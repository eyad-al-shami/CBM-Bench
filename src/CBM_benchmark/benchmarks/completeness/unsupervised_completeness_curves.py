"""Compute output-completeness insertion and deletion curves."""

from __future__ import annotations

import numpy as np
import torch
from tqdm import tqdm

from ...models.unsupervised.model_adapter import ConceptScorer, validate_concept_scores
from ..unsupervised_common import to_tensor
from .output_completeness import accuracy_from_logits


def _get_images_and_labels(batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Return images and class labels from one dataloader batch."""
    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
        raise ValueError("Expected batch format with at least images and class labels.")
    return to_tensor(batch[0], "images"), to_tensor(batch[1], "class_labels")


def _get_curve_points(num_concepts: int, step: int) -> list[int]:
    """Return the numbers of retained or removed concepts to evaluate."""
    if step < 1:
        raise ValueError("step must be at least 1.")

    points = list(range(0, num_concepts + 1, step))
    if points[-1] != num_concepts:
        points.append(num_concepts)
    return points


@torch.no_grad()
def compute_completeness_curves(
    model: ConceptScorer,
    dataloader,
    probe: torch.nn.Linear,
    rankings: torch.Tensor,
    num_concepts: int,
    num_classes: int,
    step: int,
    device: torch.device,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute class-conditional insertion and deletion accuracy curves."""
    expected_shape = (num_classes, num_concepts)
    if tuple(rankings.shape) != expected_shape:
        raise ValueError(
            f"Rankings must have shape {expected_shape}, got {tuple(rankings.shape)}."
        )

    points = _get_curve_points(num_concepts=num_concepts, step=step)
    insertion_correct = torch.zeros(len(points), device=device)
    deletion_correct = torch.zeros(len(points), device=device)
    sample_count = 0
    rankings = rankings.to(device=device, dtype=torch.long)

    for batch in tqdm(dataloader, desc="Compute unsupervised completeness curves"):
        images, labels = _get_images_and_labels(batch)
        images = images.to(device=device, non_blocking=True)
        labels = labels.long().view(-1).to(device=device, non_blocking=True)

        scores = validate_concept_scores(model.get_concept_scores(images), images)
        if scores.shape[1] != num_concepts:
            raise ValueError(
                "Model concept count changed during curve computation: "
                f"expected {num_concepts}, got {scores.shape[1]}."
            )
        if labels.shape[0] != images.shape[0]:
            raise ValueError("Class-label batch size does not match image batch size.")
        if labels.min().item() < 0 or labels.max().item() >= num_classes:
            raise ValueError("Class label is outside the linear probe class range.")

        scores = scores.to(dtype=torch.float32)
        class_rankings = rankings[labels]
        sample_count += int(labels.shape[0])

        for point_index, num_selected in enumerate(points):
            selected_mask = torch.zeros_like(scores)
            if num_selected > 0:
                selected_indices = class_rankings[:, :num_selected]
                selected_mask.scatter_(1, selected_indices, 1.0)

            insertion_logits = probe(scores * selected_mask)
            deletion_logits = probe(scores * (1.0 - selected_mask))
            insertion_correct[point_index] += accuracy_from_logits(insertion_logits, labels)
            deletion_correct[point_index] += accuracy_from_logits(deletion_logits, labels)

    if sample_count == 0:
        raise ValueError("The evaluation dataloader is empty.")

    point_array = np.asarray(points, dtype=np.int32)
    fraction_array = point_array.astype(np.float32) / float(num_concepts)
    return {
        "class_conditional": {
            "m": point_array,
            "x": fraction_array,
            "deletion": (deletion_correct / sample_count).cpu().numpy(),
            "insertion": (insertion_correct / sample_count).cpu().numpy(),
        }
    }

"""Compute class-conditional concept utility rankings."""

from __future__ import annotations

import torch
from tqdm import tqdm

from ...models.unsupervised.model_adapter import ConceptScorer, validate_concept_scores
from ..unsupervised_common import to_tensor


def _get_images_and_labels(batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Return images and class labels from one dataloader batch."""
    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
        raise ValueError("Expected batch format with at least images and class labels.")
    return to_tensor(batch[0], "images"), to_tensor(batch[1], "class_labels")


@torch.no_grad()
def get_num_model_concepts(
    model: ConceptScorer,
    dataloader,
    device: torch.device,
) -> int:
    """Read the number of concepts from the first dataloader batch."""
    for batch in dataloader:
        images, _ = _get_images_and_labels(batch)
        images = images.to(device=device, non_blocking=True)
        scores = validate_concept_scores(model.get_concept_scores(images), images)
        return int(scores.shape[1])
    raise ValueError("The ranking dataloader is empty.")


@torch.no_grad()
def compute_utility_ranking(
    model: ConceptScorer,
    dataloader,
    probe: torch.nn.Linear,
    num_concepts: int,
    num_classes: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute mean utility and descending concept order for every class.

    For a linear probe, a concept's contribution to the true-class logit is
    its concept score multiplied by its true-class probe weight. Utility is the
    absolute value of that contribution.

    Returns:
        Class sample counts, mean class utilities, and class-specific rankings.
    """
    class_counts = torch.zeros(num_classes, dtype=torch.long, device=device)
    utility_sums = torch.zeros(num_classes, num_concepts, device=device)

    for batch in tqdm(dataloader, desc="Compute class-conditional utility ranking"):
        images, labels = _get_images_and_labels(batch)
        images = images.to(device=device, non_blocking=True)
        labels = labels.long().view(-1).to(device=device, non_blocking=True)

        scores = validate_concept_scores(model.get_concept_scores(images), images)
        if scores.shape[1] != num_concepts:
            raise ValueError(
                "Model concept count changed during utility ranking: "
                f"expected {num_concepts}, got {scores.shape[1]}."
            )
        if labels.shape[0] != images.shape[0]:
            raise ValueError("Class-label batch size does not match image batch size.")
        if labels.min().item() < 0 or labels.max().item() >= num_classes:
            raise ValueError("Class label is outside the linear probe class range.")

        scores = scores.to(dtype=torch.float32)
        sample_utilities = (scores * probe.weight[labels]).abs()

        for class_index in labels.unique(sorted=True).tolist():
            class_index = int(class_index)
            class_mask = labels == class_index
            utility_sums[class_index] += sample_utilities[class_mask].sum(dim=0)
            class_counts[class_index] += class_mask.sum()

    missing_classes = torch.nonzero(class_counts == 0, as_tuple=False).flatten().tolist()
    if missing_classes:
        raise ValueError(f"Ranking split does not contain class ids: {missing_classes}")

    mean_utilities = utility_sums / class_counts.unsqueeze(1)
    rankings = torch.argsort(mean_utilities, dim=1, descending=True)
    return class_counts.cpu(), mean_utilities.cpu(), rankings.cpu()

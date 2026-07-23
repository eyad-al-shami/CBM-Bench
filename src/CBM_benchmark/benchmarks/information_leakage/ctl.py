"""Concept-to-label leakage for supervised concept models."""

import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from ...models.supervised.model_adapter import (
    ConceptPredictor,
    validate_concept_predictions,
)
from .mutual_information import (
    estimate_concept_label_mutual_information,
    estimate_discrete_mutual_information,
)


def compute_ctl(
    predictions: np.ndarray,
    ground_truth: np.ndarray,
    task_labels: np.ndarray,
    concept_output_type: str,
    n_neighbors: int = 3,
    repeats: int = 5,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute the paper's CTL score.

    For each concept, CTL is the positive difference between predicted and
    ground-truth concept mutual information with the task label, normalized by
    task-label entropy. The returned score is averaged over concepts and
    repeated estimates.

    Args:
        predictions: Predicted concepts with shape ``[N, K]``.
        ground_truth: Binary ground-truth concepts with shape ``[N, K]``.
        task_labels: Integer task labels with shape ``[N]``.
        concept_output_type: ``"binary"`` or ``"probability"``.
        n_neighbors: Neighbor count for probability mutual information.
        repeats: Number of repeated estimates. Repeats account for the small
            random perturbation used by the probability estimator.

    Returns:
        The mean CTL score, mean per-concept CTL values, and one mean CTL value
        per repeat.
    """
    predictions = np.asarray(predictions)
    ground_truth = np.asarray(ground_truth)
    task_labels = np.asarray(task_labels).reshape(-1)

    if predictions.ndim != 2 or ground_truth.ndim != 2:
        raise ValueError("predictions and ground_truth must have shape [N, K].")
    if predictions.shape != ground_truth.shape:
        raise ValueError("predictions and ground_truth must have the same shape.")
    if predictions.shape[0] != task_labels.shape[0]:
        raise ValueError("concept arrays and task_labels must contain the same samples.")
    if predictions.shape[0] == 0 or predictions.shape[1] == 0:
        raise ValueError("CTL requires at least one sample and one concept.")
    if concept_output_type not in {"binary", "probability"}:
        raise ValueError("concept_output_type must be 'binary' or 'probability'.")
    if not np.isfinite(predictions).all():
        raise ValueError("predictions contain non-finite values.")
    if not np.all((ground_truth == 0) | (ground_truth == 1)):
        raise ValueError("ground_truth must contain only 0 and 1.")
    if not np.issubdtype(task_labels.dtype, np.integer):
        raise TypeError("task_labels must contain integers.")
    if repeats < 1:
        raise ValueError("repeats must be at least 1.")
    if n_neighbors < 1:
        raise ValueError("n_neighbors must be at least 1.")

    if concept_output_type == "binary":
        if not np.all((predictions == 0) | (predictions == 1)):
            raise ValueError("binary predictions must contain only 0 and 1.")
    else:
        if not np.issubdtype(predictions.dtype, np.floating):
            raise TypeError("probability predictions must be floating point.")
        if not np.all((predictions >= 0) & (predictions <= 1)):
            raise ValueError("probability predictions must be in [0, 1].")

    task_entropy = estimate_discrete_mutual_information(task_labels, task_labels)
    if task_entropy <= 0:
        raise ValueError("task labels have zero entropy; CTL is undefined.")

    ground_truth_mi = estimate_concept_label_mutual_information(
        ground_truth,
        task_labels,
        "binary",
        n_neighbors,
    )
    ctl_by_repeat = []
    for _ in range(repeats):
        predicted_mi = estimate_concept_label_mutual_information(
            predictions,
            task_labels,
            concept_output_type,
            n_neighbors,
        )
        ctl_by_repeat.append(
            np.maximum((predicted_mi - ground_truth_mi) / task_entropy, 0.0)
        )

    ctl_by_repeat = np.stack(ctl_by_repeat)
    per_concept_ctl = ctl_by_repeat.mean(axis=0)
    ctl_per_repeat = ctl_by_repeat.mean(axis=1)
    return float(ctl_per_repeat.mean()), per_concept_ctl, ctl_per_repeat


@torch.no_grad()
def collect_ctl_inputs(
    model: ConceptPredictor,
    dataloader: torch.utils.data.DataLoader,
    device: str | torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect model predictions, ground-truth concepts, and task labels."""
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must inherit torch.nn.Module.")
    if not isinstance(model, ConceptPredictor):
        raise TypeError("model must implement ConceptPredictor.")

    all_predictions = []
    all_ground_truth = []
    all_task_labels = []

    for batch in tqdm(dataloader, desc="Collecting CTL inputs"):
        if not isinstance(batch, (tuple, list)) or len(batch) < 3:
            raise ValueError(
                "CTL expects images, task labels, and concept labels at batch "
                "positions 0, 1, and 2."
            )

        images = batch[0]
        task_labels = batch[1]
        ground_truth = batch[2]
        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise ValueError("batch images must have shape [B, C, H, W].")
        if not isinstance(task_labels, torch.Tensor) or task_labels.ndim != 1:
            raise ValueError("batch task labels must be a tensor with shape [B].")
        if not isinstance(ground_truth, torch.Tensor) or ground_truth.ndim != 2:
            raise ValueError("batch concept labels must be a tensor with shape [B, K].")
        if task_labels.shape[0] != images.shape[0]:
            raise ValueError("task-label batch size does not match images.")

        images = images.to(device)
        predictions = validate_concept_predictions(
            model.get_concept_predictions(images),
            images,
            model.concept_output_type,
        )
        if tuple(predictions.shape) != tuple(ground_truth.shape):
            raise ValueError(
                "concept predictions and ground-truth concepts must have the "
                "same shape."
            )
        if not torch.all((ground_truth == 0) | (ground_truth == 1)):
            raise ValueError("ground-truth concepts must contain only 0 and 1.")
        if torch.is_floating_point(task_labels) or task_labels.dtype == torch.bool:
            raise TypeError("task labels must contain integers.")

        all_predictions.append(predictions.detach().cpu())
        all_ground_truth.append(ground_truth.detach().cpu())
        all_task_labels.append(task_labels.detach().cpu())

    if not all_predictions:
        raise ValueError("dataloader produced no samples for CTL.")

    return (
        torch.cat(all_predictions).numpy(),
        torch.cat(all_ground_truth).numpy(),
        torch.cat(all_task_labels).numpy(),
    )


def run_ctl_benchmark(
    model: ConceptPredictor,
    dataloader: torch.utils.data.DataLoader,
    device: str | torch.device,
    benchmark_root: str,
    dataset_name: str,
    model_name: str,
    run_subdir: str,
    n_neighbors: int = 3,
    repeats: int = 5,
) -> dict:
    """Collect inputs, compute CTL, and save a JSON result.

    Results are written under
    ``<benchmark_root>/results/<dataset>/<model>/<run_subdir>``.
    """
    predictions, ground_truth, task_labels = collect_ctl_inputs(
        model,
        dataloader,
        device,
    )
    ctl, per_concept_ctl, ctl_per_repeat = compute_ctl(
        predictions,
        ground_truth,
        task_labels,
        model.concept_output_type,
        n_neighbors=n_neighbors,
        repeats=repeats,
    )

    output_dir = (
        Path(benchmark_root)
        / "results"
        / dataset_name
        / model_name
        / run_subdir
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "ctl.json"
    result = {
        "ctl": ctl,
        "per_concept_ctl": per_concept_ctl.tolist(),
        "ctl_per_repeat": ctl_per_repeat.tolist(),
        "num_samples": int(predictions.shape[0]),
        "num_concepts": int(predictions.shape[1]),
        "concept_output_type": model.concept_output_type,
        "n_neighbors": int(n_neighbors),
        "repeats": int(repeats),
        "formula": "max(0, I(c_hat_i; y) / H(y) - I(c_true_i; y) / H(y))",
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"CTL: {ctl:.6f}")
    print(f"CTL results: {result_path}")
    return result

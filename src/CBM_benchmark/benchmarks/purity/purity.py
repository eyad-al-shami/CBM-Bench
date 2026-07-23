"""Variation-of-information purity for supervised concept models."""

import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from ...models.supervised.model_adapter import (
    ConceptPredictor,
    validate_concept_predictions,
)


def _xlogx(values: np.ndarray) -> np.ndarray:
    """Return ``x * log(x)`` with ``0 * log(0) = 0``."""
    result = np.zeros_like(values, dtype=np.float64)
    positive = values > 0
    result[positive] = values[positive] * np.log(values[positive])
    return result


def _row_entropies(probabilities: np.ndarray, log_base: float) -> np.ndarray:
    """Return one entropy for every row of a probability matrix."""
    return -_xlogx(probabilities).sum(axis=1) / log_base


def discretize_concept_predictions(
    predictions: np.ndarray,
    concept_output_type: str,
    bins: int,
) -> tuple[np.ndarray, int]:
    """Convert binary predictions or probabilities into discrete values."""
    if concept_output_type == "binary":
        if not np.all((predictions == 0) | (predictions == 1)):
            raise ValueError("binary concept predictions must contain only 0 and 1.")
        return predictions.astype(np.int64, copy=False), 2

    if concept_output_type != "probability":
        raise ValueError("concept_output_type must be 'binary' or 'probability'.")
    if bins < 2:
        raise ValueError("bins must be at least 2 for probability predictions.")
    if not np.issubdtype(predictions.dtype, np.floating):
        raise TypeError("probability concept predictions must be floating point.")
    if not np.all((predictions >= 0) & (predictions <= 1)):
        raise ValueError("probability concept predictions must be in [0, 1].")

    num_samples, num_concepts = predictions.shape
    discrete = np.empty((num_samples, num_concepts), dtype=np.int64)
    quantiles = np.linspace(0.0, 1.0, bins + 1)[1:-1]
    for concept_idx in range(num_concepts):
        edges = np.quantile(predictions[:, concept_idx], quantiles)
        discrete[:, concept_idx] = np.searchsorted(
            edges,
            predictions[:, concept_idx],
            side="right",
        )
    return discrete, bins


def compute_vi_agreement_matrix(
    predictions: np.ndarray,
    ground_truth: np.ndarray,
    concept_output_type: str,
    bins: int = 10,
    base: float = 2.0,
) -> np.ndarray:
    """Return ``A[i,j] = 1 / (1 + VI(C_i, Z_j))``.

    Args:
        predictions: Model concept predictions shaped ``[N, K]``.
        ground_truth: Binary ground-truth concepts shaped ``[N, K]``.
        concept_output_type: ``"binary"`` or ``"probability"``.
        bins: Quantile bins used for probability predictions.
        base: Logarithm base used for variation of information.
    """
    predictions = np.asarray(predictions)
    ground_truth = np.asarray(ground_truth)
    if predictions.ndim != 2 or ground_truth.ndim != 2:
        raise ValueError("predictions and ground_truth must have shape [N, K].")
    if predictions.shape != ground_truth.shape:
        raise ValueError(
            "predictions and ground_truth must have the same shape, "
            f"got {predictions.shape} and {ground_truth.shape}."
        )
    if predictions.shape[0] == 0 or predictions.shape[1] < 2:
        raise ValueError("purity requires samples and at least two concepts.")
    if not np.isfinite(predictions).all():
        raise ValueError("predictions contain non-finite values.")
    if not np.all((ground_truth == 0) | (ground_truth == 1)):
        raise ValueError("ground_truth must contain only 0 and 1.")
    if base <= 1:
        raise ValueError("base must be greater than 1.")

    discrete, bins_used = discretize_concept_predictions(
        predictions,
        concept_output_type,
        bins,
    )
    num_samples, num_concepts = discrete.shape
    log_base = np.log(base)

    ground_truth = ground_truth.astype(np.float64, copy=False)
    probability_one = ground_truth.mean(axis=0)
    probability_zero = 1.0 - probability_one
    agreement = np.zeros((num_concepts, num_concepts), dtype=np.float64)
    sample_indices = np.arange(num_samples)

    for predicted_idx in range(num_concepts):
        predicted_values = discrete[:, predicted_idx]
        bin_counts = np.bincount(
            predicted_values,
            minlength=bins_used,
        ).astype(np.float64)
        bin_probabilities = bin_counts / num_samples
        one_hot_bins = np.zeros((num_samples, bins_used), dtype=np.float64)
        one_hot_bins[sample_indices, predicted_values] = 1.0
        positive_counts = ground_truth.T @ one_hot_bins
        negative_counts = bin_counts[None, :] - positive_counts

        safe_bin_counts = np.where(bin_counts > 0, bin_counts, 1.0)
        probability_positive_given_bin = positive_counts / safe_bin_counts[None, :]
        probability_negative_given_bin = 1.0 - probability_positive_given_bin
        ground_truth_entropy_given_bin = -(
            _xlogx(probability_negative_given_bin)
            + _xlogx(probability_positive_given_bin)
        ) / log_base
        ground_truth_given_prediction = (
            ground_truth_entropy_given_bin * bin_probabilities[None, :]
        ).sum(axis=1)

        positive_totals = probability_one * num_samples
        negative_totals = probability_zero * num_samples
        safe_positive_totals = np.where(
            positive_totals > 0,
            positive_totals,
            1.0,
        )[:, None]
        safe_negative_totals = np.where(
            negative_totals > 0,
            negative_totals,
            1.0,
        )[:, None]
        prediction_given_positive = positive_counts / safe_positive_totals
        prediction_given_negative = negative_counts / safe_negative_totals
        prediction_given_ground_truth = (
            probability_one
            * _row_entropies(prediction_given_positive, log_base)
            + probability_zero
            * _row_entropies(prediction_given_negative, log_base)
        )

        variation_of_information = (
            ground_truth_given_prediction + prediction_given_ground_truth
        )
        agreement[:, predicted_idx] = 1.0 / (1.0 + variation_of_information)

    return agreement


def compute_purity(agreement: np.ndarray) -> tuple[float, np.ndarray]:
    """Return mean purity and per-concept top-one minus top-two margins."""
    agreement = np.asarray(agreement, dtype=np.float64)
    if (
        agreement.ndim != 2
        or agreement.shape[0] != agreement.shape[1]
        or agreement.shape[1] < 2
    ):
        raise ValueError("agreement must have shape [K, K] with K at least 2.")
    top_two = np.partition(agreement, -2, axis=1)[:, -2:]
    margins = top_two.max(axis=1) - top_two.min(axis=1)
    return float(margins.mean()), margins


@torch.no_grad()
def collect_concept_predictions(
    model: ConceptPredictor,
    dataloader: torch.utils.data.DataLoader,
    device: str | torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect model predictions and binary concept labels from a dataloader."""
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must inherit torch.nn.Module.")
    if not isinstance(model, ConceptPredictor):
        raise TypeError("model must implement ConceptPredictor.")
    if model.concept_output_type not in {"binary", "probability"}:
        raise ValueError(
            "model.concept_output_type must be 'binary' or 'probability'."
        )

    all_predictions = []
    all_ground_truth = []
    for batch in tqdm(dataloader, desc="Collecting concept predictions for purity"):
        if not isinstance(batch, (tuple, list)) or len(batch) < 3:
            raise ValueError(
                "purity expects each batch to contain images at index 0 and "
                "ground-truth concepts at index 2."
            )
        images = batch[0].to(device)
        ground_truth = batch[2]
        if not isinstance(ground_truth, torch.Tensor):
            ground_truth = torch.as_tensor(ground_truth)
        if ground_truth.ndim == 1:
            ground_truth = ground_truth.unsqueeze(0)

        predictions = validate_concept_predictions(
            model.get_concept_predictions(images),
            images,
            model.concept_output_type,
        )
        if tuple(predictions.shape) != tuple(ground_truth.shape):
            raise ValueError(
                "concept predictions and ground-truth concepts must have the "
                f"same shape, got {tuple(predictions.shape)} and "
                f"{tuple(ground_truth.shape)}."
            )
        if not torch.all((ground_truth == 0) | (ground_truth == 1)):
            raise ValueError("ground-truth concepts must contain only 0 and 1.")

        all_predictions.append(predictions.detach().cpu())
        all_ground_truth.append(ground_truth.detach().cpu())

    if not all_predictions:
        raise ValueError("dataloader produced no samples for purity.")

    return (
        torch.cat(all_predictions).numpy(),
        torch.cat(all_ground_truth).numpy(),
    )


def run_purity_benchmark(
    model: ConceptPredictor,
    dataloader: torch.utils.data.DataLoader,
    device: str | torch.device,
    benchmark_root: str,
    dataset_name: str,
    model_name: str,
    run_subdir: str,
    bins: int = 10,
    base: float = 2.0,
) -> dict:
    """Compute and save supervised VI-based concept purity.

    Results are written under
    ``<benchmark_root>/results/<dataset>/<model>/<run_subdir>``.
    """
    predictions, ground_truth = collect_concept_predictions(
        model,
        dataloader,
        device,
    )
    agreement = compute_vi_agreement_matrix(
        predictions,
        ground_truth,
        model.concept_output_type,
        bins=bins,
        base=base,
    )
    purity, margins = compute_purity(agreement)

    output_dir = (
        Path(benchmark_root)
        / "results"
        / dataset_name
        / model_name
        / run_subdir
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    agreement_path = output_dir / "vi_agreement_matrix.npy"
    result_path = output_dir / "purity.json"

    np.save(agreement_path, agreement)
    result = {
        "purity": purity,
        "per_concept_purity": margins.tolist(),
        "num_samples": int(predictions.shape[0]),
        "num_concepts": int(predictions.shape[1]),
        "concept_output_type": model.concept_output_type,
        "agreement_formula": "1 / (1 + VI)",
        "bins": int(bins) if model.concept_output_type == "probability" else 2,
        "log_base": float(base),
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"Purity: {purity:.6f}")
    print(f"Purity agreement matrix: {agreement_path}")
    print(f"Purity results: {result_path}")
    return result

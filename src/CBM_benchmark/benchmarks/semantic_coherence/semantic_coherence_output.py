"""Output helpers for supervised and label-free semantic coherence."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch


def get_supervised_scores_csv_path(
    benchmark_root: str,
    dataset_name: str,
    model_name: str,
    run_subdir: str,
) -> Path:
    """Return the supervised semantic-coherence CSV path for one run."""
    return (
        Path(benchmark_root)
        / "results"
        / dataset_name
        / model_name
        / run_subdir
        / f"semantic_coherence_{model_name}.csv"
    )


def write_supervised_scores_csv(
    out_csv_path: str | Path,
    rows: list[dict[str, Any]],
) -> None:
    """Write supervised per-concept semantic-coherence scores."""
    path = Path(out_csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "concept_idx",
                "concept_name",
                "n_samples",
                "semantic_coherence",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def get_scores_csv_path(
    benchmark_root: str,
    dataset_name: str,
    model_name: str,
    run_subdir: str,
) -> Path:
    """Return the semantic-coherence CSV path for one benchmark run."""
    return (
        Path(benchmark_root)
        / "unsupervised_label_free"
        / "results"
        / dataset_name
        / model_name
        / run_subdir
        / f"semantic_coherence_{model_name}.csv"
    )


def get_checkpoint_path(
    out_csv_path: str,
    configured_path: str | None,
) -> Path:
    """Return the configured checkpoint path or the path beside the CSV."""
    if configured_path is not None and str(configured_path).strip() != "":
        return Path(configured_path)
    return Path(out_csv_path).with_suffix(".streaming_checkpoint.pt")


def save_checkpoint(
    checkpoint_path: Path,
    metadata: dict[str, Any],
    embedding_sums: torch.Tensor,
    sample_counts: torch.Tensor,
    concept_names: dict[int, str],
    processed_image_ids: set[int | str],
) -> None:
    """Save the semantic-coherence streaming state."""
    payload = {
        "metadata": metadata,
        "sum_u": embedding_sums.cpu(),
        "count": sample_counts.cpu(),
        "concept_name_by_idx": dict(concept_names),
        "processed_image_ids": sorted(str(image_id) for image_id in processed_image_ids),
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, checkpoint_path)


def load_checkpoint(
    checkpoint_path: Path,
    expected_metadata: dict[str, Any],
    expected_hidden_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[int, str], set[int | str]]:
    """Load and strictly validate the semantic-coherence streaming state."""
    payload = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"Checkpoint must contain a dictionary: {checkpoint_path}")

    metadata = payload.get("metadata")
    if metadata != expected_metadata:
        raise ValueError(
            "Semantic-coherence checkpoint metadata mismatch. "
            f"checkpoint={metadata}, expected={expected_metadata}"
        )

    embedding_sums = payload.get("sum_u")
    sample_counts = payload.get("count")
    concept_names = payload.get("concept_name_by_idx")
    raw_image_ids = payload.get("processed_image_ids")

    if not isinstance(embedding_sums, torch.Tensor):
        raise TypeError("Checkpoint field 'sum_u' must be a tensor.")
    if not isinstance(sample_counts, torch.Tensor):
        raise TypeError("Checkpoint field 'count' must be a tensor.")
    if not isinstance(concept_names, dict):
        raise TypeError("Checkpoint field 'concept_name_by_idx' must be a dictionary.")
    if not isinstance(raw_image_ids, list):
        raise TypeError("Checkpoint field 'processed_image_ids' must be a list.")

    num_concepts = int(expected_metadata["num_concepts"])
    expected_sum_shape = (num_concepts, int(expected_hidden_dim))
    if tuple(embedding_sums.shape) != expected_sum_shape:
        raise ValueError(
            f"Checkpoint sum_u must have shape {expected_sum_shape}, "
            f"got {tuple(embedding_sums.shape)}."
        )
    if tuple(sample_counts.shape) != (num_concepts,):
        raise ValueError(
            f"Checkpoint count must have shape {(num_concepts,)}, "
            f"got {tuple(sample_counts.shape)}."
        )

    processed_image_ids: set[int | str] = set()
    for raw_image_id in raw_image_ids:
        try:
            processed_image_ids.add(int(raw_image_id))
        except (TypeError, ValueError):
            processed_image_ids.add(str(raw_image_id))

    return (
        embedding_sums.to(dtype=torch.float64),
        sample_counts.to(dtype=torch.long),
        concept_names,
        processed_image_ids,
    )


def write_scores_csv(out_csv_path: str, rows: list[dict[str, Any]]) -> None:
    """Write already-computed per-concept semantic-coherence rows."""
    path = Path(out_csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "concept_idx",
                "concept_name",
                "n_samples",
                "is_covered",
                "semantic_coherence",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

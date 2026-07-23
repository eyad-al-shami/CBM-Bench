"""Run the complete unsupervised output-completeness workflow."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ...models.unsupervised.model_adapter import ConceptScorer
from ..unsupervised_common import load_linear_probe_head
from .output_completeness import (
    compute_summary_metrics,
    plot_and_save_curves,
    save_curves_csv,
    save_summary_csv,
)
from .unsupervised_completeness_curves import compute_completeness_curves
from .unsupervised_utility_ranking import compute_utility_ranking, get_num_model_concepts


def _get_probe_path(probe_dir: str, model_name: str, dataset_name: str) -> Path:
    """Return the exact user-specified linear probe path."""
    path = (
        Path(probe_dir).expanduser()
        / f"{model_name}-{dataset_name}-linear_probe.pt"
    )
    if not path.is_file():
        raise FileNotFoundError(f"Linear probe checkpoint not found: {path}")
    return path


def _get_ranking_path(
    benchmark_root: str,
    dataset_name: str,
    model_name: str,
    run_subdir: str,
) -> Path:
    """Return the utility-ranking output path."""
    return (
        Path(benchmark_root)
        / "unsupervised"
        / "input"
        / dataset_name
        / model_name
        / run_subdir
        / "utility-ranking.pt"
    )


def _get_results_dir(
    benchmark_root: str,
    dataset_name: str,
    model_name: str,
    run_subdir: str,
) -> Path:
    """Return the output-completeness results directory."""
    return (
        Path(benchmark_root)
        / "unsupervised"
        / "results"
        / dataset_name
        / model_name
        / run_subdir
    )


def _save_ranking(
    path: Path,
    class_counts: torch.Tensor,
    mean_utilities: torch.Tensor,
    rankings: torch.Tensor,
    model_name: str,
    dataset_name: str,
    seed: int | str,
    run_subdir: str,
    ranking_phase: str,
    probe_path: Path,
) -> None:
    """Save the utility ranking and the metadata required to interpret it."""
    payload = {
        "schema_version": 1,
        "dataset_name": dataset_name,
        "model_name": model_name,
        "seed": str(seed),
        "run_subdir": run_subdir,
        "ranking_phase": ranking_phase,
        "ordering_source": "utility",
        "ordering_scope": "class_conditional",
        "score_type": "true_class_logit_abs_change",
        "baseline_type": "zero_model_concept_score",
        "num_model_concepts": int(rankings.shape[1]),
        "num_classes": int(rankings.shape[0]),
        "probe_path": str(probe_path),
        "class_count": class_counts,
        "u_per_class": mean_utilities,
        "pi_per_class": rankings,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def _save_results(
    curves: dict[str, dict[str, np.ndarray]],
    output_dir: Path,
    model_name: str,
    dataset_name: str,
    ranking_phase: str,
) -> tuple[Path, Path, Path, list[dict]]:
    """Save completeness curves, summary values, JSON, and plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{model_name}-{dataset_name}-utility-{ranking_phase}"
    curves_path = output_dir / f"{filename}-curves.csv"
    summary_path = output_dir / f"{filename}-summary.csv"
    json_path = output_dir / f"{filename}-curves.json"

    save_curves_csv(curves, curves_path, model_name)
    summary = compute_summary_metrics(curves)
    save_summary_csv(summary, summary_path, model_name, dataset_name)

    json_curves = {
        mode: {key: value.tolist() for key, value in values.items()}
        for mode, values in curves.items()
    }
    json_path.write_text(json.dumps(json_curves, indent=2), encoding="utf-8")
    plot_and_save_curves(curves, output_dir, f"{model_name}-utility-{ranking_phase}")
    return curves_path, summary_path, json_path, summary


@torch.no_grad()
def run_output_completeness_unsupervised(
    model: ConceptScorer,
    model_name: str,
    ranking_dataloader,
    evaluation_dataloader,
    dataset_name: str,
    benchmark_root: str,
    run_subdir: str,
    seed: int | str,
    device: str | torch.device,
    probe_dir: str,
    num_classes: int,
    ranking_phase: str = "val",
    save_ranking: bool = True,
    step: int = 1,
    metric: str = "accuracy",
) -> dict[str, object]:
    """Compute the utility ranking and output-completeness curves.

    The validation loader determines the class-specific utility ranking. The
    evaluation loader determines the insertion and deletion curves. The user
    supplies the directory containing the trained linear probe.

    Args:
        model: Model implementing the ``ConceptScorer`` interface.
        model_name: Model name used in the probe filename and output paths.
        ranking_dataloader: Validation dataloader used for utility ranking.
        evaluation_dataloader: Evaluation dataloader used for the curves.
        dataset_name: Dataset name used in the probe filename and output paths.
        benchmark_root: Root directory for benchmark outputs.
        run_subdir: User-configured run directory.
        seed: Seed stored in ranking metadata.
        device: Device used by the model, probe, and benchmark tensors.
        probe_dir: Directory containing the trained linear probe.
        ranking_phase: Name of the ranking split, normally ``val``.
        save_ranking: Whether to save the computed utility ranking.
        step: Number of concepts added or removed between curve points.
        metric: Evaluation metric. Only ``accuracy`` is supported.
        num_classes: Expected number of dataset classes.

    Returns:
        Output paths, curves, and summary values.
    """
    if not isinstance(model, ConceptScorer):
        raise TypeError("model must implement ConceptScorer.")
    if ranking_dataloader is None:
        raise ValueError("ranking_dataloader must be provided.")
    if evaluation_dataloader is None:
        raise ValueError("evaluation_dataloader must be provided.")
    if not benchmark_root:
        raise ValueError("benchmark_root must be provided.")
    if not run_subdir:
        raise ValueError("run_subdir must be provided.")
    if not probe_dir:
        raise ValueError("probe_dir must be provided.")
    if metric != "accuracy":
        raise ValueError("Only the accuracy metric is supported.")

    device = torch.device(device)
    num_concepts = get_num_model_concepts(model, ranking_dataloader, device)
    probe_path = _get_probe_path(probe_dir, model_name, dataset_name)
    probe, probe_num_classes = load_linear_probe_head(
        probe_path=probe_path,
        expected_in_features=num_concepts,
        device=device,
    )

    if int(num_classes) != probe_num_classes:
        raise ValueError(
            f"Dataset has {num_classes} classes but the probe has "
            f"{probe_num_classes} classes."
        )

    class_counts, mean_utilities, rankings = compute_utility_ranking(
        model=model,
        dataloader=ranking_dataloader,
        probe=probe,
        num_concepts=num_concepts,
        num_classes=probe_num_classes,
        device=device,
    )

    ranking_path = None
    if save_ranking:
        ranking_path = _get_ranking_path(
            benchmark_root, dataset_name, model_name, run_subdir
        )
        _save_ranking(
            path=ranking_path,
            class_counts=class_counts,
            mean_utilities=mean_utilities,
            rankings=rankings,
            model_name=model_name,
            dataset_name=dataset_name,
            seed=seed,
            run_subdir=run_subdir,
            ranking_phase=ranking_phase,
            probe_path=probe_path,
        )

    curves = compute_completeness_curves(
        model=model,
        dataloader=evaluation_dataloader,
        probe=probe,
        rankings=rankings,
        num_concepts=num_concepts,
        num_classes=probe_num_classes,
        step=step,
        device=device,
    )

    output_dir = _get_results_dir(
        benchmark_root, dataset_name, model_name, run_subdir
    )
    curves_path, summary_path, json_path, summary = _save_results(
        curves=curves,
        output_dir=output_dir,
        model_name=model_name,
        dataset_name=dataset_name,
        ranking_phase=ranking_phase,
    )

    if ranking_path is not None:
        print(f"Saved utility ranking: {ranking_path}")
    print(f"Used linear probe: {probe_path}")
    print(f"Saved curves: {curves_path}")
    print(f"Saved summary: {summary_path}")

    return {
        "ranking_artifact_path": str(ranking_path) if ranking_path else None,
        "curves_csv_path": str(curves_path),
        "summary_csv_path": str(summary_path),
        "json_path": str(json_path),
        "curves": curves,
        "summary": summary,
    }

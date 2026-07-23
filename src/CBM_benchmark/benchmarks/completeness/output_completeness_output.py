"""Save and plot output-completeness results."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def save_curves_csv(
    curves: dict[str, dict[str, np.ndarray]],
    output_path: Path,
    model_name: str,
) -> None:
    """Save insertion and deletion curve points as CSV rows."""
    fieldnames = [
        "model_name",
        "ordering",
        "variant",
        "m",
        "fraction",
        "performance",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for ordering, values in curves.items():
            for variant in ("deletion", "insertion"):
                for index, point in enumerate(values["m"]):
                    writer.writerow(
                        {
                            "model_name": model_name,
                            "ordering": ordering,
                            "variant": variant,
                            "m": int(point),
                            "fraction": float(values["x"][index]),
                            "performance": float(values[variant][index]),
                        }
                    )


def save_summary_csv(
    summary: list[dict[str, float | str]],
    output_path: Path,
    model_name: str,
    dataset_name: str,
) -> None:
    """Save output-completeness summary values as CSV rows."""
    fieldnames = [
        "model_name",
        "dataset_name",
        "ordering",
        "del_auc",
        "del_aopc",
        "ins_auc",
        "ins_aopc",
        "full_perf_del",
        "base_perf_del",
        "base_perf_ins",
        "full_perf_ins",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for values in summary:
            writer.writerow(
                {
                    "model_name": model_name,
                    "dataset_name": dataset_name,
                    **values,
                }
            )


def plot_and_save_curves(
    curves: dict[str, dict[str, np.ndarray]],
    output_dir: Path,
    model_name: str,
) -> None:
    """Save one insertion/deletion plot for each ordering."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for ordering, values in curves.items():
        figure, axis = plt.subplots()
        axis.plot(values["x"], values["deletion"], label="Deletion")
        axis.plot(values["x"], values["insertion"], label="Insertion")
        axis.set_xlabel("Selected concepts / total concepts")
        axis.set_ylabel("Task accuracy")
        axis.set_title(f"{model_name} - {ordering}")
        axis.set_ylim(0, 1)
        axis.grid(True, linewidth=0.3)
        axis.legend()
        figure.tight_layout()
        figure.savefig(
            output_dir / f"{model_name}-{ordering}-curves.png",
            dpi=200,
        )
        plt.close(figure)


def save_output_completeness_results(
    ranking_path: Path,
    output_dir: Path,
    model_name: str,
    dataset_name: str,
    seed: int | str,
    ranking_phase: str,
    class_counts: torch.Tensor,
    utilities: torch.Tensor,
    ranking: torch.Tensor,
    curves: dict[str, dict[str, np.ndarray]],
    summary: list[dict[str, float | str]],
) -> dict[str, Path]:
    """Save the ranking, curves, summary values, JSON, and plot."""
    ranking_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "schema_version": 1,
            "dataset_name": dataset_name,
            "model_name": model_name,
            "seed": str(seed),
            "ranking_phase": ranking_phase,
            "ordering_scope": "class_conditional",
            "score_type": "true_class_logit_abs_change",
            "baseline_type": "zero_bottleneck_unit",
            "baseline": 0.0,
            "num_classes": int(ranking.shape[0]),
            "num_concepts": int(ranking.shape[1]),
            "class_count": class_counts,
            "u_per_class": utilities,
            "pi_per_class": ranking,
        },
        ranking_path,
    )

    filename = f"{model_name}-{dataset_name}-utility-{ranking_phase}"
    curves_path = output_dir / f"{filename}-curves.csv"
    summary_path = output_dir / f"{filename}-summary.csv"
    json_path = output_dir / f"{filename}-curves.json"
    plot_path = output_dir / f"{model_name}-class_conditional-curves.png"

    save_curves_csv(curves, curves_path, model_name)
    save_summary_csv(summary, summary_path, model_name, dataset_name)
    json_payload = {
        "ranking_phase": ranking_phase,
        "baseline": 0.0,
        "curves": {
            ordering: {
                key: value.tolist()
                for key, value in values.items()
            }
            for ordering, values in curves.items()
        },
        "summary": summary,
    }
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    plot_and_save_curves(curves, output_dir, model_name)

    return {
        "ranking": ranking_path,
        "curves": curves_path,
        "summary": summary_path,
        "json": json_path,
        "plot": plot_path,
    }

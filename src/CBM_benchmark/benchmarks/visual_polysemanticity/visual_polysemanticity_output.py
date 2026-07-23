"""Plot and file-writing helpers for visual polysemanticity."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..unsupervised_common import sanitize_token


def get_results_dir(
    benchmark_root: str,
    dataset_name: str,
    model_name: str,
    run_subdir: str,
    silhouette_threshold: float,
    images_per_concept: int,
) -> Path:
    """Return the VPS results directory for one benchmark run."""
    threshold = f"{float(silhouette_threshold):g}"
    threshold = threshold.replace("-", "neg").replace(".", "p")
    result_name = f"sil_threshold_{threshold}_top{int(images_per_concept)}"
    return (
        Path(benchmark_root)
        / "unsupervised"
        / "results"
        / dataset_name
        / model_name
        / run_subdir
        / result_name
    )


def plot_concept_diagnostics(
    concept_idx: int,
    concept_name: str,
    analysis: dict[str, Any],
    silhouette_threshold: float,
    out_path: Path,
) -> None:
    """Write the silhouette diagnostic plot for one concept."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    valid_entries = [
        entry
        for entry in analysis["silhouette_curve"]
        if entry["silhouette"] is not None
    ]
    best_k = analysis["best_k"]

    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    if len(valid_entries) == 0:
        ax.text(0.5, 0.5, "No valid silhouette values", ha="center", va="center")
    else:
        ks = [int(entry["k"]) for entry in valid_entries]
        values = [float(entry["silhouette"]) for entry in valid_entries]
        ax.plot(ks, values, marker="o", color="tab:green")
        ax.axhline(
            y=float(silhouette_threshold),
            color="tab:red",
            linestyle="--",
            linewidth=1,
            label=f"threshold={silhouette_threshold:g}",
        )
        if best_k is not None:
            best_entry = next(
                entry for entry in valid_entries if int(entry["k"]) == int(best_k)
            )
            ax.scatter(
                [int(best_k)],
                [float(best_entry["silhouette"])],
                color="tab:purple",
                s=60,
                label=f"best_k={best_k}",
            )
        ax.legend(loc="best")

    ax.set_title("Silhouette")
    ax.set_xlabel("k")
    ax.set_ylabel("Silhouette")
    fig.suptitle(f"Concept {concept_idx}: {concept_name}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_model_label_fractions(
    model_name: str,
    summary: dict[str, Any],
    out_path: Path,
) -> None:
    """Write the model-level stacked bar chart of concept labels."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fractions = [
        ("monosemantic", float(summary["monosemantic_fraction"]), "#4daf4a"),
        ("polysemantic", float(summary["polysemantic_fraction"]), "#e41a1c"),
        ("uncertain", float(summary["uncertain_fraction"]), "#ffb000"),
    ]

    fig, ax = plt.subplots(figsize=(5, 4))
    bottom = 0.0
    for label, value, color in fractions:
        ax.bar(
            [sanitize_token(model_name)],
            [value],
            bottom=bottom,
            color=color,
            label=label,
        )
        bottom += value

    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Fraction of concept predictors")
    ax.set_title("Model-level concept label fractions")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_per_concept_csv(out_path: Path, rows: list[dict[str, Any]]) -> None:
    """Write the per-concept VPS results to CSV."""
    fieldnames = [
        "concept_idx",
        "concept_name",
        "requested_top_n",
        "dataset_size",
        "selected_candidates",
        "valid_embeddings",
        "embeddings_missing_vs_requested",
        "invalid_attributions",
        "missing_selected_images",
        "num_embeddings",
        "k_max_eff",
        "best_k",
        "best_silhouette",
        "selected_label",
        "reason",
        "cluster_sizes_at_best_k",
        "plot_path",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(out_path: Path, summary: dict[str, Any]) -> None:
    """Write the model-level VPS summary to CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)


def write_json(out_path: Path, payload: dict[str, Any]) -> None:
    """Write the complete VPS result payload to JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_report(
    out_path: Path,
    model_name: str,
    dataset_name: str,
    images_per_concept: int,
    dino_model_id: str,
    anyup_q_chunk_size: int,
    max_k: int,
    min_cluster_size: int,
    silhouette_threshold: float,
    summary: dict[str, Any],
) -> None:
    """Write the Markdown report describing the VPS run and its results."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = f"""# Visual Polysemanticity Report

## Run

- Model: `{model_name}`
- Dataset: `{dataset_name}`
- Images per concept: `{images_per_concept}`

## Design Choices

- Evidence source: this metric ranks original images by raw model concept score and keeps the top `{images_per_concept}` images per concept predictor.
- Feature source: DINO sees the original transformed image tensor, not a masked patch image.
- Attribution pooling: each selected image is attributed with respect to the selected concept, positive attribution values are normalized into pixel probabilities, and AnyUp-upsampled DINO features are pooled with those probabilities.
- No masking: the metric does not create binary masks, threshold attribution maps, save evidence JPEGs, or pass patched images to DINO.
- Clustering choice: we run `k`-means over L2-normalized pooled DINO/AnyUp embeddings, evaluate only valid multi-cluster candidates, and keep the candidate with the best silhouette score.
- Labeling policy: labels are assigned per concept predictor as `monosemantic`, `polysemantic`, or `uncertain`, while the model is summarized by fractions of those labels rather than a single categorical tag.

## Thresholds And Implications

- `max_k={max_k}` defines the largest candidate number of clusters per concept.
- `min_cluster_size={min_cluster_size}` rejects any clustering whose smallest cluster is smaller than this value.
- `silhouette_threshold={silhouette_threshold:g}` is the single separation cutoff. The concept is polysemantic when its best valid silhouette reaches this threshold, monosemantic when it stays below it, and uncertain when there is not enough valid embedding evidence.

## Model Summary

- Monosemantic fraction: `{summary["monosemantic_fraction"]:.4f}`
- Polysemantic fraction: `{summary["polysemantic_fraction"]:.4f}`
- Uncertain fraction: `{summary["uncertain_fraction"]:.4f}`
- Mean best k: `{summary["mean_best_k"] if summary["mean_best_k"] is not None else "n/a"}`
- Mean best silhouette: `{summary["mean_best_silhouette"] if summary["mean_best_silhouette"] is not None else "n/a"}`

## Backbone

- DINO model id: `{dino_model_id}`
- AnyUp q chunk size: `{anyup_q_chunk_size}`
"""
    out_path.write_text(report, encoding="utf-8")

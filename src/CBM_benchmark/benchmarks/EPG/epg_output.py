"""CSV output helpers for the supervised EPG benchmark."""

import csv
from pathlib import Path


def create_epg_output_dir(
    results_folder: str,
    dataset_name: str,
    model_name: str,
    run_subdir: str,
    attribution_method: str,
) -> Path:
    """Create and return the output directory for one EPG run."""
    output_dir = (
        Path(results_folder)
        / dataset_name
        / model_name
        / run_subdir
        / attribution_method
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def save_epg_results(
    output_dir: Path,
    model_name: str,
    attribution_method: str,
    per_image_rows: list[dict],
    average_rows: list[dict],
) -> tuple[Path, Path]:
    """Save per-image scores and per-concept averages as CSV files."""
    per_image_path = (
        output_dir
        / f"all_epg_scores-{model_name}-{attribution_method}.csv"
    )
    with per_image_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_id", "concept_name", "concept_idx", "epg_score"],
        )
        writer.writeheader()
        writer.writerows(per_image_rows)

    averages_path = (
        output_dir
        / f"epg_per_concept_avg_scores-{model_name}-{attribution_method}.csv"
    )
    with averages_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["concept_idx", "avg_epg", "n_samples"],
        )
        writer.writeheader()
        writer.writerows(average_rows)

    print(f"Saved EPG scores to: {per_image_path}")
    print(f"Saved EPG averages to: {averages_path}")
    return per_image_path, averages_path

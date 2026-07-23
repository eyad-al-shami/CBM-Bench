"""Write SUB benchmark results."""

import json
from pathlib import Path


def save_sub_results(
    output_dir: Path,
    dataset_name: str,
    model_name: str,
    seed: int | str,
    mode: str,
    correct: int,
    incorrect: int,
    evaluated: int,
) -> dict[str, object]:
    """Save SUB scores as text and JSON, then return the JSON payload."""
    output_dir.mkdir(parents=True, exist_ok=True)
    accuracy = correct / evaluated
    incorrect_rate = incorrect / evaluated
    mode_label = "S+" if mode == "s_plus" else "S-"

    text_path = output_dir / f"{model_name}-{mode_label}-SUB_benchmark_results.txt"
    json_path = output_dir / f"{model_name}-{mode_label}-SUB_benchmark_results.json"

    with text_path.open("w", encoding="utf-8") as file:
        print(f"total correct: {accuracy}", file=file)
        print(f"total incorrect: {incorrect_rate}", file=file)
        print(f"images evaluated: {evaluated}", file=file)

    payload = {
        "benchmark": "sub",
        "dataset_name": dataset_name,
        "model_name": model_name,
        "seed": int(seed),
        "mode": mode_label,
        "accuracy": float(accuracy),
        "incorrect_rate": float(incorrect_rate),
        "images_evaluated": int(evaluated),
        "num_incorrect": int(incorrect),
        "num_correct": int(correct),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Saved SUB text results: {text_path}")
    print(f"Saved SUB JSON results: {json_path}")
    return payload

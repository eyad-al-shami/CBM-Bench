from __future__ import annotations

CANONICAL_DATASET_NAMES = ("CUB", "PartImageNet", "PascalPart")


def canonical_dataset_name(dataset_name: str) -> str:
    name = str(dataset_name).strip()
    if name not in CANONICAL_DATASET_NAMES:
        supported = ", ".join(CANONICAL_DATASET_NAMES)
        raise ValueError(
            f"Unsupported dataset '{dataset_name}'. Expected one of: {supported}."
        )
    return name

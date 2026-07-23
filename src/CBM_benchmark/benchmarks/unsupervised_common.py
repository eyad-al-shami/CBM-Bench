from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch


def sanitize_token(value: str) -> str:
    """Return a filesystem-safe version of a result label."""
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(value).strip())


def to_tensor(value: Any, name: str) -> torch.Tensor:
    """Convert a value to a tensor and identify invalid fields by name."""
    if isinstance(value, torch.Tensor):
        return value
    try:
        return torch.as_tensor(value)
    except Exception as exc:
        raise TypeError(f"Could not convert '{name}' to torch.Tensor.") from exc


def load_linear_probe_head(
    probe_path: Path,
    expected_in_features: int,
    device: torch.device,
) -> tuple[torch.nn.Module, int]:
    """Load and validate the exact linear-probe checkpoint requested by a user."""
    payload = torch.load(str(probe_path), map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"Probe checkpoint must contain dict payload: {probe_path}")

    required = {"state_dict", "in_features", "num_classes"}
    missing = required.difference(payload.keys())
    if missing:
        raise KeyError(f"Probe checkpoint missing keys {sorted(missing)}: {probe_path}")

    in_features = int(payload["in_features"])
    num_classes = int(payload["num_classes"])
    if in_features != int(expected_in_features):
        raise ValueError(
            "Probe input dimension mismatch. "
            f"probe_in_features={in_features}, expected={expected_in_features}"
        )
    if num_classes <= 1:
        raise ValueError(f"Probe num_classes must be >=2, got {num_classes}")

    head = torch.nn.Linear(in_features, num_classes)
    head.load_state_dict(payload["state_dict"], strict=True)
    head = head.to(device)
    head.eval()
    return head, num_classes

from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import torch
from ...models.unsupervised.model_adapter import (
    DictionaryProvider,
    validate_dictionary_vectors,
)


def compute_dictionary_incoherence(
    dictionary_vectors: torch.Tensor,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compute average-similarity dictionary disentanglement over all decoder atoms.

    Args:
        dictionary_vectors: Tensor-like decoder dictionary with shape
            [num_decoder_atoms, feature_dim]. Each row is one atom.
        eps: Minimum allowed atom norm. Atoms with norm <= eps are rejected
            because cosine similarity would be undefined.

    Returns:
        A JSON-serializable metrics dictionary. The scalar
        ``dictionary_disentanglement`` is one minus the mean average positive
        cosine. Per-atom fields report one minus each atom's average positive
        cosine with all other decoder atoms, excluding itself.
    """
    dictionary_vectors = validate_dictionary_vectors(dictionary_vectors).detach().float().cpu()

    if dictionary_vectors.shape[0] < 2:
        raise ValueError("At least two decoder atoms are required to compute dictionary disentanglement.")

    norms = dictionary_vectors.norm(dim=1)
    if torch.any(norms <= float(eps)):
        raise ValueError("All decoder atoms must have non-zero norm.")

    normalized_vectors = dictionary_vectors / norms[:, None]
    positive_cosine = torch.clamp(normalized_vectors @ normalized_vectors.T, min=0.0)
    positive_cosine.fill_diagonal_(0.0)

    average_values = positive_cosine.sum(dim=1) / float(dictionary_vectors.shape[0] - 1)
    disentanglement_values = 1.0 - average_values
    mean_disentanglement = float(disentanglement_values.mean().item())
    min_disentanglement = float(disentanglement_values.min().item())

    return {
        "num_total_concepts": int(dictionary_vectors.shape[0]),
        "num_decoder_atoms": int(dictionary_vectors.shape[0]),
        "feature_dim": int(dictionary_vectors.shape[1]),
        "dictionary_disentanglement": mean_disentanglement,
        "min_dictionary_disentanglement": min_disentanglement,
        "dictionary_disentanglement_per_decoder_atom": [
            float(value) for value in disentanglement_values.tolist()
        ],
    }


def run_dictionary_incoherence_benchmark_unsupervised(
    model: DictionaryProvider,
    model_name: str,
    dataset_name: str,
    results_folder: str | Path,
    run_subdir: str | None = None,
    save: bool = True,
) -> dict[str, Any]:
    """Run full-decoder dictionary disentanglement and optionally save JSON results.

    Args:
        model: Model implementing the ``DictionaryProvider`` interface.
        model_name: Model key written into the output metadata.
        dataset_name: Dataset token written into the output JSON.
        results_folder: Root output folder for benchmark results.
        run_subdir: Required user-configured run subdirectory.
        save: Whether to write ``dictionary_incoherence.json``.

    Returns:
        A JSON-serializable dictionary with scalar and per-decoder-atom
        disentanglement metrics.
    """
    if not isinstance(model, DictionaryProvider):
        raise TypeError("model must implement DictionaryProvider.")
    if run_subdir is None:
        raise ValueError("run_subdir must be provided.")

    dictionary_vectors = validate_dictionary_vectors(model.get_dictionary_vectors())
    metrics = compute_dictionary_incoherence(dictionary_vectors=dictionary_vectors)
    metrics.update(
        {
            "model_name": str(model_name),
            "dataset_name": str(dataset_name),
            "run_subdir": str(run_subdir),
        }
    )
    if save:
        out_dir = Path(results_folder) / str(dataset_name) / str(model_name) / str(run_subdir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "dictionary_incoherence.json").open("w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2)
        print(f"Saved dictionary disentanglement outputs to: {out_dir}")

    return metrics

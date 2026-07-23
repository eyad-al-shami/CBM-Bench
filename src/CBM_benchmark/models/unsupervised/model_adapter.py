"""Generic model interface for unsupervised concept benchmarks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import torch
from torch import nn


class ConceptScorer(ABC):
    """Interface for models that produce one score per concept."""

    @abstractmethod
    def get_concept_scores(self, images: torch.Tensor) -> torch.Tensor:
        """Return finite floating-point concept scores with shape ``[B, K]``."""


class ConceptAttributor(ABC):
    """Interface for models that attribute selected concepts to image pixels."""

    @abstractmethod
    def attribute(
        self,
        images: torch.Tensor,
        concept_indices: int | torch.Tensor,
    ) -> torch.Tensor:
        """Return finite attribution maps with shape ``[B, 1, H, W]``."""


class DictionaryProvider(ABC):
    """Interface for models that expose one dictionary vector per concept."""

    @abstractmethod
    def get_dictionary_vectors(self) -> torch.Tensor:
        """Return finite floating-point dictionary vectors with shape ``[K, D]``."""


def _validate_images(images: torch.Tensor) -> None:
    if not isinstance(images, torch.Tensor):
        raise TypeError("images must be a torch.Tensor.")
    if images.ndim != 4:
        raise ValueError(f"images must have shape [B, C, H, W], got {tuple(images.shape)}.")
    if not images.is_floating_point():
        raise TypeError("images must be a floating-point tensor.")
    if not torch.isfinite(images).all():
        raise ValueError("images contain non-finite values.")


def _validate_output_tensor(value: torch.Tensor, name: str) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor.")
    if not value.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor.")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} contain non-finite values.")


def validate_concept_scores(
    concept_scores: torch.Tensor,
    images: torch.Tensor,
) -> torch.Tensor:
    """Validate and return concept scores produced for ``images``."""
    _validate_images(images)
    _validate_output_tensor(concept_scores, "concept_scores")
    if concept_scores.ndim != 2:
        raise ValueError(
            f"concept_scores must have shape [B, K], got {tuple(concept_scores.shape)}."
        )
    if concept_scores.shape[0] != images.shape[0]:
        raise ValueError("concept_scores batch size does not match images.")
    if concept_scores.shape[1] == 0:
        raise ValueError("concept_scores must contain at least one concept.")
    if concept_scores.device != images.device:
        raise ValueError("concept_scores and images must be on the same device.")
    return concept_scores


def validate_attributions(
    attributions: torch.Tensor,
    images: torch.Tensor,
) -> torch.Tensor:
    """Validate and return attribution maps produced for ``images``."""
    _validate_images(images)
    _validate_output_tensor(attributions, "attributions")
    expected_shape = (images.shape[0], 1, images.shape[2], images.shape[3])
    if tuple(attributions.shape) != expected_shape:
        raise ValueError(
            f"attributions must have shape {expected_shape}, got {tuple(attributions.shape)}."
        )
    if attributions.device != images.device:
        raise ValueError("attributions and images must be on the same device.")
    return attributions


def validate_dictionary_vectors(dictionary_vectors: torch.Tensor) -> torch.Tensor:
    """Validate and return a concept dictionary arranged as ``[K, D]``."""
    _validate_output_tensor(dictionary_vectors, "dictionary_vectors")
    if dictionary_vectors.ndim != 2:
        raise ValueError(
            "dictionary_vectors must have shape [K, D], "
            f"got {tuple(dictionary_vectors.shape)}."
        )
    if dictionary_vectors.shape[0] == 0 or dictionary_vectors.shape[1] == 0:
        raise ValueError("dictionary_vectors must have non-empty concept and feature dimensions.")
    return dictionary_vectors


def validate_adapter(adapter: ConceptScorer, images: torch.Tensor) -> None:
    """Validate all three interfaces on one image batch before benchmarking."""
    if not isinstance(adapter, ConceptAttributor):
        raise TypeError("adapter must implement ConceptAttributor.")
    if not isinstance(adapter, DictionaryProvider):
        raise TypeError("adapter must implement DictionaryProvider.")

    concept_scores = validate_concept_scores(adapter.get_concept_scores(images), images)
    concept_indices = torch.zeros(images.shape[0], dtype=torch.long, device=images.device)
    validate_attributions(adapter.attribute(images, concept_indices), images)
    dictionary_vectors = validate_dictionary_vectors(adapter.get_dictionary_vectors())

    if dictionary_vectors.shape[0] != concept_scores.shape[1]:
        raise ValueError(
            "Dictionary concept count does not match concept-score dimension: "
            f"{dictionary_vectors.shape[0]} vs {concept_scores.shape[1]}."
        )


class CBMWrapper(nn.Module, ConceptScorer, ConceptAttributor, DictionaryProvider):
    """Adapt a PyTorch model to the three unsupervised benchmark interfaces.

    The supplied functions own all model-specific scoring, attribution, and
    dictionary extraction. Their outputs are validated without conversion.
    Call :func:`validate_adapter` with one image batch before benchmarking.

    Args:
        model: User-owned PyTorch model. It remains a registered submodule.
        scoring_function: Function returning concept scores from model and images.
        attribution_function: Function returning selected-concept attribution maps.
        dictionary_function: Function returning the model's dictionary vectors.
    """

    def __init__(
        self,
        model: nn.Module,
        scoring_function: Callable[[nn.Module, torch.Tensor], torch.Tensor],
        attribution_function: Callable[
            [nn.Module, torch.Tensor, int | torch.Tensor], torch.Tensor
        ],
        dictionary_function: Callable[[nn.Module], torch.Tensor],
    ) -> None:
        super().__init__()
        self.model = model
        self.scoring_function = scoring_function
        self.attribution_function = attribution_function
        self.dictionary_function = dictionary_function

    def get_concept_scores(self, images: torch.Tensor) -> torch.Tensor:
        """Return validated concept scores with shape ``[B, K]``."""
        concept_scores = self.scoring_function(self.model, images)
        return validate_concept_scores(concept_scores, images)

    def attribute(
        self,
        images: torch.Tensor,
        concept_indices: int | torch.Tensor,
    ) -> torch.Tensor:
        """Return validated attribution maps with shape ``[B, 1, H, W]``."""
        attributions = self.attribution_function(self.model, images, concept_indices)
        return validate_attributions(attributions, images)

    def get_dictionary_vectors(self) -> torch.Tensor:
        """Return validated dictionary vectors with shape ``[K, D]``."""
        dictionary_vectors = self.dictionary_function(self.model)
        return validate_dictionary_vectors(dictionary_vectors)

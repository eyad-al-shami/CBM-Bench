"""Public model interface for supervised concept benchmarks."""

from abc import ABC, abstractmethod
from collections.abc import Callable

import torch
from torch import nn


VALID_CONCEPT_OUTPUT_TYPES = {"binary", "probability"}


class ConceptPredictor(ABC):
    """Interface for models that return one prediction per supervised concept."""

    concept_output_type: str

    @abstractmethod
    def get_concept_predictions(self, images: torch.Tensor) -> torch.Tensor:
        """Return concept predictions with shape ``[B, K]``.

        Binary models return values in ``{0, 1}``. Soft models return
        probabilities in ``[0, 1]``.
        """


class BottleneckIntervenor(ABC):
    """Interface for models whose bottleneck concepts can be masked."""

    @abstractmethod
    def get_bottleneck_representation(
        self,
        images: torch.Tensor,
    ) -> torch.Tensor:
        """Return the task-head input grouped as ``[B, K, D]``."""

    @abstractmethod
    def predict_from_bottleneck(
        self,
        representation: torch.Tensor,
    ) -> torch.Tensor:
        """Return task logits with shape ``[B, C]`` from ``[B, K, D]``."""


class ConceptAttributor(ABC):
    """Interface for models that explain one supervised concept spatially."""

    attribution_method: str

    @abstractmethod
    def attribute(
        self,
        images: torch.Tensor,
        concept_index: int,
    ) -> torch.Tensor:
        """Return raw concept attributions with shape ``[B, 1, H, W]``.

        The returned map may contain positive and negative values. Spatial
        metrics decide how to use the attribution signs.
        """


def validate_concept_predictions(
    predictions: torch.Tensor,
    images: torch.Tensor,
    concept_output_type: str,
) -> torch.Tensor:
    """Validate concept predictions and return them unchanged."""
    if concept_output_type not in VALID_CONCEPT_OUTPUT_TYPES:
        raise ValueError(
            "concept_output_type must be 'binary' or 'probability'."
        )
    if not isinstance(predictions, torch.Tensor):
        raise TypeError("concept predictions must be a torch.Tensor.")
    if not isinstance(images, torch.Tensor) or images.ndim != 4:
        raise ValueError("images must be a tensor with shape [B, C, H, W].")
    if predictions.ndim != 2:
        raise ValueError(
            "concept predictions must have shape [B, K], "
            f"got {tuple(predictions.shape)}."
        )
    if predictions.shape[0] != images.shape[0]:
        raise ValueError("concept prediction batch size does not match images.")
    if predictions.shape[1] == 0:
        raise ValueError("concept predictions must contain at least one concept.")
    if predictions.device != images.device:
        raise ValueError("concept predictions and images must be on the same device.")
    if not torch.isfinite(predictions).all():
        raise ValueError("concept predictions contain non-finite values.")

    if concept_output_type == "binary":
        if not torch.all((predictions == 0) | (predictions == 1)):
            raise ValueError("binary concept predictions must contain only 0 and 1.")
    else:
        if not predictions.is_floating_point():
            raise TypeError("probability concept predictions must be floating point.")
        if not torch.all((predictions >= 0) & (predictions <= 1)):
            raise ValueError("probability concept predictions must be in [0, 1].")

    return predictions


def validate_bottleneck_representation(
    representation: torch.Tensor,
    images: torch.Tensor,
) -> torch.Tensor:
    """Validate a grouped bottleneck representation and return it unchanged."""
    if not isinstance(representation, torch.Tensor):
        raise TypeError("bottleneck representation must be a torch.Tensor.")
    if not isinstance(images, torch.Tensor) or images.ndim != 4:
        raise ValueError("images must be a tensor with shape [B, C, H, W].")
    if representation.ndim != 3:
        raise ValueError(
            "bottleneck representation must have shape [B, K, D], "
            f"got {tuple(representation.shape)}."
        )
    if representation.shape[0] != images.shape[0]:
        raise ValueError("bottleneck batch size does not match images.")
    if representation.shape[1] == 0 or representation.shape[2] == 0:
        raise ValueError("bottleneck representation cannot have empty dimensions.")
    if representation.device != images.device:
        raise ValueError("bottleneck representation and images must use the same device.")
    if not representation.is_floating_point():
        raise TypeError("bottleneck representation must be floating point.")
    if not torch.isfinite(representation).all():
        raise ValueError("bottleneck representation contains non-finite values.")
    return representation


def validate_task_logits(
    logits: torch.Tensor,
    representation: torch.Tensor,
) -> torch.Tensor:
    """Validate task logits and return them unchanged."""
    if not isinstance(logits, torch.Tensor):
        raise TypeError("task logits must be a torch.Tensor.")
    if logits.ndim != 2:
        raise ValueError(
            f"task logits must have shape [B, C], got {tuple(logits.shape)}."
        )
    if logits.shape[0] != representation.shape[0]:
        raise ValueError("task-logit batch size does not match the bottleneck.")
    if logits.shape[1] == 0:
        raise ValueError("task logits must contain at least one output.")
    if logits.device != representation.device:
        raise ValueError("task logits and bottleneck must use the same device.")
    if not logits.is_floating_point():
        raise TypeError("task logits must be floating point.")
    if not torch.isfinite(logits).all():
        raise ValueError("task logits contain non-finite values.")
    return logits


def validate_concept_attributions(
    attributions: torch.Tensor,
    images: torch.Tensor,
) -> torch.Tensor:
    """Validate spatial concept attributions and return them unchanged."""
    if not isinstance(attributions, torch.Tensor):
        raise TypeError("concept attributions must be a torch.Tensor.")
    if not isinstance(images, torch.Tensor) or images.ndim != 4:
        raise ValueError("images must be a tensor with shape [B, C, H, W].")
    if attributions.ndim != 4:
        raise ValueError(
            "concept attributions must have shape [B, 1, H, W], "
            f"got {tuple(attributions.shape)}."
        )
    if attributions.shape[0] != images.shape[0]:
        raise ValueError("attribution batch size does not match images.")
    if attributions.shape[1] != 1:
        raise ValueError("concept attributions must contain exactly one channel.")
    if attributions.shape[-2:] != images.shape[-2:]:
        raise ValueError("concept attributions must match the image spatial size.")
    if attributions.device != images.device:
        raise ValueError("concept attributions and images must use the same device.")
    if not attributions.is_floating_point():
        raise TypeError("concept attributions must be floating point.")
    if not torch.isfinite(attributions).all():
        raise ValueError("concept attributions contain non-finite values.")
    return attributions


class SupervisedCBMAdapter(
    nn.Module,
    ConceptPredictor,
    BottleneckIntervenor,
    ConceptAttributor,
):
    """Wrap a PyTorch model for supervised concept benchmarks.

    Args:
        model: User-owned PyTorch model.
        prediction_function: Function that extracts semantic concept
            predictions from ``model`` and ``images``.
        bottleneck_function: Function that returns the task-head input grouped
            into ``[B, K, D]`` concept units.
        task_function: Function that returns task logits from a grouped
            bottleneck representation.
        attribution_function: Function that returns a raw spatial attribution
            map for one concept.
        concept_output_type: ``"binary"`` for hard concept predictions or
            ``"probability"`` for soft concept probabilities.
        attribution_method: Name of the attribution method implemented by
            ``attribution_function``.

    Example:
        ``SupervisedCBMAdapter(model, predict_concepts, get_bottleneck,``
        ``predict_task, attribute_concept, "probability", "gradcam")``
    """

    def __init__(
        self,
        model: nn.Module,
        prediction_function: Callable[[nn.Module, torch.Tensor], torch.Tensor],
        bottleneck_function: Callable[[nn.Module, torch.Tensor], torch.Tensor],
        task_function: Callable[[nn.Module, torch.Tensor], torch.Tensor],
        attribution_function: Callable[
            [nn.Module, torch.Tensor, int],
            torch.Tensor,
        ],
        concept_output_type: str,
        attribution_method: str,
    ) -> None:
        super().__init__()
        if concept_output_type not in VALID_CONCEPT_OUTPUT_TYPES:
            raise ValueError(
                "concept_output_type must be 'binary' or 'probability'."
            )
        self.model = model
        self.prediction_function = prediction_function
        self.bottleneck_function = bottleneck_function
        self.task_function = task_function
        self.attribution_function = attribution_function
        self.concept_output_type = concept_output_type
        self.attribution_method = str(attribution_method).strip().lower()
        if not self.attribution_method:
            raise ValueError("attribution_method must be a non-empty string.")

    def get_concept_predictions(self, images: torch.Tensor) -> torch.Tensor:
        """Return validated semantic concept predictions with shape ``[B, K]``."""
        predictions = self.prediction_function(self.model, images)
        return validate_concept_predictions(
            predictions,
            images,
            self.concept_output_type,
        )

    def get_bottleneck_representation(
        self,
        images: torch.Tensor,
    ) -> torch.Tensor:
        """Return a validated bottleneck representation with shape ``[B,K,D]``."""
        representation = self.bottleneck_function(self.model, images)
        return validate_bottleneck_representation(representation, images)

    def predict_from_bottleneck(
        self,
        representation: torch.Tensor,
    ) -> torch.Tensor:
        """Return validated task logits from a bottleneck representation."""
        logits = self.task_function(self.model, representation)
        return validate_task_logits(logits, representation)

    def attribute(
        self,
        images: torch.Tensor,
        concept_index: int,
    ) -> torch.Tensor:
        """Return validated raw attributions for one concept."""
        if not isinstance(concept_index, int) or concept_index < 0:
            raise ValueError("concept_index must be a non-negative integer.")
        attributions = self.attribution_function(
            self.model,
            images,
            concept_index,
        )
        return validate_concept_attributions(attributions, images)

"""Public adapter functions for the released Minimal Concept Bottleneck Model."""

import torch
from captum.attr import LayerAttribution, LayerGradCam

from .model_adapter import SupervisedCBMAdapter


def _get_concept_predictions(
    model: torch.nn.Module,
    images: torch.Tensor,
) -> torch.Tensor:
    """Return MCBM concept probabilities with shape ``[B, K]``."""
    output = model(images, validation=True)
    return output["c_prob"]


def _get_bottleneck_representation(
    model: torch.nn.Module,
    images: torch.Tensor,
) -> torch.Tensor:
    """Return MCBM latent concept units with shape ``[B, K, D]``."""
    output = model(images, validation=True)
    head_input = output["head_input"]
    if head_input.ndim != 2 or head_input.shape[1] != model.total_z_dim:
        raise ValueError(
            f"MCBM head_input must have shape [B, {model.total_z_dim}]."
        )
    return head_input.reshape(
        head_input.shape[0],
        model.num_concepts,
        model.z_dim_per_concept,
    )


def _predict_from_bottleneck(
    model: torch.nn.Module,
    representation: torch.Tensor,
) -> torch.Tensor:
    """Run the MCBM task head on a ``[B, K, D]`` representation."""
    expected_shape = (model.num_concepts, model.z_dim_per_concept)
    if representation.ndim != 3 or representation.shape[1:] != expected_shape:
        raise ValueError(
            "MCBM bottleneck representation must have shape "
            f"[B, {model.num_concepts}, {model.z_dim_per_concept}]."
        )
    flattened = representation.reshape(representation.shape[0], -1)
    return model.head(flattened)


def _attribute_concept(
    model: torch.nn.Module,
    images: torch.Tensor,
    concept_index: int,
) -> torch.Tensor:
    """Return a raw Grad-CAM map for one concept with shape ``[B, 1, H, W]``."""
    if concept_index >= model.num_concepts:
        raise ValueError(
            f"concept_index must be smaller than {model.num_concepts}."
        )

    def concept_logits(input_images: torch.Tensor) -> torch.Tensor:
        return model(input_images, validation=True)["c_logit"]

    target_layer = model.encoder_res.layer4[-1].conv2
    grad_cam = LayerGradCam(concept_logits, target_layer)
    attributions = grad_cam.attribute(
        images,
        target=concept_index,
        relu_attributions=False,
    )
    return LayerAttribution.interpolate(
        attributions,
        images.shape[-2:],
        "bilinear",
    )


def build_mcbm_adapter(
    model: torch.nn.Module,
    attribution_method: str,
) -> SupervisedCBMAdapter:
    """Wrap a loaded MCBM for all released supervised metrics.

    Args:
        model: Loaded native Minimal Concept Bottleneck Model.
        attribution_method: Attribution method declared by the model config.

    Returns:
        One expanded supervised model adapter.
    """
    if model.concept_learning != "mcbm":
        raise ValueError("The MCBM adapter requires concept_learning='mcbm'.")

    attribution_method = str(attribution_method).strip().lower()
    if attribution_method != "gradcam":
        raise ValueError("The MCBM adapter supports only Grad-CAM.")

    return SupervisedCBMAdapter(
        model=model,
        prediction_function=_get_concept_predictions,
        bottleneck_function=_get_bottleneck_representation,
        task_function=_predict_from_bottleneck,
        attribution_function=_attribute_concept,
        concept_output_type="probability",
        attribution_method=attribution_method,
    )

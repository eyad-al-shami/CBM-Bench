"""Public adapter functions for the released Vanilla CBM."""

import torch
from captum.attr import LayerAttribution, LayerGradCam

from .model_adapter import SupervisedCBMAdapter


def _get_concept_predictions(
    model: torch.nn.Module,
    images: torch.Tensor,
) -> torch.Tensor:
    """Return Vanilla CBM concept probabilities with shape ``[B, K]``."""
    output = model(images, validation=True)
    return output["c_prob"]


def _get_bottleneck_representation(
    model: torch.nn.Module,
    images: torch.Tensor,
) -> torch.Tensor:
    """Return the task-head concept logits with shape ``[B, K, 1]``."""
    output = model(images, validation=True)
    return output["head_input"].unsqueeze(-1)


def _predict_from_bottleneck(
    model: torch.nn.Module,
    representation: torch.Tensor,
) -> torch.Tensor:
    """Run the Vanilla CBM task head on a ``[B, K, 1]`` representation."""
    return model.head(representation.squeeze(-1))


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


def build_vanilla_cbm_adapter(
    model: torch.nn.Module,
    attribution_method: str,
) -> SupervisedCBMAdapter:
    """Wrap a loaded soft Vanilla CBM for all released supervised metrics.

    Args:
        model: Loaded native Vanilla CBM.
        attribution_method: Attribution method declared by the model config.

    Returns:
        One expanded supervised model adapter.
    """
    if model.concept_learning != "soft":
        raise ValueError("The Vanilla CBM adapter requires concept_learning='soft'.")

    attribution_method = str(attribution_method).strip().lower()
    if attribution_method != "gradcam":
        raise ValueError("The Vanilla CBM adapter supports only Grad-CAM.")

    return SupervisedCBMAdapter(
        model=model,
        prediction_function=_get_concept_predictions,
        bottleneck_function=_get_bottleneck_representation,
        task_function=_predict_from_bottleneck,
        attribution_function=_attribute_concept,
        concept_output_type="probability",
        attribution_method=attribution_method,
    )

"""Public adapter functions for the released Autoregressive CBM."""

import torch
from captum.attr import LayerAttribution, LayerGradCam

from .model_adapter import SupervisedCBMAdapter


def _get_concept_predictions(
    model: torch.nn.Module,
    images: torch.Tensor,
) -> torch.Tensor:
    """Return mean AR-CBM concept probabilities with shape ``[B, K]``."""
    output = model(images, validation=True)
    probabilities = output["c_prob"]
    if probabilities.shape != (
        images.shape[0],
        model.num_concepts,
        model.num_monte_carlo,
    ):
        raise ValueError(
            "AR-CBM c_prob must have shape "
            f"[B, {model.num_concepts}, {model.num_monte_carlo}]."
        )
    return probabilities.mean(dim=-1)


def _get_bottleneck_representation(
    model: torch.nn.Module,
    images: torch.Tensor,
) -> torch.Tensor:
    """Return sampled AR-CBM concepts with shape ``[B, K, M]``."""
    output = model(images, validation=True)
    representation = output["head_input"]
    expected_shape = (
        images.shape[0],
        model.num_concepts,
        model.num_monte_carlo,
    )
    if representation.shape != expected_shape:
        raise ValueError(
            "AR-CBM head_input must have shape "
            f"[B, {model.num_concepts}, {model.num_monte_carlo}]."
        )
    return representation


def _predict_from_bottleneck(
    model: torch.nn.Module,
    representation: torch.Tensor,
) -> torch.Tensor:
    """Aggregate native task predictions across AR-CBM samples."""
    expected_shape = (model.num_concepts, model.num_monte_carlo)
    if representation.ndim != 3 or representation.shape[1:] != expected_shape:
        raise ValueError(
            "AR-CBM bottleneck representation must have shape "
            f"[B, {model.num_concepts}, {model.num_monte_carlo}]."
        )

    probability_sum = 0
    for sample_index in range(model.num_monte_carlo):
        sample_logits = model.head(representation[:, :, sample_index])
        if model.pred_dim == 1:
            probability_sum += torch.sigmoid(sample_logits)
        else:
            probability_sum += torch.softmax(sample_logits, dim=1)

    mean_probability = probability_sum / model.num_monte_carlo
    if model.pred_dim == 1:
        return torch.logit(mean_probability, eps=1e-6)
    return torch.log(mean_probability + 1e-6)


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

    def mean_concept_logits(input_images: torch.Tensor) -> torch.Tensor:
        logits = model(input_images, validation=True)["c_logit"]
        expected_shape = (
            input_images.shape[0],
            model.num_concepts,
            model.num_monte_carlo,
        )
        if logits.shape != expected_shape:
            raise ValueError(
                "AR-CBM c_logit must have shape "
                f"[B, {model.num_concepts}, {model.num_monte_carlo}]."
            )
        return logits.mean(dim=-1)

    target_layer = model.encoder_res.layer4[-1].conv2
    grad_cam = LayerGradCam(mean_concept_logits, target_layer)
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


def build_arcbm_adapter(
    model: torch.nn.Module,
    attribution_method: str,
) -> SupervisedCBMAdapter:
    """Wrap a loaded AR-CBM for all released supervised metrics.

    Args:
        model: Loaded native Autoregressive Concept Bottleneck Model.
        attribution_method: Attribution method declared by the model config.

    Returns:
        One expanded supervised model adapter.
    """
    if model.concept_learning != "autoregressive":
        raise ValueError(
            "The AR-CBM adapter requires concept_learning='autoregressive'."
        )

    attribution_method = str(attribution_method).strip().lower()
    if attribution_method != "gradcam":
        raise ValueError("The AR-CBM adapter supports only Grad-CAM.")

    return SupervisedCBMAdapter(
        model=model,
        prediction_function=_get_concept_predictions,
        bottleneck_function=_get_bottleneck_representation,
        task_function=_predict_from_bottleneck,
        attribution_function=_attribute_concept,
        concept_output_type="probability",
        attribution_method=attribution_method,
    )

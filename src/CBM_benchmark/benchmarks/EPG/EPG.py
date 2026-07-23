"""Energy Pointing Game for supervised concept models."""

from collections import defaultdict

import torch
from tqdm import tqdm

from src.CBM_benchmark.models.supervised.model_adapter import (
    ConceptAttributor,
    validate_concept_attributions,
)

from .epg_data import (
    get_epg_concept_names,
    get_epg_dataset_name,
    unpack_epg_batch,
)
from .epg_output import create_epg_output_dir, save_epg_results


def compute_epg_scores(
    attributions: torch.Tensor,
    masks: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Calculate one EPG score per attribution map.

    Args:
        attributions: Raw attribution maps with shape ``[B, 1, H, W]``.
        masks: Concept-region masks with the same shape and values in ``[0, 1]``.
        epsilon: Numerical stability value added to the attribution mass.

    Returns:
        A tensor with shape ``[B]`` containing the EPG scores.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be greater than zero.")
    if not isinstance(attributions, torch.Tensor) or attributions.ndim != 4:
        raise ValueError("attributions must have shape [B, 1, H, W].")
    if attributions.shape[1] != 1:
        raise ValueError("attributions must contain exactly one channel.")
    if not attributions.is_floating_point():
        raise TypeError("attributions must be floating point.")
    if not isinstance(masks, torch.Tensor) or masks.shape != attributions.shape:
        raise ValueError("masks must have the same shape as attributions.")
    if masks.device != attributions.device:
        raise ValueError("masks and attributions must use the same device.")
    if not torch.isfinite(attributions).all():
        raise ValueError("attributions contain non-finite values.")
    if not torch.isfinite(masks).all():
        raise ValueError("masks contain non-finite values.")
    if not torch.all((masks >= 0) & (masks <= 1)):
        raise ValueError("masks must contain values in [0, 1].")

    positive_attributions = torch.clamp(attributions, min=0)
    dimensions = (1, 2, 3)
    numerator = (positive_attributions * masks).sum(dim=dimensions)
    denominator = positive_attributions.sum(dim=dimensions) + epsilon
    return numerator / denominator


def run_epg_benchmark(
    model: ConceptAttributor,
    dataloader: torch.utils.data.DataLoader,
    device: str,
    model_name: str,
    dataset_name: str,
    run_subdir: str,
    results_folder: str = "benchmarks/epg/results",
    attribution_method: str = "gradcam",
    epsilon: float = 1e-6,
) -> dict[int, float]:
    """Run supervised EPG and save per-image and per-concept CSV files.

    The adapter returns raw spatial attributions. This function keeps their
    positive values and measures the fraction of positive attribution mass
    inside the ground-truth concept region.
    """
    if not isinstance(model, ConceptAttributor):
        raise TypeError("model must implement ConceptAttributor.")

    loader_dataset_name = get_epg_dataset_name(dataloader)
    if dataset_name != loader_dataset_name:
        raise ValueError(
            f"Configured dataset '{dataset_name}' does not match "
            f"dataloader dataset '{loader_dataset_name}'."
        )

    attribution_method = str(attribution_method).strip().lower()
    model_attribution_method = str(
        getattr(model, "attribution_method", "")
    ).strip().lower()
    if not model_attribution_method:
        raise ValueError("ConceptAttributor must declare attribution_method.")
    if attribution_method != model_attribution_method:
        raise ValueError(
            f"EPG requests attribution_method='{attribution_method}', but the "
            f"model adapter provides '{model_attribution_method}'."
        )

    concept_names = get_epg_concept_names(dataloader.dataset)
    output_dir = create_epg_output_dir(
        results_folder=results_folder,
        dataset_name=dataset_name,
        model_name=model_name,
        run_subdir=run_subdir,
        attribution_method=attribution_method,
    )

    device = torch.device(device)
    model = model.to(device)
    model.eval()

    scores_by_concept: dict[int, list[float]] = defaultdict(list)
    per_image_rows: list[dict] = []

    for batch in tqdm(dataloader, desc="Energy Pointing Game"):
        images, concept_labels, masks_by_sample, image_ids = unpack_epg_batch(
            batch,
            dataset_name,
        )
        if concept_labels.shape[1] != len(concept_names):
            raise ValueError(
                f"Dataset exposes {len(concept_names)} concept names but batches "
                f"contain {concept_labels.shape[1]} concept labels."
            )

        images = images.to(device)
        for sample_index in range(images.shape[0]):
            image = images[sample_index : sample_index + 1]
            active_indices = torch.where(concept_labels[sample_index] == 1)[0]

            for concept_index_tensor in active_indices:
                concept_index = int(concept_index_tensor.item())
                mask = masks_by_sample[sample_index][concept_index]
                mask = mask.unsqueeze(0).to(device=device, dtype=torch.float32)

                with torch.enable_grad():
                    attributions = model.attribute(image, concept_index)
                attributions = validate_concept_attributions(attributions, image)

                score = float(
                    compute_epg_scores(
                        attributions=attributions,
                        masks=mask,
                        epsilon=epsilon,
                    )[0].item()
                )
                scores_by_concept[concept_index].append(score)
                per_image_rows.append(
                    {
                        "image_id": image_ids[sample_index],
                        "concept_name": concept_names[concept_index],
                        "concept_idx": concept_index,
                        "epg_score": score,
                    }
                )

    average_scores: dict[int, float] = {}
    average_rows: list[dict] = []
    for concept_index in range(len(concept_names)):
        concept_scores = scores_by_concept[concept_index]
        average = (
            float(sum(concept_scores) / len(concept_scores))
            if concept_scores
            else 0.0
        )
        average_scores[concept_index] = average
        average_rows.append(
            {
                "concept_idx": concept_index,
                "avg_epg": average,
                "n_samples": len(concept_scores),
            }
        )

    save_epg_results(
        output_dir=output_dir,
        model_name=model_name,
        attribution_method=attribution_method,
        per_image_rows=per_image_rows,
        average_rows=average_rows,
    )
    return average_scores

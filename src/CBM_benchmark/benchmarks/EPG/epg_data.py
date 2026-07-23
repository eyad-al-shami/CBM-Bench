"""Dataset input handling for the supervised EPG benchmark."""

from typing import Any

import torch

from src.CBM_benchmark.utils.dataset_names import canonical_dataset_name


SUPPORTED_DATASETS = {"CUB", "PartImageNet", "PascalPart"}


def get_epg_dataset_name(dataloader: torch.utils.data.DataLoader) -> str:
    """Return and validate the dataset name used by an EPG dataloader."""
    dataset_name = getattr(dataloader.dataset, "dataset_name", None)
    if dataset_name is None:
        raise ValueError("EPG requires dataloader.dataset.dataset_name.")

    dataset_name = canonical_dataset_name(dataset_name)
    if dataset_name not in SUPPORTED_DATASETS:
        supported = ", ".join(sorted(SUPPORTED_DATASETS))
        raise ValueError(f"EPG supports only these datasets: {supported}.")
    return dataset_name


def get_epg_concept_names(dataset: Any) -> list[str]:
    """Return concept names in the same order as the concept-label vector."""
    dataset_name = canonical_dataset_name(dataset.dataset_name)

    if dataset_name == "CUB":
        if not hasattr(dataset, "attributes_names"):
            raise ValueError("CUB EPG requires dataset.attributes_names.")
        concept_names = [str(name) for name in dataset.attributes_names]
    else:
        if not hasattr(dataset, "part_categories"):
            raise ValueError(
                f"{dataset_name} EPG requires dataset.part_categories."
            )
        concept_names = [str(category.name) for category in dataset.part_categories]

    if not concept_names:
        raise ValueError("EPG requires at least one concept name.")
    return concept_names


def _validate_images_and_labels(
    images: torch.Tensor,
    concept_labels: torch.Tensor,
) -> None:
    """Validate the common image and concept-label tensors."""
    if not isinstance(images, torch.Tensor) or images.ndim != 4:
        raise ValueError("EPG images must have shape [B, C, H, W].")
    if not isinstance(concept_labels, torch.Tensor) or concept_labels.ndim != 2:
        raise ValueError("EPG concept labels must have shape [B, K].")
    if concept_labels.shape[0] != images.shape[0]:
        raise ValueError("EPG image and concept-label batch sizes do not match.")
    if concept_labels.shape[1] == 0:
        raise ValueError("EPG concept labels must contain at least one concept.")
    if not torch.all((concept_labels == 0) | (concept_labels == 1)):
        raise ValueError("EPG concept labels must contain only 0 and 1.")


def _validate_mask(mask: torch.Tensor, image_height: int, image_width: int) -> None:
    """Validate one concept-region mask with shape ``[1, H, W]``."""
    if not isinstance(mask, torch.Tensor) or mask.ndim != 3:
        raise ValueError("Each EPG concept mask must have shape [1, H, W].")
    if mask.shape[0] != 1:
        raise ValueError("Each EPG concept mask must contain exactly one channel.")
    if mask.shape[-2:] != (image_height, image_width):
        raise ValueError("EPG concept masks must match the image spatial size.")
    mask_float = mask.float()
    if not torch.isfinite(mask_float).all():
        raise ValueError("EPG concept masks contain non-finite values.")
    if not torch.all((mask_float >= 0) & (mask_float <= 1)):
        raise ValueError("EPG concept masks must contain values in [0, 1].")


def _convert_image_ids(image_ids: Any, batch_size: int) -> list[int]:
    """Convert the dataset image IDs to a list of integers."""
    if isinstance(image_ids, torch.Tensor):
        image_ids = image_ids.flatten().tolist()
    if not isinstance(image_ids, (list, tuple)) or len(image_ids) != batch_size:
        raise ValueError("EPG requires one image ID per batch item.")
    return [int(image_id) for image_id in image_ids]


def _build_cub_masks(
    concept_labels: torch.Tensor,
    bird_masks: torch.Tensor,
    image_height: int,
    image_width: int,
) -> list[dict[int, torch.Tensor]]:
    """Use the CUB foreground mask for every active concept in an image."""
    batch_size = concept_labels.shape[0]
    if not isinstance(bird_masks, torch.Tensor):
        raise TypeError("CUB EPG bird masks must be a torch.Tensor.")
    if bird_masks.shape != (batch_size, 1, image_height, image_width):
        raise ValueError("CUB EPG bird masks must have shape [B, 1, H, W].")

    masks_by_sample: list[dict[int, torch.Tensor]] = []
    for sample_index in range(batch_size):
        bird_mask = bird_masks[sample_index]
        _validate_mask(bird_mask, image_height, image_width)
        active_indices = torch.where(concept_labels[sample_index] == 1)[0].tolist()
        masks_by_sample.append(
            {int(concept_index): bird_mask for concept_index in active_indices}
        )
    return masks_by_sample


def _build_part_masks(
    dataset_name: str,
    concept_labels: torch.Tensor,
    part_masks: list[torch.Tensor],
    image_height: int,
    image_width: int,
) -> list[dict[int, torch.Tensor]]:
    """Align ordered part masks with the active concept indices."""
    batch_size = concept_labels.shape[0]
    if not isinstance(part_masks, list) or len(part_masks) != batch_size:
        raise ValueError(
            f"{dataset_name} EPG requires a list of part masks with length B."
        )

    masks_by_sample: list[dict[int, torch.Tensor]] = []
    for sample_index in range(batch_size):
        sample_masks = part_masks[sample_index]
        if not isinstance(sample_masks, torch.Tensor) or sample_masks.ndim != 3:
            raise ValueError(
                f"{dataset_name} EPG part masks must have shape [N_active, H, W]."
            )

        active_indices = torch.where(concept_labels[sample_index] == 1)[0].tolist()
        if sample_masks.shape[0] != len(active_indices):
            raise ValueError(
                f"{dataset_name} EPG received {sample_masks.shape[0]} masks for "
                f"{len(active_indices)} active concepts."
            )

        concept_masks: dict[int, torch.Tensor] = {}
        for mask_index, concept_index in enumerate(active_indices):
            mask = sample_masks[mask_index].unsqueeze(0)
            _validate_mask(mask, image_height, image_width)
            concept_masks[int(concept_index)] = mask
        masks_by_sample.append(concept_masks)
    return masks_by_sample


def unpack_epg_batch(
    batch: tuple,
    dataset_name: str,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    list[dict[int, torch.Tensor]],
    list[int],
]:
    """Convert a supported dataset batch into the values required by EPG.

    CUB batches contain seven values and provide one bird mask per image.
    PartImageNet and Pascal-Part batches contain five values and provide masks
    ordered by the active concept indices.
    """
    if not isinstance(batch, (tuple, list)):
        raise TypeError("EPG dataloader batches must be tuples or lists.")

    if dataset_name == "CUB":
        if len(batch) != 7:
            raise ValueError("CUB EPG batches must contain exactly seven values.")
        images = batch[0]
        concept_labels = batch[2]
        region_masks = batch[3]
        image_ids = batch[6]
    else:
        if len(batch) != 5:
            raise ValueError(
                f"{dataset_name} EPG batches must contain exactly five values."
            )
        images = batch[0]
        concept_labels = batch[2]
        region_masks = batch[3]
        image_ids = batch[4]

    _validate_images_and_labels(images, concept_labels)
    batch_size = images.shape[0]
    image_height, image_width = images.shape[-2:]

    if dataset_name == "CUB":
        masks_by_sample = _build_cub_masks(
            concept_labels,
            region_masks,
            image_height,
            image_width,
        )
    else:
        masks_by_sample = _build_part_masks(
            dataset_name,
            concept_labels,
            region_masks,
            image_height,
            image_width,
        )

    return (
        images,
        concept_labels,
        masks_by_sample,
        _convert_image_ids(image_ids, batch_size),
    )

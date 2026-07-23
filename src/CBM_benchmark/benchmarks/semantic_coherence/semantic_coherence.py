"""Semantic coherence for supervised concept models."""

from typing import Any

import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.CBM_benchmark.models.supervised.model_adapter import (
    ConceptAttributor,
    validate_concept_attributions,
)
from src.CBM_benchmark.utils.dataset_names import canonical_dataset_name

from ..visual_feature_utils import (
    extract_upsampled_dino_features,
    load_dino_and_anyup,
    resize_images_to_224,
)
from .semantic_coherence_output import (
    get_supervised_scores_csv_path,
    write_supervised_scores_csv,
)


SUPPORTED_DATASETS = {"CUB", "PartImageNet", "PascalPart"}


def _get_concept_names(dataset: Any) -> list[str]:
    """Return concept names aligned with the dataset concept-label vectors."""
    dataset_name = canonical_dataset_name(dataset.dataset_name)
    if dataset_name == "CUB":
        if not hasattr(dataset, "attributes_names"):
            raise ValueError("CUB semantic coherence requires attributes_names.")
        concept_names = [str(name) for name in dataset.attributes_names]
    else:
        if not hasattr(dataset, "part_categories"):
            raise ValueError(
                f"{dataset_name} semantic coherence requires part_categories."
            )
        concept_names = [str(category.name) for category in dataset.part_categories]

    if not concept_names:
        raise ValueError("Semantic coherence requires at least one concept name.")
    return concept_names


def _unpack_batch(batch: tuple | list) -> tuple[torch.Tensor, torch.Tensor]:
    """Return images and ground-truth concept labels from a supported batch."""
    if not isinstance(batch, (tuple, list)):
        raise TypeError("Semantic-coherence batches must be tuples or lists.")
    if len(batch) not in {5, 7}:
        raise ValueError(
            "Semantic coherence expects a five-item PartImageNet/Pascal-Part "
            "batch or a seven-item CUB batch."
        )

    images = batch[0]
    concept_labels = batch[2]
    if not isinstance(images, torch.Tensor) or images.ndim != 4:
        raise ValueError("Images must have shape [B, C, H, W].")
    if not isinstance(concept_labels, torch.Tensor) or concept_labels.ndim != 2:
        raise ValueError("Concept labels must have shape [B, K].")
    if images.shape[0] != concept_labels.shape[0]:
        raise ValueError("Image and concept-label batch sizes do not match.")
    if not torch.all((concept_labels == 0) | (concept_labels == 1)):
        raise ValueError("Concept labels must contain only 0 and 1.")
    return images, concept_labels


def attributions_to_probability_weights(
    attributions: torch.Tensor,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize positive attribution mass over pixels for each concept.

    Args:
        attributions: Raw maps with shape ``[K, H, W]``.
        epsilon: Numerical stability value added to each positive mass.

    Returns:
        Probability weights shaped ``[K, H*W]`` and a boolean validity mask
        shaped ``[K]``. A concept is valid when it has positive attribution.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be greater than zero.")
    if not isinstance(attributions, torch.Tensor) or attributions.ndim != 3:
        raise ValueError("attributions must have shape [K, H, W].")
    if not attributions.is_floating_point():
        raise TypeError("attributions must be floating point.")
    if not torch.isfinite(attributions).all():
        raise ValueError("attributions contain non-finite values.")

    positive = torch.clamp(attributions, min=0)
    positive = positive.reshape(positive.shape[0], -1)
    positive_mass = positive.sum(dim=1)
    valid = positive_mass > epsilon

    weights = torch.zeros_like(positive)
    weights[valid] = positive[valid] / (
        positive_mass[valid].unsqueeze(1) + epsilon
    )
    return weights, valid


def pool_attribution_weighted_features(
    attributions: torch.Tensor,
    feature_map: torch.Tensor,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool one normalized DINO embedding per concept attribution map.

    Args:
        attributions: Raw maps shaped ``[K, H, W]``.
        feature_map: AnyUp feature map shaped ``[D, H_feature, W_feature]``.
        epsilon: Numerical stability value for attribution normalization.

    Returns:
        Unit-normalized embeddings shaped ``[K, D]`` and their validity mask.
    """
    if not isinstance(attributions, torch.Tensor) or attributions.ndim != 3:
        raise ValueError("attributions must have shape [K, H, W].")
    if not attributions.is_floating_point():
        raise TypeError("attributions must be floating point.")
    if not torch.isfinite(attributions).all():
        raise ValueError("attributions contain non-finite values.")
    if not isinstance(feature_map, torch.Tensor) or feature_map.ndim != 3:
        raise ValueError("feature_map must have shape [D, H, W].")
    if not feature_map.is_floating_point():
        raise TypeError("feature_map must be floating point.")
    if not torch.isfinite(feature_map).all():
        raise ValueError("feature_map contains non-finite values.")

    feature_height, feature_width = feature_map.shape[-2:]
    if attributions.shape[-2:] != (feature_height, feature_width):
        attributions = F.interpolate(
            attributions.unsqueeze(1),
            size=(feature_height, feature_width),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

    weights, valid = attributions_to_probability_weights(
        attributions,
        epsilon=epsilon,
    )
    feature_matrix = feature_map.reshape(feature_map.shape[0], -1)
    feature_matrix = feature_matrix.permute(1, 0).contiguous()
    weights = weights.to(device=feature_map.device, dtype=feature_map.dtype)
    embeddings = weights @ feature_matrix
    embeddings = F.normalize(embeddings, dim=1)
    return embeddings, valid


def compute_semantic_coherence_scores(
    embedding_sums: torch.Tensor,
    sample_counts: torch.Tensor,
    concept_names: list[str],
) -> tuple[dict[int, float], list[dict[str, Any]]]:
    """Compute average pairwise cosine similarity for every concept."""
    if embedding_sums.ndim != 2:
        raise ValueError("embedding_sums must have shape [K, D].")
    if sample_counts.shape != (embedding_sums.shape[0],):
        raise ValueError("sample_counts must have shape [K].")
    if len(concept_names) != embedding_sums.shape[0]:
        raise ValueError("concept_names length must match the concept dimension.")

    scores: dict[int, float] = {}
    rows: list[dict[str, Any]] = []
    for concept_index, concept_name in enumerate(concept_names):
        sample_count = int(sample_counts[concept_index].item())
        if sample_count < 2:
            score = 0.0
        else:
            embedding_sum = embedding_sums[concept_index]
            score = (
                float((embedding_sum * embedding_sum).sum().item()) - sample_count
            ) / (sample_count * (sample_count - 1))

        scores[concept_index] = float(score)
        rows.append(
            {
                "concept_idx": concept_index,
                "concept_name": concept_name,
                "n_samples": sample_count,
                "semantic_coherence": float(score),
            }
        )
    return scores, rows


def run_semantic_coherence(
    model: ConceptAttributor,
    dataloader: torch.utils.data.DataLoader,
    device: str,
    model_name: str,
    dataset_name: str,
    run_subdir: str,
    benchmark_root: str = "benchmarks/semantic_coherence",
    attribution_method: str = "gradcam",
    dino_model_id: str = "facebook/dinov2-large",
    anyup_repo_or_dir: str | None = None,
    anyup_q_chunk_size: int = 256,
    local_files_only: bool = False,
    epsilon: float = 1e-6,
) -> dict[int, float]:
    """Compute supervised semantic coherence in one streaming run.

    For every ground-truth-active concept, the adapter produces a raw spatial
    attribution. Positive attribution values pool an AnyUp-upsampled DINOv2
    feature map into a normalized evidence embedding. Per-concept coherence is
    the average pairwise cosine similarity across valid image embeddings.

    Args:
        model: Supervised model adapter that returns spatial concept
            attributions.
        dataloader: CUB, PartImageNet, or Pascal-Part evaluation dataloader.
        device: Device used by the adapter, DINOv2, and AnyUp.
        model_name: Model name used in the output path and filename.
        dataset_name: Configured dataset name, checked against the dataloader.
        run_subdir: Run-specific output suffix.
        benchmark_root: Root directory for semantic-coherence outputs.
        attribution_method: Method that the adapter must declare.
        dino_model_id: Hugging Face DINOv2 model identifier.
        anyup_repo_or_dir: AnyUp GitHub repository or local directory.
        anyup_q_chunk_size: AnyUp query chunk size.
        local_files_only: Whether DINOv2 loading must use local files.
        epsilon: Numerical stability value for attribution normalization.

    Returns:
        Per-concept semantic-coherence scores keyed by concept index.
    """
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must inherit torch.nn.Module.")
    if not isinstance(model, ConceptAttributor):
        raise TypeError("model must implement ConceptAttributor.")
    if int(anyup_q_chunk_size) <= 0:
        raise ValueError("anyup_q_chunk_size must be positive.")
    if epsilon <= 0:
        raise ValueError("epsilon must be greater than zero.")

    configured_dataset_name = canonical_dataset_name(dataset_name)
    if not hasattr(dataloader.dataset, "dataset_name"):
        raise ValueError("The dataset must declare dataset_name.")
    loader_dataset_name = canonical_dataset_name(dataloader.dataset.dataset_name)
    if configured_dataset_name not in SUPPORTED_DATASETS:
        supported = ", ".join(sorted(SUPPORTED_DATASETS))
        raise ValueError(f"Semantic coherence supports only: {supported}.")
    if configured_dataset_name != loader_dataset_name:
        raise ValueError(
            f"Configured dataset '{configured_dataset_name}' does not match "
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
            f"Semantic coherence requests '{attribution_method}', but the model "
            f"adapter provides '{model_attribution_method}'."
        )

    device = torch.device(device)
    model = model.to(device).eval()
    dino, upsampler = load_dino_and_anyup(
        dino_model_id=dino_model_id,
        device=device,
        anyup_repo_or_dir=anyup_repo_or_dir,
        local_files_only=local_files_only,
        dtype=None,
    )

    concept_names = _get_concept_names(dataloader.dataset)
    num_concepts = len(concept_names)
    hidden_dim = int(dino.config.hidden_size)
    embedding_sums = torch.zeros((num_concepts, hidden_dim), dtype=torch.float64)
    sample_counts = torch.zeros((num_concepts,), dtype=torch.long)

    for batch in tqdm(dataloader, desc="Supervised semantic coherence"):
        images, concept_labels = _unpack_batch(batch)
        if concept_labels.shape[1] != num_concepts:
            raise ValueError(
                f"Dataset exposes {num_concepts} concepts but batches contain "
                f"{concept_labels.shape[1]} concept labels."
            )

        model_images = images.to(device)
        dino_images = resize_images_to_224(model_images)
        feature_maps = extract_upsampled_dino_features(
            dino=dino,
            upsampler=upsampler,
            images=dino_images,
            anyup_q_chunk_size=anyup_q_chunk_size,
        )

        for sample_index in range(model_images.shape[0]):
            active_indices = torch.where(concept_labels[sample_index] == 1)[0]
            image = model_images[sample_index : sample_index + 1]

            for concept_index_tensor in active_indices:
                concept_index = int(concept_index_tensor.item())
                with torch.enable_grad():
                    attribution = model.attribute(image, concept_index)
                attribution = validate_concept_attributions(attribution, image)

                embeddings, valid = pool_attribution_weighted_features(
                    attributions=attribution.detach()[:, 0],
                    feature_map=feature_maps[sample_index],
                    epsilon=epsilon,
                )
                if not bool(valid[0].item()):
                    continue

                embedding_sums[concept_index] += (
                    embeddings[0].detach().cpu().to(torch.float64)
                )
                sample_counts[concept_index] += 1

    if int(sample_counts.sum().item()) == 0:
        raise ValueError("No valid concept attributions were found.")

    scores, rows = compute_semantic_coherence_scores(
        embedding_sums=embedding_sums,
        sample_counts=sample_counts,
        concept_names=concept_names,
    )
    output_path = get_supervised_scores_csv_path(
        benchmark_root=benchmark_root,
        dataset_name=configured_dataset_name,
        model_name=model_name,
        run_subdir=run_subdir,
    )
    write_supervised_scores_csv(output_path, rows)
    print(f"Semantic coherence CSV: {output_path}")
    return scores

from __future__ import annotations

import math
from typing import Any, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm

from ...models.unsupervised.model_adapter import (
    ConceptAttributor,
    ConceptScorer,
    validate_attributions,
    validate_concept_scores,
)
from ..unsupervised_common import to_tensor
from ..visual_feature_utils import (
    extract_upsampled_dino_features,
    load_dino_and_anyup,
    resize_images_to_224,
)
from .semantic_coherence_output import (
    get_checkpoint_path,
    get_scores_csv_path,
    load_checkpoint,
    save_checkpoint,
    write_scores_csv,
)

def _attributions_to_probability_weights(
    attributions: torch.Tensor,   # [K,H,W] or [H,W]
    *,
    mode: str = "relu",           # "relu" | "abs" | "softmax"
    temperature: float = 1.0,     # used only for softmax
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convert attribution maps into per-concept probability weights over pixels.

    Returns:
      W: [K, HW] float weights where each row sums to 1 (for valid concepts)
      valid: [K] bool where True means that concept has nonzero usable mass

    Modes:
      - "relu":   p ∝ relu(A)
      - "abs":    p ∝ |A|
      - "softmax": p = softmax(A / T) over pixels
    """
    if attributions.dim() == 2:
        attributions = attributions.unsqueeze(0)  # [1,H,W]
    if attributions.dim() != 3:
        raise ValueError(f"Expected attributions [K,H,W] or [H,W], got {tuple(attributions.shape)}")

    K, H, W = attributions.shape
    A = attributions.float().reshape(K, H * W)  # [K, HW]

    mode = (mode or "").lower()
    if mode == "relu":
        A = F.relu(A)
        row_sum = A.sum(dim=1)
        valid = row_sum > eps
        W = torch.zeros_like(A)
        W[valid] = A[valid] / (row_sum[valid].unsqueeze(1) + eps)
        return W, valid

    if mode == "abs":
        A = A.abs()
        row_sum = A.sum(dim=1)
        valid = row_sum > eps
        W = torch.zeros_like(A)
        W[valid] = A[valid] / (row_sum[valid].unsqueeze(1) + eps)
        return W, valid

    if mode == "softmax":
        T = float(temperature)
        if T <= 0:
            raise ValueError("temperature must be > 0 for softmax mode.")
        # Softmax always sums to 1, but can be numerically degenerate if all -inf etc.
        W = torch.softmax(A / T, dim=1)
        # consider valid if not all NaN and has finite mass
        valid = torch.isfinite(W).all(dim=1)
        W = torch.where(torch.isfinite(W), W, torch.zeros_like(W))
        return W, valid

    raise ValueError(f"Unknown mode='{mode}'. Use one of: relu, abs, softmax.")


def _to_image_id(raw_image_id) -> int | str:
    if isinstance(raw_image_id, torch.Tensor):
        if raw_image_id.numel() != 1:
            raise ValueError(
                "Expected scalar image id tensor, "
                f"got shape {tuple(raw_image_id.shape)}"
            )
        return int(raw_image_id.item())
    try:
        return int(raw_image_id)
    except (TypeError, ValueError):
        return str(raw_image_id)


def _extract_images_image_ids(batch) -> tuple[torch.Tensor, list[int | str]]:
    if not isinstance(batch, (tuple, list)):
        raise TypeError(f"Expected batch tuple/list, got {type(batch)}.")

    if len(batch) == 7:
        images = batch[0]
        image_ids = batch[6]
    elif len(batch) == 5:
        images = batch[0]
        image_ids = batch[4]
    else:
        raise ValueError(
            "Unsupported batch format for semantic_coherence_unsupervised_label_free. "
            f"Expected exactly 5 or 7 items, got {len(batch)}."
        )

    return images, [_to_image_id(raw_image_id) for raw_image_id in image_ids]


def _select_model_concepts(scores_row: torch.Tensor, selection_mode: str) -> list[int]:
    if scores_row.dim() != 1:
        raise ValueError(f"Expected concept score row [C], got {tuple(scores_row.shape)}")

    if selection_mode == "all_concepts":
        return list(range(int(scores_row.shape[0])))
    if selection_mode == "active_only_positive":
        return torch.nonzero(scores_row > 0, as_tuple=False).flatten().tolist()
    raise ValueError(f"Unsupported selection_mode: {selection_mode}")


def _compute_scores(
    num_concepts: int,
    embedding_sums: torch.Tensor,
    sample_counts: torch.Tensor,
    concept_names: dict[int, str],
    min_samples_for_score: int = 2,
) -> tuple[dict[int, float], list[dict[str, Any]]]:
    """Compute per-concept label-free semantic-coherence scores.

    Concepts with fewer than `min_samples_for_score` image samples are marked
    with `is_covered=0` and receive a NaN score so downstream summaries can
    distinguish missing coverage from true zero coherence.
    """
    if int(min_samples_for_score) < 2:
        raise ValueError("min_samples_for_score must be at least 2.")

    rows = []
    scores: dict[int, float] = {}
    for concept_idx in range(int(num_concepts)):
        n_samples = int(sample_counts[concept_idx].item())
        is_covered = n_samples >= int(min_samples_for_score)
        if is_covered:
            embedding_sum = embedding_sums[concept_idx]
            semantic_coherence = (
                float((embedding_sum * embedding_sum).sum().item()) - n_samples
            ) / (n_samples * (n_samples - 1))
        else:
            semantic_coherence = math.nan
        scores[concept_idx] = float(semantic_coherence)

        rows.append(
            {
                "concept_idx": concept_idx,
                "concept_name": concept_names[concept_idx],
                "n_samples": n_samples,
                "is_covered": int(is_covered),
                "semantic_coherence": float(semantic_coherence),
            }
        )
    return scores, rows


def run_semantic_coherence_unsupervised_label_free(
    name: str,
    model: ConceptScorer,
    model_name: str,
    dataloader,
    benchmark_root: str,
    dataset_name: str,
    seed: int | str,
    run_subdir: str,
    num_concepts: int,
    concept_selection_mode: str,
    device: str,
    method_token: str = "unsupervised_native",
    dino_model_id: str = "facebook/dinov2-large",
    anyup_repo_or_dir: str | None = None,
    anyup_q_chunk_size: int = 256,
    local_files_only: bool = False,
    dtype: torch.dtype | None = torch.float32,
    force_image_size_224: bool = True,
    prob_mode: str = "relu",
    softmax_temperature: float = 1.0,
    attribution_sub_batch_size: int = 16,
    min_samples_for_score: int = 2,
    resume_checkpoint_path: str | None = None,
    checkpoint_every_images: int = 100,
):
    """Compute label-free semantic coherence for an unsupervised CBM.

    Each dataloader batch is processed as one DINOv2/AnyUp feature batch. For
    every selected model concept, its positive attribution values pool the
    spatial features into one normalized evidence embedding. The function
    streams the embedding sums and counts needed to compute average pairwise
    cosine similarity without storing individual embeddings.

    Args:
        name: Benchmark name stored in resume metadata and progress output.
        model: Model implementing ``ConceptScorer`` and ``ConceptAttributor``.
        model_name: Model identifier stored in output metadata.
        dataloader: Iterable yielding supported benchmark image batches.
        benchmark_root: Root directory for semantic-coherence outputs.
        dataset_name: Dataset identifier stored in resume metadata.
        seed: Experiment seed stored in resume metadata.
        run_subdir: User-configured run identifier.
        num_concepts: Number of concepts returned by the model.
        concept_selection_mode: ``active_only_positive`` selects concepts with
            scores greater than zero; ``all_concepts`` selects every concept.
        device: Device containing the prepared model and benchmark tensors.
        method_token: Attribution-method identifier stored in resume metadata.
        dino_model_id: Hugging Face identifier for the DINOv2 feature model.
        anyup_repo_or_dir: Optional AnyUp repository or local directory.
        anyup_q_chunk_size: Internal AnyUp query chunk size.
        local_files_only: Whether DINOv2 must be loaded from local files.
        dtype: Optional dtype used for images, DINOv2, and AnyUp.
        force_image_size_224: Whether input images are resized to 224 by 224.
        prob_mode: Attribution-to-weight conversion mode.
        softmax_temperature: Temperature used only by softmax weighting.
        attribution_sub_batch_size: Maximum concepts attributed together for
            one image.
        min_samples_for_score: Minimum valid image embeddings required to score
            a concept. Must be at least two.
        resume_checkpoint_path: Optional streaming-state path. When omitted, a
            streaming checkpoint beside the result CSV is used.
        checkpoint_every_images: Number of processed images between resume
            checkpoint writes.

    Returns:
        Mapping from each concept index to its semantic-coherence score. Concepts
        below ``min_samples_for_score`` map to NaN and are marked uncovered in
        the CSV.
    """
    if not isinstance(model, ConceptScorer):
        raise TypeError("model must implement ConceptScorer.")
    if not isinstance(model, ConceptAttributor):
        raise TypeError("model must implement ConceptAttributor.")
    if dataloader is None:
        raise ValueError("dataloader must be provided.")
    if not benchmark_root:
        raise ValueError("benchmark_root must be provided.")
    if not run_subdir:
        raise ValueError("run_subdir must be provided.")
    if num_concepts is None:
        raise ValueError("num_concepts must be provided.")
    if int(num_concepts) <= 0:
        raise ValueError(f"num_concepts must be positive, got {num_concepts}")
    if int(attribution_sub_batch_size) <= 0:
        raise ValueError("attribution_sub_batch_size must be positive.")
    if int(min_samples_for_score) < 2:
        raise ValueError("min_samples_for_score must be at least 2.")
    if int(checkpoint_every_images) <= 0:
        raise ValueError("checkpoint_every_images must be positive.")
    if concept_selection_mode not in {"active_only_positive", "all_concepts"}:
        raise ValueError(
            "concept_selection_mode must be 'active_only_positive' or 'all_concepts', "
            f"got {concept_selection_mode!r}."
        )

    device = torch.device(device)

    dino, upsampler = load_dino_and_anyup(
        dino_model_id=dino_model_id,
        device=device,
        anyup_repo_or_dir=anyup_repo_or_dir,
        local_files_only=local_files_only,
        dtype=dtype,
    )

    hidden_dim = int(dino.config.hidden_size)

    concept_names = [f"concept_{idx}" for idx in range(int(num_concepts))]
    concept_name_by_idx = {idx: name for idx, name in enumerate(concept_names)}

    out_csv_path = str(
        get_scores_csv_path(
            benchmark_root=benchmark_root,
            dataset_name=dataset_name,
            model_name=model_name,
            run_subdir=run_subdir,
        )
    )
    checkpoint_path = get_checkpoint_path(
        out_csv_path=out_csv_path,
        configured_path=resume_checkpoint_path,
    )
    metadata = {
        "name": str(name),
        "dataset_name": str(dataset_name),
        "model_name": str(model_name),
        "seed": str(seed),
        "run_subdir": str(run_subdir),
        "num_concepts": int(num_concepts),
        "dino_model_id": str(dino_model_id),
        "method_token": str(method_token),
        "prob_mode": str(prob_mode),
        "softmax_temperature": float(softmax_temperature),
        "force_image_size_224": bool(force_image_size_224),
        "concept_selection_mode": str(concept_selection_mode),
    }

    sum_u = torch.zeros((int(num_concepts), hidden_dim), dtype=torch.float64)
    count = torch.zeros((int(num_concepts),), dtype=torch.long)
    processed_image_ids: set[int | str] = set()
    if checkpoint_path.is_file():
        print(f"Resuming semantic coherence from: {checkpoint_path}")
        sum_u, count, concept_name_by_idx, processed_image_ids = load_checkpoint(
            checkpoint_path=checkpoint_path,
            expected_metadata=metadata,
            expected_hidden_dim=hidden_dim,
        )

    images_since_checkpoint = 0

    for batch in tqdm(dataloader, desc=f"Semantic coherence label-free streaming ({name})"):
        images_raw, image_ids = _extract_images_image_ids(batch)
        pending_local_indices = [
            local_idx for local_idx, image_id in enumerate(image_ids) if image_id not in processed_image_ids
        ]
        if len(pending_local_indices) == 0:
            continue

        images = to_tensor(images_raw, "images")
        if images.dim() == 3:
            images = images.unsqueeze(0)
        if images.dim() != 4:
            raise ValueError(f"Expected images shape [B,C,H,W], got {tuple(images.shape)}")

        pending_index_tensor = torch.tensor(pending_local_indices, dtype=torch.long)
        images = images.index_select(0, pending_index_tensor).to(device=device, non_blocking=True)
        image_ids = [image_ids[idx] for idx in pending_local_indices]

        if force_image_size_224 and tuple(images.shape[-2:]) != (224, 224):
            images = resize_images_to_224(images)
        if dtype is not None:
            images = images.to(dtype=dtype)

        concept_scores = validate_concept_scores(model.get_concept_scores(images), images)
        if int(concept_scores.shape[1]) != int(num_concepts):
            raise ValueError(
                "Model concept dimension mismatch. "
                f"expected={int(num_concepts)}, got={int(concept_scores.shape[1])}"
            )
        hr_features = extract_upsampled_dino_features(
            dino=dino,
            upsampler=upsampler,
            images=images,
            anyup_q_chunk_size=anyup_q_chunk_size,
        )

        for image_idx, image_id in enumerate(image_ids):
            selected_model_indices = _select_model_concepts(
                scores_row=concept_scores[image_idx],
                selection_mode=concept_selection_mode,
            )
            if len(selected_model_indices) == 0:
                processed_image_ids.add(image_id)
                images_since_checkpoint += 1
                if images_since_checkpoint >= int(checkpoint_every_images):
                    save_checkpoint(
                        checkpoint_path=checkpoint_path,
                        metadata=metadata,
                        embedding_sums=sum_u,
                        sample_counts=count,
                        concept_names=concept_name_by_idx,
                        processed_image_ids=processed_image_ids,
                    )
                    images_since_checkpoint = 0
                continue

            feature_matrix = hr_features[image_idx].reshape(hidden_dim, 224 * 224).permute(1, 0).contiguous()
            image_single = images[image_idx : image_idx + 1]
            for attr_start in range(0, len(selected_model_indices), int(attribution_sub_batch_size)):
                concept_slice = selected_model_indices[attr_start : attr_start + int(attribution_sub_batch_size)]
                concept_tensor = torch.tensor(concept_slice, device=device, dtype=torch.long)
                repeated_images = image_single.repeat(int(len(concept_slice)), 1, 1, 1)
                with torch.enable_grad():
                    attributions = validate_attributions(
                        model.attribute(repeated_images, concept_tensor),
                        repeated_images,
                    )
                attributions = attributions[:, 0]
                weights_flat, valid = _attributions_to_probability_weights(
                    attributions,
                    mode=prob_mode,
                    temperature=softmax_temperature,
                    eps=1e-6,
                )
                if int(valid.sum().item()) == 0:
                    continue

                weights_flat = weights_flat.to(device=device, dtype=feature_matrix.dtype)
                pooled_vectors = weights_flat @ feature_matrix
                pooled_vectors = F.normalize(pooled_vectors, dim=1)

                for offset, concept_idx in enumerate(concept_slice):
                    if not bool(valid[offset].item()):
                        continue
                    sum_u[int(concept_idx)] += pooled_vectors[offset].detach().cpu().to(torch.float64)
                    count[int(concept_idx)] += 1

            processed_image_ids.add(image_id)
            images_since_checkpoint += 1
            if images_since_checkpoint >= int(checkpoint_every_images):
                save_checkpoint(
                    checkpoint_path=checkpoint_path,
                    metadata=metadata,
                    embedding_sums=sum_u,
                    sample_counts=count,
                    concept_names=concept_name_by_idx,
                    processed_image_ids=processed_image_ids,
                )
                images_since_checkpoint = 0

    if int(count.sum().item()) == 0:
        raise ValueError("No valid concept attributions were accumulated for semantic coherence.")

    if images_since_checkpoint > 0:
        save_checkpoint(
            checkpoint_path=checkpoint_path,
            metadata=metadata,
            embedding_sums=sum_u,
            sample_counts=count,
            concept_names=concept_name_by_idx,
            processed_image_ids=processed_image_ids,
        )

    scores, rows = _compute_scores(
        num_concepts=int(num_concepts),
        embedding_sums=sum_u,
        sample_counts=count,
        concept_names=concept_name_by_idx,
        min_samples_for_score=int(min_samples_for_score),
    )
    write_scores_csv(out_csv_path=out_csv_path, rows=rows)
    print(f"Semantic coherence CSV: {out_csv_path}")

    if checkpoint_path.is_file():
        checkpoint_path.unlink()

    return scores

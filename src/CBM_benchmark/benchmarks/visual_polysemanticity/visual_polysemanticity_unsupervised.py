from __future__ import annotations

import json
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import silhouette_score
from ...models.unsupervised.model_adapter import (
    ConceptAttributor,
    ConceptScorer,
    validate_attributions,
    validate_concept_scores,
)
from ..unsupervised_common import sanitize_token, to_tensor
from ..visual_feature_utils import (
    extract_upsampled_dino_features,
    load_dino_and_anyup,
    resize_images_to_224,
)
from .visual_polysemanticity_output import (
    get_results_dir,
    plot_concept_diagnostics,
    plot_model_label_fractions,
    write_json,
    write_per_concept_csv,
    write_report,
    write_summary_csv,
)


def _extract_images_and_ids(batch) -> tuple[torch.Tensor, list[int | str]]:
    """Extract image tensors and scalar image ids from supported benchmark batches."""
    if not isinstance(batch, (tuple, list)):
        raise TypeError(f"Expected dataloader batch to be tuple/list, got {type(batch)}.")

    if len(batch) == 7:
        images = batch[0]
        image_ids = batch[6]
    elif len(batch) == 5:
        images = batch[0]
        image_ids = batch[4]
    else:
        raise ValueError(
            "Unsupported batch format for visual_polysemanticity_unsupervised. "
            f"Expected exactly 5 or 7 items, got {len(batch)}."
        )

    image_tensor = to_tensor(images, "images")
    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)
    if image_tensor.dim() != 4:
        raise ValueError(f"Expected images shape [B,C,H,W], got {tuple(image_tensor.shape)}")

    converted_ids: list[int | str] = []
    for raw_id in image_ids:
        if isinstance(raw_id, torch.Tensor):
            if raw_id.numel() != 1:
                raise ValueError(
                    "Expected scalar image id tensor, "
                    f"got shape {tuple(raw_id.shape)}"
                )
            converted_ids.append(int(raw_id.item()))
            continue
        try:
            converted_ids.append(int(raw_id))
        except (TypeError, ValueError):
            converted_ids.append(str(raw_id))

    if len(converted_ids) != int(image_tensor.shape[0]):
        raise ValueError(
            f"Expected image_ids length {int(image_tensor.shape[0])}, got {len(converted_ids)}"
        )
    return image_tensor, converted_ids


def _rank_top_images_by_concept(
    model: ConceptScorer,
    concept_selection_mode: str,
    dataloader,
    images_per_concept: int,
    device: torch.device,
) -> tuple[
    list[list[dict[str, int | str]]],
    dict[int | str, list[dict[str, int | str]]],
    int,
    int,
]:
    """Select the highest-scoring dataset images for every model concept.

    The function evaluates ``model.get_concept_scores`` over the dataloader,
    stores the complete ``[number of images, number of concepts]`` score matrix
    on CPU, and applies ``torch.topk`` to each concept column. In
    ``active_only_positive`` mode, only images with a positive concept score are
    eligible. In ``all_concepts`` mode, every image is eligible.

    Args:
        model: Model implementing ``get_concept_scores(images) -> [B, C]``.
        concept_selection_mode: Either ``active_only_positive`` or
            ``all_concepts``.
        dataloader: Iterable yielding benchmark batches supported by
            ``_extract_images_and_ids``.
        images_per_concept: Maximum number of images selected for each concept.
        device: Device on which the model and input images are evaluated.

    Returns:
        A tuple containing selections grouped by concept, the same selections
        grouped by image id, the concept count, and the dataset size.

    Raises:
        ValueError: If inputs or model scores are invalid, or the dataloader is
            empty.
    """
    if images_per_concept < 1:
        raise ValueError("images_per_concept must be >= 1.")

    score_batches: list[torch.Tensor] = []
    all_image_ids: list[int | str] = []
    num_concepts: int | None = None

    for batch in tqdm(dataloader, desc="Visual polysemanticity ranking"):
        images, image_ids = _extract_images_and_ids(batch)
        images = images.to(device=device, non_blocking=True)

        with torch.no_grad():
            scores = validate_concept_scores(model.get_concept_scores(images), images)

        if num_concepts is None:
            num_concepts = int(scores.shape[1])
        elif int(scores.shape[1]) != num_concepts:
            raise ValueError(
                "Concept-score dimension changed across batches: "
                f"expected={num_concepts}, got={int(scores.shape[1])}."
            )

        scores_cpu = scores.detach().cpu().float()
        score_batches.append(scores_cpu)
        all_image_ids.extend(image_ids)

    if num_concepts is None:
        raise ValueError("No samples found in dataloader for visual polysemanticity.")

    all_scores = torch.cat(score_batches, dim=0)
    dataset_size = int(all_scores.shape[0])

    selected_per_concept: list[list[dict[str, int | str]]] = []
    selected_by_image: dict[int | str, list[dict[str, int | str]]] = defaultdict(list)
    for concept_idx in range(num_concepts):
        concept_scores = all_scores[:, concept_idx]
        if concept_selection_mode == "active_only_positive":
            candidate_indices = torch.nonzero(
                concept_scores > 0,
                as_tuple=False,
            ).flatten()
        else:
            candidate_indices = torch.arange(dataset_size)

        selection_count = min(int(images_per_concept), int(candidate_indices.numel()))
        if selection_count == 0:
            selected_per_concept.append([])
            continue

        candidate_scores = concept_scores[candidate_indices]
        top_candidate_positions = torch.topk(
            candidate_scores,
            k=selection_count,
            largest=True,
            sorted=True,
        ).indices
        selected_indices = candidate_indices[top_candidate_positions].tolist()
        selected = []
        for rank, image_index in enumerate(selected_indices):
            item = {
                "concept_idx": int(concept_idx),
                "image_id": all_image_ids[int(image_index)],
                "selection_rank": int(rank),
            }
            selected.append(item)
            selected_by_image[item["image_id"]].append(item)
        selected_per_concept.append(selected)

    return selected_per_concept, selected_by_image, int(num_concepts), int(dataset_size)


def _pool_feature_with_attribution(
    hr_feature: torch.Tensor,
    attribution_hw: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor | None:
    """Pool one [D,224,224] feature map with relu-normalized attribution weights."""
    if hr_feature.dim() != 3:
        raise ValueError(f"Expected hr_feature shape [D,H,W], got {tuple(hr_feature.shape)}")

    attr = F.relu(attribution_hw.float())
    if tuple(attr.shape[-2:]) != tuple(hr_feature.shape[-2:]):
        attr = F.interpolate(
            attr.unsqueeze(0).unsqueeze(0),
            size=tuple(hr_feature.shape[-2:]),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

    mass = float(attr.sum().item())
    if mass <= float(eps):
        return None

    flat_weights = (attr.flatten() / (attr.sum() + float(eps))).to(
        device=hr_feature.device,
        dtype=hr_feature.dtype,
    )
    feature_matrix = hr_feature.reshape(int(hr_feature.shape[0]), -1).permute(1, 0).contiguous()
    pooled = flat_weights @ feature_matrix
    return F.normalize(pooled.float(), dim=0)


def _collect_attribution_pooled_embeddings(
    model: ConceptAttributor,
    dataloader,
    selected_by_image: dict[int | str, list[dict[str, int | str]]],
    selected_per_concept: list[list[dict[str, int | str]]],
    dino: torch.nn.Module,
    upsampler: torch.nn.Module,
    model_device: torch.device,
    feature_batch_size: int,
    anyup_q_chunk_size: int,
) -> tuple[dict[int, np.ndarray], dict[int, dict[str, int]]]:
    """Build per-concept embeddings from original-image DINO/AnyUp features and attributions."""
    vectors_by_concept: dict[int, list[np.ndarray]] = defaultdict(list)
    selected_seen: set[tuple[int, str, int]] = set()
    invalid_attribution_count = [0 for _ in selected_per_concept]
    selected_count = [len(items) for items in selected_per_concept]

    batch_size = max(1, int(feature_batch_size))
    for batch in tqdm(dataloader, desc="Visual polysemanticity attribution pooling"):
        images, image_ids = _extract_images_and_ids(batch)
        selected_positions = [
            (bi, image_id, selected_by_image[image_id])
            for bi, image_id in enumerate(image_ids)
            if image_id in selected_by_image
        ]
        if len(selected_positions) == 0:
            continue

        for start in range(0, len(selected_positions), batch_size):
            chunk = selected_positions[start : start + batch_size]
            batch_indices = [item[0] for item in chunk]
            image_model = images[batch_indices].to(device=model_device, non_blocking=True)
            image_dino = resize_images_to_224(image_model)

            hr_features = extract_upsampled_dino_features(
                dino=dino,
                upsampler=upsampler,
                images=image_dino,
                anyup_q_chunk_size=int(anyup_q_chunk_size),
            )

            for local_idx, (_batch_index, _image_id, requests) in enumerate(chunk):
                requests_sorted = sorted(
                    requests,
                    key=lambda item: (
                        int(item["concept_idx"]),
                        int(item["selection_rank"]),
                    ),
                )
                image_single = image_model[local_idx : local_idx + 1]

                for request in requests_sorted:
                    key = (
                        int(request["concept_idx"]),
                        str(request["image_id"]),
                        int(request["selection_rank"]),
                    )
                    selected_seen.add(key)

                    with torch.enable_grad():
                        attributions = validate_attributions(
                            model.attribute(image_single, int(request["concept_idx"])),
                            image_single,
                        )
                    attribution_hw = attributions[0, 0]
                    pooled = _pool_feature_with_attribution(
                        hr_feature=hr_features[local_idx],
                        attribution_hw=attribution_hw.to(device=model_device),
                    )
                    if pooled is None:
                        invalid_attribution_count[int(request["concept_idx"])] += 1
                        continue

                    vectors_by_concept[int(request["concept_idx"])].append(
                        pooled.detach().cpu().numpy().astype(np.float32, copy=False)
                    )

    stats_by_concept: dict[int, dict[str, int]] = {}
    for concept_idx, selected_items in enumerate(selected_per_concept):
        missing = 0
        for item in selected_items:
            key = (
                int(item["concept_idx"]),
                str(item["image_id"]),
                int(item["selection_rank"]),
            )
            if key not in selected_seen:
                missing += 1
        stats_by_concept[int(concept_idx)] = {
            "selected_candidates": int(selected_count[int(concept_idx)]),
            "valid_embeddings": int(len(vectors_by_concept.get(int(concept_idx), []))),
            "invalid_attributions": int(invalid_attribution_count[int(concept_idx)]),
            "missing_selected_images": int(missing),
        }

    embeddings_by_concept: dict[int, np.ndarray] = {}
    hidden_dim = int(dino.config.hidden_size)
    for concept_idx in range(len(selected_per_concept)):
        vectors = vectors_by_concept.get(int(concept_idx), [])
        if len(vectors) == 0:
            embeddings_by_concept[int(concept_idx)] = np.zeros((0, hidden_dim), dtype=np.float32)
        else:
            embeddings_by_concept[int(concept_idx)] = np.stack(vectors, axis=0).astype(np.float32, copy=False)
    return embeddings_by_concept, stats_by_concept


def _finalize_concept_label(
    *,
    n_embeddings: int,
    min_cluster_size: int,
    best_k: int | None,
    best_silhouette: float | None,
    silhouette_threshold: float,
) -> tuple[str, str]:
    """Return the concept-level label and reason from embedding-cluster evidence."""
    if n_embeddings <= 0:
        return "uncertain", "no_valid_embeddings"
    if n_embeddings < 2 * int(min_cluster_size):
        return "uncertain", "insufficient_embeddings"
    if best_k is None or best_silhouette is None:
        return "uncertain", "no_valid_silhouette"
    if float(best_silhouette) >= float(silhouette_threshold):
        return "polysemantic", "best_silhouette_supports_multiple_modes"
    return "monosemantic", "best_silhouette_below_threshold"


def _analyze_concept_embeddings(
    *,
    embeddings: np.ndarray,
    max_k: int,
    min_cluster_size: int,
    silhouette_threshold: float,
    random_state: int,
) -> dict[str, Any]:
    """Cluster one concept's embeddings and return silhouette-based diagnostics."""
    if embeddings.ndim != 2:
        raise ValueError(f"Expected embeddings shape [N,D], got {tuple(embeddings.shape)}")

    n_embeddings = int(embeddings.shape[0])
    k_max_eff = min(int(max_k), n_embeddings // int(min_cluster_size))
    silhouette_by_k: dict[int, float | None] = {}
    cluster_sizes_by_k: dict[int, list[int]] = {}

    for k in range(2, k_max_eff + 1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            estimator = KMeans(
                n_clusters=int(k),
                n_init=10,
                random_state=int(random_state),
            )
            labels = estimator.fit_predict(embeddings)

        unique_labels = np.unique(labels)
        if int(unique_labels.shape[0]) != int(k):
            silhouette_by_k[int(k)] = None
            continue

        cluster_sizes = [
            int(np.sum(labels == label))
            for label in unique_labels
        ]
        if min(cluster_sizes) < int(min_cluster_size):
            silhouette_by_k[int(k)] = None
            continue
        if int(unique_labels.shape[0]) > n_embeddings - 1:
            silhouette_by_k[int(k)] = None
            continue

        cluster_sizes_by_k[int(k)] = cluster_sizes
        silhouette_by_k[int(k)] = float(
            silhouette_score(embeddings, labels, metric="euclidean")
        )

    best_k: int | None = None
    best_silhouette: float | None = None
    for k in sorted(silhouette_by_k):
        value = silhouette_by_k[int(k)]
        if value is None:
            continue
        if best_silhouette is None or float(value) > float(best_silhouette):
            best_k = int(k)
            best_silhouette = float(value)

    selected_label, reason = _finalize_concept_label(
        n_embeddings=n_embeddings,
        min_cluster_size=int(min_cluster_size),
        best_k=best_k,
        best_silhouette=best_silhouette,
        silhouette_threshold=float(silhouette_threshold),
    )

    return {
        "num_embeddings": int(n_embeddings),
        "k_max_eff": int(k_max_eff),
        "best_k": None if best_k is None else int(best_k),
        "best_silhouette": None if best_silhouette is None else float(best_silhouette),
        "selected_label": str(selected_label),
        "reason": str(reason),
        "cluster_sizes_at_best_k": None if best_k is None else cluster_sizes_by_k[int(best_k)],
        "silhouette_curve": [
            {
                "k": int(k),
                "silhouette": None if silhouette_by_k[int(k)] is None else float(silhouette_by_k[int(k)]),
            }
            for k in sorted(silhouette_by_k)
        ],
    }


def run_visual_polysemanticity_unsupervised(
    *,
    model: ConceptScorer,
    dataloader,
    model_name: str,
    dataset_name: str,
    benchmark_root: str,
    concept_selection_mode: str,
    device: str,
    seed: int | str,
    run_subdir: str,
    images_per_concept: int | str = 15,
    dino_model_id: str = "facebook/dinov2-large",
    anyup_repo_or_dir: str | None = None,
    anyup_q_chunk_size: int = 256,
    max_k: int = 6,
    min_cluster_size: int = 3,
    silhouette_threshold: float = 0.2,
    feature_batch_size: int = 4,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Run visual polysemanticity from original-image DINO/AnyUp attribution pooling.

    The benchmark first selects top-activating images for every model concept,
    then computes one embedding for each selected image/concept pair by pooling
    AnyUp-upsampled DINO features with the concept's positive attribution map.
    Those embeddings are clustered per concept to label visual polysemanticity.
    ``model`` must implement both ``ConceptScorer`` and ``ConceptAttributor``;
    scores and attribution maps are validated at their benchmark boundaries.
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
    if concept_selection_mode not in {"active_only_positive", "all_concepts"}:
        raise ValueError(
            "concept_selection_mode must be 'active_only_positive' or 'all_concepts', "
            f"got {concept_selection_mode!r}."
        )
    if max_k < 2:
        raise ValueError("max_k must be >= 2.")
    if min_cluster_size < 1:
        raise ValueError("min_cluster_size must be >= 1.")
    if feature_batch_size < 1:
        raise ValueError("feature_batch_size must be >= 1.")
    if anyup_q_chunk_size < 1:
        raise ValueError("anyup_q_chunk_size must be >= 1.")
    resolved_images_per_concept = int(images_per_concept)
    if resolved_images_per_concept < 1:
        raise ValueError("images_per_concept must be >= 1.")
    results_root = get_results_dir(
        benchmark_root=benchmark_root,
        dataset_name=dataset_name,
        model_name=model_name,
        run_subdir=run_subdir,
        silhouette_threshold=float(silhouette_threshold),
        images_per_concept=resolved_images_per_concept,
    )
    results_root.mkdir(parents=True, exist_ok=True)

    model_device = torch.device(device)
    random_state = int(seed)

    selected_per_concept, selected_by_image, num_concepts, dataset_size = _rank_top_images_by_concept(
        model=model,
        concept_selection_mode=concept_selection_mode,
        dataloader=dataloader,
        images_per_concept=int(resolved_images_per_concept),
        device=model_device,
    )
    concept_names = [f"concept_{idx}" for idx in range(int(num_concepts))]

    dino_model, upsampler = load_dino_and_anyup(
        dino_model_id=str(dino_model_id),
        device=model_device,
        anyup_repo_or_dir=anyup_repo_or_dir,
        local_files_only=bool(local_files_only),
        dtype=None,
    )

    embeddings_by_concept, evidence_stats = _collect_attribution_pooled_embeddings(
        model=model,
        dataloader=dataloader,
        selected_by_image=selected_by_image,
        selected_per_concept=selected_per_concept,
        dino=dino_model,
        upsampler=upsampler,
        model_device=model_device,
        feature_batch_size=int(feature_batch_size),
        anyup_q_chunk_size=int(anyup_q_chunk_size),
    )

    plots_root = results_root / "plots"
    concept_plots_root = plots_root / "concepts"
    per_concept_payloads: dict[int, dict[str, Any]] = {}

    for concept_idx in tqdm(
        range(int(num_concepts)),
        desc="Visual polysemanticity clustering",
    ):
        embeddings = embeddings_by_concept[int(concept_idx)]
        analysis = _analyze_concept_embeddings(
            embeddings=embeddings,
            max_k=int(max_k),
            min_cluster_size=int(min_cluster_size),
            silhouette_threshold=float(silhouette_threshold),
            random_state=int(random_state),
        )

        concept_name = concept_names[int(concept_idx)]
        plot_path = concept_plots_root / (
            f"concept_{int(concept_idx):04d}_{sanitize_token(concept_name)}.png"
        )
        plot_concept_diagnostics(
            concept_idx=int(concept_idx),
            concept_name=concept_name,
            analysis=analysis,
            silhouette_threshold=float(silhouette_threshold),
            out_path=plot_path,
        )
        analysis["plot_path"] = str(plot_path)
        per_concept_payloads[int(concept_idx)] = analysis

    per_concept_rows: list[dict[str, Any]] = []
    per_concept_json: list[dict[str, Any]] = []
    for concept_idx in range(int(num_concepts)):
        analysis = per_concept_payloads[int(concept_idx)]
        stats = evidence_stats[int(concept_idx)]
        selected_candidates = int(stats["selected_candidates"])
        valid_embeddings = int(stats["valid_embeddings"])
        invalid_attributions = int(stats["invalid_attributions"])
        missing_selected_images = int(stats["missing_selected_images"])
        missing_vs_requested = max(0, int(resolved_images_per_concept) - valid_embeddings)

        row = {
            "concept_idx": int(concept_idx),
            "concept_name": concept_names[int(concept_idx)],
            "requested_top_n": int(resolved_images_per_concept),
            "dataset_size": int(dataset_size),
            "selected_candidates": int(selected_candidates),
            "valid_embeddings": int(valid_embeddings),
            "embeddings_missing_vs_requested": int(missing_vs_requested),
            "invalid_attributions": int(invalid_attributions),
            "missing_selected_images": int(missing_selected_images),
            "num_embeddings": int(analysis["num_embeddings"]),
            "k_max_eff": int(analysis["k_max_eff"]),
            "best_k": analysis["best_k"],
            "best_silhouette": analysis["best_silhouette"],
            "selected_label": str(analysis["selected_label"]),
            "reason": str(analysis["reason"]),
            "cluster_sizes_at_best_k": json.dumps(analysis["cluster_sizes_at_best_k"]),
            "plot_path": analysis["plot_path"],
        }
        per_concept_rows.append(row)
        per_concept_json.append(
            {
                **row,
                "cluster_sizes_at_best_k": analysis["cluster_sizes_at_best_k"],
                "silhouette_curve": analysis["silhouette_curve"],
            }
        )

    per_concept_csv_path = results_root / f"visual_polysemanticity_{model_name}.csv"
    write_per_concept_csv(per_concept_csv_path, per_concept_rows)

    label_counts = {
        "monosemantic": 0,
        "polysemantic": 0,
        "uncertain": 0,
    }
    for row in per_concept_rows:
        label_counts[str(row["selected_label"])] += 1

    num_concepts_total = len(per_concept_rows)
    summary = {
        "model_name": str(model_name),
        "dataset_name": str(dataset_name),
        "images_per_concept": int(resolved_images_per_concept),
        "dino_model_id": str(dino_model_id),
        "anyup_q_chunk_size": int(anyup_q_chunk_size),
        "num_concepts_total": int(num_concepts_total),
        "num_monosemantic": int(label_counts["monosemantic"]),
        "num_polysemantic": int(label_counts["polysemantic"]),
        "num_uncertain": int(label_counts["uncertain"]),
        "monosemantic_fraction": float(label_counts["monosemantic"] / num_concepts_total),
        "polysemantic_fraction": float(label_counts["polysemantic"] / num_concepts_total),
        "uncertain_fraction": float(label_counts["uncertain"] / num_concepts_total),
        "mean_best_k": None,
        "mean_best_silhouette": None,
    }

    best_k_values = [row["best_k"] for row in per_concept_rows if row["best_k"] is not None]
    best_silhouette_values = [
        row["best_silhouette"]
        for row in per_concept_rows
        if row["best_silhouette"] is not None
    ]
    if len(best_k_values) > 0:
        summary["mean_best_k"] = float(np.mean(best_k_values))
    if len(best_silhouette_values) > 0:
        summary["mean_best_silhouette"] = float(np.mean(best_silhouette_values))

    summary_csv_path = results_root / f"visual_polysemanticity_{model_name}_summary.csv"
    write_summary_csv(summary_csv_path, summary)

    model_plot_path = plots_root / f"visual_polysemanticity_{sanitize_token(model_name)}_label_fractions.png"
    plot_model_label_fractions(
        model_name=str(model_name),
        summary=summary,
        out_path=model_plot_path,
    )

    report_path = results_root / f"visual_polysemanticity_{sanitize_token(model_name)}_report.md"
    write_report(
        out_path=report_path,
        model_name=str(model_name),
        dataset_name=str(dataset_name),
        images_per_concept=int(resolved_images_per_concept),
        dino_model_id=str(dino_model_id),
        anyup_q_chunk_size=int(anyup_q_chunk_size),
        max_k=int(max_k),
        min_cluster_size=int(min_cluster_size),
        silhouette_threshold=float(silhouette_threshold),
        summary=summary,
    )

    json_path = results_root / f"visual_polysemanticity_{model_name}.json"
    json_payload = {
        "metadata": {
            "model_name": str(model_name),
            "dataset_name": str(dataset_name),
            "run_subdir": str(run_subdir),
            "seed": int(random_state),
            "images_per_concept": int(resolved_images_per_concept),
            "dino_model_id": str(dino_model_id),
            "anyup_repo_or_dir": anyup_repo_or_dir,
            "anyup_q_chunk_size": int(anyup_q_chunk_size),
            "max_k": int(max_k),
            "min_cluster_size": int(min_cluster_size),
            "silhouette_threshold": float(silhouette_threshold),
            "feature_batch_size": int(feature_batch_size),
            "device": str(model_device),
            "local_files_only": bool(local_files_only),
        },
        "summary": {
            **summary,
            "label_fraction_plot_path": str(model_plot_path),
            "report_path": str(report_path),
        },
        "per_concept": per_concept_json,
    }
    write_json(json_path, json_payload)

    print(f"[visual_polysemanticity] Per-concept CSV: {per_concept_csv_path}")
    print(f"[visual_polysemanticity] Summary CSV:     {summary_csv_path}")
    print(f"[visual_polysemanticity] JSON export:     {json_path}")
    print(f"[visual_polysemanticity] Report:          {report_path}")
    print(f"[visual_polysemanticity] Model plot:      {model_plot_path}")

    return json_payload

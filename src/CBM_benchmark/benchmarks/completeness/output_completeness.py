"""Compute supervised output completeness with a zero masking baseline."""

from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from ...models.supervised.model_adapter import (
    BottleneckIntervenor,
    validate_bottleneck_representation,
    validate_task_logits,
)
from .output_completeness_output import (
    plot_and_save_curves,
    save_curves_csv,
    save_output_completeness_results,
    save_summary_csv,
)


def _get_images_and_labels(batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Return images and task labels from one dataloader batch."""
    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
        raise ValueError("Expected each batch to contain images and task labels.")
    if not isinstance(batch[0], torch.Tensor):
        raise TypeError("images must be a torch.Tensor.")
    if not isinstance(batch[1], torch.Tensor):
        raise TypeError("task labels must be a torch.Tensor.")
    return batch[0], batch[1]


def _validate_labels(
    labels: torch.Tensor,
    batch_size: int,
    num_classes: int,
) -> torch.Tensor:
    """Validate categorical task labels and return them as a flat tensor."""
    if labels.ndim != 1:
        raise ValueError(f"task labels must have shape [B], got {tuple(labels.shape)}.")
    if labels.shape[0] != batch_size:
        raise ValueError("task-label batch size does not match images.")
    if labels.dtype == torch.bool or labels.is_floating_point():
        raise TypeError("task labels must contain integer class indices.")
    labels = labels.long()
    if labels.numel() > 0:
        if labels.min().item() < 0 or labels.max().item() >= num_classes:
            raise ValueError("task label is outside the configured class range.")
    return labels


def _validate_logit_classes(logits: torch.Tensor, num_classes: int) -> None:
    """Check that logits represent the configured task classes."""
    output_count = int(logits.shape[1])
    if output_count == 1 and num_classes == 2:
        return
    if output_count != num_classes:
        raise ValueError(
            f"Expected logits for {num_classes} classes, got {output_count}."
        )


def true_class_logit_score(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Return one true-class logit score per sample."""
    if logits.shape[1] == 1:
        if labels.min().item() < 0 or labels.max().item() > 1:
            raise ValueError("Single-logit task output requires binary labels.")
        positive_logit = logits[:, 0]
        return torch.where(labels == 1, positive_logit, -positive_logit)
    return logits.gather(1, labels[:, None])[:, 0]


def accuracy_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Return the number of correct task predictions."""
    if logits.shape[1] == 1:
        predictions = (logits[:, 0] > 0).long()
    else:
        predictions = logits.argmax(dim=1)
    return (predictions == labels).sum()


def trapz_auc(values: np.ndarray, fractions: np.ndarray) -> float:
    """Return trapezoidal area under a performance curve."""
    return float(np.trapz(y=values, x=fractions))


def deletion_aopc(curve: np.ndarray) -> float:
    """Return the mean decrease from full-model deletion performance."""
    if len(curve) <= 1:
        return 0.0
    return float(np.mean(curve[0] - curve[1:]))


def insertion_aopc(curve: np.ndarray) -> float:
    """Return the mean increase from zero-input insertion performance."""
    if len(curve) <= 1:
        return 0.0
    return float(np.mean(curve[1:] - curve[0]))


def compute_summary_metrics(
    curves: dict[str, dict[str, np.ndarray]],
) -> list[dict[str, float | str]]:
    """Compute AUC, AOPC, and endpoint values for each ordering."""
    summary = []
    for ordering, values in curves.items():
        fractions = values["x"]
        deletion = values["deletion"]
        insertion = values["insertion"]
        summary.append(
            {
                "ordering": ordering,
                "del_auc": trapz_auc(deletion, fractions),
                "del_aopc": deletion_aopc(deletion),
                "ins_auc": trapz_auc(insertion, fractions),
                "ins_aopc": insertion_aopc(insertion),
                "full_perf_del": float(deletion[0]),
                "base_perf_del": float(deletion[-1]),
                "base_perf_ins": float(insertion[0]),
                "full_perf_ins": float(insertion[-1]),
            }
        )
    return summary


def _validate_ranking(
    ranking: torch.Tensor,
    num_classes: int,
    num_concepts: int,
) -> torch.Tensor:
    """Validate one concept-index permutation per task class."""
    expected_shape = (num_classes, num_concepts)
    if not isinstance(ranking, torch.Tensor):
        raise TypeError("ranking must be a torch.Tensor.")
    if tuple(ranking.shape) != expected_shape:
        raise ValueError(
            f"ranking must have shape {expected_shape}, got {tuple(ranking.shape)}."
        )
    if ranking.dtype == torch.bool or ranking.is_floating_point():
        raise TypeError("ranking must contain integer concept indices.")

    ranking = ranking.long()
    expected = torch.arange(num_concepts).expand(num_classes, num_concepts)
    if not torch.equal(ranking.cpu().sort(dim=1).values, expected):
        raise ValueError("each ranking row must be a permutation of concept indices.")
    return ranking


def _ranking_to_ranks(ranking: torch.Tensor) -> torch.Tensor:
    """Convert ordered concept indices into a rank for every concept."""
    num_classes, num_concepts = ranking.shape
    ranks = torch.empty_like(ranking)
    positions = torch.arange(num_concepts, device=ranking.device)
    for class_index in range(num_classes):
        ranks[class_index, ranking[class_index]] = positions
    return ranks


@torch.no_grad()
def compute_class_conditional_utilities(
    model: BottleneckIntervenor,
    dataloader,
    device: str | torch.device,
    num_classes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-class concept utilities and descending rankings.

    A concept's utility is the mean absolute change in the true-class logit
    when its complete ``D``-dimensional bottleneck unit is replaced by zero.

    Returns:
        Class counts ``[C]``, utilities ``[C, K]``, and rankings ``[C, K]``.
    """
    if not isinstance(model, BottleneckIntervenor):
        raise TypeError("model must implement BottleneckIntervenor.")
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")

    device = torch.device(device)
    utility_sums = None
    class_counts = torch.zeros(num_classes, dtype=torch.long, device=device)
    num_concepts = None

    for batch in tqdm(dataloader, desc="Compute supervised concept utilities"):
        images, labels = _get_images_and_labels(batch)
        if images.ndim != 4:
            raise ValueError(f"images must have shape [B,C,H,W], got {tuple(images.shape)}.")
        images = images.to(device=device, non_blocking=True)
        labels = _validate_labels(labels, images.shape[0], num_classes)
        labels = labels.to(device=device, non_blocking=True)

        representation = validate_bottleneck_representation(
            model.get_bottleneck_representation(images),
            images,
        )
        logits = validate_task_logits(
            model.predict_from_bottleneck(representation),
            representation,
        )
        _validate_logit_classes(logits, num_classes)
        full_scores = true_class_logit_score(logits, labels)

        current_num_concepts = int(representation.shape[1])
        if num_concepts is None:
            num_concepts = current_num_concepts
            utility_sums = torch.zeros(
                num_classes,
                num_concepts,
                device=device,
            )
        elif current_num_concepts != num_concepts:
            raise ValueError("model concept count changed between batches.")

        for class_index in range(num_classes):
            class_counts[class_index] += (labels == class_index).sum()

        for concept_index in range(num_concepts):
            masked = representation.clone()
            masked[:, concept_index, :] = 0
            masked_logits = validate_task_logits(
                model.predict_from_bottleneck(masked),
                masked,
            )
            _validate_logit_classes(masked_logits, num_classes)
            changes = (
                full_scores - true_class_logit_score(masked_logits, labels)
            ).abs()

            for class_index in range(num_classes):
                class_samples = labels == class_index
                utility_sums[class_index, concept_index] += changes[
                    class_samples
                ].sum()

    if utility_sums is None:
        raise ValueError("ranking dataloader is empty.")
    if torch.any(class_counts == 0):
        missing = torch.nonzero(class_counts == 0).flatten().tolist()
        raise ValueError(f"ranking dataloader has no samples for classes {missing}.")

    utilities = utility_sums / class_counts[:, None]
    rankings = torch.argsort(utilities, dim=1, descending=True)
    return class_counts.cpu(), utilities.cpu(), rankings.cpu()


@torch.no_grad()
def compute_class_conditional_curves(
    model: BottleneckIntervenor,
    dataloader,
    ranking: torch.Tensor,
    device: str | torch.device,
    num_classes: int,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute class-conditional insertion and deletion accuracy curves."""
    if not isinstance(model, BottleneckIntervenor):
        raise TypeError("model must implement BottleneckIntervenor.")
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")
    if ranking.ndim != 2:
        raise ValueError("ranking must have shape [C, K].")

    device = torch.device(device)
    num_concepts = int(ranking.shape[1])
    ranking = _validate_ranking(ranking, num_classes, num_concepts).to(device)
    ranks = _ranking_to_ranks(ranking)
    points = list(range(num_concepts + 1))
    deletion_correct = torch.zeros(len(points), device=device)
    insertion_correct = torch.zeros(len(points), device=device)
    sample_count = 0

    for batch in tqdm(dataloader, desc="Compute supervised completeness curves"):
        images, labels = _get_images_and_labels(batch)
        if images.ndim != 4:
            raise ValueError(f"images must have shape [B,C,H,W], got {tuple(images.shape)}.")
        images = images.to(device=device, non_blocking=True)
        labels = _validate_labels(labels, images.shape[0], num_classes)
        labels = labels.to(device=device, non_blocking=True)

        representation = validate_bottleneck_representation(
            model.get_bottleneck_representation(images),
            images,
        )
        if representation.shape[1] != num_concepts:
            raise ValueError(
                "model concept count does not match the utility ranking."
            )

        sample_ranks = ranks[labels]
        sample_count += int(labels.shape[0])

        for point_index, num_selected in enumerate(points):
            insertion_mask = sample_ranks < num_selected
            deletion_mask = sample_ranks >= num_selected
            insertion_representation = representation * insertion_mask[
                :, :, None
            ].to(representation.dtype)
            deletion_representation = representation * deletion_mask[
                :, :, None
            ].to(representation.dtype)

            insertion_logits = validate_task_logits(
                model.predict_from_bottleneck(insertion_representation),
                insertion_representation,
            )
            deletion_logits = validate_task_logits(
                model.predict_from_bottleneck(deletion_representation),
                deletion_representation,
            )
            _validate_logit_classes(insertion_logits, num_classes)
            _validate_logit_classes(deletion_logits, num_classes)
            insertion_correct[point_index] += accuracy_from_logits(
                insertion_logits,
                labels,
            )
            deletion_correct[point_index] += accuracy_from_logits(
                deletion_logits,
                labels,
            )

    if sample_count == 0:
        raise ValueError("evaluation dataloader is empty.")

    point_array = np.asarray(points, dtype=np.int32)
    fraction_array = point_array.astype(np.float32) / float(num_concepts)
    return {
        "class_conditional": {
            "m": point_array,
            "x": fraction_array,
            "deletion": (deletion_correct / sample_count).cpu().numpy(),
            "insertion": (insertion_correct / sample_count).cpu().numpy(),
        }
    }


@torch.no_grad()
def run_output_completeness_benchmark(
    model: BottleneckIntervenor,
    ranking_dataloader,
    evaluation_dataloader,
    device: str | torch.device,
    benchmark_root: str,
    dataset_name: str,
    model_name: str,
    run_subdir: str,
    seed: int | str,
    num_classes: int,
    ranking_phase: str = "val",
) -> dict[str, object]:
    """Compute ranking and curves in one run, then save all outputs.

    The ranking dataloader is normally the validation split. The evaluation
    dataloader is normally the test split. Both utility computation and curve
    computation mask complete concept units with the fixed value zero.
    """
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must inherit torch.nn.Module.")
    if not isinstance(model, BottleneckIntervenor):
        raise TypeError("model must implement BottleneckIntervenor.")
    if ranking_dataloader is None:
        raise ValueError("ranking_dataloader must be provided.")
    if evaluation_dataloader is None:
        raise ValueError("evaluation_dataloader must be provided.")
    if not benchmark_root:
        raise ValueError("benchmark_root must be provided.")
    if not dataset_name:
        raise ValueError("dataset_name must be provided.")
    if not model_name:
        raise ValueError("model_name must be provided.")
    if not run_subdir:
        raise ValueError("run_subdir must be provided.")
    if not ranking_phase:
        raise ValueError("ranking_phase must be provided.")

    model.eval()
    class_counts, utilities, ranking = compute_class_conditional_utilities(
        model=model,
        dataloader=ranking_dataloader,
        device=device,
        num_classes=num_classes,
    )
    curves = compute_class_conditional_curves(
        model=model,
        dataloader=evaluation_dataloader,
        ranking=ranking,
        device=device,
        num_classes=num_classes,
    )
    summary = compute_summary_metrics(curves)

    root = Path(benchmark_root)
    ranking_path = (
        root
        / "input"
        / dataset_name
        / model_name
        / run_subdir
        / "utility-ranking.pt"
    )
    output_dir = root / "results" / dataset_name / model_name / run_subdir
    paths = save_output_completeness_results(
        ranking_path=ranking_path,
        output_dir=output_dir,
        model_name=model_name,
        dataset_name=dataset_name,
        seed=seed,
        ranking_phase=ranking_phase,
        class_counts=class_counts,
        utilities=utilities,
        ranking=ranking,
        curves=curves,
        summary=summary,
    )

    print(f"Saved utility ranking: {paths['ranking']}")
    print(f"Saved completeness curves: {paths['curves']}")
    print(f"Saved completeness summary: {paths['summary']}")
    print(f"Saved completeness plot: {paths['plot']}")

    return {
        "class_counts": class_counts,
        "utilities": utilities,
        "ranking": ranking,
        "curves": curves,
        "summary": summary,
        "paths": paths,
    }

"""Evaluate CUB concept predictions on synthetic SUB image edits."""

from collections.abc import Sequence
from pathlib import Path

import torch
import torchvision.transforms as transforms
from datasets import load_dataset
from tqdm import tqdm

from ...models.supervised.model_adapter import (
    ConceptPredictor,
    validate_concept_predictions,
)
from .sub_cub_metadata import (
    find_removed_concept_index,
    load_class_attribute_labels,
    load_selected_concept_names,
)
from .sub_output import save_sub_results


@torch.no_grad()
def run_sub_benchmark(
    model: ConceptPredictor,
    device: str | torch.device,
    benchmark_root: str,
    dataset_name: str,
    model_name: str,
    run_subdir: str,
    seed: int | str,
    cub_data_root: str,
    validation_labels_path: str,
    resize_dim: int,
    input_size: int,
    mean: Sequence[float],
    std: Sequence[float],
    mode: str,
) -> dict[str, object]:
    """Compute one SUB score without changing its original decision rule.

    ``s_plus`` measures whether the inserted concept is predicted present.
    ``s_minus`` measures whether the removed concept is predicted absent.
    Concept predictions are converted to binary values with the original
    inclusive threshold ``prediction >= 0.5``.
    """
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must inherit torch.nn.Module.")
    if not isinstance(model, ConceptPredictor):
        raise TypeError("model must implement ConceptPredictor.")
    if dataset_name != "CUB":
        raise ValueError("SUB supports only the CUB dataset.")
    if mode not in {"s_plus", "s_minus"}:
        raise ValueError("mode must be 's_plus' or 's_minus'.")
    if not benchmark_root:
        raise ValueError("benchmark_root must be provided.")
    if not model_name:
        raise ValueError("model_name must be provided.")
    if not run_subdir:
        raise ValueError("run_subdir must be provided.")
    if resize_dim < 1 or input_size < 1:
        raise ValueError("resize_dim and input_size must be positive.")
    if len(mean) != 3 or len(std) != 3:
        raise ValueError("mean and std must contain three image-channel values.")

    device = torch.device(device)
    transform = transforms.Compose(
        [
            transforms.Resize((resize_dim, resize_dim)),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    selected_concept_names = load_selected_concept_names(cub_data_root)
    concept_name_to_index = {
        name: index for index, name in enumerate(selected_concept_names)
    }
    class_attribute_labels = None
    if mode == "s_minus":
        class_attribute_labels = load_class_attribute_labels(
            cub_data_root,
            validation_labels_path,
        )

    dataset = load_dataset("Jessica-bader/SUB")["test"]
    model.eval()
    incorrect = 0
    evaluated = 0

    for sample in tqdm(dataset, desc=f"Compute SUB {mode}"):
        inserted_name = dataset.features["attr_label"].int2str(
            sample["attr_label"]
        )
        if inserted_name not in concept_name_to_index:
            continue

        transformed_image = transform(sample["image"])
        if not isinstance(transformed_image, torch.Tensor):
            raise TypeError("SUB transform must return a torch.Tensor.")
        if transformed_image.ndim != 3:
            raise ValueError(
                "SUB transform must return an image with shape [C,H,W]."
            )
        image = transformed_image.unsqueeze(0).to(device)
        predictions = validate_concept_predictions(
            model.get_concept_predictions(image),
            image,
            model.concept_output_type,
        )
        if predictions.shape[1] != len(selected_concept_names):
            raise ValueError(
                "SUB requires exactly 112 CUB concept predictions, "
                f"got {predictions.shape[1]}."
            )
        predicted_present = predictions[0] >= 0.5

        if mode == "s_plus":
            concept_index = concept_name_to_index[inserted_name]
            prediction_is_correct = bool(predicted_present[concept_index])
        else:
            bird_name = dataset.features["bird_label"].int2str(
                sample["bird_label"]
            )
            concept_index = find_removed_concept_index(
                bird_name=bird_name,
                inserted_concept_name=inserted_name,
                selected_concept_names=selected_concept_names,
                class_attribute_labels=class_attribute_labels,
            )
            if concept_index is None:
                continue
            prediction_is_correct = not bool(predicted_present[concept_index])

        evaluated += 1
        if not prediction_is_correct:
            incorrect += 1

    if evaluated == 0:
        raise ValueError("SUB found no eligible edited images to evaluate.")

    correct = evaluated - incorrect
    output_dir = (
        Path(benchmark_root)
        / "results"
        / dataset_name
        / model_name
        / run_subdir
    )
    return save_sub_results(
        output_dir=output_dir,
        dataset_name=dataset_name,
        model_name=model_name,
        seed=seed,
        mode=mode,
        correct=correct,
        incorrect=incorrect,
        evaluated=evaluated,
    )

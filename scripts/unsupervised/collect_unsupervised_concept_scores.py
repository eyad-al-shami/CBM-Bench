import json
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig
from tqdm import tqdm

from src.CBM_benchmark.benchmarks.unsupervised_common import to_tensor
from src.CBM_benchmark.models.unsupervised.model_adapter import (
    ConceptScorer,
    validate_concept_scores,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_ROOT = REPO_ROOT / "configs"


def _resolve_output_dir(cfg: DictConfig) -> Path:
    """Return the required user-configured activation output directory."""
    output_dir = cfg.activation_collection.output_dir
    if output_dir is None or str(output_dir).strip() == "":
        raise ValueError("activation_collection.output_dir must be provided.")

    output_dir = Path(str(output_dir)).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


@hydra.main(config_path=str(CONFIGS_ROOT), config_name="config.yaml", version_base=None)
def main(cfg: DictConfig) -> None:
    model = instantiate(cfg.model, _convert_="all")
    if not isinstance(model, ConceptScorer):
        raise TypeError("The selected model must return one ConceptScorer adapter.")
    if not isinstance(model, torch.nn.Module):
        raise TypeError("The selected model adapter must inherit torch.nn.Module.")
    model = model.to(cfg.device)
    model.eval()

    dataset_builder = instantiate(cfg.dataset)
    dataloader = dataset_builder.build()

    output_dir = _resolve_output_dir(cfg)
    dataset_name = str(HydraConfig.get().runtime.choices.dataset)
    model_name = str(cfg.model.name)
    split = str(cfg.dataset.split)

    concept_batches = []
    class_label_batches = []

    for batch in tqdm(dataloader, desc="Collecting concept activations"):
        if not isinstance(batch, (tuple, list)) or len(batch) < 2:
            raise ValueError(
                "Expected batch format with at least (images, class_labels, ...)."
            )

        images = to_tensor(batch[0], "images").to(cfg.device, non_blocking=True)
        class_labels = to_tensor(batch[1], "class_labels").long().view(-1)

        with torch.no_grad():
            concept_scores = validate_concept_scores(
                model.get_concept_scores(images),
                images,
            )

        batch_size = concept_scores.shape[0]
        if class_labels.shape[0] != batch_size:
            raise ValueError(
                f"Class labels batch size ({class_labels.shape[0]}) does not match concept scores batch size ({batch_size})."
            )

        concept_batches.append(concept_scores.detach().cpu())
        class_label_batches.append(class_labels.detach().cpu())

    if not concept_batches:
        raise ValueError("No batches were collected from the dataloader.")

    concept_scores_all = torch.cat(concept_batches, dim=0)
    class_labels_all = torch.cat(class_label_batches, dim=0)
    num_classes = int(cfg.dataset.num_classes)
    labels_out_of_range = (
        class_labels_all.min().item() < 0
        or class_labels_all.max().item() >= num_classes
    )
    if labels_out_of_range:
        raise ValueError("Class label is outside the configured dataset class range.")

    payload = {
        "concept_scores": concept_scores_all,
        "class_labels": class_labels_all,
        "metadata": {
            "model_name": model_name,
            "dataset_name": dataset_name,
            "split": split,
            "seed": int(cfg.seed),
            "num_samples": int(concept_scores_all.shape[0]),
            "num_concepts": int(concept_scores_all.shape[1]),
        },
    }
    save_path = output_dir / f"{model_name}-{dataset_name}-{split}-concept_activations.pt"
    torch.save(payload, save_path)

    manifest_path = output_dir / f"{save_path.stem}-manifest.json"
    manifest = {
        "model_name": model_name,
        "dataset_name": dataset_name,
        "num_classes": num_classes,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Saved activations to: {save_path}")
    print(f"Saved manifest to: {manifest_path}")
    print(f"Concept scores shape: {tuple(payload['concept_scores'].shape)}")
    print(f"Class labels shape: {tuple(payload['class_labels'].shape)}")


if __name__ == "__main__":
    main()

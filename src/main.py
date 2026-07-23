import os

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig

from src.CBM_benchmark.benchmarks.unsupervised_common import to_tensor
from src.CBM_benchmark.models.supervised.model_adapter import (
    BottleneckIntervenor,
    ConceptAttributor,
    ConceptPredictor,
)
from src.CBM_benchmark.models.unsupervised.model_adapter import (
    ConceptScorer,
    validate_concept_scores,
)
from src.CBM_benchmark.utils.dataset_names import canonical_dataset_name


UNSUPERVISED_BENCHMARKS = {
    "dictionary_incoherence_unsupervised",
    "output_completeness_unsupervised",
    "semantic_coherence_unsupervised_label_free",
    "visual_polysemanticity_unsupervised",
}

SUPERVISED_BENCHMARKS = {
    "ctl",
    "epg",
    "output_completeness",
    "purity",
    "semantic_coherence",
    "sub",
}


def get_run_subdir(cfg: DictConfig) -> str:
    """Return the user-configured output subdirectory."""
    run_subdir = str(cfg.experiment.run_subdir).strip()
    if not run_subdir:
        raise ValueError("experiment.run_subdir must not be empty.")
    return run_subdir


def load_model(model_config: DictConfig, device: str) -> torch.nn.Module:
    """Instantiate one model adapter and prepare it for evaluation."""
    model = instantiate(model_config, _convert_="all")
    if isinstance(model, (tuple, list)):
        raise TypeError("Model targets must return one model adapter.")
    if not isinstance(model, torch.nn.Module):
        raise TypeError("The model adapter must inherit torch.nn.Module.")

    model = model.to(device)
    model.eval()
    return model


def build_dataloader(
    dataset_config: DictConfig,
    split: str | None = None,
) -> torch.utils.data.DataLoader:
    """Build a dataloader from the selected dataset configuration."""
    if split is None:
        dataset_builder = instantiate(dataset_config)
    else:
        dataset_builder = instantiate(dataset_config, split=split)
    return dataset_builder.build()


@torch.no_grad()
def infer_num_model_concepts(
    model: ConceptScorer,
    dataloader: torch.utils.data.DataLoader,
    device: str | torch.device,
) -> int:
    """Return the concept dimension from one strictly validated model batch."""
    if not isinstance(model, ConceptScorer):
        raise TypeError("model must implement ConceptScorer.")

    try:
        batch = next(iter(dataloader))
    except StopIteration as exc:
        raise ValueError("dataloader produced no batches.") from exc

    if not isinstance(batch, (tuple, list)) or len(batch) < 1:
        raise ValueError(
            "Expected dataloader batch to contain images at position 0."
        )

    images = to_tensor(batch[0], "images").to(device=device, non_blocking=True)
    if images.dim() == 3:
        images = images.unsqueeze(0)
    if images.dim() != 4:
        raise ValueError(
            f"Expected images shape [B,C,H,W], got {tuple(images.shape)}"
        )

    concept_scores = validate_concept_scores(
        model.get_concept_scores(images[:1]),
        images[:1],
    )
    return int(concept_scores.shape[1])


def run_unsupervised_benchmark(
    cfg: DictConfig,
    benchmark: str,
    model: torch.nn.Module,
    dataset_name: str,
    run_subdir: str,
) -> None:
    """Run one of the released unsupervised benchmarks."""
    if benchmark == "dictionary_incoherence_unsupervised":
        print("Running unsupervised dictionary incoherence benchmark...")
        instantiate(
            cfg.benchmark,
            model=model,
            model_name=cfg.model.name,
            dataset_name=dataset_name,
            run_subdir=run_subdir,
        )
        return

    dataloader = build_dataloader(cfg.dataset)
    print(f"Evaluation samples: {len(dataloader.dataset)}")

    if benchmark == "semantic_coherence_unsupervised_label_free":
        print("Running label-free unsupervised semantic coherence benchmark...")
        instantiate(
            cfg.benchmark,
            model=model,
            dataloader=dataloader,
            model_name=cfg.model.name,
            dataset_name=dataset_name,
            run_subdir=run_subdir,
            concept_selection_mode=cfg.model.concept_selection_mode,
            num_concepts=infer_num_model_concepts(
                model=model,
                dataloader=dataloader,
                device=cfg.device,
            ),
        )
        return

    if benchmark == "output_completeness_unsupervised":
        print("Running unsupervised output completeness benchmark...")
        ranking_dataloader = build_dataloader(
            cfg.dataset,
            split=cfg.benchmark.ranking_phase,
        )
        instantiate(
            cfg.benchmark,
            model=model,
            model_name=cfg.model.name,
            ranking_dataloader=ranking_dataloader,
            evaluation_dataloader=dataloader,
            dataset_name=dataset_name,
            run_subdir=run_subdir,
            num_classes=cfg.dataset.num_classes,
        )
        return

    if benchmark == "visual_polysemanticity_unsupervised":
        print("Running unsupervised visual polysemanticity benchmark...")
        instantiate(
            cfg.benchmark,
            model=model,
            dataloader=dataloader,
            model_name=cfg.model.name,
            dataset_name=dataset_name,
            concept_selection_mode=cfg.model.concept_selection_mode,
            run_subdir=run_subdir,
        )
        return

    raise ValueError(f"Unsupported unsupervised benchmark: {benchmark}")


def run_sub_benchmark(
    cfg: DictConfig,
    model: torch.nn.Module,
    dataset_name: str,
    run_subdir: str,
) -> None:
    """Run the supervised CUB SUB benchmark."""
    if dataset_name != "CUB":
        raise ValueError("SUB supports only the CUB dataset.")
    if not isinstance(model, ConceptPredictor):
        raise TypeError(
            "The supervised model adapter must implement ConceptPredictor."
        )

    print("Running supervised SUB benchmark...")
    instantiate(
        cfg.benchmark,
        model=model,
        device=cfg.device,
        model_name=cfg.model.name,
        dataset_name=dataset_name,
        run_subdir=run_subdir,
        seed=cfg.seed,
        cub_data_root=cfg.dataset.data_root,
        validation_labels_path=os.path.join(
            cfg.dataset.processed_data_root,
            "val.pkl",
        ),
        resize_dim=cfg.model.transform_params.resize,
        input_size=cfg.model.transform_params.input_size,
        mean=cfg.model.transform_params.normalize.mean,
        std=cfg.model.transform_params.normalize.std,
    )


def run_supervised_benchmark(
    cfg: DictConfig,
    benchmark: str,
    model: torch.nn.Module,
    dataset_name: str,
    run_subdir: str,
) -> None:
    """Run one of the released supervised benchmarks."""
    if benchmark == "sub":
        run_sub_benchmark(cfg, model, dataset_name, run_subdir)
        return

    dataloader = build_dataloader(cfg.dataset)
    print(f"Evaluation samples: {len(dataloader.dataset)}")

    if benchmark == "purity":
        print("Running supervised purity benchmark...")
        if not isinstance(model, ConceptPredictor):
            raise TypeError(
                "The supervised model adapter must implement ConceptPredictor."
            )
        instantiate(
            cfg.benchmark,
            model=model,
            dataloader=dataloader,
            device=cfg.device,
            model_name=cfg.model.name,
            dataset_name=dataset_name,
            run_subdir=run_subdir,
        )
        return

    if benchmark == "ctl":
        print("Running supervised concept-to-label leakage benchmark...")
        if not isinstance(model, ConceptPredictor):
            raise TypeError(
                "The supervised model adapter must implement ConceptPredictor."
            )
        instantiate(
            cfg.benchmark,
            model=model,
            dataloader=dataloader,
            device=cfg.device,
            model_name=cfg.model.name,
            dataset_name=dataset_name,
            run_subdir=run_subdir,
        )
        return

    if benchmark == "output_completeness":
        print("Running supervised output completeness benchmark...")
        if not isinstance(model, BottleneckIntervenor):
            raise TypeError(
                "The supervised model adapter must implement BottleneckIntervenor."
            )
        ranking_dataloader = build_dataloader(
            cfg.dataset,
            split=cfg.benchmark.ranking_phase,
        )
        instantiate(
            cfg.benchmark,
            model=model,
            ranking_dataloader=ranking_dataloader,
            evaluation_dataloader=dataloader,
            device=cfg.device,
            model_name=cfg.model.name,
            dataset_name=dataset_name,
            run_subdir=run_subdir,
            seed=cfg.seed,
            num_classes=cfg.dataset.num_classes,
        )
        return

    if benchmark == "epg":
        print("Running supervised Energy Pointing Game benchmark...")
        if not isinstance(model, ConceptAttributor):
            raise TypeError(
                "The supervised model adapter must implement ConceptAttributor."
            )
        instantiate(
            cfg.benchmark,
            model=model,
            dataloader=dataloader,
            device=cfg.device,
            model_name=cfg.model.name,
            dataset_name=dataset_name,
            run_subdir=run_subdir,
        )
        return

    if benchmark == "semantic_coherence":
        print("Running supervised semantic coherence benchmark...")
        if not isinstance(model, ConceptAttributor):
            raise TypeError(
                "The supervised model adapter must implement ConceptAttributor."
            )
        instantiate(
            cfg.benchmark,
            model=model,
            dataloader=dataloader,
            device=cfg.device,
            model_name=cfg.model.name,
            dataset_name=dataset_name,
            run_subdir=run_subdir,
        )
        return

    raise ValueError(f"Unsupported supervised benchmark: {benchmark}")


@hydra.main(config_path="../configs", config_name="config.yaml", version_base=None)
def main(cfg: DictConfig) -> None:
    """Load the selected model and run one configured benchmark."""
    benchmark = str(HydraConfig.get().runtime.choices.benchmark).lower()
    supported_benchmarks = SUPERVISED_BENCHMARKS | UNSUPERVISED_BENCHMARKS
    if benchmark not in supported_benchmarks:
        raise ValueError(f"Unsupported benchmark: {benchmark}")

    dataset_name = canonical_dataset_name(
        HydraConfig.get().runtime.choices.dataset
    )
    run_subdir = get_run_subdir(cfg)

    print(f"Model: {cfg.model.name}")
    print(f"Dataset: {dataset_name}")
    print(f"Benchmark: {benchmark}")
    print(f"Run subdirectory: {run_subdir}")
    print("Benchmark configuration:")
    print(cfg.benchmark)

    if cfg.debug:
        print("Debug mode enabled. Model and dataset loading were skipped.")
        return

    model = load_model(cfg.model, cfg.device)

    if benchmark in UNSUPERVISED_BENCHMARKS:
        run_unsupervised_benchmark(
            cfg,
            benchmark,
            model,
            dataset_name,
            run_subdir,
        )
    else:
        run_supervised_benchmark(
            cfg,
            benchmark,
            model,
            dataset_name,
            run_subdir,
        )


if __name__ == "__main__":
    main()

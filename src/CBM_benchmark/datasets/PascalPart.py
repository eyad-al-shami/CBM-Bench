from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class PartCategory:
    """Pascal-Part concept metadata (index-aligned with concept vectors)."""

    id: int
    name: str


@dataclass(frozen=True)
class PascalPartSample:
    """One benchmark-ready sample.

    Fields:
    - image: normalized float tensor [3, 224, 224]
    - class_label: integer class index
    - attr_labels: binary concept vector [num_concepts] as long tensor
    - part_masks: binary masks [K, 224, 224] aligned to active concept indices
    - image_id: integer sample code (split-local index)
    """

    image: torch.Tensor
    class_label: int
    attr_labels: torch.Tensor
    part_masks: torch.Tensor
    image_id: int


REQUIRED_METADATA_KEYS = (
    "num_classes",
    "num_parts",
    "class_names",
    "part_names",
    "sample_files",
)


def _load_metadata(split_dir: Path) -> dict[str, Any]:
    metadata_path = split_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing metadata file: {metadata_path}")

    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    for key in REQUIRED_METADATA_KEYS:
        if key not in metadata:
            raise ValueError(f"Metadata '{metadata_path}' missing required key '{key}'.")

    if not isinstance(metadata["sample_files"], list) or len(metadata["sample_files"]) == 0:
        raise ValueError(f"Metadata '{metadata_path}' must contain a non-empty 'sample_files' list.")

    return metadata


def _validate_train_val_compatibility(train_meta: dict[str, Any], val_meta: dict[str, Any]) -> None:
    train_num_classes = int(train_meta["num_classes"])
    val_num_classes = int(val_meta["num_classes"])
    train_num_parts = int(train_meta["num_parts"])
    val_num_parts = int(val_meta["num_parts"])

    if train_num_classes != val_num_classes:
        raise ValueError(
            "Pascal-Part train/val class mismatch: "
            f"train={train_num_classes}, val={val_num_classes}."
        )
    if train_num_parts != val_num_parts:
        raise ValueError(
            "Pascal-Part train/val concept mismatch: "
            f"train={train_num_parts}, val={val_num_parts}."
        )

    if list(train_meta["class_names"]) != list(val_meta["class_names"]):
        raise ValueError("Pascal-Part train/val class_names differ.")
    if list(train_meta["part_names"]) != list(val_meta["part_names"]):
        raise ValueError("Pascal-Part train/val part_names differ.")


def _resolve_source_split(requested_split: str, test_split_source: str) -> str:
    requested = str(requested_split).strip().lower()
    if requested in {"train", "val"}:
        return requested
    if requested == "test":
        source = str(test_split_source).strip().lower()
        if source not in {"train", "val"}:
            raise ValueError(
                f"Invalid test_split_source='{test_split_source}'. Expected 'train' or 'val'."
            )
        return source
    raise ValueError(f"Unsupported split='{requested_split}'. Expected one of: train, val, test.")


class PascalPartSingleObjectDataset(Dataset):
    """Dataset adapter for Pascal-Part single-object `.pt` samples.

    Data source:
    - `<dataset_root>/train/metadata.json` + `<dataset_root>/train/*.pt`
    - `<dataset_root>/val/metadata.json` + `<dataset_root>/val/*.pt`

    Semantics:
    - Class/concept spaces come exactly from metadata (no remapping).
    - `split='test'` maps to `test_split_source` files (default: `val`) while
      keeping `phase='test'` for benchmark bookkeeping.
    - Part masks are reordered by sorted `part_indices` and validated against
      active concept indices from `concept_vector`.
    """

    def __init__(
        self,
        dataset_root: str,
        split: str,
        normalize_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        normalize_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        n_attributes: int | None = None,
        num_classes: int | None = None,
        test_split_source: str = "val",
    ) -> None:
        self.dataset_root = Path(dataset_root)
        if not self.dataset_root.is_dir():
            raise FileNotFoundError(f"Pascal-Part dataset root not found: {self.dataset_root}")

        self.dataset_name = "PascalPart"
        self.phase = str(split)
        self.requested_split = str(split)
        self.source_split = _resolve_source_split(self.requested_split, test_split_source)

        train_meta = _load_metadata(self.dataset_root / "train")
        val_meta = _load_metadata(self.dataset_root / "val")
        _validate_train_val_compatibility(train_meta, val_meta)

        canonical_meta = train_meta
        self.class_names = [str(name) for name in canonical_meta["class_names"]]
        self.part_names = [str(name) for name in canonical_meta["part_names"]]
        self.num_classes = int(canonical_meta["num_classes"])
        self.n_attributes = int(canonical_meta["num_parts"])
        self.num_concepts = self.n_attributes
        self.part_categories = [
            PartCategory(id=index, name=name) for index, name in enumerate(self.part_names)
        ]

        if num_classes is not None and int(num_classes) != self.num_classes:
            raise ValueError(
                f"Configured num_classes={num_classes} but metadata num_classes={self.num_classes}."
            )
        if n_attributes is not None and int(n_attributes) != self.n_attributes:
            raise ValueError(
                f"Configured n_attributes={n_attributes} but metadata num_parts={self.n_attributes}."
            )

        source_meta = train_meta if self.source_split == "train" else val_meta
        self.split_dir = self.dataset_root / self.source_split
        self.sample_files = [str(file_name) for file_name in source_meta["sample_files"]]
        if len(self.sample_files) == 0:
            raise ValueError(f"No sample files found for split='{self.source_split}'.")

        self.normalize_mean = torch.tensor(normalize_mean, dtype=torch.float32).view(3, 1, 1)
        self.normalize_std = torch.tensor(normalize_std, dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.sample_files)

    def _prepare_image(self, image_tensor: torch.Tensor, sample_path: Path) -> torch.Tensor:
        image = torch.as_tensor(image_tensor)
        if image.dim() != 3:
            raise ValueError(
                f"Expected image tensor with shape [C,H,W] or [H,W,C] at '{sample_path}', "
                f"got {tuple(image.shape)}."
            )
        if image.shape[0] != 3 and image.shape[-1] == 3:
            image = image.permute(2, 0, 1).contiguous()
        if image.shape[0] != 3:
            raise ValueError(f"Expected 3 channels at '{sample_path}', got shape {tuple(image.shape)}.")

        image = image.float()
        if image.max().item() > 1.0:
            image = image / 255.0
        image = (image - self.normalize_mean) / self.normalize_std
        return image

    def _prepare_concepts_and_masks(
        self,
        sample: dict[str, Any],
        sample_path: Path,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        concept_vector = torch.as_tensor(sample["concept_vector"], dtype=torch.long).flatten()
        if concept_vector.numel() != self.n_attributes:
            raise ValueError(
                f"Concept vector length mismatch at '{sample_path}': expected {self.n_attributes}, "
                f"found {int(concept_vector.numel())}."
            )
        attr_labels = (concept_vector > 0).long()

        part_indices = torch.as_tensor(sample.get("part_indices", []), dtype=torch.long).flatten()
        part_masks = torch.as_tensor(sample.get("part_masks", []))
        if part_masks.numel() == 0:
            part_masks = torch.zeros((0, 224, 224), dtype=torch.float32)
        if part_masks.dim() == 2:
            part_masks = part_masks.unsqueeze(0)
        if part_masks.dim() != 3:
            raise ValueError(
                f"Expected part_masks shape [K,H,W] at '{sample_path}', got {tuple(part_masks.shape)}."
            )
        if part_indices.numel() != int(part_masks.shape[0]):
            raise ValueError(
                f"part_indices/part_masks length mismatch at '{sample_path}': "
                f"indices={int(part_indices.numel())}, masks={int(part_masks.shape[0])}."
            )

        if part_indices.numel() > 0:
            order = torch.argsort(part_indices)
            part_indices = part_indices[order]
            part_masks = part_masks[order]

        active_indices = torch.where(attr_labels > 0)[0]
        if part_indices.numel() != active_indices.numel() or not torch.equal(part_indices, active_indices):
            raise ValueError(
                f"Active concept indices and part_indices diverge at '{sample_path}'. "
                f"active={active_indices.tolist()}, part_indices={part_indices.tolist()}."
            )

        part_masks = (part_masks > 0).float()
        return attr_labels, part_masks

    def __getitem__(self, index: int) -> PascalPartSample:
        sample_path = self.split_dir / self.sample_files[index]
        sample = torch.load(sample_path, map_location="cpu")

        image = self._prepare_image(sample["image"], sample_path=sample_path)
        class_label = int(sample["label"])
        if class_label < 0 or class_label >= self.num_classes:
            raise ValueError(
                f"Label out of range at '{sample_path}': label={class_label}, "
                f"num_classes={self.num_classes}."
            )

        attr_labels, part_masks = self._prepare_concepts_and_masks(sample=sample, sample_path=sample_path)

        return PascalPartSample(
            image=image,
            class_label=class_label,
            attr_labels=attr_labels,
            part_masks=part_masks,
            image_id=int(index),
        )


@dataclass
class PascalPartDatasetBuilder:
    """Hydra builder for Pascal-Part single-object dataset.

    Example config:
    - `_target_: src.CBM_benchmark.datasets.PascalPart.PascalPartDatasetBuilder`
    - `dataset_root: /.../single_object_cbm_dataset`
    - `split: test`
    - `num_concepts: 89`
    - `num_classes: 20`
    """

    dataset_root: str
    split: str
    num_concepts: int
    batch_size: int = 1
    num_workers: int = 8
    pin_memory: bool = True
    num_classes: int | None = None
    normalize_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalize_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    test_split_source: str = "val"

    def collate_fn(self, batch: list[PascalPartSample]):
        images = torch.stack([sample.image for sample in batch], dim=0)
        class_labels = torch.tensor([sample.class_label for sample in batch], dtype=torch.long)
        attr_labels = torch.stack([sample.attr_labels for sample in batch], dim=0)
        part_masks = [sample.part_masks for sample in batch]
        image_ids = [sample.image_id for sample in batch]
        return images, class_labels, attr_labels, part_masks, image_ids

    def build(self) -> DataLoader:
        dataset = PascalPartSingleObjectDataset(
            dataset_root=self.dataset_root,
            split=self.split,
            normalize_mean=self.normalize_mean,
            normalize_std=self.normalize_std,
            n_attributes=self.num_concepts,
            num_classes=self.num_classes,
            test_split_source=self.test_split_source,
        )

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=self.collate_fn,
        )

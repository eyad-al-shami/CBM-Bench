from __future__ import annotations

import json
import os
from collections import defaultdict, namedtuple
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

PartImageNetSample = namedtuple(
    "PartImageNetSample",
    ["image", "class_label", "attr_labels", "part_masks", "image_id"],
)

MASK_TRANSFORMS = (
    transforms.Resize,
    transforms.CenterCrop,
    transforms.RandomCrop,
    transforms.RandomResizedCrop,
    transforms.ToTensor,
)


@dataclass(frozen=True)
class PartCategory:
    id: int
    name: str


def _safe_int(value: Any, default: int = -1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _read_coco_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"COCO annotation file must be a dict: {path}")
    for key in ("images", "annotations", "categories"):
        if key not in data:
            raise ValueError(f"COCO annotation file missing '{key}': {path}")
    return data


def _resolve_annotation_path(dataset_root: str, annotation_file: str) -> Path:
    ann_path = Path(annotation_file)
    if ann_path.is_absolute():
        return ann_path
    return Path(dataset_root) / "annotations" / ann_path


def _build_index_by_image_id(annotations: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in annotations:
        image_id = _safe_int(annotation.get("image_id"), default=-1)
        if image_id >= 0:
            by_image[image_id].append(annotation)
    return dict(by_image)


def _to_binary_mask(mask_tensor: torch.Tensor) -> torch.Tensor:
    if mask_tensor.dim() == 3 and mask_tensor.shape[0] == 1:
        mask_tensor = mask_tensor[0]
    return (mask_tensor > 0.5).float()


class PartImageNetDataset(Dataset):
    """PartImageNet loader with strict training-equivalent semantics.

    - Class labels come from whole-object annotations (whole_*.json).
    - Concept labels come from part annotations (part_*.json).
    - No label fallback from file names or heuristics.
    """

    def __init__(
        self,
        dataset_root: str,
        split: str,
        part_annotation_file: str,
        whole_annotation_file: str,
        transform: Any = None,
        n_attributes: int | None = None,
        class_mapping: dict[int, int] | None = None,
        part_category_mapping: dict[int, int] | None = None,
    ):
        self.dataset_root = os.fspath(dataset_root)
        self.split = str(split)
        self.phase = self.split
        self.dataset_name = "PartImageNet"
        self.transform = transform or transforms.Compose([transforms.ToTensor()])

        part_path = _resolve_annotation_path(self.dataset_root, part_annotation_file)
        whole_path = _resolve_annotation_path(self.dataset_root, whole_annotation_file)
        if not part_path.is_file():
            raise FileNotFoundError(f"Part annotation file not found: {part_path}")
        if not whole_path.is_file():
            raise FileNotFoundError(f"Whole annotation file not found: {whole_path}")

        part_data = _read_coco_json(part_path)
        whole_data = _read_coco_json(whole_path)

        part_images = {
            _safe_int(image.get("id")): image
            for image in part_data["images"]
            if _safe_int(image.get("id"), default=-1) >= 0
        }
        whole_images = {
            _safe_int(image.get("id")): image
            for image in whole_data["images"]
            if _safe_int(image.get("id"), default=-1) >= 0
        }

        part_categories_by_id = {
            _safe_int(category.get("id")): category
            for category in part_data["categories"]
            if _safe_int(category.get("id"), default=-1) >= 0
        }
        whole_categories_by_id = {
            _safe_int(category.get("id")): category
            for category in whole_data["categories"]
            if _safe_int(category.get("id"), default=-1) >= 0
        }

        part_category_ids = sorted(part_categories_by_id.keys())
        if part_category_mapping is None:
            if n_attributes is None:
                selected_part_ids = part_category_ids
            else:
                if n_attributes <= 0:
                    raise ValueError(f"n_attributes must be > 0, got {n_attributes}")
                if n_attributes > len(part_category_ids):
                    raise ValueError(
                        f"n_attributes={n_attributes} is larger than available part categories={len(part_category_ids)}"
                    )
                selected_part_ids = part_category_ids[:n_attributes]
            self.part_id_to_index = {
                category_id: index for index, category_id in enumerate(selected_part_ids)
            }
        else:
            self.part_id_to_index = {int(category_id): int(index) for category_id, index in part_category_mapping.items()}
            if n_attributes is not None and int(n_attributes) != len(self.part_id_to_index):
                raise ValueError(
                    f"n_attributes={n_attributes} does not match provided part mapping size={len(self.part_id_to_index)}"
                )

        self.n_attributes = len(self.part_id_to_index)
        self.part_categories = [
            PartCategory(
                id=category_id,
                name=str(part_categories_by_id.get(category_id, {}).get("name", f"part_{category_id}")),
            )
            for category_id, _ in sorted(self.part_id_to_index.items(), key=lambda item: item[1])
        ]

        whole_category_ids = sorted(whole_categories_by_id.keys())
        if class_mapping is None:
            self.class_mapping = {
                category_id: index for index, category_id in enumerate(whole_category_ids)
            }
        else:
            self.class_mapping = {int(category_id): int(index) for category_id, index in class_mapping.items()}

        self.num_classes = len(self.class_mapping)
        self.class_names = [
            str(whole_categories_by_id.get(category_id, {}).get("name", f"class_{category_id}"))
            for category_id, _ in sorted(self.class_mapping.items(), key=lambda item: item[1])
        ]

        self.annotations_by_image = _build_index_by_image_id(part_data["annotations"])
        self.whole_annotations_by_image = _build_index_by_image_id(whole_data["annotations"])

        self.samples: list[dict[str, Any]] = []
        common_image_ids = sorted(set(part_images.keys()) & set(whole_images.keys()))
        for image_id in common_image_ids:
            whole_annotations = self.whole_annotations_by_image.get(image_id, [])
            if len(whole_annotations) == 0:
                continue

            class_category_id = _safe_int(whole_annotations[0].get("category_id"), default=-1)
            if class_category_id not in self.class_mapping:
                raise ValueError(
                    f"Whole class category_id={class_category_id} not found in class_mapping for split='{self.split}'."
                )

            image_meta = whole_images.get(image_id, part_images.get(image_id))
            file_name = str(image_meta.get("file_name", ""))
            image_path = self._resolve_image_path(file_name)

            self.samples.append(
                {
                    "image_id": image_id,
                    "file_name": file_name,
                    "image_path": image_path,
                    "class_label": self.class_mapping[class_category_id],
                }
            )

        if len(self.samples) == 0:
            raise ValueError(
                f"No valid PartImageNet samples built for split='{self.split}'. "
                f"part={part_path} whole={whole_path}"
            )

        mask_ops = []
        if hasattr(self.transform, "transforms"):
            mask_ops = [
                operation
                for operation in self.transform.transforms
                if isinstance(operation, MASK_TRANSFORMS)
            ]
        if not any(isinstance(operation, transforms.ToTensor) for operation in mask_ops):
            mask_ops.append(transforms.ToTensor())
        self.mask_transform = transforms.Compose(mask_ops)

    def _resolve_image_path(self, file_name: str) -> Path:
        file_path = Path(file_name)
        if file_path.is_absolute() and file_path.exists():
            return file_path

        candidates = [
            Path(self.dataset_root) / "images" / self.split / file_path,
            Path(self.dataset_root) / "images" / file_path,
            Path(self.dataset_root) / self.split / file_path,
            Path(self.dataset_root) / file_path,
        ]

        for candidate in candidates:
            if candidate.exists():
                return candidate

        tried = "\n".join(str(candidate) for candidate in candidates)
        raise FileNotFoundError(
            f"Could not resolve image path for '{file_name}' in split='{self.split}'. Tried:\n{tried}"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _decode_bbox(self, bbox: list[float] | tuple[float, ...] | None, height: int, width: int) -> np.ndarray:
        mask = np.zeros((height, width), dtype=np.uint8)
        if bbox is None or len(bbox) < 4:
            return mask

        x, y, w, h = bbox[:4]
        x1 = max(0, int(round(x)))
        y1 = max(0, int(round(y)))
        x2 = min(width, int(round(x + w)))
        y2 = min(height, int(round(y + h)))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 1
        return mask

    def _decode_rle(self, segmentation: dict[str, Any], height: int, width: int) -> np.ndarray:
        try:
            from pycocotools import mask as mask_utils
        except ImportError as error:
            raise ImportError(
                "RLE segmentation found but pycocotools is not installed. "
                "Install pycocotools or provide polygon segmentations."
            ) from error

        if isinstance(segmentation.get("counts"), list):
            encoded = mask_utils.frPyObjects(segmentation, height, width)
        else:
            encoded = segmentation

        decoded = mask_utils.decode(encoded)
        if decoded.ndim == 3:
            decoded = decoded.max(axis=2)
        return (decoded > 0).astype(np.uint8)

    def _decode_polygon(self, segmentation: list[list[float]], height: int, width: int) -> np.ndarray:
        mask = Image.new("L", (width, height), 0)
        drawer = ImageDraw.Draw(mask)
        for polygon in segmentation:
            if polygon is None or len(polygon) < 6:
                continue
            points = [(polygon[idx], polygon[idx + 1]) for idx in range(0, len(polygon) - 1, 2)]
            drawer.polygon(points, fill=1, outline=1)
        return np.array(mask, dtype=np.uint8)

    def _decode_segmentation(self, annotation: dict[str, Any], height: int, width: int) -> np.ndarray:
        segmentation = annotation.get("segmentation")
        if isinstance(segmentation, list):
            return self._decode_polygon(segmentation, height, width)
        if isinstance(segmentation, dict):
            return self._decode_rle(segmentation, height, width)
        return self._decode_bbox(annotation.get("bbox"), height, width)

    def _build_part_targets(self, image_id: int, height: int, width: int) -> tuple[torch.Tensor, list[np.ndarray]]:
        attr_labels = torch.zeros(self.n_attributes, dtype=torch.long)
        part_masks_by_index: dict[int, np.ndarray] = {}

        for annotation in self.annotations_by_image.get(image_id, []):
            part_id = _safe_int(annotation.get("category_id"), default=-1)
            part_index = self.part_id_to_index.get(part_id)
            if part_index is None:
                continue

            mask = self._decode_segmentation(annotation, height, width)
            if mask.max() == 0:
                continue

            attr_labels[part_index] = 1
            if part_index not in part_masks_by_index:
                part_masks_by_index[part_index] = mask
            else:
                np.maximum(part_masks_by_index[part_index], mask, out=part_masks_by_index[part_index])

        ordered_masks = [part_masks_by_index[index] for index in sorted(part_masks_by_index.keys())]
        return attr_labels, ordered_masks

    def _transform_part_masks(self, masks: list[np.ndarray], output_height: int, output_width: int) -> torch.Tensor:
        transformed_masks = []
        for mask in masks:
            pil_mask = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
            transformed = self.mask_transform(pil_mask)
            transformed_masks.append(_to_binary_mask(transformed))

        if transformed_masks:
            return torch.stack(transformed_masks, dim=0)
        return torch.zeros((0, output_height, output_width), dtype=torch.float32)

    def __getitem__(self, idx: int) -> PartImageNetSample:
        sample = self.samples[idx]
        image_path = sample["image_path"]
        image_id = int(sample["image_id"])

        with Image.open(image_path) as image_handle:
            image = image_handle.convert("RGB")

        original_width, original_height = image.size
        attr_labels, masks = self._build_part_targets(
            image_id=image_id,
            height=original_height,
            width=original_width,
        )

        image = self.transform(image)
        if isinstance(image, torch.Tensor):
            output_height = int(image.shape[-2])
            output_width = int(image.shape[-1])
        else:
            output_width, output_height = image.size

        part_masks = self._transform_part_masks(
            masks,
            output_height=output_height,
            output_width=output_width,
        )

        return PartImageNetSample(
            image=image,
            class_label=int(sample["class_label"]),
            attr_labels=attr_labels,
            part_masks=part_masks,
            image_id=image_id,
        )


@dataclass
class PartImageNetDatasetBuilder:
    """Build a PartImageNet dataloader with one configured concept count."""

    dataset_root: str
    part_annotation_files: dict[str, str]
    whole_annotation_files: dict[str, str]
    split: str
    transform_builder: Any
    num_concepts: int
    batch_size: int = 1
    num_workers: int = 8
    pin_memory: bool = True
    num_classes: int | None = None

    def _resolve_split_file(self, files_by_split: dict[str, str], split: str, file_kind: str) -> str:
        if split not in files_by_split:
            raise KeyError(
                f"Split '{split}' missing in {file_kind}. Available keys: {list(files_by_split.keys())}"
            )
        return files_by_split[split]

    def _build_class_mapping_from_train(self) -> dict[int, int]:
        train_file = self._resolve_split_file(self.whole_annotation_files, "train", "whole_annotation_files")
        train_path = _resolve_annotation_path(self.dataset_root, train_file)
        train_data = _read_coco_json(train_path)

        category_ids = sorted(
            _safe_int(category.get("id"), default=-1)
            for category in train_data["categories"]
        )
        category_ids = [category_id for category_id in category_ids if category_id >= 0]
        mapping = {category_id: index for index, category_id in enumerate(category_ids)}

        if self.num_classes is not None and int(self.num_classes) != len(mapping):
            raise ValueError(
                f"Configured num_classes={self.num_classes} but train whole categories={len(mapping)}"
            )

        return mapping

    def _build_part_mapping_from_train(self) -> dict[int, int]:
        train_file = self._resolve_split_file(self.part_annotation_files, "train", "part_annotation_files")
        train_path = _resolve_annotation_path(self.dataset_root, train_file)
        train_data = _read_coco_json(train_path)

        category_ids = sorted(
            _safe_int(category.get("id"), default=-1)
            for category in train_data["categories"]
        )
        category_ids = [category_id for category_id in category_ids if category_id >= 0]

        if self.num_concepts <= 0:
            raise ValueError(f"num_concepts must be > 0, got {self.num_concepts}")
        if self.num_concepts > len(category_ids):
            raise ValueError(
                f"Configured num_concepts={self.num_concepts} but train part categories={len(category_ids)}"
            )
        category_ids = category_ids[: self.num_concepts]

        return {category_id: index for index, category_id in enumerate(category_ids)}

    def collate_fn(self, batch):
        images = torch.stack([sample.image for sample in batch], dim=0)
        class_labels = torch.tensor([sample.class_label for sample in batch], dtype=torch.long)
        attr_labels = torch.stack([sample.attr_labels for sample in batch], dim=0)
        part_masks = [sample.part_masks for sample in batch]
        image_ids = [sample.image_id for sample in batch]
        return images, class_labels, attr_labels, part_masks, image_ids

    def build(self):
        split = str(self.split)
        part_file = self._resolve_split_file(self.part_annotation_files, split, "part_annotation_files")
        whole_file = self._resolve_split_file(self.whole_annotation_files, split, "whole_annotation_files")

        class_mapping = self._build_class_mapping_from_train()
        part_mapping = self._build_part_mapping_from_train()

        dataset = PartImageNetDataset(
            dataset_root=self.dataset_root,
            split=split,
            part_annotation_file=part_file,
            whole_annotation_file=whole_file,
            transform=self.transform_builder,
            n_attributes=self.num_concepts,
            class_mapping=class_mapping,
            part_category_mapping=part_mapping,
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

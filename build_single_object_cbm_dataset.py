import json
from pathlib import Path

import numpy as np
import scipy.io
import torch
from PIL import Image
from tqdm import tqdm


VOC_ROOT = Path("VOCdevkit/VOC2010")
PART_ANNOTATIONS_ROOT = Path("trainval/Annotations_Part")
OUTPUT_ROOT = Path("single_object_cbm_dataset")
SPLITS = ("train", "val")
RESIZE_SHORT_SIDE = 256
CROP_SIZE = 224
EXPECTED_SPLIT_COUNTS = {"train": 2358, "val": 2379}
EXPECTED_NUM_CLASSES = 20
EXPECTED_NUM_PARTS = 89


def normalize_part_name(part_name: str) -> str:
    """Remove the numeric suffix used for repeated instances of one part."""
    base_name, separator, suffix = part_name.rpartition("_")
    if separator and suffix.isdigit():
        return base_name
    return part_name


def read_split_ids(split: str) -> list[str]:
    """Read image identifiers from one VOC 2010 split file."""
    split_file = VOC_ROOT / "ImageSets" / "Main" / f"{split}.txt"
    with split_file.open("r", encoding="utf-8") as f:
        return [line.strip().split()[0] for line in f if line.strip()]


def resize_and_center_crop_size(
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Return the resized dimensions and 224-pixel center-crop origin."""
    if width < height:
        new_width = RESIZE_SHORT_SIDE
        new_height = int(round(height * RESIZE_SHORT_SIDE / width))
    else:
        new_height = RESIZE_SHORT_SIDE
        new_width = int(round(width * RESIZE_SHORT_SIDE / height))
    left = (new_width - CROP_SIZE) // 2
    top = (new_height - CROP_SIZE) // 2
    return new_width, new_height, left, top


def transform_image(
    image: Image.Image,
    new_width: int,
    new_height: int,
    left: int,
    top: int,
) -> torch.Tensor:
    """Resize and center-crop one RGB image into a uint8 tensor."""
    image = image.resize((new_width, new_height), resample=Image.BILINEAR)
    image = image.crop((left, top, left + CROP_SIZE, top + CROP_SIZE))
    image_np = np.array(image, dtype=np.uint8, copy=True)
    return torch.from_numpy(image_np).permute(2, 0, 1).contiguous()


def transform_mask(
    mask: np.ndarray,
    new_width: int,
    new_height: int,
    left: int,
    top: int,
) -> torch.Tensor:
    """Resize and center-crop one binary part mask."""
    mask_image = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    mask_image = mask_image.resize((new_width, new_height), resample=Image.NEAREST)
    mask_image = mask_image.crop((left, top, left + CROP_SIZE, top + CROP_SIZE))
    mask_np = (np.array(mask_image, dtype=np.uint8, copy=True) > 0).astype(np.uint8)
    return torch.from_numpy(mask_np).contiguous()


def collect_dataset_metadata() -> tuple[list[str], list[str], dict[str, int]]:
    """Validate source files and collect the dataset vocabulary and split sizes."""
    class_names = set()
    part_names = set()
    split_counts = {}

    for split in SPLITS:
        split_count = 0
        for image_id in tqdm(read_split_ids(split), desc=f"Collecting names ({split})"):
            annotation_path = PART_ANNOTATIONS_ROOT / f"{image_id}.mat"
            image_path = VOC_ROOT / "JPEGImages" / f"{image_id}.jpg"
            if not annotation_path.is_file():
                raise FileNotFoundError(
                    f"Missing PASCAL-Part annotation: {annotation_path}"
                )
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing VOC 2010 image: {image_path}")

            annotation = scipy.io.loadmat(annotation_path)["anno"][0, 0]
            objects = annotation["objects"]
            if objects.shape[1] != 1:
                continue

            split_count += 1
            obj = objects[0, 0]
            class_names.add(str(obj["class"][0]))

            parts = obj["parts"]
            for part_index in range(parts.shape[1]):
                part_name = str(parts[0, part_index]["part_name"][0])
                part_names.add(normalize_part_name(part_name))

        split_counts[split] = split_count

    return sorted(class_names), sorted(part_names), split_counts


def validate_dataset_metadata(
    class_names: list[str],
    part_names: list[str],
    split_counts: dict[str, int],
) -> None:
    """Require the exact single-object Pascal-Part dataset used in the paper."""
    if len(class_names) != EXPECTED_NUM_CLASSES:
        raise ValueError(
            f"Expected {EXPECTED_NUM_CLASSES} classes, found {len(class_names)}."
        )
    if len(part_names) != EXPECTED_NUM_PARTS:
        raise ValueError(
            f"Expected {EXPECTED_NUM_PARTS} parts, found {len(part_names)}."
        )

    for split, expected_count in EXPECTED_SPLIT_COUNTS.items():
        actual_count = split_counts[split]
        if actual_count != expected_count:
            raise ValueError(
                f"Expected {expected_count} {split} samples, found {actual_count}."
            )


def save_split(
    split: str,
    class_names: list[str],
    part_names: list[str],
) -> int:
    """Create one validated benchmark-ready split and return its sample count."""
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    part_to_idx = {name: idx for idx, name in enumerate(part_names)}

    split_dir = OUTPUT_ROOT / split
    split_dir.mkdir(parents=True, exist_ok=True)

    saved_files = []
    sample_count = 0

    for image_id in tqdm(read_split_ids(split), desc=f"Saving split ({split})"):
        annotation_path = PART_ANNOTATIONS_ROOT / f"{image_id}.mat"
        image_path = VOC_ROOT / "JPEGImages" / f"{image_id}.jpg"

        annotation = scipy.io.loadmat(annotation_path)["anno"][0, 0]
        objects = annotation["objects"]
        if objects.shape[1] != 1:
            continue

        obj = objects[0, 0]
        object_class_name = str(obj["class"][0])
        object_label = class_to_idx[object_class_name]

        concept_masks = {}
        parts = obj["parts"]
        for part_index in range(parts.shape[1]):
            part = parts[0, part_index]
            part_name = normalize_part_name(str(part["part_name"][0]))
            part_mask = np.asarray(part["mask"], dtype=np.uint8) > 0
            if part_name in concept_masks:
                concept_masks[part_name] = np.logical_or(concept_masks[part_name], part_mask)
            else:
                concept_masks[part_name] = part_mask

        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")
        width, height = image.size
        new_width, new_height, left, top = resize_and_center_crop_size(width, height)
        image_tensor = transform_image(image, new_width, new_height, left, top)

        part_indices = sorted(part_to_idx[name] for name in concept_masks.keys())
        concept_vector = torch.zeros(len(part_names), dtype=torch.uint8)
        for part_index in part_indices:
            concept_vector[part_index] = 1

        if part_indices:
            part_masks = torch.stack(
                [transform_mask(concept_masks[part_names[idx]], new_width, new_height, left, top) for idx in part_indices],
                dim=0,
            )
        else:
            part_masks = torch.zeros((0, CROP_SIZE, CROP_SIZE), dtype=torch.uint8)

        sample = {
            "image_id": image_id,
            "image": image_tensor,
            "label": object_label,
            "class_name": object_class_name,
            "concept_vector": concept_vector,
            "part_indices": torch.tensor(part_indices, dtype=torch.long),
            "part_masks": part_masks,
        }

        sample_filename = f"{sample_count:06d}.pt"
        torch.save(sample, split_dir / sample_filename)
        saved_files.append(sample_filename)
        sample_count += 1

    metadata = {
        "split": split,
        "num_samples": sample_count,
        "num_classes": len(class_names),
        "num_parts": len(part_names),
        "class_names": class_names,
        "class_indices": list(range(len(class_names))),
        "part_names": part_names,
        "sample_files": saved_files,
    }

    with (split_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(
        f"[{split}] samples={sample_count}, classes={len(class_names)}, parts={len(part_names)}, "
        f"saved_to={split_dir}"
    )
    return sample_count


def main() -> None:
    """Build the exact single-object Pascal-Part dataset used by the benchmark."""
    class_names, part_names, split_counts = collect_dataset_metadata()
    validate_dataset_metadata(class_names, part_names, split_counts)

    print(
        f"Validated {len(class_names)} classes, {len(part_names)} merged part "
        f"concepts, and split counts {split_counts}."
    )
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        saved_count = save_split(split, class_names, part_names)
        if saved_count != EXPECTED_SPLIT_COUNTS[split]:
            raise RuntimeError(
                f"Expected to save {EXPECTED_SPLIT_COUNTS[split]} {split} "
                f"samples, saved {saved_count}."
            )


if __name__ == "__main__":
    main()

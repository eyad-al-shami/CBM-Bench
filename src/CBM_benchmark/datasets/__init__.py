from dataclasses import dataclass
import os

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from .CUB import CUBDataset
import torch

def build_transforms(params: dict, train: bool = False):
    # params from cfg.model.transform_params
    ops = []
    if train:
        # add train-time augs as needed (RandAugment, RandomResizedCrop, HFlip, etc.)
        ops.append(transforms.Resize(params.get("resize_shorter", params["input_size"])))
        ops.append(transforms.RandomCrop(params["center_crop"]) if "center_crop" in params else transforms.Resize(params["input_size"]))
        ops.append(transforms.RandomHorizontalFlip())
    else:
        if "resize" in params:
            ops.append(transforms.Resize((params["resize"], params["resize"])))
        if "center_crop" in params:
            ops.append(transforms.CenterCrop(params["center_crop"]))
        else:
            ops.append(transforms.Resize(params["input_size"]))

    ops.append(transforms.ToTensor())

    norm = params.get("normalize")
    if norm is not None:
        ops.append(transforms.Normalize(mean=norm["mean"], std=norm["std"]))

    return transforms.Compose(ops)


@dataclass
class CUBDatasetBuilder:
    """Build a CUB dataloader from image and processed-metadata directories."""

    data_root: str
    processed_data_root: str
    split: str
    transform_builder: any
    num_concepts: int
    batch_size: int = 1
    num_workers: int = 8
    pin_memory: bool = True
    num_classes: int = 200

    def collate_fn(self, batch):
        images = torch.stack([sample.image for sample in batch], dim=0)
        attr_labels = torch.stack([sample.attr_labels for sample in batch], dim=0)
        bird_masks = torch.stack([sample.bird_mask for sample in batch], dim=0)

        class_labels = torch.tensor([sample.class_label for sample in batch], dtype=torch.long)

        bboxes = [sample.bbox for sample in batch]
        attr_positions = [sample.attr_positions for sample in batch]
        image_ids = [sample.image_id for sample in batch]

        return (
            images,
            class_labels,
            attr_labels,
            bird_masks,
            bboxes,
            attr_positions,
            image_ids,
        )

    def build(self):

        transform = self.transform_builder
        print(f"Using transforms: {transform}") 

        pkl_paths = {
            "train": os.path.join(self.processed_data_root, "train.pkl"),
            "val": os.path.join(self.processed_data_root, "val.pkl"),
            "test": os.path.join(self.processed_data_root, "test.pkl"),
        }

        dataset = CUBDataset(data_root=self.data_root, 
                            pkl_file_paths=pkl_paths,
                            transform=transform, 
                            phase=self.split)

        loader = DataLoader(dataset, 
                            batch_size=self.batch_size, 
                            shuffle=False, 
                            drop_last=False, 
                            num_workers=self.num_workers, 
                            pin_memory=self.pin_memory, 
                            collate_fn=self.collate_fn)
        return loader

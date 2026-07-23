"""
General utils for training, evaluation and data loading
"""
import os
import pickle
import re
from collections import defaultdict, namedtuple
from pathlib import Path

import numpy as np
import torchvision.transforms as transforms
from PIL import Image
from torch import tensor
from torch.utils.data import Dataset

Sample = namedtuple(
    "Sample",
    [
        "image",
        "class_label",
        "attr_labels",
        "bbox",
        "attr_positions",
        "image_id",
        "bird_mask",
    ],
)
AttrPosition = namedtuple("AttrPosition", ["active", "attr_id", "part_id", "coordinates", "attr_name", "part_name"])
AttributePosition = AttrPosition

MASK_TRANSFORMS = (
    transforms.Resize,
    transforms.CenterCrop,
    transforms.RandomCrop,
    transforms.RandomResizedCrop,
    transforms.ToTensor  # Keep ToTensor to convert the mask to a tensor
)

PART_PATTERN = re.compile(r'has_(?:upper_|under_)?([a-z]+?)(?:_|::)')

def _parse_bbox_line(line):
    parts = line.split()
    if len(parts) < 5: return None
    img_id = int(parts[0])
    x, y, w, h = (int(float(v)) for v in parts[1:5])
    return img_id, (x, y, w, h)

def _parse_part_loc_line(line):
    parts = line.split()
    if len(parts) < 5: return None
    image_id = int(parts[0]); part_id = int(parts[1])
    x = float(parts[2]); y = float(parts[3]); visible = int(parts[4])
    return visible == 1, image_id, part_id, (x, y)

def _read_bboxes(path):
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            rec = _parse_bbox_line(line)
            if rec: out[rec[0]] = rec[1]
    return out

def _read_visible_parts(path):
    vis = defaultdict(dict)
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            visible, *rec = _parse_part_loc_line(line)
            image_id, part_id, xy = rec
            vis[image_id][part_id] = xy if visible else False
                
    return vis

def _read_attribute_vocab(attributes_txt, selected_ids, rename=lambda s: s.replace('bill','beak')):
    id_to_name = {}
    with open(attributes_txt) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            idx_str, name = line.split()[:2]
            idx = int(idx_str)
            if idx in selected_ids:
                clean = rename(name)
                id_to_name[idx] = clean
    ordered_names = [id_to_name[i] for i in selected_ids if i in id_to_name]
    return id_to_name, ordered_names

def _get_part_name(attribute_name):
    """
    Extracts the part name from the attribute name.
    """
    match = PART_PATTERN.match(attribute_name)
    if match:
        return match.group(1)  # Return the captured group
    return None  # Return None if no match is found

def _get_classes_names(cub_root):
    """
    cub_root = path to .../CUB_200_2011
    Returns a list[str] length 200, index = (class_id-1).
    """
    classes_txt = os.path.join(cub_root, "classes.txt")
    names = [None] * 200
    with open(classes_txt) as f:
        for line in f:
            line = line.strip()
            if not line: 
                continue
            idx_str, folder = line.split()[:2]  # e.g., "1", "001.Black_footed_Albatross"
            idx = int(idx_str) - 1
            name = folder.split(".", 1)[1]     # "Black_footed_Albatross"
            names[idx] = name
    if any(n is None for n in names):
        raise ValueError("classes.txt parse left gaps; check file.")
    return names

class CUBDataset(Dataset):

    def __init__(self, 
                data_root, 
                pkl_file_paths,  
                transform=None, 
                phase="train"):
        """
        Arguments:
        pkl_file_paths: dictionary of full path to all the pkl data
        transform: whether to apply any special transformation. Default = None, i.e. use standard ImageNet preprocessing
        """
        self.data_root = data_root
        self.data = []
        self.class_names = _get_classes_names(self.data_root)
        self.dataset_name = "CUB"

        self.phase = phase
        valid_phases = ["train", "val", "test"]
        assert self.phase in valid_phases, f"Phase must be one of {valid_phases}, but got {self.phase}"
        print(f"Creating CUBDataset for phase: {self.phase}")

        if self.phase not in pkl_file_paths:
            raise KeyError(f"Missing CUB metadata path for split '{self.phase}'.")
        self.pkl_file_path = Path(pkl_file_paths[self.phase])
        if not self.pkl_file_path.is_file():
            raise FileNotFoundError(
                f"CUB metadata file not found: {self.pkl_file_path}"
            )

        self.selected_attributes_indexes = np.array([1, 4, 6, 7, 10, 14, 15, 20, 21, 23, 25, 29, 30, 35, 36, 38, 40, 44, 45, 50, 51, 53, 54, 56, 57, 59, 63, 64, 69, 70, 72, 75, 80, 84, 90, 91, \
                                                    93, 99, 101, 106, 110, 111, 116, 117, 119, 125, 126, 131, 132, 134, 145, 149, 151, 152, 153, 157, 158, 163, 164, 168, 172, 178, 179, 181, \
                                                    183, 187, 188, 193, 194, 196, 198, 202, 203, 208, 209, 211, 212, 213, 218, 220, 221, 225, 235, 236, 238, 239, 240, 242, 243, 244, 249, 253, \
                                                    254, 259, 260, 262, 268, 274, 277, 283, 289, 292, 293, 294, 298, 299, 304, 305, 308, 309, 310, 311])
        self.selected_attributes_ids = (self.selected_attributes_indexes + 1)
        self.selected_attributes_parts_ids = {
                                                "back": [1], 
                                                "beak": [2], 
                                                "belly": [3], 
                                                "breast": [4], 
                                                "crown": [5], 
                                                "forehead": [6],
                                                "eye": [7, 11], 
                                                "leg": [8, 12], 
                                                "wing": [9, 13], 
                                                "nape": [10], 
                                                "tail": [14], 
                                                "throat": [15]
                                            }
        
        self.non_part_attrs = {
                                'upperparts': [16], 
                                'primary': [17], 
                                'head': [18], 
                                'underparts': [19], 
                                'shape': [20], 
                                'upper': [21], 
                                'under': [22], 
                                'size': [23]
                            }
        

        self.transform = transform

        mask_transforms_list = [
            t for t in transform.transforms
            if isinstance(t, MASK_TRANSFORMS)
        ]
        # Create the new Compose object for the mask
        self.mask_transform = transforms.Compose(mask_transforms_list)
        print(f"Using mask transforms: {self.mask_transform}")
        self._load_data_()

    def _load_data_(self):
        # 1. Load base list data (pkl)
        with self.pkl_file_path.open("rb") as file:
            self.data.extend(pickle.load(file))

        # 2. Ancillary file paths
        bbox_txt = os.path.join(self.data_root, 'bounding_boxes.txt')
        part_loc_txt = os.path.join(self.data_root, 'parts', 'part_locs.txt')
        attributes_txt = os.path.join(os.path.dirname(self.data_root), 'attributes.txt')

        # 3. Parse resources
        self.id_to_bbox = _read_bboxes(bbox_txt)
        self.visible_part_id_to_coor = _read_visible_parts(part_loc_txt) # image_id: part_id: xy or False
        self.id_to_attrs, self.attributes_names = _read_attribute_vocab(
            attributes_txt, set(self.selected_attributes_ids)
        )
        # 4. Augment each sample with attribute positions
        for d in self.data:
            attr_vec = np.array(d['attribute_label'], dtype=int)
            vis_parts_for_image = self.visible_part_id_to_coor.get(d['id'], {})

            attr_positions = []
            for attr_lable, attr_id in zip(attr_vec, self.selected_attributes_ids):
                attr_id = int(attr_id)
                attr_name = self.id_to_attrs[attr_id]
                attr_part_name = _get_part_name(attr_name)
                if attr_lable == 1:
                    if attr_part_name in self.selected_attributes_parts_ids:
                        part_ids = self.selected_attributes_parts_ids[attr_part_name]
                        coords = {pid: vis_parts_for_image[pid] for pid in part_ids if pid in vis_parts_for_image}
                        attr_positions.append(AttributePosition(True, attr_id=attr_id, part_id=part_ids, coordinates=coords, attr_name=attr_name, part_name=attr_part_name))
                    elif attr_part_name in self.non_part_attrs:
                        attr_positions.append(AttributePosition(True, attr_id=attr_id, part_id=self.non_part_attrs[attr_part_name], coordinates='binary_mask', attr_name=attr_name, part_name=attr_part_name))
                    else:
                        raise ValueError(f"Attribute part name '{attr_part_name}' not found in selected attributes parts ids or non_part_attrs.")
                else:
                    attr_positions.append(AttributePosition(False, attr_id=attr_id, part_id=None, coordinates=None, attr_name=attr_name,part_name=attr_part_name))
            d['attrs_positions'] = attr_positions

    def __len__(self):
        return len(self.data)

    def adjust_bbox(self, bbox, original_size, new_size):
        """
        Adjusts the bounding box to match the resized image dimensions.

        Arguments:
        bbox: tuple (x, y, width, height) representing the original bounding box.
        original_size: tuple (original_width, original_height) of the image.
        new_size: tuple (new_width, new_height) of the resized image.

        Returns:
        Adjusted bounding box as a tuple (new_x, new_y, new_width, new_height).
        """
        original_width, original_height = original_size
        new_width, new_height = new_size

        # Calculate scaling factors
        scale_x = new_width / original_width
        scale_y = new_height / original_height

        # Adjust bounding box coordinates and dimensions
        x, y, width, height = bbox
        new_x = int(x * scale_x)
        new_y = int(y * scale_y)
        new_width = int(width * scale_x)
        new_height = int(height * scale_y)

        return new_x, new_y, new_width, new_height

    def _scale_attr_positions(self, attrs_positions, orig_size, new_size):
        if orig_size == new_size:
            return attrs_positions
        ow, oh = orig_size
        nw, nh = new_size
        sx, sy = nw / ow, nh / oh
        for attr_position in attrs_positions:
            if not attr_position.active:
                continue
            single_value_with_false_coordinates = (
                len(attr_position.coordinates) == 1
                and next(iter(attr_position.coordinates.values())) is False
            )
            if (
                attr_position.coordinates == 'binary_mask'
                or single_value_with_false_coordinates
            ):
                continue
            for part_id, xy in attr_position.coordinates.items():
                if xy is False:
                    continue
                x, y = xy
                scaled_x = int(x * sx)
                scaled_y = int(y * sy)
                attr_position.coordinates[part_id] = (scaled_x, scaled_y)

    def _resolve_image_path(self, stored_path: str) -> Path:
        """Resolve a metadata image path under the configured CUB root."""
        metadata_path = Path(stored_path)
        class_directory = metadata_path.parent.name
        if not class_directory or class_directory == "." or not metadata_path.name:
            raise ValueError(f"Invalid CUB image path in metadata: {stored_path}")

        image_path = (
            Path(self.data_root)
            / "images"
            / class_directory
            / metadata_path.name
        )
        if not image_path.is_file():
            raise FileNotFoundError(f"CUB image not found: {image_path}")
        return image_path

    def __getitem__(self, idx):
        d = self.data[idx]
        img_id = d['id']
        img_path = self._resolve_image_path(d['img_path'])
        with Image.open(img_path) as im:
            img = im.convert('RGB')

        relative_image_path = img_path.relative_to(Path(self.data_root) / "images")
        mask_path = (
            Path(self.data_root)
            / "segmentations"
            / relative_image_path.with_suffix(".png")
        )
        if not mask_path.is_file():
            raise FileNotFoundError(f"CUB segmentation mask not found: {mask_path}")
        with Image.open(mask_path) as m:
            mask = m.convert('L')

        mask_np = np.array(mask)
        threshold = 180
        mask_np = np.where(mask_np >= threshold, 255, 0).astype(np.uint8)
        mask = Image.fromarray(mask_np)

        orig_size = img.size
        bbox = self.id_to_bbox.get(img_id, (0,0,0,0))

        if self.transform:
            img = self.transform(img)
            mask = self.mask_transform(mask)
            if hasattr(img, 'shape'):  # tensor [C,H,W]
                new_size = (img.shape[2], img.shape[1])
            else:
                new_size = img.size
            bbox = self.adjust_bbox(bbox, orig_size, new_size)
            self._scale_attr_positions(d.get('attrs_positions', {}), orig_size, new_size)
            attr_positions = d.get('attrs_positions', {})
        else:
            attr_positions = d.get('attrs_positions', {})

        class_label = d['class_label']

        attr_labels = tensor(d['attribute_label'])

        return Sample(
            img,
            class_label,
            attr_labels,
            bbox,
            [attr_positions],
            img_id,
            mask,
        )

"""Load the CUB metadata required by the SUB benchmark."""

import pickle
from pathlib import Path


CUB_CONCEPT_LINE_INDICES = (
    1,
    4,
    6,
    7,
    10,
    14,
    15,
    20,
    21,
    23,
    25,
    29,
    30,
    35,
    36,
    38,
    40,
    44,
    45,
    50,
    51,
    53,
    54,
    56,
    57,
    59,
    63,
    64,
    69,
    70,
    72,
    75,
    80,
    84,
    90,
    91,
    93,
    99,
    101,
    106,
    110,
    111,
    116,
    117,
    119,
    125,
    126,
    131,
    132,
    134,
    145,
    149,
    151,
    152,
    153,
    157,
    158,
    163,
    164,
    168,
    172,
    178,
    179,
    181,
    183,
    187,
    188,
    193,
    194,
    196,
    198,
    202,
    203,
    208,
    209,
    211,
    212,
    213,
    218,
    220,
    221,
    225,
    235,
    236,
    238,
    239,
    240,
    242,
    243,
    244,
    249,
    253,
    254,
    259,
    260,
    262,
    268,
    274,
    277,
    283,
    289,
    292,
    293,
    294,
    298,
    299,
    304,
    305,
    308,
    309,
    310,
    311,
)


def load_selected_concept_names(cub_data_root: str) -> list[str]:
    """Return the 112 CUB concept names in model-output order."""
    path = Path(cub_data_root).parent / "attributes.txt"
    if not path.is_file():
        raise FileNotFoundError(f"CUB attribute file not found: {path}")

    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) <= max(CUB_CONCEPT_LINE_INDICES):
        raise ValueError("CUB attribute file does not contain all 312 attributes.")

    names = []
    for line_index in CUB_CONCEPT_LINE_INDICES:
        parts = lines[line_index].split()
        if len(parts) < 2:
            raise ValueError(f"Invalid CUB attribute line: {lines[line_index]!r}")
        names.append(parts[1].replace("::", "--"))
    return names


def load_class_attribute_labels(
    cub_data_root: str,
    validation_labels_path: str,
) -> dict[str, list[int]]:
    """Return one validation attribute vector for every CUB class name."""
    classes_path = Path(cub_data_root) / "classes.txt"
    labels_path = Path(validation_labels_path)
    if not classes_path.is_file():
        raise FileNotFoundError(f"CUB classes file not found: {classes_path}")
    if not labels_path.is_file():
        raise FileNotFoundError(f"CUB validation labels not found: {labels_path}")

    class_names = {}
    for line in classes_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Invalid CUB class line: {line!r}")
        class_index = int(parts[0]) - 1
        class_names[class_index] = parts[1].split(".", 1)[1]

    with labels_path.open("rb") as file:
        records = pickle.load(file)

    labels_by_class_index = {}
    for record in records:
        class_index = int(record["class_label"])
        if class_index not in labels_by_class_index:
            labels_by_class_index[class_index] = record["attribute_label"]

    labels_by_class_name = {}
    for class_index, labels in labels_by_class_index.items():
        if class_index not in class_names:
            raise ValueError(f"Unknown class index in CUB labels: {class_index}")
        labels_by_class_name[class_names[class_index]] = list(labels)
    return labels_by_class_name


def find_removed_concept_index(
    bird_name: str,
    inserted_concept_name: str,
    selected_concept_names: list[str],
    class_attribute_labels: dict[str, list[int]],
) -> int | None:
    """Return the removed concept with the same attribute type, if present."""
    if bird_name not in class_attribute_labels:
        raise ValueError(f"Unknown CUB class in SUB data: {bird_name}")

    attribute_type = inserted_concept_name.split("--")[0]
    class_labels = class_attribute_labels[bird_name]
    if len(class_labels) != len(selected_concept_names):
        raise ValueError(
            "CUB validation concept vector does not contain 112 concepts."
        )

    for concept_index, concept_name in enumerate(selected_concept_names):
        if attribute_type in concept_name and class_labels[concept_index]:
            return concept_index
    return None

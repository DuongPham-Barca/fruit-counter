"""Class names shared by datasets, the detector, and the counter."""

LEGACY_CLASSES = ("orange", "apple")
CLASSES = (*LEGACY_CLASSES, "banana", "pear", "strawberry", "pineapple", "watermelon", "mango", "lemon", "peach")
"""Ordered by YOLO class ID. The detector reserves label 0 for background."""

FRUIT_COLORS = dict(zip(CLASSES, (
    "#ffa500", "#ff3246", "#f7dd42", "#a4e45a", "#f2248c",
    "#e9aa40", "#35c87a", "#ff7537", "#ffff79", "#ffadad",
), strict=True))


def model_label(class_id: int) -> int:
    """Convert a dataset class id to a FruitCounterNet label (background is 0)."""
    if not 0 <= class_id < len(CLASSES):
        raise ValueError(f"class id {class_id} is outside 0..{len(CLASSES) - 1}")
    return class_id + 1


def class_name(label: int, classes: tuple[str, ...] = CLASSES) -> str:
    """Convert a FruitCounterNet label back to a class name."""
    if not 1 <= label <= len(classes):
        raise ValueError(f"label {label} is not a fruit class")
    return classes[label - 1]


def checkpoint_classes(checkpoint: dict, num_classes: int) -> tuple[str, ...]:
    """Read the detector vocabulary, including old checkpoints without names."""
    classes = tuple(checkpoint.get("classes", CLASSES[:num_classes - 1]))
    if not classes or len(classes) != num_classes - 1 or classes != CLASSES[:len(classes)]:
        raise ValueError("Checkpoint class names do not match the detector's label mapping")
    return classes

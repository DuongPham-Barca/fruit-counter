"""Read Open Images bounding boxes and attribution for the selected fruits."""

import csv
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import quote

from .labels import CLASSES
from .prepare_coco import DatasetImage, _download, yolo_lines

BOXES_BASE_URL = "https://storage.googleapis.com/openimages"
IMAGE_BASE_URL = "https://open-images-dataset.s3.amazonaws.com"
OPEN_IMAGES_MIDS = {
    "orange": "/m/0cyhj_",
    "apple": "/m/014j1m",
    "banana": "/m/09qck",
    "pear": "/m/061_f",
    "strawberry": "/m/07fbm7",
    "pineapple": "/m/0fp6w",
    "watermelon": "/m/0kpqd",
    "mango": "/m/0fldg",
    "lemon": "/m/09k_b",
    "peach": "/m/0dj6p",
}
MID_TO_CLASS = {OPEN_IMAGES_MIDS[name]: class_id for class_id, name in enumerate(CLASSES)}
BOX_FILES = {
    "train": "v6/oidv6-train-annotations-bbox.csv",
    "validation": "v5/validation-annotations-bbox.csv",
    "test": "v5/test-annotations-bbox.csv",
}
METADATA_FILES = {
    "train": "train-images-boxable-with-rotation.csv",
    "validation": "validation-images-with-rotation.csv",
    "test": "test-images-with-rotation.csv",
}


def select_boxes(path: Path) -> dict[str, list[str]]:
    """Stream the box CSV and omit images with group boxes for target fruits."""
    boxes = defaultdict(list)
    grouped = set()
    with path.open(newline="", encoding="utf-8") as file:
        rows = csv.reader(file)
        fields = next(rows)
        image, label, left, right, top, bottom, group, depiction = (
            fields.index(name) for name in (
                "ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax", "IsGroupOf", "IsDepiction",
            )
        )
        for row in rows:
            class_id = MID_TO_CLASS.get(row[label])
            if class_id is None or row[depiction] == "1":
                continue
            image_id = row[image]
            if row[group] == "1":
                grouped.add(image_id)
                continue
            xmin, xmax, ymin, ymax = (float(row[index]) for index in (left, right, top, bottom))
            boxes[image_id].append((class_id, xmin, ymin, xmax - xmin, ymax - ymin))
    images = {}
    for image_id, items in boxes.items():
        if image_id not in grouped:
            lines = yolo_lines(items, 1, 1, min_size=1e-6)
            if lines:
                images[image_id] = lines
    return images


def open_images_examples(cache: Path) -> Iterator[DatasetImage]:
    for source_split, location in BOX_FILES.items():
        split = "val" if source_split == "validation" else source_split
        box_path = cache / Path(location).name
        metadata_path = cache / METADATA_FILES[source_split]
        _download(f"{BOXES_BASE_URL}/{location}", box_path)
        _download(f"{BOXES_BASE_URL}/2018_04/{source_split}/{metadata_path.name}", metadata_path)
        print(f"selecting Open Images {source_split} fruit boxes", flush=True)
        boxes = select_boxes(box_path)
        with metadata_path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                image_id = row["ImageID"]
                labels = boxes.pop(image_id, None)
                if labels is None:
                    continue
                yield DatasetImage(
                    split, f"oi_{image_id}", labels,
                    f"{IMAGE_BASE_URL}/{source_split}/{quote(image_id, safe='')}.jpg",
                    row["License"], row["OriginalLandingURL"], "Open Images", row["Author"], row["Title"],
                )
        if boxes:
            raise ValueError(f"Open Images {source_split} has {len(boxes)} selected images without metadata")

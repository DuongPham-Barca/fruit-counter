"""Build a YOLO-format fruit dataset from COCO 2017 annotations.

Only images with bounding boxes for the project's COCO fruit classes are downloaded.
COCO annotations are CC BY 4.0; each image keeps its own Flickr license, which
is recorded in ``licenses.csv``.

Splits: COCO train2017 -> ``train`` and ``val`` (a deterministic hash of the
image id holds out ``val_fraction``); COCO val2017 -> ``test``.
Images with a crowd box (one box around a pile of fruit) are skipped: keeping
them without that box would teach the model that the pile is background.
"""

import csv
import hashlib
import json
import math
import re
import shutil
import tempfile
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.client import IncompleteRead
from pathlib import Path
from urllib.parse import urlsplit

from .labels import CLASSES

ANNOTATION_ARCHIVE = "annotations_trainval2017.zip"
ANNOTATIONS_URL = (
    "https://huggingface.co/datasets/pcuenq/coco-2017-mirror/resolve/"
    f"5200d2cffae8121713bec767b4693bdafc0eeb0b/{ANNOTATION_ARCHIVE}"
)
COCO_TO_CLASS = {name: CLASSES.index(name) for name in ("orange", "apple", "banana")}


@dataclass(frozen=True)
class DatasetImage:
    split: str
    stem: str
    labels: list[str]
    url: str
    license: str
    original_url: str
    source: str
    author: str = ""
    title: str = ""


def _download(url: str, path: Path, attempts: int = 4) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(attempts):
        temporary = None
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "fruit-counter"})
            with (
                urllib.request.urlopen(request, timeout=60) as response,
                tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as file,
            ):
                temporary = Path(file.name)
                try:
                    shutil.copyfileobj(response, file, length=1 << 20)
                except IncompleteRead as error:
                    raise OSError(f"Incomplete download: {url}") from error
                expected_size = response.headers.get("Content-Length")
                if file.tell() == 0 or (expected_size is not None and file.tell() != int(expected_size)):
                    raise OSError(f"Incomplete download: {url}")
            temporary.replace(path)
            return
        except OSError:
            if attempt + 1 == attempts:
                raise
            time.sleep(2**attempt)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def _load_annotations(cache: Path, coco_split: str) -> dict:
    json_path = cache / f"instances_{coco_split}.json"
    if not json_path.exists():
        zip_path = cache / ANNOTATION_ARCHIVE
        _download(ANNOTATIONS_URL, zip_path)
        with zipfile.ZipFile(zip_path) as archive:
            with (
                archive.open(f"annotations/{json_path.name}") as source,
                tempfile.NamedTemporaryFile(dir=cache, delete=False) as target,
            ):
                temporary = Path(target.name)
                try:
                    shutil.copyfileobj(source, target, length=1 << 20)
                    target.close()
                    temporary.replace(json_path)
                finally:
                    temporary.unlink(missing_ok=True)
    return json.loads(json_path.read_text())


def _is_val(image_id: int, fraction: float) -> bool:
    digest = hashlib.sha256(str(image_id).encode()).digest()
    return int.from_bytes(digest[:4], "big") / 2**32 < fraction


def select_images(coco: dict) -> dict[int, dict]:
    """Return {image_id: {"image": ..., "boxes": [(class_id, x, y, w, h), ...]}}."""
    categories = {c["id"]: COCO_TO_CLASS[c["name"]] for c in coco["categories"] if c["name"] in COCO_TO_CLASS}
    images = {image["id"]: image for image in coco["images"]}
    boxes = defaultdict(list)
    crowded = set()
    for annotation in coco["annotations"]:
        class_id = categories.get(annotation["category_id"])
        if class_id is None:
            continue
        if annotation.get("iscrowd"):
            crowded.add(annotation["image_id"])
        else:
            boxes[annotation["image_id"]].append((class_id, *annotation["bbox"]))
    return {
        image_id: {"image": images[image_id], "boxes": items}
        for image_id, items in boxes.items()
        if image_id not in crowded
    }


def yolo_lines(boxes: list, width: int, height: int, min_size: float = 1) -> list[str]:
    lines = []
    for class_id, x, y, w, h in boxes:
        if not all(math.isfinite(value) for value in (x, y, w, h)):
            continue
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(width, x + w), min(height, y + h)
        if x2 - x1 < min_size or y2 - y1 < min_size:
            continue
        lines.append(
            f"{class_id} {(x1 + x2) / (2 * width):.6f} {(y1 + y2) / (2 * height):.6f} "
            f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"
        )
    return lines


def coco_examples(cache: Path, val_fraction: float) -> Iterator[DatasetImage]:
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    for coco_split in ("train2017", "val2017"):
        print(f"selecting COCO {coco_split} fruit boxes", flush=True)
        coco = _load_annotations(cache, coco_split)
        licenses = {item["id"]: item["name"] for item in coco["licenses"]}
        for image_id, item in sorted(select_images(coco).items()):
            image = item["image"]
            if coco_split == "val2017":
                split = "test"
            else:
                split = "val" if _is_val(image_id, val_fraction) else "train"
            lines = yolo_lines(item["boxes"], image["width"], image["height"])
            if lines:
                yield DatasetImage(
                    split, f"coco_{image_id:012d}", lines, image["coco_url"],
                    licenses.get(image["license"], ""), image.get("flickr_url", ""), "COCO 2017",
                )
        del coco


def _flickr_id(url: str) -> str:
    parsed = urlsplit(url)
    if parsed.hostname and parsed.hostname.endswith(".staticflickr.com"):
        match = re.match(r"(\d+)_", Path(parsed.path).name)
    elif parsed.hostname in {"flickr.com", "www.flickr.com"}:
        match = re.match(r"/photos/[^/]+/(\d+)(?:/|$)", parsed.path)
    else:
        return ""
    return match[1] if match else ""


def write_dataset(
    output: Path, images: Iterable[DatasetImage], classes: tuple[str, ...], workers: int,
) -> dict:
    if workers < 1:
        raise ValueError("workers must be positive")
    output.mkdir(parents=True, exist_ok=True)
    jobs = []
    seen_flickr = set()
    for image in images:
        photo_id = _flickr_id(image.original_url)
        if photo_id and photo_id in seen_flickr:
            continue
        if photo_id:
            seen_flickr.add(photo_id)
        jobs.append(image)

    planned = {(image.split, image.stem) for image in jobs}
    for split in ("train", "val", "test"):
        for directory, extension in (("images", "*.jpg"), ("labels", "*.txt")):
            for path in (output / split / directory).glob(extension):
                if (split, path.stem) not in planned:
                    raise ValueError(
                        f"Unexpected file from a different dataset plan: {path}. Choose a new output path."
                    )

    print(f"downloading {len(jobs)} selected images", flush=True)

    def fetch(image: DatasetImage) -> str | None:
        root = output / image.split
        try:
            _download(image.url, root / "images" / f"{image.stem}.jpg")
            label_path = root / "labels" / f"{image.stem}.txt"
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text("\n".join(image.labels) + "\n", encoding="utf-8")
        except OSError as error:
            return f"{image.url}: {error}"
        return None

    failures = []
    with ThreadPoolExecutor(workers) as pool:
        for done, error in enumerate(pool.map(fetch, jobs), start=1):
            if error:
                failures.append(error)
            if done % 250 == 0:
                print(f"  {done}/{len(jobs)} ({len(failures)} failed)", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} downloads failed, e.g. {failures[0]}; rerun to resume")

    summary = {split: {"images": 0, **dict.fromkeys(classes, 0)} for split in ("train", "val", "test")}
    sources = defaultdict(Counter)
    with (output / "licenses.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "file", "source", "image_url", "license", "original_url", "author", "title"])
        for image in jobs:
            writer.writerow((
                image.split, image.stem, image.source, image.url, image.license,
                image.original_url, image.author, image.title,
            ))
            summary[image.split]["images"] += 1
            sources[image.source][image.split] += 1
            for line in image.labels:
                summary[image.split][classes[int(line.split(maxsplit=1)[0])]] += 1
    result = {"classes": list(classes), "splits": summary, "source_images": dict(sources)}
    (output / "dataset.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def prepare(output: Path, cache: Path, val_fraction: float = 0.1, workers: int = 8) -> dict:
    return write_dataset(output, coco_examples(cache, val_fraction), CLASSES[:3], workers)

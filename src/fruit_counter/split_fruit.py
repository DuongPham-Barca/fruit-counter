"""Create a local 80/10/10 split from prepared fruit images and YOLO labels."""

import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .labels import CLASSES

SOURCE_DATASET = Path("data/datasets/fruit-10")
TRAINING_DATASET = Path("data/datasets/fruit-10-80-10-10")
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Sample:
    image: Path
    label: Path
    annotations: tuple[tuple[str, ...], ...]
    class_ids: tuple[int, ...]


def _read_samples(source: Path) -> tuple[list[Sample], int]:
    samples = []
    by_digest: dict[bytes, Sample] = {}
    stems = set()
    duplicate_count = 0
    for split in SPLITS:
        image_dir = source / split / "images"
        for image in sorted(image_dir.glob("*.jpg")):
            label = source / split / "labels" / f"{image.stem}.txt"
            annotations = tuple(sorted(tuple(line.split()) for line in label.read_text().splitlines() if line.strip()))
            if any(len(row) != 5 for row in annotations):
                raise ValueError(f"Invalid YOLO annotation in {label}")
            class_ids = tuple(int(row[0]) for row in annotations)
            if any(not 0 <= class_id < len(CLASSES) for class_id in class_ids):
                raise ValueError(f"Unknown fruit class in {label}")

            digest = hashlib.sha256(image.read_bytes()).digest()
            duplicate = by_digest.get(digest)
            if duplicate is not None:
                if duplicate.annotations != annotations:
                    raise ValueError(f"Matching images have conflicting labels: {duplicate.label} and {label}")
                duplicate_count += 1
                continue
            if image.stem in stems:
                raise ValueError(f"Different images use the same filename: {image.name}")
            sample = Sample(image, label, annotations, class_ids)
            samples.append(sample)
            by_digest[digest] = sample
            stems.add(image.stem)
    return samples, duplicate_count


def _assign_splits(samples: list[Sample], seed: int) -> dict[str, list[Sample]]:
    prevalence = Counter(class_id for sample in samples for class_id in set(sample.class_ids))
    strata = defaultdict(list)
    for sample in samples:
        # Preserve coverage of rare classes when an image has several fruit classes.
        stratum = min(sample.class_ids, key=lambda key: (prevalence[key], key), default=len(CLASSES))
        strata[stratum].append(sample)

    rng = random.Random(seed)
    assigned = {split: [] for split in SPLITS}
    total = 0
    for stratum in sorted(strata):
        members = sorted(strata[stratum], key=lambda sample: sample.image.name)
        rng.shuffle(members)
        total += len(members)
        train_total = round(0.8 * total)
        val_total = (total - train_total + 1) // 2
        # Round cumulative totals so the per-class rounding adds up to the requested split.
        train_end = train_total - len(assigned["train"])
        val_end = train_end + val_total - len(assigned["val"])
        assigned["train"].extend(members[:train_end])
        assigned["val"].extend(members[train_end:val_end])
        assigned["test"].extend(members[val_end:])
    return assigned


def _copy_licenses(source: Path, output: Path, split_by_stem: dict[str, str]) -> None:
    if not source.is_file():
        return
    with source.open(newline="", encoding="utf-8") as file:
        rows = csv.DictReader(file)
        if not rows.fieldnames or not {"split", "file"}.issubset(rows.fieldnames):
            raise ValueError(f"Missing split or file column in {source}")
        with output.open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=rows.fieldnames)
            writer.writeheader()
            for row in rows:
                if row["file"] in split_by_stem:
                    row["split"] = split_by_stem[row["file"]]
                    writer.writerow(row)


def split_fruit(source: Path, output: Path, seed: int = 42) -> dict:
    """Split locally available image-label pairs and publish a separate dataset."""
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Choose a new output directory.")
    samples, duplicate_count = _read_samples(source)
    assigned = _assign_splits(samples, seed)
    if not all(assigned.values()):
        raise ValueError(f"Too few unique labeled images to create all three splits in {source}")

    summary = {
        "classes": list(CLASSES),
        "source_dataset": str(source),
        "source_has_manifest": (source / "dataset.json").is_file(),
        "split_seed": seed,
        "split_ratios": dict(zip(SPLITS, (0.8, 0.1, 0.1), strict=True)),
        "duplicates_removed": duplicate_count,
        "splits": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        split_by_stem = {}
        for split, members in assigned.items():
            images = staging / split / "images"
            labels = staging / split / "labels"
            images.mkdir(parents=True)
            labels.mkdir()
            counts = dict.fromkeys(CLASSES, 0)
            for sample in members:
                shutil.copyfile(sample.image, images / sample.image.name)
                shutil.copyfile(sample.label, labels / sample.label.name)
                split_by_stem[sample.image.stem] = split
                for class_id in sample.class_ids:
                    counts[CLASSES[class_id]] += 1
            summary["splits"][split] = {"images": len(members), **counts}
        _copy_licenses(source / "licenses.csv", staging / "licenses.csv", split_by_stem)
        (staging / "dataset.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    return summary

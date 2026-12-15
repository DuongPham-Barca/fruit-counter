"""List confident detections that no ground-truth box covers, to review missing labels.

Run the project's own checkpoint over a split and report boxes with a high score that
overlap no label. They are either fruit nobody labeled or real mistakes. Nothing in the
dataset is modified: the script writes a CSV, a summary and annotated images.

    PYTHONPATH=src .venv/bin/python tools/find_missing_labels.py \
        --data data/datasets/fruit-10-80-10-10 --split train \
        --checkpoint outputs/<run>/checkpoints/best_map50.pt
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.ops import box_iou

from fruit_counter.dataset import YoloDetectionDataset, eval_transforms
from fruit_counter.labels import checkpoint_classes
from fruit_counter.model import ModelConfig, build_model
from fruit_counter.train import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/label_review"))
    parser.add_argument("--score", type=float, default=0.9, help="minimum detection score")
    parser.add_argument("--max-iou", type=float, default=0.3, help="overlap with a label that counts as covered")
    parser.add_argument("--top-images", type=int, default=60, help="annotated images to save")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(args.checkpoint)
    config = ModelConfig.from_dict(checkpoint["model_config"])
    classes = checkpoint_classes(checkpoint, config.num_classes)
    model = build_model(config)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()

    dataset = YoloDetectionDataset(args.data, args.split, eval_transforms())
    args.output.mkdir(parents=True, exist_ok=True)
    rows, per_image = [], {}
    for index in range(len(dataset)):
        image, target = dataset[index]
        with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
            output = model([image.to(device)])[0]
        keep = output["scores"] >= args.score
        boxes = output["boxes"][keep].float().cpu()
        labels = output["labels"][keep].cpu()
        scores = output["scores"][keep].float().cpu()
        truth = target["boxes"]
        if len(boxes) and len(truth):
            overlap = box_iou(boxes, truth).max(dim=1).values
        else:
            overlap = torch.zeros(len(boxes))
        missing = overlap < args.max_iou
        name = dataset.images[index].name
        for box, label, score, iou in zip(
            boxes[missing], labels[missing], scores[missing], overlap[missing], strict=True
        ):
            rows.append([name, classes[int(label) - 1], f"{float(score):.3f}", f"{float(iou):.2f}",
                         *[f"{float(v):.1f}" for v in box]])
        if missing.any():
            per_image[index] = (int(missing.sum()), boxes, missing, truth)

    with open(args.output / f"{args.split}_candidates.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "class", "score", "max_iou_with_label", "x1", "y1", "x2", "y2"])
        writer.writerows(rows)

    by_source = Counter()
    for row in rows:
        by_source["coco" if row[0].startswith("coco_") else "open_images"] += 1
    images_by_source = Counter()
    for index in per_image:
        images_by_source["coco" if dataset.images[index].name.startswith("coco_") else "open_images"] += 1
    summary = {
        "split": args.split,
        "images": len(dataset),
        "images_with_candidates": len(per_image),
        "candidates": len(rows),
        "score_threshold": args.score,
        "by_class": dict(Counter(row[1] for row in rows)),
        "candidates_by_source": dict(by_source),
        "images_with_candidates_by_source": dict(images_by_source),
    }
    (args.output / f"{args.split}_summary.json").write_text(json.dumps(summary, indent=2))

    review = args.output / f"{args.split}_review"
    review.mkdir(exist_ok=True)
    ranked = sorted(per_image.items(), key=lambda item: -item[1][0])[: args.top_images]
    for index, (count, boxes, missing, truth) in ranked:
        picture = Image.fromarray((dataset[index][0].permute(1, 2, 0).numpy() * 255).astype("uint8"))
        draw = ImageDraw.Draw(picture)
        for box in truth:
            draw.rectangle(box.tolist(), outline=(0, 255, 0), width=3)
        for box, flag in zip(boxes, missing, strict=True):
            if flag:
                draw.rectangle(box.tolist(), outline=(255, 0, 0), width=2)
        picture.thumbnail((800, 800))
        picture.save(review / f"{count:03d}_{dataset.images[index].stem}.jpg", quality=85)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

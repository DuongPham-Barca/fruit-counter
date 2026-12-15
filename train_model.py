#!/usr/bin/env python
"""Readable training entrypoint for the fruit detector.

Edit the configuration block below or pass command-line arguments. The detectors
are defined in src/fruit_counter/model.py and src/fruit_counter/mobile_fcos.py.
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

# Avoids CUDA memory fragmentation, which spills a 4 GB GPU into system RAM. Set before torch loads.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from fruit_counter.labels import CLASSES
from fruit_counter.model import MODEL_CHOICES, ModelConfig
from fruit_counter.split_fruit import TRAINING_DATASET
from fruit_counter.train import TrainConfig, train

# ============================================================
# CONFIGURATION
# ============================================================
DATA_DIR = TRAINING_DATASET
OUTPUT_DIR = Path("outputs/comparison")
BACKBONE = "resnet50"
EPOCHS = TrainConfig.epochs
SAVE_EVERY = TrainConfig.save_every
BATCH_SIZE = 1
ACCUMULATE_GRAD_BATCHES = 8
LEARNING_RATE = 0.01
NUM_WORKERS = 4
DEVICE = "cuda"
USE_AMP = True
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a fruit detector from scratch")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, help="defaults to outputs/comparison/<model>")
    parser.add_argument("--model", "--backbone", dest="backbone", choices=MODEL_CHOICES, default=BACKBONE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--accumulate", type=int, default=ACCUMULATE_GRAD_BATCHES)
    parser.add_argument("--group-by-aspect", action="store_true", help="batch similar image shapes to reduce padding")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--eval-every", type=int, default=TrainConfig.eval_every, help="validate every N epochs")
    parser.add_argument("--save-every", type=int, default=SAVE_EVERY, help="snapshots every N epochs (0 disables)")
    parser.add_argument("--limit-batches", type=int, help="batches per epoch, for smoke tests")
    parser.add_argument("--resume", nargs="?", const="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ========================================================
    # 1. MODEL
    # All weights are randomly initialized; no pretrained model.
    # ========================================================
    model_config = ModelConfig(backbone=args.backbone)

    # ========================================================
    # 2. DATA + OPTIMIZER + TRAINING SETTINGS
    # Effective batch = batch_size * gradient accumulation.
    # ========================================================
    train_config = TrainConfig(
        data=str(args.data),
        output=str(args.output or OUTPUT_DIR / args.backbone),
        backbone=args.backbone,
        epochs=args.epochs,
        batch_size=args.batch_size,
        accumulate=args.accumulate,
        group_by_aspect=args.group_by_aspect,
        lr=args.lr,
        workers=args.workers,
        seed=SEED,
        device=args.device,
        amp=USE_AMP and not args.no_amp and args.device.startswith("cuda"),
        eval_every=args.eval_every,
        save_every=args.save_every,
        limit_batches=args.limit_batches,
    )

    print("=" * 64)
    print("FRUIT DETECTOR TRAINING")
    mobile = args.backbone == "mobile_fcos"
    print("Model          :", "MobileFruitFCOS" if mobile else f"FruitCounterNet ({args.backbone} + FPN)")
    print(f"Classes        : {', '.join(CLASSES)}")
    print(f"Dataset        : {args.data}")
    print(f"Output         : {train_config.output}")
    print(f"Epochs         : {args.epochs}")
    print(f"Batch          : {args.batch_size} x {args.accumulate} accumulation")
    print(f"Group by aspect: {args.group_by_aspect}")
    print(f"Learning rate  : {args.lr}")
    print("Optimizer      : SGD (momentum=0.9, weight_decay=1e-4)")
    print("Scheduler      : Linear warmup + cosine decay")
    print(f"Device / AMP   : {args.device} / {train_config.amp}")
    if mobile:
        print("Class / box    : Sigmoid focal loss / GIoU")
        print("Centerness     : BCEWithLogits")
    else:
        print("RPN loss       : BCEWithLogits + SmoothL1")
        print("Class loss     : CrossEntropy (Softmax during inference)")
        print("Box loss       : SmoothL1")
    print("Validation     : loss + mAP50 + precision/recall + confusion matrix")
    print("=" * 64)

    # ========================================================
    # 3. TRAIN -> VALIDATE -> SAVE BEST/LAST CHECKPOINTS
    # ========================================================
    result = train(
        train_config,
        model_config,
        Path(args.resume) if args.resume else None,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

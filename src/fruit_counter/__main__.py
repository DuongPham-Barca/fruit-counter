"""Command line interface: prepare data, train, evaluate, and count fruit."""

import argparse
import json
import os
from itertools import chain
from pathlib import Path

from .split_fruit import SOURCE_DATASET, TRAINING_DATASET, split_fruit

# Reduces CUDA memory fragmentation, which matters on a 4 GB GPU. Set before torch loads.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _add_count(commands) -> None:
    count = commands.add_parser("count", help="count fruit crossing a line in a video")
    count.add_argument("--input", type=Path, required=True)
    count.add_argument("--output", type=Path, default=Path("runs/count"))
    count.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="FruitCounterNet checkpoint (best_map50.pt)",
    )
    count.add_argument("--device", default="cuda")
    count.add_argument("--min-score", type=float, default=0.1,
                       help="lowest detection score passed to the tracker")
    count.add_argument("--width", type=int, default=640, help="processing width in pixels")
    count.add_argument("--line", type=float, default=0.5, help="fraction from the left, or from the top for btt")
    count.add_argument("--direction", choices=("ltr", "rtl", "btt"), default="ltr", help="btt counts bottom to top")


def _add_train(commands) -> None:
    from .model import MODEL_CHOICES
    from .train import TrainConfig

    train = commands.add_parser("train", help="train a fruit detector from random initialization")
    train.add_argument("--data", type=Path, required=True, help="YOLO-format dataset root")
    train.add_argument("--output", type=Path, default=Path("runs/train"))
    train.add_argument("--model", "--backbone", dest="backbone", choices=MODEL_CHOICES,
                       help="detector architecture (default resnet50)")
    train.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    train.add_argument("--batch-size", type=int, default=2)
    train.add_argument("--accumulate", type=int, default=4)
    train.add_argument("--lr", type=float)
    train.add_argument("--workers", type=int, default=4)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--device", default="cuda")
    train.add_argument("--no-amp", action="store_true")
    train.add_argument("--eval-every", type=int, default=TrainConfig.eval_every, help="validate every N epochs")
    train.add_argument("--save-every", type=int, default=TrainConfig.save_every,
                       help="also keep epoch_NNN.pt every N epochs (0: last and best only)")
    train.add_argument("--log-every", type=int, default=20, help="TensorBoard scalars every N steps")
    train.add_argument("--vis-images", type=int, default=4,
                       help="val images drawn with predictions in TensorBoard")
    train.add_argument("--min-size", type=int, nargs="+",
                       help="shorter image side(s) in px; training samples one, inference uses the last "
                            "(default 512)")
    train.add_argument("--max-size", type=int, help="longer image side cap in px (default 912)")
    train.add_argument("--limit-batches", type=int, help="batches per epoch, for smoke tests")
    train.add_argument("--resume", type=Path, help="continue from last.pt or epoch_NNN.pt")
    train.add_argument("--init-from", type=Path,
                       help="start from the weights of an earlier run of this project with a fresh "
                            "optimizer and LR schedule (model architecture is read from it)")
    train.add_argument("--rotate", type=float, default=10.0, help="max augmentation rotation in degrees")
    train.add_argument("--strong-augment", action="store_true",
                       help="add zoom-out and IoU-crop augmentation (less memorizing, more small fruit)")
    train.add_argument("--balance-threshold", type=float, default=0.0,
                       help="repeat-factor sampling threshold for rare classes, e.g. 0.1 (0 disables)")


def _add_evaluate(commands) -> None:
    evaluate = commands.add_parser("evaluate", help="report per-class AP@0.5 on a split")
    evaluate.add_argument("--data", type=Path, required=True)
    evaluate.add_argument("--weights", type=Path, required=True)
    evaluate.add_argument("--split", default="test")
    evaluate.add_argument("--device", default="cuda")


def _add_prepare(commands) -> None:
    prepare = commands.add_parser("prepare-coco", help="build the COCO fruit subset")
    prepare.add_argument("--output", type=Path, default=Path("data/datasets/coco-fruit"))
    prepare.add_argument("--cache", type=Path, default=Path("data/cache/coco"))
    prepare.add_argument("--val-fraction", type=float, default=0.1)
    prepare.add_argument("--workers", type=int, default=8)

    combined = commands.add_parser("prepare-fruit", help="build the ten-class COCO and Open Images dataset")
    combined.add_argument("--output", type=Path, default=SOURCE_DATASET)
    combined.add_argument("--cache", type=Path, default=Path("data/cache"))
    combined.add_argument("--val-fraction", type=float, default=0.1, help="fraction of COCO train2017 used for val")
    combined.add_argument("--workers", type=int, default=16)

    split = commands.add_parser("split-fruit", help="create an 80/10/10 train/val/test split from local fruit images")
    split.add_argument("--source", type=Path, default=SOURCE_DATASET)
    split.add_argument("--output", type=Path, default=TRAINING_DATASET)
    split.add_argument("--seed", type=int, default=42)


def _run(args) -> object:
    if args.command == "demo":
        from .demo import make_demo

        make_demo(args.output)
        return str(args.output)
    if args.command == "prepare-coco":
        from .prepare_coco import prepare

        return prepare(args.output, args.cache, args.val_fraction, args.workers)
    if args.command == "prepare-fruit":
        from .labels import CLASSES
        from .prepare_coco import coco_examples, write_dataset
        from .prepare_open_images import open_images_examples

        images = chain(
            open_images_examples(args.cache / "open-images"),
            coco_examples(args.cache / "coco", args.val_fraction),
        )
        return write_dataset(args.output, images, CLASSES, args.workers)
    if args.command == "split-fruit":
        return split_fruit(args.source, args.output, args.seed)
    if args.command == "train":
        from .model import ModelConfig
        from .train import TrainConfig, train

        if args.init_from:
            from .train import load_checkpoint

            checkpoint = load_checkpoint(args.init_from)
            model_config = ModelConfig.from_dict(checkpoint["model_config"])
            if args.backbone is not None and args.backbone != model_config.backbone:
                raise ValueError("Selected model does not match the --init-from checkpoint")
            args.backbone = model_config.backbone
            del checkpoint
        else:
            args.backbone = args.backbone or "resnet50"
            model_config = ModelConfig(backbone=args.backbone)
        if args.min_size:
            model_config.min_size = tuple(args.min_size)
        if args.max_size:
            model_config.max_size = args.max_size
        config = TrainConfig(
            data=str(args.data), output=str(args.output), backbone=args.backbone,
            epochs=args.epochs, batch_size=args.batch_size, accumulate=args.accumulate,
            lr=args.lr, workers=args.workers, seed=args.seed, device=args.device,
            amp=not args.no_amp, eval_every=args.eval_every, save_every=args.save_every,
            log_every=args.log_every, vis_images=args.vis_images, limit_batches=args.limit_batches,
            rotate_degrees=args.rotate, balance_threshold=args.balance_threshold,
            strong_augment=args.strong_augment,
            init_from=str(args.init_from) if args.init_from else None,
        )
        result = train(config, model_config, resume=args.resume)
        return {"best_map": result["best_map"], "best": result["best"]}
    if args.command == "evaluate":
        from torch.utils.data import DataLoader

        from .dataset import YoloDetectionDataset, collate
        from .evaluate import evaluate_model
        from .fruit_counter_net import FruitCounterNetDetector

        detector = FruitCounterNetDetector(args.weights, args.device, min_score=0.05)
        loader = DataLoader(YoloDetectionDataset(args.data, args.split), batch_size=2,
                            collate_fn=collate)
        return evaluate_model(detector.model, loader, detector.device, classes=detector.classes)

    from .fruit_counter_net import FruitCounterNetDetector
    from .pipeline import count_video

    detector = FruitCounterNetDetector(args.weights, args.device, min_score=args.min_score)
    result = count_video(
        args.input,
        args.output,
        args.width,
        args.line,
        args.direction,
        detector=detector,
        method=f"fruit_counter_net:{args.weights}",
        classes=detector.classes,
    )
    return {"counts": result["counts"], "total": result["total"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Count fruit in conveyor videos")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="create a synthetic conveyor video")
    demo.add_argument("--output", type=Path, default=Path("runs/demo.mp4"))
    _add_prepare(commands)
    _add_train(commands)
    _add_evaluate(commands)
    _add_count(commands)
    args = parser.parse_args()
    try:
        result = _run(args)
    except KeyboardInterrupt:
        parser.exit(130, "stopped\n")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(result if isinstance(result, str) else json.dumps(result))


if __name__ == "__main__":
    main()

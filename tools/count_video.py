#!/usr/bin/env python
"""Run a trained detector, tracker, and counter on a video."""

import argparse
import json
from pathlib import Path

from fruit_counter.fruit_counter_net import FruitCounterNetDetector
from fruit_counter.pipeline import count_video


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/count"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--line", type=float, default=0.5, help="fraction from the left, or from the top for btt")
    parser.add_argument("--direction", choices=("ltr", "rtl", "btt"), default="ltr", help="btt counts bottom to top")
    parser.add_argument("--min-score", type=float, default=0.1)
    args = parser.parse_args()
    detector = FruitCounterNetDetector(args.checkpoint, args.device, args.min_score)
    result = count_video(
        args.input,
        args.output,
        args.width,
        args.line,
        args.direction,
        detector=detector,
        method=f"fruit_counter_net:{args.checkpoint}",
        classes=detector.classes,
    )
    print(json.dumps({"counts": result["counts"], "total": result["total"]}))


if __name__ == "__main__":
    main()

# Fruit Counter

Full Vietnamese project documentation: [TAI_LIEU_DU_AN.md](TAI_LIEU_DU_AN.md).

Train FruitCounterNet from random initialization, track ten fruit classes in prerecorded
conveyor video, and count confirmed tracks crossing a configured line. FruitCounterNet
is the project's custom detector based on the two-stage Faster R-CNN design.

Pipeline: **FruitCounterNet → ByteTrack-style tracker → line-crossing counter**.

## Project layout

```text
train_model.py                   readable training entrypoint and settings
evaluate_model.py                evaluate one trained checkpoint
src/fruit_counter/
├── model.py                     explicit CNN, RPN and box-head layers
├── fruit_counter_net.py         checkpoint/inference adapter
├── dataset.py                   YOLO parsing, augmentation and loaders
├── train.py                     training config, checkpoints and public API
├── engine.py                    train_one_epoch, validation, TensorBoard, checkpoints
├── evaluate.py                  loss and AP@0.5 metrics
├── tracker.py                   tracking and line crossing
├── pipeline.py                  end-to-end video pipeline
├── video.py                     FFmpeg I/O
tools/                           dataset preparation and video-count utilities
tests/                           unit and integration tests
```

Start with `train_model.py`: it reads top-to-bottom as Dataset → CNN → loss/optimizer
→ train/validate, like the brain-tumor project. `engine.py` keeps that complete loop
in one place instead of scattering it across a folder.

## Setup

Python 3.10+, FFmpeg/FFprobe and a CUDA build of PyTorch are recommended.

```sh
source .venv/bin/activate
python -m pip install -e . --no-build-isolation
python -c "import torch; print(torch.cuda.is_available())"
```

## Dataset

Data uses YOLO text layout:

```text
<dataset>/
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Each label is `class cx cy width height`, normalized to 0..1.
A missing label file represents a background image.

| YOLO ID | Fruit |
| --- | --- |
| 0 | Orange |
| 1 | Apple |
| 2 | Banana |
| 3 | Pear |
| 4 | Strawberry |
| 5 | Pineapple |
| 6 | Watermelon |
| 7 | Mango |
| 8 | Lemon |
| 9 | Peach |

Run these commands from the repository root to prepare the combined dataset and create an 80/10/10 split.

```sh
PYTHONPATH=src python -m fruit_counter prepare-fruit --workers 16
PYTHONPATH=src python -m fruit_counter split-fruit
```

The command downloads the selected fruit images and writes YOLO labels under
`data/datasets/fruit-10`. It reuses completed downloads on subsequent runs.
`split-fruit` creates `data/datasets/fruit-10-80-10-10` from locally available pairs,
allocating 80% to train, 10% to validation, and 10% to test. Use a new `--output`
when rebuilding the split after adding images. `dataset.json` lists class and image
counts. See the [data notes](data/README.md) for source labels and split rules.

## Model architecture

The complete architecture is declared in `src/fruit_counter/model.py`; convolution,
GroupNorm, ReLU, residual connections, RPN outputs and classification outputs are
visible directly in project source rather than hidden inside a TorchVision ResNet
factory.

```text
RGB image
  → ResNet: Conv2d → GroupNorm → ReLU → residual stages
  → FPN multi-scale features
  → RPN: Conv2d → ReLU → objectness logits + box deltas
  → RoIAlign
  → 4 × (Conv2d → GroupNorm → ReLU)
  → Linear → ReLU
  → class logits (CrossEntropy / inference Softmax) + box deltas (SmoothL1)
```

RPN objectness uses BCE-with-logits, which includes the sigmoid operation internally.
The class head uses Softmax over ten fruit classes and background.

Every detector weight starts from random initialization. No pretrained backbone or
detector checkpoint is downloaded.

## Train

From the repository root, activate the environment in each terminal you use:

```sh
source .venv/bin/activate
```

Start a fresh run:

```sh
python train_model.py --epochs 100 --output outputs/fruit_counter_net_r50_fruit10_scratch-version
```

The default dataset is `data/datasets/fruit-10-80-10-10` and the default device is CUDA.
Checkpoints are saved under `outputs/fruit_counter_net_r50_fruit10_scratch-version/checkpoints/`.
Resume an interrupted run from `last.pt`:

```sh
python train_model.py --epochs 100 --output outputs/fruit_counter_net_r50_fruit10_scratch-version --resume outputs/fruit_counter_net_r50_fruit10_scratch-version/checkpoints/last.pt
```

Use `python train_model.py --help` to see optional overrides.

Monitor training in a second terminal:

```sh
tensorboard --logdir outputs/fruit_counter_net_r50_fruit10_scratch-version/logs/tensorboard
```

The terminal displays a `tqdm` progress bar for every epoch with the current loss,
epoch-average loss, learning rate, batch speed, and estimated remaining time.

TensorBoard records training loss components, validation loss components, mAP50,
per-class precision/recall, macro precision/recall, a background and fruit-class confusion
matrix, learning rate, gradient norm, GPU memory, speed, and annotated validation images.
Precision, recall, and the confusion matrix use confidence ≥ 0.5 and IoU ≥ 0.5.

Resume restores model, optimizer, AMP scaler, Python/NumPy/PyTorch RNG and data-loader
generator state. Changes to data, batch size, accumulation, optimizer or seed are
rejected instead of silently changing the experiment.
Start a new training run for the 10-class model. Older orange/apple checkpoints
retain their original class mapping when counting video.

## Run artifacts

```text
outputs/fruit_counter_net_r50_fruit10_scratch-version/
├── run_metadata.json
├── checkpoints/
│   ├── best_map50.pt
│   ├── best_val_loss.pt
│   ├── last.pt
│   └── epoch_NNN.pt
├── logs/
│   ├── metrics.jsonl
│   └── tensorboard/
└── evaluation/
    └── val_epoch_NNN.json
```

Run settings and dependency versions are recorded in `run_metadata.json`. Resume
metadata is stored separately, so the original run information is not overwritten.

## Evaluate

Evaluate the best checkpoint on the held-out test split:

```sh
PYTHONPATH=src python evaluate_model.py \
  --weights outputs/fruit_counter_net_r50_fruit10_scratch-version/checkpoints/best_map50.pt \
  --split test
```

The current evaluator reports AP@0.5 and maximum recall by class. A COCO
mAP@[0.50:0.95] evaluator should be added before publishing benchmark results.

## Count a video

```sh
PYTHONPATH=src python tools/count_video.py video.mp4 \
  outputs/fruit_counter_net_r50_fruit10_scratch-version/checkpoints/best_map50.pt \
  --output outputs/count
```

The output contains `annotated.mp4`, `summary.json`, and `events.csv`.

## Tests

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```

Tests cover config inheritance and overrides, random model initialization, training and
resume artifacts, YOLO parsing and augmentation, AP calculation, tracker association,
line crossing, and the end-to-end synthetic video pipeline.

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

from fruit_counter.fruit_counter_net import FruitCounterNetDetector
from fruit_counter.labels import CLASSES
from fruit_counter.mobile_fcos import MobileFruitFCOS
from fruit_counter.model import ModelConfig, build_model
from fruit_counter.train import TrainConfig, load_checkpoint, train


def mobile_config():
    return ModelConfig(backbone="mobile_fcos", min_size=(96,), max_size=128, detections_per_image=12)


class MobileFruitTests(unittest.TestCase):
    def test_random_initialization_and_pyramid(self):
        with (
            mock.patch("torch.hub.load_state_dict_from_url", side_effect=AssertionError),
            mock.patch("torchvision.models._api.load_state_dict_from_url", side_effect=AssertionError),
        ):
            model = build_model(mobile_config())
        self.assertIsInstance(model, MobileFruitFCOS)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        with torch.no_grad():
            maps = model.backbone(torch.zeros(1, 3, 128, 128))
        self.assertEqual([m.shape[-1] for m in maps.values()], [32, 16, 8, 4, 2])
        self.assertLess(sum(p.numel() for p in model.parameters()), 2_000_000)

    def test_gradients_and_foreground_labels(self):
        torch.manual_seed(4)
        model = build_model(mobile_config())
        image = torch.rand(3, 96, 128)
        target = {
            "boxes": torch.tensor([[12.0, 8.0, 44.0, 48.0], [60.0, 50.0, 90.0, 90.0]]),
            "labels": torch.tensor([1, len(CLASSES)]),
        }
        empty = {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long)}
        losses = model([image], [target])
        self.assertEqual(set(losses), {"classification", "bbox_regression", "bbox_ctrness"})
        self.assertTrue(all(torch.isfinite(v) and v > 0 for v in losses.values()))
        self.assertEqual(target["labels"].tolist(), [1, len(CLASSES)])
        sum(losses.values()).backward()
        grad = next(model.backbone.parameters()).grad
        self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
        self.assertTrue(all(torch.isfinite(v) for v in model([image], [empty]).values()))

        model.eval()
        classifier = model.head.classification_head.cls_logits
        with torch.no_grad():
            classifier.weight.zero_()
            for index in (0, len(CLASSES) - 1):
                classifier.bias.fill_(-50)
                classifier.bias[index] = 50
                out = model([image])[0]
                self.assertEqual(out["labels"].unique().tolist(), [index + 1])
                self.assertEqual(len(out["boxes"]), 12)

    def test_last_checkpoint_resume_and_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "val"):
                (root / split / "images").mkdir(parents=True)
                (root / split / "labels").mkdir()
                Image.new("RGB", (128, 96), "orange").save(root / split / "images" / "one.jpg")
                (root / split / "labels" / "one.txt").write_text("0 0.5 0.5 0.3 0.4\n")
            config = TrainConfig(
                data=str(root),
                output=str(root / "run"),
                backbone="mobile_fcos",
                device="cpu",
                workers=0,
                batch_size=1,
                accumulate=1,
                vis_images=0,
            )
            self.assertEqual((config.epochs, config.eval_every, config.save_every), (40, 2, 0))
            config.epochs = 2
            train(config, mobile_config())
            folder = root / "run" / "checkpoints"
            self.assertEqual({p.name for p in folder.glob("*.pt")}, {"last.pt", "best_map50.pt", "best_val_loss.pt"})
            last_path = folder / "last.pt"
            before = load_checkpoint(last_path)
            self.assertIn("optimizer", before)
            best = folder / "best_map50.pt"
            detector = FruitCounterNetDetector(best, "cpu", min_score=0.0)
            self.assertTrue(detector(np.zeros((96, 128, 3), dtype=np.uint8)))
            config.epochs = 3
            with self.assertRaisesRegex(ValueError, "inference"):
                train(config, resume=best)
            with self.assertRaisesRegex(ValueError, "model config"):
                train(config, ModelConfig(backbone="resnet50"), resume=last_path)

            def interrupt_after_update(model, *args):
                with torch.no_grad():
                    next(model.parameters()).add_(1)
                raise KeyboardInterrupt

            with mock.patch("fruit_counter.engine.train_one_epoch", side_effect=interrupt_after_update):
                with self.assertRaises(KeyboardInterrupt):
                    train(config, resume=last_path)
            saved = load_checkpoint(folder / "last.pt")
            self.assertEqual(saved["epoch"], 1)
            first = next(iter(saved["model"]))
            torch.testing.assert_close(saved["model"][first], before["model"][first])
            train(config, resume=Path("auto"))
            last = load_checkpoint(folder / "last.pt")
            self.assertEqual((last["epoch"], last["step"]), (2, 3))

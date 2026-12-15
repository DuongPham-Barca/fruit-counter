import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import torch
from PIL import Image

from fruit_counter.dataset import build_loaders
from fruit_counter.engine import _validate_resume_config
from fruit_counter.model import ModelConfig
from fruit_counter.train import TrainConfig, load_checkpoint, lr_factor, train


class GroupedTrainingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.config = TrainConfig(
            data=str(root),
            output=str(root / "run"),
            backbone="mobile_fcos",
            batch_size=1,
            accumulate=8,
            workers=0,
            device="cpu",
            epochs=1,
            vis_images=0,
        )
        for split, count in (("train", 9), ("val", 1)):
            (root / split / "images").mkdir(parents=True)
            (root / split / "labels").mkdir()
            for i in range(count):
                size = (128, 96) if i < 4 else (96, 128)
                Image.new("RGB", size, "orange").save(root / split / "images" / f"{i}.jpg")
                (root / split / "labels" / f"{i}.txt").write_text("0 0.5 0.5 0.3 0.4\n")
        self.grouped = replace(self.config, batch_size=2, accumulate=4, group_by_aspect=True)

    def test_randomized_groups_retain_every_sample_and_last_partial_batch(self):
        def batches():
            generator = torch.Generator().manual_seed(42)
            _, _, loader, _ = build_loaders(self.grouped, torch.device("cpu"), generator)
            return list(loader.batch_sampler), list(loader.batch_sampler)

        first, second = batches()
        self.assertEqual((first, second), batches())
        self.assertNotEqual(first, second)
        for groups in (first, second):
            self.assertEqual([len(group) for group in groups], [2, 2, 2, 2, 1])
            self.assertEqual(sorted(i for group in groups for i in group), list(range(9)))
            mixed = sum(len({i < 4 for i in group}) > 1 for group in groups)
            self.assertLessEqual(mixed, 1)

    def test_rejects_changed_schedule_or_invalid_grouping(self):
        before = asdict(self.config)
        for invalid in (
            replace(self.grouped, accumulate=8),
            replace(self.grouped, lr=0.2),
            replace(self.grouped, limit_batches=2),
            replace(self.grouped, group_by_aspect=False),
        ):
            with self.assertRaisesRegex(ValueError, "Resume would change"):
                _validate_resume_config(before, invalid)
        with self.assertRaisesRegex(ValueError, "batch_size"):
            replace(self.config, group_by_aspect=True).validate()

    def test_switch_and_return_keep_optimizer_step_and_lr(self):
        model = ModelConfig(backbone="mobile_fcos", min_size=(96,), max_size=128)
        last = Path(self.config.output) / "checkpoints" / "last.pt"
        train(self.config, model)
        self.assertEqual(load_checkpoint(last)["step"], 2)
        train(replace(self.grouped, epochs=2), model, resume=Path("auto"))
        state = load_checkpoint(last)
        self.assertEqual((state["epoch"], state["step"]), (1, 4))
        self.assertTrue(state["optimizer"]["state"])
        expected_lr = self.config.base_lr * lr_factor(step=3, warmup_steps=1, total_steps=4)
        self.assertAlmostEqual(state["optimizer"]["param_groups"][0]["lr"], expected_lr)
        self.assertTrue(state["train_config"]["group_by_aspect"])
        train(replace(self.config, epochs=3), model, resume=Path("auto"))
        self.assertEqual(load_checkpoint(last)["step"], 6)

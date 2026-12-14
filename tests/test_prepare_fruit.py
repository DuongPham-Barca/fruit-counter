import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from fruit_counter.labels import CLASSES
from fruit_counter.prepare_coco import DatasetImage, write_dataset
from fruit_counter.prepare_open_images import select_boxes
from fruit_counter.split_fruit import SPLITS, split_fruit


class OpenImagesTests(unittest.TestCase):
    def test_converts_individual_fruit_boxes_and_filters_grouped_images(self):
        with tempfile.TemporaryDirectory() as directory:
            annotations = Path(directory) / "boxes.csv"
            annotations.write_text(
                "ImageID,LabelName,XMin,XMax,YMin,YMax,IsGroupOf,IsDepiction\n"
                "a,/m/0dj6p,0.2,0.6,0.3,0.5,0,0\n"
                "a,/m/0cyhj_,0,1,0,1,0,1\n"
                "a,/m/06z37_,0,1,0,1,0,0\n"
                "b,/m/014j1m,0.2,0.6,0.3,0.5,0,0\n"
                "b,/m/09qck,0.2,0.6,0.3,0.5,1,0\n"
                "c,/m/0dj6p,0.7,0.7,0.3,0.5,0,0\n",
                encoding="utf-8",
            )
            self.assertEqual(select_boxes(annotations), {"a": ["9 0.400000 0.400000 0.400000 0.200000"]})

    def test_merges_sources_and_removes_cross_split_flickr_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "image.jpg"
            source.write_bytes(b"image contents")
            open_images = DatasetImage(
                "val", "oi_a", ["9 0.4 0.4 0.4 0.2"], source.as_uri(),
                "CC BY", "https://www.flickr.com/photos/example/123/", "Open Images",
            )
            coco = DatasetImage(
                "train", "coco_a", ["0 0.4 0.4 0.4 0.2"], source.as_uri(),
                "CC BY", "https://farm1.staticflickr.com/9/123_unique.jpg", "COCO 2017",
            )
            output = root / "dataset"
            summary = write_dataset(output, [open_images, coco], CLASSES, workers=1)
            self.assertEqual(summary["splits"]["val"]["peach"], 1)
            self.assertEqual(summary["splits"]["train"]["images"], 0)
            self.assertEqual((output / "val/labels/oi_a.txt").read_text(), "9 0.4 0.4 0.4 0.2\n")

    def test_failed_image_download_creates_no_label_and_can_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "image.jpg"
            sample = DatasetImage("train", "oi_a", ["9 0.4 0.4 0.4 0.2"], source.as_uri(), "", "", "Open Images")
            output = root / "dataset"
            with patch("fruit_counter.prepare_coco.time.sleep"):
                with self.assertRaisesRegex(RuntimeError, "1 downloads failed"):
                    write_dataset(output, [sample], CLASSES, workers=1)
            self.assertFalse((output / "train/labels/oi_a.txt").exists())
            source.write_bytes(b"image contents")
            summary = write_dataset(output, [sample], CLASSES, workers=1)
            self.assertEqual(summary["splits"]["train"]["images"], 1)


class SplitFruitTests(unittest.TestCase):
    def test_balances_classes_and_removes_target_leakage_from_identical_images(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            output = Path(directory) / "split"
            for split in SPLITS:
                (source / split / "images").mkdir(parents=True)
                (source / split / "labels").mkdir()

            for index in range(20):
                folder = source / SPLITS[index % 3]
                Image.new("RGB", (8, 8), (10 * index,) * 3).save(folder / "images" / f"{index}.jpg")
                class_id = 0 if index < 10 else 7
                (folder / "labels" / f"{index}.txt").write_text(f"{class_id} 0.5 0.5 0.2 0.2\n")
            duplicate = source / "test" / "images" / "duplicate.jpg"
            duplicate.write_bytes((source / "train" / "images" / "0.jpg").read_bytes())
            (source / "test" / "labels" / "duplicate.txt").write_text("0 0.5 0.5 0.2 0.2\n")
            (source / "licenses.csv").write_text("split,file,license\ntrain,0,CC BY\n")

            summary = split_fruit(source, output)
            self.assertEqual(summary["duplicates_removed"], 1)
            self.assertTrue(duplicate.exists())
            assigned = {}
            for split, count in zip(SPLITS, (16, 2, 2), strict=True):
                stems = {path.stem for path in (output / split / "images").glob("*.jpg")}
                self.assertEqual(stems, {path.stem for path in (output / split / "labels").glob("*.txt")})
                self.assertEqual(len(stems), count)
                self.assertTrue(stems.isdisjoint(assigned))
                assigned.update(dict.fromkeys(stems, split))
                self.assertEqual(summary["splits"][split]["orange"], count // 2)
                self.assertEqual(summary["splits"][split]["mango"], count // 2)
            self.assertIn(f"{assigned['0']},0,CC BY", (output / "licenses.csv").read_text())
            with self.assertRaises(FileExistsError):
                split_fruit(source, output)

    def test_missing_label_does_not_publish_an_output(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            output = Path(directory) / "split"
            images = source / "train" / "images"
            images.mkdir(parents=True)
            Image.new("RGB", (8, 8)).save(images / "missing_label.jpg")
            with self.assertRaisesRegex(FileNotFoundError, "missing_label.txt"):
                split_fruit(source, output)
            self.assertFalse(output.exists())

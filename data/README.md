# Video data

No real conveyor footage is available yet. Keep raw videos under `data/raw/` locally;
the directory is ignored by Git. Split train, validation, and test by recording
session. Record each video's expected crossing counts by fruit.

## Public pretraining data

`PYTHONPATH=src python -m fruit_counter prepare-fruit` prepares the source dataset at
`data/datasets/fruit-10/` using the [project class IDs](../README.md#dataset).
`PYTHONPATH=src python -m fruit_counter split-fruit` pools the locally available image
and label pairs and creates `data/datasets/fruit-10-80-10-10/`. The split uses seed 42
by default and distributes images by their rarest annotated class to support class
coverage. Its `dataset.json` records the split counts and whether the source export
had a manifest. The split carries over source attribution when `licenses.csv` is
available. Both `data/datasets/` and `data/cache/` are ignored by Git.

- [COCO 2017](https://cocodataset.org/#download) supplies boxes for orange, apple,
  and banana. A stable split of `train2017` assigns images to train and validation.
  `val2017` images go to test. Images with crowd annotations for a target fruit are skipped.
- [Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html)
  supplies boxes for all ten classes using its published train, validation, and test splits.
  The exporter skips fruit depictions and images with target-fruit group boxes.
- When both sources contain the same Flickr photo ID, the exporter keeps the Open
  Images version. `licenses.csv` records each retained image's source and license.

Use a new output directory when changing the source split or rebuilding the combined
split after adding images. The public sources cover different label sets, so a fruit
visible in a COCO image can be unlabeled.
Use the same class IDs for conveyor footage and evaluate counting on held-out recording sessions.

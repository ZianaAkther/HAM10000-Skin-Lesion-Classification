"""Unit tests for data_pipeline/datasets.py, using a few tiny fake images (no dataset)."""

import os
import tempfile

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from data_pipeline.datasets import HAM10000Dataset
from data_pipeline.metadata import encode_metadata


def make_fake_images(folder, n):
    """Save n small coloured .jpg files and return a table with path and label columns."""
    rows = []
    for i in range(n):
        path = os.path.join(folder, f"img_{i}.jpg")
        Image.new("RGB", (60, 45), color=(40 * i, 100, 150)).save(path)
        rows.append({"path": path, "label": i % 7, "age": 50, "sex": "male", "localization": "back"})
    return pd.DataFrame(rows)


def test_image_only_item_has_correct_shape_type_and_label():
    with tempfile.TemporaryDirectory() as folder:
        df = make_fake_images(folder, 3)
        dataset = HAM10000Dataset(df, training=False)
        image, label = dataset[2]
        assert len(dataset) == 3
        assert image.shape == (3, 224, 224)
        assert image.dtype == torch.float32
        assert label.item() == 2 and label.dtype == torch.long


def test_validation_items_are_identical_every_time():
    with tempfile.TemporaryDirectory() as folder:
        dataset = HAM10000Dataset(make_fake_images(folder, 1), training=False)
        first_image, _ = dataset[0]
        second_image, _ = dataset[0]
        assert torch.equal(first_image, second_image)


def test_metadata_item_has_20_features():
    with tempfile.TemporaryDirectory() as folder:
        df = make_fake_images(folder, 2)
        dataset = HAM10000Dataset(df, training=True, metadata=encode_metadata(df))
        image, meta, label = dataset[0]
        assert image.shape == (3, 224, 224)
        assert meta.shape == (20,) and meta.dtype == torch.float32


def test_dataloader_makes_batches():
    with tempfile.TemporaryDirectory() as folder:
        dataset = HAM10000Dataset(make_fake_images(folder, 5), training=True)
        images, labels = next(iter(DataLoader(dataset, batch_size=4, shuffle=False)))
        assert images.shape == (4, 3, 224, 224)
        assert labels.tolist() == [0, 1, 2, 3]


if __name__ == "__main__":
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print(f"All {len(tests)} tests passed.")
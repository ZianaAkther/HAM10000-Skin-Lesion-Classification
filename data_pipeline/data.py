"""Load the official HAM10000 split with image paths and numeric labels.

Shared by all models, so every model trains and is tested on exactly the same data.
"""

import hashlib
import os

import pandas as pd

from data_pipeline.make_official_splits import OFFICIAL_SPLITS

IMAGE_FOLDERS = ("HAM10000_images_part_1", "HAM10000_images_part_2")


def find_images(data_dir):
    """Map every image_id to its .jpg path (uppercase folders only; lowercase ones are duplicates)."""
    image_paths = {}
    for folder in IMAGE_FOLDERS:
        folder_path = os.path.join(data_dir, folder)
        for fname in os.listdir(folder_path):
            if fname.endswith(".jpg"):
                image_paths[os.path.splitext(fname)[0]] = os.path.join(folder_path, fname)
    return image_paths


def load_official_splits(split_dir, image_paths, class_order, expected=OFFICIAL_SPLITS):
    """Return {"train": df, "val": df, "test": df}, each with 'path' and 'label' columns.

    Raises an error if a CSV is not the approved file, a lesion is in two splits,
    a diagnosis is unknown, or an image file is missing.
    """
    label_to_idx = {c: i for i, c in enumerate(class_order)}
    splits = {}
    for name, (n_images, _n_lesions, expected_sha) in expected.items():
        csv_path = os.path.join(split_dir, f"{name}.csv")
        with open(csv_path, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != expected_sha:
                raise ValueError(f"{name}.csv is not the official split file.")

        df = pd.read_csv(csv_path)
        if len(df) != n_images:
            raise ValueError(f"{name}.csv has {len(df)} rows, expected {n_images}.")
        df["path"] = df["image_id"].map(image_paths)
        df["label"] = df["dx"].map(label_to_idx)

        if df["label"].isna().any():
            raise ValueError(f"{name}.csv contains a diagnosis not in class_order.")
        if not df["path"].fillna("").map(os.path.isfile).all():
            raise FileNotFoundError(f"{name}.csv refers to image files that do not exist.")
        splits[name] = df

    train, val, test = (set(d["lesion_id"]) for d in splits.values())
    if (train & val) or (train & test) or (val & test):
        raise ValueError("A lesion appears in more than one split (leakage).")
    return splits


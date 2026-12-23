"""Unit tests for data_pipeline/data.py, using tiny fake CSVs and empty fake image files."""

import hashlib
import os
import tempfile

import pandas as pd

from data_pipeline.data import find_images, load_official_splits

CLASS_ORDER = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
GOOD_LESIONS = {"train": ["L1", "L2"], "val": ["L3"], "test": ["L4"]}


def make_fake_dataset(root, lesions_per_split):
    """Create empty fake .jpg files and fake split CSVs. Return (image_paths, split_dir, expected)."""
    image_root = os.path.join(root, "images")
    part_1 = os.path.join(image_root, "HAM10000_images_part_1")
    os.makedirs(part_1)
    os.makedirs(os.path.join(image_root, "HAM10000_images_part_2"))
    split_dir = os.path.join(root, "splits")
    os.makedirs(split_dir)

    expected = {}
    for name, lesion_ids in lesions_per_split.items():
        rows = []
        for lesion_id in lesion_ids:
            image_id = f"ISIC_{name}_{lesion_id}"
            open(os.path.join(part_1, image_id + ".jpg"), "wb").close()
            rows.append({"lesion_id": lesion_id, "image_id": image_id, "dx": "mel"})
        csv_path = os.path.join(split_dir, f"{name}.csv")
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        with open(csv_path, "rb") as f:
            expected[name] = (len(rows), len(lesion_ids), hashlib.sha256(f.read()).hexdigest())

    return find_images(image_root), split_dir, expected


def raises(error_type, function):
    """Return True if calling function() raises error_type."""
    try:
        function()
    except error_type:
        return True
    return False


def test_find_images_reads_both_folders_and_only_jpg_files():
    with tempfile.TemporaryDirectory() as root:
        make_fake_dataset(root, GOOD_LESIONS)
        image_root = os.path.join(root, "images")
        open(os.path.join(image_root, "HAM10000_images_part_2", "ISIC_extra.jpg"), "wb").close()
        open(os.path.join(image_root, "HAM10000_images_part_1", "notes.txt"), "wb").close()

        image_paths = find_images(image_root)
        assert len(image_paths) == 5
        assert "ISIC_extra" in image_paths
        assert "notes" not in image_paths


def test_valid_split_loads_with_paths_and_labels():
    with tempfile.TemporaryDirectory() as root:
        image_paths, split_dir, expected = make_fake_dataset(root, GOOD_LESIONS)
        splits = load_official_splits(split_dir, image_paths, CLASS_ORDER, expected)
        assert list(splits) == ["train", "val", "test"]
        assert len(splits["train"]) == 2
        assert (splits["train"]["label"] == CLASS_ORDER.index("mel")).all()
        assert splits["test"]["path"].map(os.path.isfile).all()


def test_wrong_fingerprint_is_rejected():
    with tempfile.TemporaryDirectory() as root:
        image_paths, split_dir, expected = make_fake_dataset(root, GOOD_LESIONS)
        expected["val"] = (expected["val"][0], expected["val"][1], "0" * 64)
        assert raises(ValueError, lambda: load_official_splits(split_dir, image_paths, CLASS_ORDER, expected))


def test_lesion_in_two_splits_is_rejected():
    with tempfile.TemporaryDirectory() as root:
        leaky = {"train": ["L1"], "val": ["L2"], "test": ["L1"]}
        image_paths, split_dir, expected = make_fake_dataset(root, leaky)
        assert raises(ValueError, lambda: load_official_splits(split_dir, image_paths, CLASS_ORDER, expected))


def test_missing_image_file_is_rejected():
    with tempfile.TemporaryDirectory() as root:
        image_paths, split_dir, expected = make_fake_dataset(root, GOOD_LESIONS)
        os.remove(image_paths["ISIC_test_L4"])
        assert raises(FileNotFoundError, lambda: load_official_splits(split_dir, image_paths, CLASS_ORDER, expected))


if __name__ == "__main__":
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print(f"All {len(tests)} tests passed.")

    
"""Test HOG split preparation with synthetic CSVs and images."""

from hashlib import sha256
import json
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.utils.validation import check_is_fitted

from data_pipeline.metadata import DEFAULT_CONFIG_PATH, load_config
from models import train_hog_svm
from models.hog_svm import build_hog_svm_pipeline, extract_hog_features


CLASS_ORDER = ("nv", "mel")
CSV_HEADER = "image_id,lesion_id,dx\n"


@pytest.fixture
def split_csv(tmp_path):
    path = tmp_path / "train.csv"
    path.write_text(CSV_HEADER + "002,lesion_b,mel\n001,lesion_a,nv\n", encoding="utf-8")
    return path


def test_build_image_index_uses_only_direct_jpg_files(tmp_path):
    first = tmp_path / "part_1"
    second = tmp_path / "part_2"
    nested = first / "nested.jpg"
    nested.mkdir(parents=True)
    second.mkdir()
    jpg = first / "001.jpg"
    uppercase_jpg = second / "002.JPG"
    for path in (jpg, uppercase_jpg, first / "ignored.png", nested / "nested.jpg", tmp_path / "outside.jpg"):
        path.touch()

    assert train_hog_svm.build_image_index([first, str(second)]) == {
        "001": jpg,
        "002": uppercase_jpg,
    }


def test_build_image_index_rejects_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="Image directory not found"):
        train_hog_svm.build_image_index([tmp_path / "missing"])


def test_build_image_index_rejects_file_as_directory(tmp_path):
    path = tmp_path / "file.jpg"
    path.touch()

    with pytest.raises(NotADirectoryError, match="not a directory"):
        train_hog_svm.build_image_index([path])


def test_build_image_index_rejects_duplicate_ids(tmp_path):
    first = tmp_path / "part_1"
    second = tmp_path / "part_2"
    for directory in (first, second):
        directory.mkdir()
        (directory / "001.jpg").touch()

    with pytest.raises(ValueError, match="Duplicate image ID '001'"):
        train_hog_svm.build_image_index([first, second])


def test_load_split_preserves_row_order_and_strings(split_csv):
    split = train_hog_svm.load_split(split_csv, CLASS_ORDER)

    assert split["image_id"].tolist() == ["002", "001"]
    assert split["lesion_id"].tolist() == ["lesion_b", "lesion_a"]
    assert split["dx"].tolist() == ["mel", "nv"]


@pytest.mark.parametrize("column", ["image_id", "lesion_id", "dx"])
def test_load_split_rejects_missing_required_column(tmp_path, column):
    columns = ["image_id", "lesion_id", "dx"]
    columns.remove(column)
    path = tmp_path / "split.csv"
    path.write_text(",".join(columns) + "\nvalue,value\n", encoding="utf-8")

    with pytest.raises(ValueError, match=f"missing columns: {column}"):
        train_hog_svm.load_split(path, CLASS_ORDER)


@pytest.mark.parametrize(
    ("content", "message"),
    [("", "is empty"), (CSV_HEADER, "has no data rows")],
    ids=["empty", "header-only"],
)
def test_load_split_rejects_empty_csv(tmp_path, content, message):
    path = tmp_path / "split.csv"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        train_hog_svm.load_split(path, CLASS_ORDER)


@pytest.mark.parametrize("column", ["image_id", "lesion_id", "dx"])
@pytest.mark.parametrize("value", ["", "   "], ids=["missing", "whitespace"])
def test_load_split_rejects_missing_or_blank_values(tmp_path, column, value):
    row = {"image_id": "001", "lesion_id": "lesion_a", "dx": "nv"}
    row[column] = value
    path = tmp_path / "split.csv"
    path.write_text(CSV_HEADER + ",".join(row.values()) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=f"missing or blank {column}"):
        train_hog_svm.load_split(path, CLASS_ORDER)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ("001,lesion_a,nv\n001,lesion_b,mel\n", "duplicate image ID '001'"),
        ("001,lesion_a,unexpected\n", "unknown diagnoses: unexpected"),
    ],
    ids=["duplicate-id", "unknown-diagnosis"],
)
def test_load_split_rejects_invalid_records(tmp_path, rows, message):
    path = tmp_path / "split.csv"
    path.write_text(CSV_HEADER + rows, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        train_hog_svm.load_split(path, CLASS_ORDER)


def test_extract_split_features_preserves_csv_order(split_csv, tmp_path, monkeypatch):
    split = train_hog_svm.load_split(split_csv, CLASS_ORDER)
    index = {image_id: tmp_path / f"{image_id}.jpg" for image_id in ("001", "002")}

    def fake_extract(path):
        return np.full(8100, int(path.stem), dtype=np.float32)

    monkeypatch.setattr(train_hog_svm, "extract_hog_features", fake_extract)

    features, labels = train_hog_svm.extract_split_features(split, index)

    assert features.shape == (2, 8100)
    assert features.dtype == np.float32
    assert labels.tolist() == ["mel", "nv"]
    np.testing.assert_array_equal(features[0], np.full(8100, 2, dtype=np.float32))
    np.testing.assert_array_equal(features[1], np.full(8100, 1, dtype=np.float32))


def test_extract_split_features_checks_missing_ids_before_extraction(
    split_csv, tmp_path, monkeypatch
):
    split = train_hog_svm.load_split(split_csv, CLASS_ORDER)

    def unexpected_extract(path):
        pytest.fail(f"Extraction started before all IDs were checked: {path}")

    monkeypatch.setattr(train_hog_svm, "extract_hog_features", unexpected_extract)

    with pytest.raises(FileNotFoundError, match="missing 1 split image ID.*001"):
        train_hog_svm.extract_split_features(split, {"002": tmp_path / "002.jpg"})


def test_extract_split_features_propagates_extraction_error(split_csv, tmp_path, monkeypatch):
    split = train_hog_svm.load_split(split_csv, CLASS_ORDER)
    index = {image_id: tmp_path / f"{image_id}.jpg" for image_id in ("001", "002")}
    failure = OSError("Could not read image 001.jpg")

    def fake_extract(path):
        if path == index["001"]:
            raise failure
        return np.ones(8100, dtype=np.float32)

    monkeypatch.setattr(train_hog_svm, "extract_hog_features", fake_extract)

    with pytest.raises(OSError) as error:
        train_hog_svm.extract_split_features(split, index)

    assert error.value is failure


def test_extract_split_features_matches_real_hog_rows(split_csv, tmp_path):
    with Image.new("L", (128, 128), color=120) as image:
        image.save(tmp_path / "001.jpg")
    gradient = np.tile(np.arange(128, dtype=np.uint8), (128, 1))
    with Image.fromarray(gradient) as image:
        image.save(tmp_path / "002.jpg")

    index = train_hog_svm.build_image_index([tmp_path])
    split = train_hog_svm.load_split(split_csv, CLASS_ORDER)
    features, labels = train_hog_svm.extract_split_features(split, index)

    assert labels.tolist() == ["mel", "nv"]
    assert not np.array_equal(features[0], features[1])
    np.testing.assert_array_equal(features[0], extract_hog_features(index["002"]))
    np.testing.assert_array_equal(features[1], extract_hog_features(index["001"]))


@pytest.fixture
def frozen_config_lf():
    return DEFAULT_CONFIG_PATH.read_bytes().replace(b"\r\n", b"\n")


@pytest.fixture
def write_official_splits(tmp_path, monkeypatch):
    def write(train_rows, validation_rows):
        paths = (tmp_path / "train.csv", tmp_path / "val.csv")
        expected = {}
        for name, path, rows in zip(("train", "validation"), paths, (train_rows, validation_rows)):
            content = CSV_HEADER + "".join(",".join(row) + "\n" for row in rows)
            path.write_bytes(content.encode("utf-8"))
            expected[name] = (len(rows), sha256(path.read_bytes()).hexdigest())
        monkeypatch.setattr(train_hog_svm, "OFFICIAL_SPLITS", expected)
        return paths, expected

    return write


@pytest.fixture
def artifact_inputs(tmp_path):
    labels = np.repeat(load_config()["class_order"], 2)
    features = np.arange(2 * len(labels), dtype=np.float32).reshape(-1, 2)
    pipeline = build_hog_svm_pipeline().fit(features, labels)
    validation = features[:2] + 0.5
    return (
        tmp_path / "hog_svm.joblib",
        tmp_path / "validation_results.json",
        pipeline,
        {"stage_seconds": {}},
        validation,
        pipeline.predict(validation),
    )


@pytest.mark.parametrize("line_ending", [b"\n", b"\r\n"], ids=["lf", "crlf"])
def test_verify_config_accepts_original_content(tmp_path, frozen_config_lf, line_ending):
    path = tmp_path / "config.json"
    path.write_bytes(frozen_config_lf.replace(b"\n", line_ending))

    assert train_hog_svm._verify_config(path) == train_hog_svm.OFFICIAL_CONFIG_SHA256


def test_verify_config_rejects_altered_content(tmp_path, frozen_config_lf):
    path = tmp_path / "config.json"
    altered = frozen_config_lf + b" "
    path.write_bytes(altered)

    with pytest.raises(ValueError, match="Preprocessing config SHA-256 mismatch") as error:
        train_hog_svm._verify_config(path)

    assert str(path) in str(error.value)
    assert train_hog_svm.OFFICIAL_CONFIG_SHA256 in str(error.value)
    assert sha256(altered).hexdigest() in str(error.value)


def test_load_official_splits_accepts_verified_files(write_official_splits):
    paths, _ = write_official_splits(
        [("002", "t2", "mel"), ("001", "t1", "nv")],
        [("004", "v2", "mel"), ("003", "v1", "nv")],
    )

    splits = train_hog_svm._load_official_splits(*paths, CLASS_ORDER)

    assert splits["train"]["image_id"].tolist() == ["002", "001"]
    assert splits["validation"]["image_id"].tolist() == ["004", "003"]


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("hash", "Official validation CSV SHA-256 mismatch"),
        ("count", "Expected 3 validation rows, got 2"),
        ("class", "validation split is missing diagnoses: mel"),
        ("image", "overlap on 1 image_id"),
        ("lesion", "overlap on 1 lesion_id"),
    ],
)
def test_load_official_splits_rejects_invalid_pair(write_official_splits, problem, message):
    train = [("001", "t1", "nv"), ("002", "t2", "mel")]
    validation = [("003", "v1", "nv"), ("004", "v2", "mel")]
    if problem == "class":
        validation[1] = ("004", "v2", "nv")
    elif problem == "image":
        validation[0] = ("001", "v1", "nv")
    elif problem == "lesion":
        validation[0] = ("003", "t1", "nv")
    paths, expected = write_official_splits(train, validation)
    count, digest = expected["validation"]
    if problem == "hash":
        expected["validation"] = (count, "0" * 64)
    elif problem == "count":
        expected["validation"] = (count + 1, digest)

    with pytest.raises(ValueError, match=message):
        train_hog_svm._load_official_splits(*paths, CLASS_ORDER)


def test_smoke_sampling_is_deterministic_unique_and_in_csv_order():
    split = pd.DataFrame({"dx": ["mel", "nv"] * 6, "image_id": range(12)})

    sample = train_hog_svm._sample_split(split, 3, "Training")

    pd.testing.assert_frame_equal(sample, train_hog_svm._sample_split(split, 3, "Training"))
    assert sample["dx"].value_counts().to_dict() == {"mel": 3, "nv": 3}
    assert sample["image_id"].is_unique
    assert sample.index.is_monotonic_increasing


def test_smoke_sampling_rejects_insufficient_class_records():
    split = pd.DataFrame({"dx": ["mel", "nv", "nv"]})

    with pytest.raises(ValueError, match="Training needs 2 images per diagnosis.*mel"):
        train_hog_svm._sample_split(split, 2, "Training")


def test_validation_metrics_follow_configured_class_order():
    order = ["nv", "mel", "bkl"]
    labels = np.array(["nv", "nv", "nv", "mel", "mel", "bkl"])
    predictions = np.array(["nv", "nv", "mel", "nv", "mel", "nv"])

    metrics = train_hog_svm._validation_metrics(labels, predictions, order)

    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["macro_f1"] == pytest.approx((4 / 7 + 1 / 2) / 3)
    assert metrics["balanced_accuracy"] == pytest.approx(7 / 18)
    assert list(metrics["per_class_recall"]) == order
    assert metrics["per_class_recall"] == pytest.approx({"nv": 2 / 3, "mel": 1 / 2, "bkl": 0})
    assert metrics["confusion_matrix"] == [[2, 1, 0], [1, 1, 0], [1, 0, 0]]


def test_save_artifacts_writes_report_and_reloadable_model(artifact_inputs):
    model_path, report_path, _, _, validation, expected = artifact_inputs

    train_hog_svm._save_artifacts(*artifact_inputs)

    np.testing.assert_array_equal(joblib.load(model_path).predict(validation), expected)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["stage_seconds"]["model_save_and_reload"] >= 0


@pytest.mark.parametrize("existing_index", [0, 1], ids=["model", "report"])
def test_save_artifacts_refuses_to_overwrite_existing_file(artifact_inputs, existing_index):
    existing = artifact_inputs[existing_index]
    other = artifact_inputs[1 - existing_index]
    existing.write_bytes(b"keep this file")

    with pytest.raises(FileExistsError):
        train_hog_svm._save_artifacts(*artifact_inputs)

    assert existing.read_bytes() == b"keep this file"
    assert not other.exists()


@pytest.mark.parametrize("stage", ["dump", "reload", "report"])
def test_save_artifacts_cleans_up_failed_attempt(artifact_inputs, monkeypatch, stage):
    model_path, report_path, *_ = artifact_inputs
    existing = model_path.parent / "existing.txt"
    existing.write_bytes(b"preserve")

    def fail_write(value, output, **kwargs):
        output.write(b"partial" if stage == "dump" else "partial")
        raise OSError("simulated artifact failure")

    def fail_reload(path):
        assert path.is_file()
        raise OSError("simulated artifact failure")

    if stage == "dump":
        monkeypatch.setattr(train_hog_svm.joblib, "dump", fail_write)
    elif stage == "reload":
        monkeypatch.setattr(train_hog_svm.joblib, "load", fail_reload)
    else:
        monkeypatch.setattr(train_hog_svm.json, "dump", fail_write)

    with pytest.raises(OSError, match="simulated artifact failure"):
        train_hog_svm._save_artifacts(*artifact_inputs)

    assert not model_path.exists()
    assert not report_path.exists()
    assert existing.read_bytes() == b"preserve"


def test_main_full_mode_with_synthetic_features(tmp_path, monkeypatch, write_official_splits):
    config = load_config()
    classes = config["class_order"]
    train = [(f"train_{i}", f"t{i}", label) for i, label in enumerate(classes * 2)]
    validation = [(f"val_{i}", f"v{i}", label) for i, label in enumerate(classes)]
    paths, expected = write_official_splits(train, validation)
    training_features = np.arange(2 * len(train), dtype=np.float32).reshape(-1, 2)
    validation_features = np.arange(2 * len(validation), dtype=np.float32).reshape(-1, 2) + 100
    features_by_id = {
        row[0]: features
        for row, features in zip(train + validation, np.vstack([training_features, validation_features]))
    }
    image_index = {image_id: tmp_path / f"{image_id}.jpg" for image_id in features_by_id}
    monkeypatch.setattr(train_hog_svm, "build_image_index", lambda directories: image_index)
    monkeypatch.setattr(
        train_hog_svm,
        "extract_split_features",
        lambda split, index: (
            np.stack([features_by_id[index[image_id].stem] for image_id in split["image_id"]]),
            split["dx"].to_numpy(dtype=str),
        ),
    )

    load_split = train_hog_svm.load_split
    loaded_paths = []

    def record_load(path, class_order):
        assert path in paths
        loaded_paths.append(path)
        return load_split(path, class_order)

    monkeypatch.setattr(train_hog_svm, "load_split", record_load)
    output_dir = tmp_path / "outputs"
    monkeypatch.setattr(sys, "argv", [
        "train_hog_svm", "--train-csv", str(paths[0]), "--val-csv", str(paths[1]),
        "--image-dirs", str(tmp_path), "--output-dir", str(output_dir), "--mode", "full",
    ])

    train_hog_svm.main()

    assert loaded_paths == list(paths)
    model_path = output_dir / "full" / "hog_svm.joblib"
    report_path = output_dir / "full" / "validation_results.json"
    assert model_path.is_file() and report_path.is_file()
    pipeline = joblib.load(model_path)
    check_is_fitted(pipeline)
    scaler = pipeline.named_steps["scaler"]
    np.testing.assert_allclose(scaler.mean_, training_features.mean(axis=0))
    assert scaler.n_samples_seen_ == len(train)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["mode"] == "full" and report["seed"] == 42
    assert report["sample_counts"] == {"train": len(train), "validation": len(validation)}
    assert report["per_class_sample_counts"] == {
        "train": dict.fromkeys(classes, 2), "validation": dict.fromkeys(classes, 1),
    }
    assert report["class_order"] == classes
    assert report["class_weights"] == config["class_weights"]
    assert report["official_split_sha256"] == {name: digest for name, (_, digest) in expected.items()}
    assert report["preprocessing_config_sha256"] == train_hog_svm.OFFICIAL_CONFIG_SHA256
    assert report["preprocessing_config_sha256_normalization"] == "CRLF-to-LF"
    assert report["hog_settings"] == {
        "image_size": [128, 128], "image_mode": "L", "resampling": "LANCZOS",
        "orientations": 9, "pixels_per_cell": [8, 8], "cells_per_block": [2, 2],
        "block_norm": "L2-Hys", "feature_dim": 8100,
        "feature_vector": True, "visualize": False, "transform_sqrt": False,
    }
    assert report["svm_settings"] == pipeline.named_steps["svc"].get_params()
    assert {"image_indexing", "training", "validation", "model_save_and_reload"} <= report["stage_seconds"].keys()
    assert {
        "python", "numpy", "pandas", "Pillow", "scipy", "scikit-image", "scikit-learn", "joblib",
    } <= report["versions"].keys()
    metrics = report["validation_metrics"]
    assert {"accuracy", "macro_f1", "balanced_accuracy", "per_class_recall", "confusion_matrix"} <= metrics.keys()
    assert np.asarray(metrics["confusion_matrix"]).sum() == len(validation)

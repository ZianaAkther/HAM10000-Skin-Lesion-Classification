"""Train and validate the HAM10000 HOG-SVM on the official splits."""

import argparse
from collections.abc import Mapping, Sequence
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from platform import python_version
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from data_pipeline.metadata import DEFAULT_CONFIG_PATH, load_config
from models import hog_svm
from models.hog_svm import HOG_FEATURE_DIM, extract_hog_features


def build_image_index(image_dirs: Sequence[str | Path]) -> dict[str, Path]:
    """Index .jpg files directly inside the supplied directories by filename stem."""
    image_index: dict[str, Path] = {}
    for directory in image_dirs:
        image_dir = Path(directory)
        if not image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {image_dir}")
        if not image_dir.is_dir():
            raise NotADirectoryError(f"Image path is not a directory: {image_dir}")
        for path in image_dir.iterdir():
            if path.suffix.lower() != ".jpg" or not path.is_file():
                continue
            image_id = path.stem
            if image_id in image_index:
                raise ValueError(
                    f"Duplicate image ID {image_id!r}: '{image_index[image_id]}' and '{path}'."
                )
            image_index[image_id] = path
    return image_index


def load_split(csv_path: str | Path, class_order: Sequence[str]) -> pd.DataFrame:
    """Read and validate split rows in their original CSV order."""
    required_columns = ("image_id", "lesion_id", "dx")
    try:
        split = pd.read_csv(csv_path, dtype={column: str for column in required_columns})
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"Split CSV is empty: {csv_path}") from error

    missing_columns = set(required_columns) - set(split.columns)
    if missing_columns:
        raise ValueError(f"Split '{csv_path}' is missing columns: {', '.join(sorted(missing_columns))}.")
    if split.empty:
        raise ValueError(f"Split CSV has no data rows: {csv_path}")
    for column in required_columns:
        values = split[column]
        if values.isna().any() or values.str.strip().eq("").any():
            raise ValueError(f"Split '{csv_path}' contains missing or blank {column} values.")

    duplicate_ids = split["image_id"].duplicated()
    if duplicate_ids.any():
        duplicate_id = split.loc[duplicate_ids, "image_id"].iloc[0]
        raise ValueError(f"Split '{csv_path}' contains duplicate image ID {duplicate_id!r}.")
    unknown_labels = set(split["dx"]) - set(class_order)
    if unknown_labels:
        raise ValueError(f"Split '{csv_path}' contains unknown diagnoses: {', '.join(sorted(unknown_labels))}.")
    return split


def extract_split_features(
    split_df: pd.DataFrame, image_index: Mapping[str, Path]
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a float32 HOG matrix and aligned diagnosis labels from a loaded split."""
    image_ids = split_df["image_id"].tolist()
    missing_ids = [image_id for image_id in image_ids if image_id not in image_index]
    if missing_ids:
        examples = ", ".join(missing_ids[:5])
        raise FileNotFoundError(
            f"Image index is missing {len(missing_ids)} split image ID(s). First IDs: {examples}."
        )

    features = np.empty((len(image_ids), HOG_FEATURE_DIM), dtype=np.float32)
    for row, image_id in enumerate(image_ids):
        features[row] = extract_hog_features(image_index[image_id])
    return features, split_df["dx"].to_numpy(dtype=str)


SEED = 42
OFFICIAL_CONFIG_SHA256 = "700ce1290c7a976b5677c8d6430f8251a188d35eb759f1d470e0acd3f3c961aa"
OFFICIAL_SPLITS = {
    "train": (7004, "c961f9f4804f7c8db88d8256b4a1a880588c497f0eba4188277521336df4d2c6"),
    "validation": (1506, "d73f44ac6dab12422955f030b8a7d035f80d83081a702d575745f0380f2b4392"),
}


def _verify_config(config_path: Path) -> str:
    """Verify the frozen config after normalizing CRLF line endings to LF."""
    normalized = config_path.read_bytes().replace(b"\r\n", b"\n")
    actual_hash = sha256(normalized).hexdigest()
    if actual_hash != OFFICIAL_CONFIG_SHA256:
        raise ValueError(
            f"Preprocessing config SHA-256 mismatch for '{config_path}'. "
            f"Expected {OFFICIAL_CONFIG_SHA256}, got normalized SHA-256 {actual_hash}."
        )
    return actual_hash


def _load_official_splits(
    train_csv: Path, val_csv: Path, class_order: Sequence[str]
) -> dict[str, pd.DataFrame]:
    """Verify the approved CSVs and check coverage and separation."""
    paths = {"train": train_csv, "validation": val_csv}
    for name, path in paths.items():
        _, expected_hash = OFFICIAL_SPLITS[name]
        actual_hash = sha256(path.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(
                f"Official {name} CSV SHA-256 mismatch for '{path}'. "
                f"Expected {expected_hash}, got {actual_hash}."
            )

    splits = {name: load_split(path, class_order) for name, path in paths.items()}
    for name, split in splits.items():
        expected_count, _ = OFFICIAL_SPLITS[name]
        if len(split) != expected_count:
            raise ValueError(f"Expected {expected_count:,} {name} rows, got {len(split):,}.")
        missing = set(class_order) - set(split["dx"])
        if missing:
            raise ValueError(f"The {name} split is missing diagnoses: {', '.join(sorted(missing))}.")

    for column in ("image_id", "lesion_id"):
        overlap = set(splits["train"][column]) & set(splits["validation"][column])
        if overlap:
            raise ValueError(f"Train and validation overlap on {len(overlap):,} {column} values.")
    return splits


def _sample_split(split: pd.DataFrame, per_class: int, name: str) -> pd.DataFrame:
    """Draw a seeded subset without replacement and keep CSV row order."""
    counts = split["dx"].value_counts()
    too_small = counts[counts < per_class]
    if not too_small.empty:
        raise ValueError(f"{name} needs {per_class} images per diagnosis for smoke mode; found {too_small.to_dict()}.")
    return (
        split.groupby("dx", sort=False)
        .sample(n=per_class, replace=False, random_state=SEED)
        .sort_index()
    )


def _validation_metrics(
    labels: np.ndarray, predictions: np.ndarray, class_order: Sequence[str]
) -> dict:
    """Return validation metrics with class-specific results in config order."""
    recalls = recall_score(labels, predictions, labels=class_order, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=class_order, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "per_class_recall": dict(zip(class_order, recalls.tolist())),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=class_order).tolist(),
    }


def _save_artifacts(
    model_path: Path,
    report_path: Path,
    pipeline: Pipeline,
    report: dict,
    validation_features: np.ndarray,
    predictions: np.ndarray,
) -> None:
    """Write new artifacts and check that the saved pipeline predicts identically."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        start = perf_counter()
        with model_path.open("xb") as output:
            created.append(model_path)
            joblib.dump(pipeline, output)
        restored = joblib.load(model_path)
        if not np.array_equal(restored.predict(validation_features), predictions):
            raise RuntimeError("Reloaded HOG-SVM predictions differ from the original predictions.")
        report["stage_seconds"]["model_save_and_reload"] = perf_counter() - start
        with report_path.open("x", encoding="utf-8") as output:
            created.append(report_path)
            json.dump(report, output, indent=2, allow_nan=False)
            output.write("\n")
    except (Exception, KeyboardInterrupt):
        for path in created:
            path.unlink(missing_ok=True)
        raise


def main() -> None:
    """Run the approved HOG-SVM training and validation workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--val-csv", type=Path, required=True)
    parser.add_argument("--image-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    args = parser.parse_args()

    output_dir = args.output_dir / args.mode
    model_path = output_dir / "hog_svm.joblib"
    report_path = output_dir / "validation_results.json"
    for path in (model_path, report_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Output already exists: {path}. Choose a different output directory.")

    timings = {}
    start = perf_counter()
    config_hash = _verify_config(args.config)
    config = load_config(args.config)
    pipeline = hog_svm.build_hog_svm_pipeline(args.config)
    class_order = config["class_order"]
    splits = _load_official_splits(args.train_csv, args.val_csv, class_order)
    scope = "Engineering verification only" if args.mode == "smoke" else "Full validation"
    if args.mode == "smoke":
        splits["train"] = _sample_split(splits["train"], 20, "Training")
        splits["validation"] = _sample_split(splits["validation"], 10, "Validation")
    timings["split_verification_and_selection"] = perf_counter() - start
    print(f"{args.mode} mode | {scope}.", flush=True)

    print("Indexing images...", flush=True)
    start = perf_counter()
    image_index = build_image_index(args.image_dirs)
    required_ids = set(splits["train"]["image_id"]) | set(splits["validation"]["image_id"])
    missing = sorted(required_ids - image_index.keys())
    if missing:
        raise FileNotFoundError(f"Missing {len(missing):,} selected image IDs. First IDs: {', '.join(missing[:5])}.")
    timings["image_indexing"] = perf_counter() - start
    print(f"Indexed {len(image_index):,} images; all {len(required_ids):,} selected images found.", flush=True)

    prepared = {}
    for name, split in splits.items():
        print(f"Extracting {name} HOG features for {len(split):,} images...", flush=True)
        start = perf_counter()
        prepared[name] = extract_split_features(split, image_index)
        timings[f"{name}_feature_extraction"] = perf_counter() - start
        print(f"Finished {name} feature extraction in {timings[f'{name}_feature_extraction']:.2f}s.", flush=True)
    train_features, train_labels = prepared["train"]
    val_features, val_labels = prepared["validation"]

    print("Fitting the pipeline on training features...", flush=True)
    start = perf_counter()
    pipeline.fit(train_features, train_labels)
    timings["training"] = perf_counter() - start
    print(f"Finished training in {timings['training']:.2f}s.", flush=True)

    print("Predicting and scoring the validation split...", flush=True)
    start = perf_counter()
    predictions = pipeline.predict(val_features)
    metrics = _validation_metrics(val_labels, predictions, class_order)
    timings["validation"] = perf_counter() - start
    print(f"Finished validation in {timings['validation']:.2f}s.", flush=True)

    svc = pipeline.named_steps["svc"]
    report = {
        "mode": args.mode,
        "scope": scope,
        "seed": SEED,
        "sample_counts": {name: len(split) for name, split in splits.items()},
        "per_class_sample_counts": {
            name: {label: int(split["dx"].eq(label).sum()) for label in class_order}
            for name, split in splits.items()
        },
        "official_split_sha256": {name: details[1] for name, details in OFFICIAL_SPLITS.items()},
        "preprocessing_config_sha256": config_hash,
        "preprocessing_config_sha256_normalization": "CRLF-to-LF",
        "class_order": class_order,
        "class_weights": svc.class_weight,
        "hog_settings": {
            "image_size": hog_svm.HOG_IMAGE_SIZE,
            "image_mode": "L",
            "resampling": "LANCZOS",
            "orientations": hog_svm.HOG_ORIENTATIONS,
            "pixels_per_cell": hog_svm.HOG_PIXELS_PER_CELL,
            "cells_per_block": hog_svm.HOG_CELLS_PER_BLOCK,
            "block_norm": hog_svm.HOG_BLOCK_NORM,
            "feature_dim": HOG_FEATURE_DIM,
            "feature_vector": True,
            "visualize": False,
            "transform_sqrt": False,
        },
        "svm_settings": svc.get_params(),
        "validation_metrics": metrics,
        "stage_seconds": timings,
        "versions": {
            "python": python_version(),
            **{
                package: version(package)
                for package in ("numpy", "pandas", "Pillow", "scipy", "scikit-image", "scikit-learn", "joblib")
            },
        },
    }
    _save_artifacts(model_path, report_path, pipeline, report, val_features, predictions)
    print(f"Saved model and validation report to {output_dir}. Reloaded predictions match.", flush=True)


if __name__ == "__main__":
    main()

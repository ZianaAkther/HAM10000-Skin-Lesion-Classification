"""Evaluate the saved HOG-SVM on one official split. Run validation first."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report

from data_pipeline.make_official_splits import OFFICIAL_SPLITS
from data_pipeline.metadata import DEFAULT_CONFIG_PATH, load_config
from models.train_hog_svm import (
    _validation_metrics, _verify_config, build_image_index, extract_split_features, load_split,
)

REFERENCE = {
    "accuracy": 0.6440903054448871,
    "macro_f1": 0.26806898626867215,
    "balanced_accuracy": 0.26730544890707264,
}


def check_validation(metrics):
    for name, expected in REFERENCE.items():
        if not math.isclose(metrics[name], expected, abs_tol=1e-12, rel_tol=0):
            raise ValueError(f"Validation {name}: expected {expected}, got {metrics[name]}")


def score_split(pipeline, frame, image_index, classes):
    features, labels = extract_split_features(frame, image_index)
    predicted = pipeline.predict(features)
    metrics = _validation_metrics(labels, predicted, classes)
    report = classification_report(labels, predicted, labels=classes, output_dict=True, zero_division=0)
    metrics["per_class"] = {label: report[label] for label in classes}
    rows = pd.DataFrame({"image_id": frame["image_id"], "true": labels, "pred": predicted})
    return metrics, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("artifacts/hog_svm/hog_svm.joblib"))
    parser.add_argument("--data-dir", type=Path, required=True, help="Parent of uppercase HAM10000 image folders")
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output-dir", type=Path, required=True, help="Same results root for both runs")
    args = parser.parse_args()

    _verify_config(DEFAULT_CONFIG_PATH)
    classes = load_config()["class_order"]
    with args.model.open("rb") as stream:
        model_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if args.split == "test":
        prior = args.output_dir / "validation" / "model1_val_metrics.json"
        if not prior.is_file():
            raise ValueError("Run validation successfully in this output directory first.")
        validation = json.loads(prior.read_text(encoding="utf-8"))
        if (validation["model_sha256"] != model_hash or validation["split"] != "val"
                or validation["split_sha256"] != OFFICIAL_SPLITS["val"][2]):
            raise ValueError("Validation report does not match this model and official split.")
        check_validation(validation)

    csv = args.split_dir / f"{args.split}.csv"
    count, _, digest = OFFICIAL_SPLITS[args.split]
    if hashlib.sha256(csv.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Official split SHA-256 mismatch: {csv}")
    frame = load_split(csv, classes)
    if len(frame) != count:
        raise ValueError(f"Expected {count} images, got {len(frame)}")
    output = args.output_dir / ("validation" if args.split == "val" else "test")
    if output.exists():
        raise FileExistsError(f"Evaluation directory already exists: {output}")
    index = build_image_index([args.data_dir / f"HAM10000_images_part_{i}" for i in (1, 2)])
    pipeline = joblib.load(args.model)
    if list(pipeline.classes_) != classes:
        raise ValueError("Model classes differ from the frozen config.")
    output.mkdir(parents=True, exist_ok=False)
    metrics, rows = score_split(pipeline, frame, index, classes)
    if args.split == "val":
        check_validation(metrics)
    metrics.update(split=args.split, split_sha256=digest, model_sha256=model_hash,
                   n_images=count, class_order=classes)
    rows.to_csv(output / f"model1_{args.split}_predictions.csv", index=False)
    # Publish the validation gate only after predictions have been written.
    report = output / f"model1_{args.split}_metrics.json"
    temporary = report.with_suffix(".tmp")
    temporary.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(report)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

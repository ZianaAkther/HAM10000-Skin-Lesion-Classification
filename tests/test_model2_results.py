"""Consistency tests for the saved Model 2 evaluation outputs in results/model2/.

Every number in model2_{val,test}_metrics.json is recomputed from the per-image rows in
model2_{val,test}_predictions.csv. If they agree, the metrics really come from those
predictions. Nothing is re-evaluated: no model, no images, no test-set run.
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

from data_pipeline.metadata import load_config

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "model2")


def load_outputs(split):
    with open(os.path.join(RESULTS_DIR, f"model2_{split}_metrics.json")) as f:
        metrics = json.load(f)
    predictions = pd.read_csv(os.path.join(RESULTS_DIR, f"model2_{split}_predictions.csv"))
    return metrics, predictions


def check_split(split):
    metrics, predictions = load_outputs(split)
    classes = metrics["class_order"]
    labels = list(range(len(classes)))

    # 1. One row per image, every image once
    assert metrics["split"] == split
    assert len(predictions) == metrics["n_images"]
    assert predictions["image_id"].is_unique

    # 2. Each row agrees with itself: probabilities sum to 1, pred = most likely class
    probs = predictions[[f"prob_{c}" for c in classes]].to_numpy()
    y_true = predictions["true"].map(classes.index).to_numpy()
    y_pred = predictions["pred"].map(classes.index).to_numpy()
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
    assert (probs.argmax(axis=1) == y_pred).all()
    assert np.allclose(probs.max(axis=1), predictions["confidence"], atol=1e-6)

    # 3. The headline metrics, recomputed from the rows
    assert np.isclose(accuracy_score(y_true, y_pred), metrics["accuracy"])
    assert np.isclose(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0), metrics["macro_f1"])
    assert np.isclose(balanced_accuracy_score(y_true, y_pred), metrics["balanced_accuracy"])

    # 4. Per-class precision / recall / F1 / support, and the confusion matrix
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    for i, name in enumerate(classes):
        saved = metrics["per_class"][name]
        assert np.isclose(precision[i], saved["precision"])
        assert np.isclose(recall[i], saved["recall"])
        assert np.isclose(f1[i], saved["f1-score"])
        assert support[i] == saved["support"]
    assert confusion_matrix(y_true, y_pred, labels=labels).tolist() == metrics["confusion_matrix"]


def test_val_outputs_are_consistent():
    check_split("val")


def test_test_outputs_are_consistent():
    check_split("test")


def test_both_splits_come_from_the_same_checkpoint_and_class_order():
    val_metrics, val_predictions = load_outputs("val")
    test_metrics, test_predictions = load_outputs("test")
    assert val_metrics["checkpoint_epoch"] == test_metrics["checkpoint_epoch"] == 20
    assert val_metrics["class_order"] == test_metrics["class_order"] == load_config()["class_order"]
    # validation and test images never overlap
    assert not set(val_predictions["image_id"]) & set(test_predictions["image_id"])


if __name__ == "__main__":
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print(f"All {len(tests)} tests passed.")
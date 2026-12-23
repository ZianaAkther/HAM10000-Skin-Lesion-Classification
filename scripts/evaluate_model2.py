"""Evaluate a trained Model 2 checkpoint on one split (validation or test).

Run from the repository root, for example on Kaggle:
    python -m scripts.evaluate_model2 --checkpoint path/to/model2_resnet18_best.pt \
        --data-dir DATA_DIR --split-dir /kaggle/working/splits --output-dir /kaggle/working/eval --split val

Run --split val first: it must reproduce the validation macro F1 stored in the checkpoint.
Run --split test ONCE, only after every training decision is final.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
import torch
import torchvision
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader

from data_pipeline.data import find_images, load_official_splits
from data_pipeline.datasets import HAM10000Dataset
from data_pipeline.metadata import load_config
from models.resnet18 import build_resnet18
from training.engine import evaluate


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Model 2 on the validation or test split.")
    parser.add_argument("--checkpoint", required=True, help="path to model2_resnet18_best.pt")
    parser.add_argument("--data-dir", required=True, help="HAM10000 folder with the image folders")
    parser.add_argument("--split-dir", required=True, help="folder with train.csv, val.csv, test.csv")
    parser.add_argument("--output-dir", required=True, help="where to save metrics and predictions")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def sha256_of(path):
    """SHA-256 fingerprint of a file, read in 1 MB pieces."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def code_commit():
    """The git commit of the code being run, or None if git is not available."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root,
                                capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Rebuild the exact model that was trained, and load its saved weights
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    class_order = checkpoint["class_order"]
    model = build_resnet18(num_classes=len(class_order), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state"])
    print(f"Loaded epoch {checkpoint['epoch']} (val macro F1 at training time: {checkpoint['val_macro_f1']:.4f})")

    # 2. Data: one verified official split, with NO augmentation
    config = load_config()
    if config["class_order"] != class_order:
        raise ValueError("Checkpoint class order does not match the preprocessing config.")
    df = load_official_splits(args.split_dir, find_images(args.data_dir), class_order)[args.split]
    loader = DataLoader(HAM10000Dataset(df, training=False), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.num_workers)
    print(f"Evaluating on {args.split}: {len(df)} images")

    # 3. Same class-weighted loss as in training, so the loss matches the training log
    class_weights = torch.tensor([config["class_weights"][c] for c in class_order], dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(device))
    result = evaluate(model, loader, loss_fn, device, num_classes=len(class_order))

    # 4. Extra detail: precision / recall / F1 per class, and the confusion matrix
    labels = list(range(len(class_order)))
    report = classification_report(result["y_true"], result["y_pred"], labels=labels,
                                   target_names=class_order, output_dict=True, zero_division=0)
    matrix = confusion_matrix(result["y_true"], result["y_pred"], labels=labels)

    metrics = {
        "split": args.split,
        "n_images": len(df),
        "checkpoint_epoch": checkpoint["epoch"],
        "loss": float(result["loss"]),
        "accuracy": float(result["accuracy"]),
        "macro_f1": float(result["macro_f1"]),
        "balanced_accuracy": float(result["balanced_accuracy"]),
        "per_class": {c: report[c] for c in class_order},
        "class_order": class_order,
        "confusion_matrix": matrix.tolist(),
        # Where these numbers came from: exact checkpoint, code, data split, settings and software
        "provenance": {
            "checkpoint_file": os.path.basename(args.checkpoint),
            "checkpoint_sha256": sha256_of(args.checkpoint),
            "code_commit": code_commit(),
            "split_csv_sha256": sha256_of(os.path.join(args.split_dir, f"{args.split}.csv")),
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "settings": {"batch_size": args.batch_size, "num_workers": args.num_workers,
                         "augmentation": False, "loss": "class-weighted cross-entropy"},
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "torchvision": torchvision.__version__, "numpy": np.__version__,
                         "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        },
    }
    with open(os.path.join(args.output_dir, f"model2_{args.split}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # 5. One row per image: true class, predicted class, confidence, all 7 probabilities
    predictions = pd.DataFrame(result["probs"], columns=[f"prob_{c}" for c in class_order])
    predictions.insert(0, "image_id", df["image_id"].to_numpy())
    predictions.insert(1, "true", [class_order[i] for i in result["y_true"]])
    predictions.insert(2, "pred", [class_order[i] for i in result["y_pred"]])
    predictions.insert(3, "confidence", result["probs"].max(axis=1))
    predictions.to_csv(os.path.join(args.output_dir, f"model2_{args.split}_predictions.csv"), index=False)

    # 6. Print a summary
    print(f"Accuracy {result['accuracy']:.4f} | macro F1 {result['macro_f1']:.4f} | "
          f"balanced acc. {result['balanced_accuracy']:.4f} | loss {result['loss']:.4f}")
    print(classification_report(result["y_true"], result["y_pred"], labels=labels,
                                target_names=class_order, digits=3, zero_division=0))
    print("Confusion matrix (rows = true class, columns = predicted):", class_order)
    print(matrix)


if __name__ == "__main__":
    main()
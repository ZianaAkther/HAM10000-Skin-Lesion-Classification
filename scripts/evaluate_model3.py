"""Reload the best Model 3 checkpoint and evaluate one official split."""

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
import torchvision
from PIL import __version__ as pillow_version
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from data_pipeline.data import find_images, load_official_splits
from data_pipeline.metadata import DEFAULT_CONFIG_PATH
from models.multimodal_resnet18 import MultimodalResNet18
from scripts.train_model3 import ARCHITECTURE, CONFIG_SHA256, get_device, make_dataset, read_config, weighted_loss
from training.engine import evaluate


def sha256_of(path):
    """Return the SHA-256 fingerprint of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_commit():
    """Return the source checkout's commit, or None when Git is unavailable."""
    repo_root = Path(__file__).resolve().parents[1]
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_tree_dirty():
    """Report whether tracked or untracked source changes exist at evaluation time."""
    repo_root = Path(__file__).resolve().parents[1]
    try:
        result = subprocess.run(["git", "status", "--porcelain"], cwd=repo_root,
                                capture_output=True, text=True, check=True)
        return bool(result.stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return None


def load_checkpoint(path, config, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["architecture"] != ARCHITECTURE or checkpoint["config_sha256"] != CONFIG_SHA256
            or checkpoint["class_order"] != config["class_order"] or checkpoint["meta_cols"] != config["meta_cols"]):
        raise ValueError("Checkpoint architecture, preprocessing or feature order mismatch.")
    model = MultimodalResNet18(**checkpoint["architecture"], pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--split-dir", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--output-dir", required=True, help="New directory for these results")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--batch-size", type=int, help="Defaults to the checkpoint training batch size")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    device = get_device(args.device)
    config = read_config(args.config)
    model, checkpoint = load_checkpoint(args.checkpoint, config, device)
    classes = config["class_order"]
    frame = load_official_splits(args.split_dir, find_images(args.data_dir), classes)[args.split]
    batch_size = args.batch_size if args.batch_size is not None else checkpoint["args"]["batch_size"]
    loader = DataLoader(make_dataset(frame, config, False), shuffle=False, num_workers=args.num_workers,
                        batch_size=batch_size)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    result = evaluate(model, loader, weighted_loss(config, device), device)
    if args.split == "val" and not math.isclose(result["macro_f1"], checkpoint["val_macro_f1"], abs_tol=1e-6):
        raise ValueError(f"Validation macro F1 {result['macro_f1']} differs from checkpoint {checkpoint['val_macro_f1']}")
    labels = list(range(len(classes)))
    report = classification_report(result["y_true"], result["y_pred"], labels=labels,
                                   target_names=classes, output_dict=True, zero_division=0)
    metrics = {key: float(result[key]) for key in ("loss", "accuracy", "macro_f1", "balanced_accuracy")}
    metrics.update(split=args.split, n_images=len(frame), checkpoint_epoch=checkpoint["epoch"],
                   class_order=classes, per_class={c: report[c] for c in classes},
                   confusion_matrix=confusion_matrix(result["y_true"], result["y_pred"], labels=labels).tolist())
    split_path = Path(args.split_dir) / f"{args.split}.csv"
    metrics["provenance"] = {
        "source_commit": source_commit(),
        "source_tree_dirty": source_tree_dirty(),
        "checkpoint_file": os.path.basename(args.checkpoint),
        "checkpoint_sha256": sha256_of(args.checkpoint),
        "split_csv": split_path.name,
        "split_csv_sha256": sha256_of(split_path),
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training": {
            "architecture": checkpoint["architecture"],
            "args": checkpoint["args"],
            "seed": checkpoint["seed"],
            "config_sha256": checkpoint["config_sha256"],
            "environment": checkpoint["environment"],
        },
        "evaluation": {
            "split": args.split,
            "n_images": len(frame),
            "batch_size": batch_size,
            "num_workers": args.num_workers,
            "augmentation": False,
            "loss": "class-weighted cross-entropy",
            "device": str(device),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "Pillow": pillow_version,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
    }
    prefix = f"model3_{args.split}"
    (output / f"{prefix}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    preds = pd.DataFrame({"image_id": frame["image_id"].to_numpy(), "true": [classes[i] for i in result["y_true"]],
                          "pred": [classes[i] for i in result["y_pred"]], "confidence": result["probs"].max(axis=1)})
    for i, name in enumerate(classes):
        preds[f"prob_{name}"] = result["probs"][:, i]
    preds.to_csv(output / f"{prefix}_predictions.csv", index=False)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

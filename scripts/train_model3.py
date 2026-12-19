"""Train multimodal ResNet18 on the official training and validation splits."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from data_pipeline.data import find_images, load_official_splits
from data_pipeline.datasets import HAM10000Dataset
from data_pipeline.metadata import DEFAULT_CONFIG_PATH, encode_metadata, load_config
from models.multimodal_resnet18 import MultimodalResNet18
from scripts.train_model2 import set_seed
from training.engine import evaluate, train_one_epoch

CONFIG_SHA256 = "700ce1290c7a976b5677c8d6430f8251a188d35eb759f1d470e0acd3f3c961aa"
ARCHITECTURE = {"metadata_dim": 20, "hidden_dim": 32, "num_classes": 7}


def read_config(path):
    normalized = Path(path).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(normalized).hexdigest() != CONFIG_SHA256:
        raise ValueError("Expected the frozen Phase 1 preprocessing config.")
    return load_config(path)


def make_dataset(frame, config, training):
    features = encode_metadata(frame, config)
    if (features.columns.tolist() != config["meta_cols"] or features.shape[1] != 20
            or not features.index.equals(frame.index)):
        raise ValueError("Encoded metadata must match split row order and the 20 saved columns.")
    dataset = HAM10000Dataset(frame, training=training, metadata=features)
    if not torch.isfinite(dataset.metadata).all():
        raise ValueError("Encoded float32 metadata contains non-finite values.")
    return dataset


def get_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Enable a GPU accelerator before training.")
    return torch.device(name)


def weighted_loss(config, device):
    weights = [config["class_weights"][c] for c in config["class_order"]]
    return nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))


def environment(device):
    commit = os.environ.get("MODEL3_SOURCE_COMMIT")
    if not commit:
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            commit = None
    return {"source_commit": commit, "python": platform.python_version(),
            "packages": {p: version(p) for p in ("torch", "torchvision", "numpy", "pandas", "scikit-learn", "Pillow")},
            "cuda": torch.version.cuda, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--split-dir", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--output-dir", required=True, help="New directory for this run")
    parser.add_argument("--weights-file", help="Original torchvision resnet18-f37072fd.pth for offline training")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.patience) < 1 or args.num_workers < 0:
        parser.error("epochs, batch size and patience must be positive; workers must be nonnegative")
    return args


def main():
    args = parse_args()
    device = get_device(args.device)
    set_seed(args.seed)
    config = read_config(args.config)
    splits = load_official_splits(args.split_dir, find_images(args.data_dir), config["class_order"])
    options = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    train = DataLoader(make_dataset(splits["train"], config, True), shuffle=True, **options)
    val = DataLoader(make_dataset(splits["val"], config, False), shuffle=False, **options)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    model = MultimodalResNet18(**ARCHITECTURE, weights_file=args.weights_file).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = weighted_loss(config, device)
    run = environment(device)
    history = []
    best_score, best_epoch = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train, loss_fn, optimizer, device)
        result = evaluate(model, val, loss_fn, device)
        score = float(result["macro_f1"])
        record = {"epoch": epoch, "train_loss": loss, "val_loss": result["loss"],
                  "val_accuracy": float(result["accuracy"]), "val_macro_f1": score,
                  "val_balanced_accuracy": result["balanced_accuracy"]}
        history.append(record)
        print(json.dumps(record), flush=True)
        if score > best_score:
            best_score, best_epoch = score, epoch
            checkpoint = {"model_state": model.state_dict(), "architecture": ARCHITECTURE,
                          "class_order": config["class_order"], "meta_cols": config["meta_cols"],
                          "config_sha256": CONFIG_SHA256, "epoch": epoch, "val_macro_f1": score,
                          "args": vars(args), "seed": args.seed, "environment": run}
            tmp = output / "checkpoint.tmp"
            torch.save(checkpoint, tmp)
            tmp.replace(output / "model3_multimodal_best.pt")
        (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if epoch - best_epoch >= args.patience:
            break
    print(f"Best epoch {best_epoch}, validation macro F1 {best_score:.6f}")


if __name__ == "__main__":
    main()

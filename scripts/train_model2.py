"""Train Model 2 (ResNet18, image only) on the official HAM10000 split.

Run from the repository root, for example on Kaggle:
    python -m scripts.train_model2 --data-dir /kaggle/input/skin-cancer-mnist-ham10000 \
        --split-dir /kaggle/working/splits --output-dir /kaggle/working/model2

Only the train and validation splits are used here. The test split is evaluated
once, separately, after training is finished.
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from data_pipeline.data import find_images, load_official_splits
from data_pipeline.datasets import HAM10000Dataset
from data_pipeline.metadata import load_config
from models.resnet18 import build_resnet18
from training.engine import evaluate, train_one_epoch


def parse_args():
    parser = argparse.ArgumentParser(description="Train Model 2: ResNet18 (image only).")
    parser.add_argument("--data-dir", required=True, help="HAM10000 folder with the image folders")
    parser.add_argument("--split-dir", required=True, help="folder with train.csv, val.csv, test.csv")
    parser.add_argument("--output-dir", required=True, help="where to save the model and history")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5, help="stop after this many epochs without improvement")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="use only N images per split (quick smoke test)")
    parser.add_argument("--no-pretrained", action="store_true", help="random weights, no download (tests only)")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    print("Device:", device)

    # 1. Data: the verified official split, with class order and weights from the saved config
    config = load_config()
    splits = load_official_splits(args.split_dir, find_images(args.data_dir), config["class_order"])
    train_df, val_df = splits["train"], splits["val"]
    if args.limit:
        train_df, val_df = train_df.head(args.limit), val_df.head(args.limit)
    print(f"Train images: {len(train_df)} | Validation images: {len(val_df)}")

    train_loader = DataLoader(HAM10000Dataset(train_df, training=True), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(HAM10000Dataset(val_df, training=False), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")

    # 2. Model, class-weighted loss, optimizer
    model = build_resnet18(num_classes=len(config["class_order"]), pretrained=not args.no_pretrained).to(device)
    class_weights = torch.tensor([config["class_weights"][c] for c in config["class_order"]], dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # 3. Train; keep the epoch with the best VALIDATION macro F1
    best_f1, best_epoch, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val = evaluate(model, val_loader, loss_fn, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val["loss"],
                        "val_accuracy": val["accuracy"], "val_macro_f1": val["macro_f1"],
                        "val_balanced_accuracy": val["balanced_accuracy"]})
        print(f"Epoch {epoch:2d} | train loss {train_loss:.4f} | val loss {val['loss']:.4f} | "
              f"val macro F1 {val['macro_f1']:.4f} | val bal. acc {val['balanced_accuracy']:.4f} | "
              f"{time.time() - start:.0f}s")

        if val["macro_f1"] > best_f1:
            best_f1, best_epoch = val["macro_f1"], epoch
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "class_order": config["class_order"],
                        "val_macro_f1": val["macro_f1"], "args": vars(args)},
                       os.path.join(args.output_dir, "model2_resnet18_best.pt"))
            print(f"  -> new best model saved (val macro F1 {best_f1:.4f})")
        elif epoch - best_epoch >= args.patience:
            print(f"No improvement for {args.patience} epochs - stopping early.")
            break

    with open(os.path.join(args.output_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"Done. Best epoch {best_epoch}, best validation macro F1 {best_f1:.4f}")


if __name__ == "__main__":
    main()

"""Shared training and evaluation loops for the HAM10000 models.

Works for Model 2 (batches of image, label) and Model 3 (image, metadata, label),
so both models are trained and measured by exactly the same code.
"""

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score


def _unpack(batch, device):
    """Split a batch into (list of model inputs, labels) and move them to the device."""
    *inputs, labels = batch
    return [x.to(device) for x in inputs], labels.to(device)


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    """Train the model on every batch once. Return the average training loss."""
    model.train()
    total_loss, n_images = 0.0, 0
    for batch in loader:
        inputs, labels = _unpack(batch, device)
        optimizer.zero_grad()
        scores = model(*inputs)
        loss = loss_fn(scores, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        n_images += len(labels)
    return total_loss / n_images


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, num_classes=7):
    """Measure the model without changing it. Return loss, metrics and all predictions."""
    model.eval()
    total_loss = 0.0
    all_labels, all_probs = [], []
    for batch in loader:
        inputs, labels = _unpack(batch, device)
        scores = model(*inputs)
        total_loss += loss_fn(scores, labels).item() * len(labels)
        all_probs.append(torch.softmax(scores, dim=1).cpu())
        all_labels.append(labels.cpu())

    y_true = torch.cat(all_labels).numpy()
    probs = torch.cat(all_probs).numpy()
    y_pred = probs.argmax(axis=1)
    classes = list(range(num_classes))
    recalls = recall_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    present = np.isin(classes, y_true)
    return {
        "loss": total_loss / len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0),
        "balanced_accuracy": float(recalls[present].mean()),
        "per_class_recall": recalls.tolist(),
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs,
    }

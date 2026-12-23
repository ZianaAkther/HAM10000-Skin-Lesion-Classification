"""Save/load tests for the Model 2 checkpoint format.

The first test always runs: it saves a model exactly like scripts/train_model2.py does and loads
it back the way scripts/evaluate_model2.py does. The second test checks the real trained file;
it runs only when the MODEL2_CHECKPOINT environment variable points to model2_resnet18_best.pt.
"""

import hashlib
import json
import os
import sys
import tempfile
import traceback
import unittest

import torch

from data_pipeline.metadata import load_config
from models.resnet18 import build_resnet18

EXPECTED_SHA256 = "77c6073a6986f672337267594adf18c40101b38ef2702b5123315c34fd3a19c1"
TRAINING_SETTINGS = {"epochs": 20, "batch_size": 32, "lr": 1e-4, "patience": 5, "seed": 42,
                     "limit": None, "no_pretrained": False}
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "model2")


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def test_checkpoint_save_load_roundtrip():
    torch.manual_seed(0)
    class_order = load_config()["class_order"]
    model = build_resnet18(num_classes=len(class_order), pretrained=False)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model2_resnet18_best.pt")
        # same dictionary as scripts/train_model2.py saves
        torch.save({"model_state": model.state_dict(), "epoch": 3, "class_order": class_order,
                    "val_macro_f1": 0.5, "args": dict(TRAINING_SETTINGS)}, path)
        # same loading as scripts/evaluate_model2.py
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    restored = build_resnet18(num_classes=len(class_order), pretrained=False)
    restored.load_state_dict(checkpoint["model_state"])  # strict: every weight must match by name
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, restored.state_dict()[name]), name
    assert checkpoint["class_order"] == class_order
    assert checkpoint["args"] == TRAINING_SETTINGS

    model.eval()
    restored.eval()
    image = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        assert torch.equal(model(image), restored(image))


def test_real_trained_checkpoint():
    path = os.environ.get("MODEL2_CHECKPOINT")
    if not path:
        # unittest.SkipTest is reported as SKIP by pytest, unittest and the runner below
        raise unittest.SkipTest("set MODEL2_CHECKPOINT to the .pt file to run it")
    assert sha256_of(path) == EXPECTED_SHA256

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_resnet18(num_classes=7, pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    assert checkpoint["class_order"] == load_config()["class_order"]
    assert checkpoint["epoch"] == 20
    for key, value in TRAINING_SETTINGS.items():
        assert checkpoint["args"][key] == value, key

    # the validation run in results/model2 reproduced the score stored in this checkpoint
    with open(os.path.join(RESULTS_DIR, "model2_val_metrics.json")) as f:
        assert abs(json.load(f)["macro_f1"] - checkpoint["val_macro_f1"]) < 1e-9


if __name__ == "__main__":
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_")]
    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0}
    for test in tests:
        try:
            test()
            status, detail = "PASS", ""
        except unittest.SkipTest as reason:
            status, detail = "SKIP", f" ({reason})"
        except Exception:
            status, detail = "FAIL", "\n" + traceback.format_exc()
        counts[status] += 1
        print(status, test.__name__ + detail)
    print(f"{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped.")
    sys.exit(1 if counts["FAIL"] else 0)

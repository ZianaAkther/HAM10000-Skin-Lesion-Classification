"""Exercise Model 3 using two synthetic images and no pretrained downloads."""

import json
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

from data_pipeline.metadata import DEFAULT_CONFIG_PATH
from models.multimodal_resnet18 import MultimodalResNet18
from scripts import evaluate_model3, train_model3


@pytest.fixture
def frame(tmp_path):
    paths = [tmp_path / "white.png", tmp_path / "black.png"]
    for path, color in zip(paths, ("white", "black")):
        Image.new("RGB", (24, 24), color).save(path)
    return pd.DataFrame({"image_id": ["a", "b"], "path": paths, "label": [3, 1],
                         "age": [float("inf"), 70], "sex": ["male", "female"],
                         "localization": ["ear", "back"]}, index=[12, 2])


def test_metadata_stays_with_image(frame):
    config = train_model3.read_config(DEFAULT_CONFIG_PATH)
    data = train_model3.make_dataset(frame, config, False)
    for i, category in enumerate(("loc_ear", "loc_back")):
        image, metadata, label = data[i]
        assert image.shape == (3, 224, 224)
        assert (image.mean() > 0).item() == (i == 0)
        assert metadata.dtype == torch.float32 and metadata.shape == (20,)
        assert torch.isfinite(metadata).all() and metadata[config["meta_cols"].index(category)] == 1
        assert metadata[config["meta_cols"].index("age_missing")] == (i == 0)
        assert label.item() == frame.iloc[i]["label"]


def test_training_and_validation_roundtrip(frame, tmp_path, monkeypatch):
    # Substitute only the external inputs. Run the real optimizer, engine and reporting.
    for module in (train_model3, evaluate_model3):
        monkeypatch.setattr(module, "find_images", lambda path: {})
        monkeypatch.setattr(module, "load_official_splits", lambda *args: {"train": frame, "val": frame})
    model = MultimodalResNet18(pretrained=False)
    before = model.classifier.weight.detach().clone()
    monkeypatch.setattr(train_model3, "MultimodalResNet18", lambda **kwargs: model)
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    split_csv = split_dir / "val.csv"
    split_csv.write_text("official validation split fixture\n", encoding="utf-8")
    common = ["--data-dir", ".", "--split-dir", str(split_dir), "--device", "cpu", "--num-workers", "0"]
    run, evaluation = tmp_path / "run", tmp_path / "validation"
    monkeypatch.setattr(sys, "argv", ["train", *common, "--epochs", "1", "--batch-size", "2", "--output-dir", str(run)])
    train_model3.main()
    assert not torch.equal(before, model.classifier.weight)
    assert json.loads((run / "history.json").read_text())[0]["epoch"] == 1
    path = run / "model3_multimodal_best.pt"
    config = train_model3.read_config(DEFAULT_CONFIG_PATH)
    restored, checkpoint = evaluate_model3.load_checkpoint(path, config, torch.device("cpu"))
    image, meta, _ = train_model3.make_dataset(frame, config, False)[0]
    with torch.no_grad():
        inputs = image.unsqueeze(0), meta.unsqueeze(0)
        logits = restored(*inputs)
        assert logits.shape == (1, 7) and torch.isfinite(logits).all()
        torch.testing.assert_close(logits, model.eval()(*inputs))
    monkeypatch.setattr(sys, "argv", ["evaluate", *common, "--checkpoint", str(path), "--output-dir", str(evaluation)])
    evaluate_model3.main()
    metrics = json.loads((evaluation / "model3_val_metrics.json").read_text())
    assert metrics["macro_f1"] == checkpoint["val_macro_f1"]
    provenance = metrics["provenance"]
    assert provenance["source_commit"] == evaluate_model3.source_commit()
    assert provenance["checkpoint_sha256"] == evaluate_model3.sha256_of(path)
    assert provenance["split_csv_sha256"] == evaluate_model3.sha256_of(split_csv)
    assert metrics["split"] == provenance["evaluation"]["split"] == "val"
    assert metrics["n_images"] == provenance["evaluation"]["n_images"] == len(frame)
    assert metrics["checkpoint_epoch"] == checkpoint["epoch"]
    assert provenance["training"]["environment"] == checkpoint["environment"]
    assert provenance["training"]["args"]["batch_size"] == 2
    assert provenance["evaluation"]["batch_size"] == 2
    assert provenance["evaluation"]["num_workers"] == 0
    assert provenance["environment"]["torch"]
    predictions = pd.read_csv(evaluation / "model3_val_predictions.csv")
    assert predictions["image_id"].tolist() == frame.image_id.tolist()
    assert np.allclose(predictions.filter(like="prob_").sum(axis=1), 1)

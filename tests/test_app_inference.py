"""Tests for the Streamlit app (app.py) and its inference helpers (app_utils/inference.py).

Preprocessing, input-validation and artifact-check tests always run. Tests that need a real
model file report SKIP when that file is not in place (see README: "Run the app").
Run from the repository root:  python -m tests.test_app_inference
"""

import io
import os
import sys
import tempfile
import traceback
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch
from PIL import Image

from app_utils import inference
from data_pipeline.datasets import HAM10000Dataset
from data_pipeline.metadata import encode_metadata
from models.hog_svm import extract_hog_features

CONFIG = inference.load_project_config()
CLASSES = CONFIG["class_order"]


def image_bytes(fmt="JPEG", size=(600, 450), seed=0):
    """A synthetic, non-uniform image (no real patient data needed)."""
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, fmt)
    return buffer.getvalue()


def require(key):
    if not inference.ARTIFACTS[key].path.is_file():
        raise unittest.SkipTest(f"{inference.ARTIFACTS[key].name} not in place")


# ---------------------------------------------------------------- preprocessing consistency

def test_cnn_preprocessing_matches_the_evaluation_dataset():
    with inference.uploaded_image_file(image_bytes()) as path:
        _, app_tensor = inference.image_tensor(path)
        dataset = HAM10000Dataset(pd.DataFrame({"path": [path], "label": [0]}), training=False)
        eval_tensor, _ = dataset[0]
    assert app_tensor.shape == (1, 3, 224, 224)
    assert torch.equal(app_tensor[0], eval_tensor)


def test_hog_features_are_the_training_features():
    data = image_bytes(fmt="PNG")
    with tempfile.TemporaryDirectory() as folder:
        direct = os.path.join(folder, "direct.png")
        Path(direct).write_bytes(data)
        expected = extract_hog_features(direct)
    with inference.uploaded_image_file(data) as path:
        assert np.array_equal(extract_hog_features(path), expected)


def test_patient_details_are_encoded_like_the_training_data():
    cases = [(45, "female", "back"), (85, "male", "lower extremity"), (None, "unknown", "unknown"),
             (0, "female", "face")]
    for age, sex, location in cases:
        app_row = inference.encode_patient(age, sex, location, CONFIG)
        frame = pd.DataFrame({"age": [np.nan if age is None else age], "sex": [sex], "localization": [location]})
        expected = torch.tensor(encode_metadata(frame, CONFIG).to_numpy(), dtype=torch.float32)
        assert app_row.shape == (1, 20)
        assert torch.equal(app_row, expected)
    missing_age = CONFIG["meta_cols"].index("age_missing")
    assert inference.encode_patient(None, "male", "back", CONFIG)[0, missing_age] == 1
    assert inference.encode_patient(0, "male", "back", CONFIG)[0, missing_age] == 1  # 0 = unknown, as in training


def test_invalid_patient_details_are_rejected():
    for age, sex, location in [(-1, "male", "back"), (150, "male", "back"),
                               (40, "other", "back"), (40, "male", "elbow")]:
        try:
            inference.encode_patient(age, sex, location, CONFIG)
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid details {(age, sex, location)}")


# ---------------------------------------------------------------- input and artifact errors

def test_invalid_uploads_are_rejected_with_a_clear_error():
    gif = io.BytesIO()
    Image.new("RGB", (100, 100)).save(gif, "GIF")
    bad_inputs = {"empty": b"", "not an image": b"hello world", "GIF": gif.getvalue(),
                  "too small": image_bytes(size=(20, 20)), "truncated": image_bytes()[:500]}
    for name, data in bad_inputs.items():
        try:
            with inference.uploaded_image_file(data):
                pass
        except inference.InvalidImageError:
            continue
        raise AssertionError(f"accepted invalid upload: {name}")


def test_temporary_upload_file_is_deleted():
    with inference.uploaded_image_file(image_bytes()) as path:
        assert os.path.isfile(path)
    assert not os.path.exists(path)


def test_missing_wrong_or_pointer_artifacts_are_refused():
    with tempfile.TemporaryDirectory() as folder:
        cases = {"missing": None, "wrong file": b"not the model",
                 "LFS pointer": b"version https://git-lfs.github.com/spec/v1\n"}
        for name, content in cases.items():
            path = Path(folder) / name.replace(" ", "_")
            if content is not None:
                path.write_bytes(content)
            fake = inference.Artifact("test model", path, "0" * 64, "nowhere")
            with mock.patch.dict(inference.ARTIFACTS, {"resnet18": fake}):
                try:
                    inference.load_resnet18(CONFIG)
                except inference.ArtifactError as error:
                    assert "test model" in str(error)
                    continue
            raise AssertionError(f"loaded a {name} artifact")


# ---------------------------------------------------------------- real saved models

def test_model1_hog_svm_real_inference():
    require("hog_svm")
    pipeline = inference.load_hog_svm(CONFIG)
    with inference.uploaded_image_file(image_bytes()) as path:
        result = inference.predict_hog_svm(pipeline, path, CONFIG)
        features = extract_hog_features(path)[np.newaxis, :]
    assert result.score_kind == "decision score"            # never shown as probabilities
    assert list(result.scores) == CLASSES
    assert result.predicted == pipeline.predict(features)[0]
    assert result.heatmap is None


def check_cnn_prediction(result, model, inputs):
    probabilities = np.array([result.scores[c] for c in CLASSES])
    assert result.score_kind == "probability"
    assert abs(probabilities.sum() - 1) < 1e-5
    assert result.predicted == CLASSES[int(probabilities.argmax())]
    with torch.no_grad():                                     # plain forward pass, no Grad-CAM
        plain = torch.softmax(model(*inputs), dim=1)[0].numpy()
    assert np.allclose(plain, probabilities, atol=1e-6)
    assert result.heatmap.shape == (224, 224)
    assert 0 <= result.heatmap.min() and result.heatmap.max() <= 1
    assert result.overlay.shape == (224, 224, 3) and result.overlay.dtype == np.uint8


def test_model2_resnet18_real_inference_and_gradcam():
    require("resnet18")
    model = inference.load_resnet18(CONFIG)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with inference.uploaded_image_file(image_bytes()) as path:
        result = inference.predict_resnet18(model, path, CONFIG)
        _, tensor = inference.image_tensor(path)
    check_cnn_prediction(result, model, (tensor,))
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())  # nothing trained


def test_model3_multimodal_real_inference_and_gradcam():
    require("multimodal")
    model = inference.load_multimodal(CONFIG)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    metadata = inference.encode_patient(60, "male", "back", CONFIG)
    unknown = inference.encode_patient(None, "unknown", "unknown", CONFIG)
    with inference.uploaded_image_file(image_bytes()) as path:
        result = inference.predict_multimodal(model, path, metadata, CONFIG)
        other = inference.predict_multimodal(model, path, unknown, CONFIG)
        _, tensor = inference.image_tensor(path)
    check_cnn_prediction(result, model, (tensor, metadata))
    assert result.scores != other.scores                     # the patient details are really used
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())  # nothing trained


# ---------------------------------------------------------------- the Streamlit page

def test_app_runs_every_model_end_to_end():
    for key in inference.ARTIFACTS:
        require(key)
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(inference.REPO_ROOT / "app.py"), default_timeout=600).run()
    assert not app.exception
    assert any("not medical diagnoses" in block.value for block in app.info)   # disclaimer is visible
    for key in ["hog_svm", "resnet18", "multimodal"]:
        app.file_uploader[0].upload("lesion.jpg", image_bytes(), "image/jpeg").run()
        app.radio[0].set_value(key).run()
        assert (len(app.selectbox) == 2) == (key == "multimodal")              # details only for Model 3
        app.button[0].click().run()
        assert not app.exception and not app.error, [e.value for e in app.error]
        assert app.header and any(f"({c})" in app.header[0].value for c in CLASSES)


def test_app_shows_an_error_for_an_invalid_upload():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(inference.REPO_ROOT / "app.py"), default_timeout=600).run()
    app.file_uploader[0].upload("lesion.jpg", b"not an image", "image/jpeg").run()
    assert not app.exception                                   # the page does not crash
    assert app.error and "Cannot use this file" in app.error[0].value
    assert app.button[0].disabled                              # nothing can be analysed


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

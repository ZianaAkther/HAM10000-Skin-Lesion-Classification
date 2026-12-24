"""Load the three saved HAM10000 models and classify one uploaded image (used by app.py).

Nothing here trains a model. Every step reuses the project's own code, so an uploaded image
goes through exactly the preprocessing that the test images went through during evaluation:

    Model 1  models.hog_svm.extract_hog_features         -> saved scaler + SVM (decision scores)
    Model 2  data_pipeline.images (224x224, ImageNet)      -> ResNet18 checkpoint (probabilities)
    Model 3  same images + data_pipeline.metadata.encode_metadata -> multimodal checkpoint

Each model file is checked against the SHA-256 recorded for the evaluated model before it is
loaded, so the app can only run the exact models behind the reported results.
"""

import hashlib
import io
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image

from data_pipeline.images import get_resnet_transform, load_and_resize_image
from data_pipeline.metadata import DEFAULT_CONFIG_PATH, encode_metadata
from explain.gradcam import GradCAM, overlay_heatmap
from models.hog_svm import extract_hog_features
from models.resnet18 import build_resnet18
from scripts.evaluate_model3 import load_checkpoint as load_model3_checkpoint
from scripts.train_model3 import read_config

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Artifact:
    """One saved model file: where the app expects it, its fingerprint, and where to get it."""
    name: str
    path: Path
    sha256: str
    source: str


ARTIFACTS = {
    "hog_svm": Artifact(
        name="Model 1 (HOG-SVM) pipeline",
        path=REPO_ROOT / "artifacts" / "hog_svm" / "hog_svm.joblib",
        sha256="c2981a71e449c85be5c79e5c1d0377e9d7073e3bfb12c88e7f530538d8f7ac83",
        source="hog_svm.joblib from the team's HAM10000-HOG-SVM-full.zip (Google Drive)",
    ),
    "resnet18": Artifact(
        name="Model 2 (ResNet18) checkpoint",
        path=REPO_ROOT / "artifacts" / "model2" / "model2_resnet18_best.pt",
        sha256="77c6073a6986f672337267594adf18c40101b38ef2702b5123315c34fd3a19c1",
        source="https://www.kaggle.com/datasets/rezuanachowdhury/model2-resnet18-checkpoint",
    ),
    "multimodal": Artifact(
        name="Model 3 (Multimodal ResNet18) checkpoint",
        path=REPO_ROOT / "results" / "model3" / "model3_multimodal_best.pt",
        sha256="99668e9fd538c2bdfbf7bee163a1a72c8bf497db53854d1cb5d0bf82005c9f2c",
        source="the repository via Git LFS (run: git lfs pull)",
    ),
}

ACCEPTED_FORMATS = {"JPEG", "PNG"}
MIN_IMAGE_SIDE = 32


class ArtifactError(RuntimeError):
    """A model file is missing, incomplete or not the evaluated version."""


class InvalidImageError(ValueError):
    """The upload is not a readable JPEG or PNG image."""


@dataclass
class Prediction:
    """What the app shows for one image."""
    predicted: str                   # class code, e.g. "mel"
    scores: dict                     # class code -> score, in the config's class order
    score_kind: str                  # "probability" or "decision score"
    image: Image.Image = None        # the 224x224 image the CNN saw (CNN models only)
    heatmap: np.ndarray = None       # Grad-CAM in [0, 1] (CNN models only)
    overlay: np.ndarray = None       # heatmap blended over the image (CNN models only)
    notes: list = field(default_factory=list)


def load_project_config():
    """The frozen preprocessing config (verified by its SHA-256, as in Model 3 training)."""
    return read_config(DEFAULT_CONFIG_PATH)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_artifact(key):
    """Return the path of a model file after checking it exists and is the evaluated version."""
    artifact = ARTIFACTS[key]
    if not artifact.path.is_file():
        raise ArtifactError(f"{artifact.name} not found at {artifact.path}. Get it from: {artifact.source}")
    with open(artifact.path, "rb") as f:
        if f.read(40).startswith(b"version https://git-lfs"):
            raise ArtifactError(f"{artifact.name} is only a Git LFS pointer. Run: git lfs pull")
    if sha256_of(artifact.path) != artifact.sha256:
        raise ArtifactError(f"{artifact.name} at {artifact.path} is not the evaluated model "
                            f"(SHA-256 mismatch). Get the original from: {artifact.source}")
    return artifact.path


# ---------------------------------------------------------------- loading (no training)

def load_hog_svm(config):
    pipeline = joblib.load(verify_artifact("hog_svm"))
    if [str(c) for c in pipeline.classes_] != config["class_order"]:
        raise ArtifactError("Model 1 class order does not match the preprocessing config.")
    return pipeline


def load_resnet18(config):
    checkpoint = torch.load(verify_artifact("resnet18"), map_location="cpu", weights_only=True)
    if checkpoint["class_order"] != config["class_order"]:
        raise ArtifactError("Model 2 class order does not match the preprocessing config.")
    model = build_resnet18(num_classes=len(config["class_order"]), pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    return model.eval()


def load_multimodal(config):
    # Reuses Model 3's own loader: checks architecture, config hash, class and feature order.
    model, _ = load_model3_checkpoint(verify_artifact("multimodal"), config, torch.device("cpu"))
    return model.eval()


# ---------------------------------------------------------------- inputs

def check_image(data):
    """Raise InvalidImageError unless the bytes are a readable JPEG or PNG; return its format."""
    if not data:
        raise InvalidImageError("The uploaded file is empty.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            image_format = image.format
            image.load()  # decode every pixel now, so a damaged file fails here
            width, height = image.size
    except (OSError, Image.DecompressionBombError) as error:
        raise InvalidImageError(f"This file is not a readable image ({error}).") from error
    if image_format not in ACCEPTED_FORMATS:
        raise InvalidImageError(f"Unsupported image format {image_format}. Please upload a JPEG or PNG.")
    if min(width, height) < MIN_IMAGE_SIDE:
        raise InvalidImageError(f"The image is too small ({width}x{height}); "
                                f"it must be at least {MIN_IMAGE_SIDE} pixels on each side.")
    return image_format


@contextmanager
def uploaded_image_file(data):
    """Validate uploaded bytes, then yield a temporary file path for the project's loaders.

    The project's preprocessing functions read images from a path, so the upload is written to
    a temporary file and the functions are used unchanged. The file is deleted afterwards.
    """
    image_format = check_image(data)
    handle, path = tempfile.mkstemp(suffix=".jpg" if image_format == "JPEG" else ".png")
    try:
        with os.fdopen(handle, "wb") as f:
            f.write(data)
        yield path
    finally:
        os.remove(path)


def encode_patient(age, sex, localization, config):
    """Encode one patient's details exactly like the training data (20 features, saved order).

    age: a number of years, or None if unknown. Age 0 also means unknown (as in the dataset).
    """
    if age is not None and not (0 <= age <= 120):
        raise ValueError("Age must be between 0 and 120 years, or unknown.")
    if sex not in config["sex_categories"]:
        raise ValueError(f"Sex must be one of {config['sex_categories']}.")
    if localization not in config["localization_categories"]:
        raise ValueError(f"Body location must be one of {config['localization_categories']}.")
    row = pd.DataFrame({"age": [np.nan if age is None else float(age)],
                        "sex": [sex], "localization": [localization]})
    features = encode_metadata(row, config)
    return torch.tensor(features.to_numpy(), dtype=torch.float32)


def image_tensor(image_path):
    """The resized RGB image and its normalized tensor, exactly as in evaluation (no augmentation)."""
    image = load_and_resize_image(image_path)
    return image, get_resnet_transform(training=False)(image).unsqueeze(0)


# ---------------------------------------------------------------- prediction

def predict_hog_svm(pipeline, image_path, config):
    features = extract_hog_features(image_path)[np.newaxis, :]
    predicted = str(pipeline.predict(features)[0])
    scores = pipeline.decision_function(features)[0]
    return Prediction(predicted=predicted, score_kind="decision score",
                      scores={c: float(s) for c, s in zip(config["class_order"], scores)},
                      notes=["SVM decision scores are not probabilities. The model was trained "
                             "without probability calibration (probability=False)."])


def _predict_cnn(model, target_layer, image, inputs, config):
    cam = GradCAM(model, target_layer)
    try:
        heatmap, predicted_index, probabilities = cam(*inputs)
    finally:
        cam.remove()
    return Prediction(predicted=config["class_order"][predicted_index], score_kind="probability",
                      scores={c: float(p) for c, p in zip(config["class_order"], probabilities)},
                      image=image, heatmap=heatmap, overlay=overlay_heatmap(image, heatmap))


def predict_resnet18(model, image_path, config):
    image, tensor = image_tensor(image_path)
    # Same Grad-CAM layer as the Model 2 figures (scripts/gradcam_model2.py)
    return _predict_cnn(model, model.layer4, image, (tensor,), config)


def predict_multimodal(model, image_path, metadata, config):
    image, tensor = image_tensor(image_path)
    # Same Grad-CAM layer as the Model 3 figures (HAM10000_Multimodal_ResNet18.ipynb)
    return _predict_cnn(model, model.backbone.layer4[1].conv2, image, (tensor, metadata), config)

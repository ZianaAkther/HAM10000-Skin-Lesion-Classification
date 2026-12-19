"""Extract HOG features for the HAM10000 HOG-SVM model."""

from math import isfinite
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.feature import hog
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data_pipeline.metadata import DEFAULT_CONFIG_PATH, load_config


HOG_IMAGE_SIZE = (128, 128)
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)
HOG_BLOCK_NORM = "L2-Hys"
HOG_FEATURE_DIM = 8100


def extract_hog_features(image_path: str | Path) -> np.ndarray:
    """Return a deterministic, flat float32 HOG vector for one image."""
    path = Path(image_path)
    try:
        with Image.open(path) as image:
            grayscale = image.convert("L").resize(
                HOG_IMAGE_SIZE, resample=Image.Resampling.LANCZOS
            )
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Image file not found: {path}") from error
    except (OSError, Image.DecompressionBombError) as error:
        raise OSError(f"Could not read image '{path}': {error}") from error

    features = hog(
        np.asarray(grayscale),
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm=HOG_BLOCK_NORM,
        feature_vector=True,
        visualize=False,
        transform_sqrt=False,
    ).astype(np.float32, copy=False)

    if features.shape != (HOG_FEATURE_DIM,):
        raise ValueError(
            f"Unexpected HOG shape for '{path}': {features.shape}, expected ({HOG_FEATURE_DIM},)."
        )
    if not np.isfinite(features).all():
        raise ValueError(f"HOG features contain NaN or infinity for '{path}'.")
    return features


def build_hog_svm_pipeline(config_path: str | Path = DEFAULT_CONFIG_PATH) -> Pipeline:
    """Build an unfitted scaler and SVM that use diagnosis strings as labels."""
    config = load_config(config_path)
    diagnoses = config.get("class_order")
    class_weights = config.get("class_weights")

    if (
        not isinstance(diagnoses, list)
        or any(not isinstance(label, str) for label in diagnoses)
        or len(diagnoses) != 7
        or len(set(diagnoses)) != 7
    ):
        raise ValueError("Config class_order must list seven distinct diagnosis strings.")
    if not isinstance(class_weights, dict) or class_weights.keys() != set(diagnoses):
        raise ValueError("Config class_weights must cover exactly the diagnoses in class_order.")
    for diagnosis, weight in class_weights.items():
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not isfinite(weight)
            or weight <= 0
        ):
            raise ValueError(f"Class weight for {diagnosis!r} must be finite and strictly positive.")

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svc",
                SVC(
                    kernel="rbf",
                    C=1.0,
                    gamma="scale",
                    probability=False,
                    random_state=42,
                    class_weight=class_weights,
                ),
            ),
        ]
    )

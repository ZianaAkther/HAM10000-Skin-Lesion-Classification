"""Test HOG extraction with synthetic images."""

import joblib
import numpy as np
import pytest
from PIL import Image
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted

from data_pipeline.metadata import load_config
from models.hog_svm import build_hog_svm_pipeline, extract_hog_features


@pytest.fixture
def textured_image_path(tmp_path):
    path = tmp_path / "textured.png"
    rng = np.random.default_rng(42)
    pixels = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
    with Image.fromarray(pixels) as image:
        image.save(path)
    return path


@pytest.mark.parametrize("mode", ["RGB", "L"])
@pytest.mark.parametrize("size", [(64, 48), (180, 96)])
def test_feature_shape_dtype_and_finiteness(tmp_path, mode, size):
    path = tmp_path / "sample.png"
    with Image.new(mode, size) as image:
        image.save(path)

    features = extract_hog_features(path)

    assert features.shape == (8100,)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()


def test_repeated_extraction_returns_identical_features(textured_image_path):
    first = extract_hog_features(textured_image_path)
    second = extract_hog_features(textured_image_path)

    np.testing.assert_array_equal(first, second)


def test_string_and_path_inputs_return_identical_features(textured_image_path):
    from_path = extract_hog_features(textured_image_path)
    from_string = extract_hog_features(str(textured_image_path))

    np.testing.assert_array_equal(from_path, from_string)


def test_constant_intensity_image_has_finite_zero_features(tmp_path):
    path = tmp_path / "constant.png"
    with Image.new("L", (73, 41), color=120) as image:
        image.save(path)

    features = extract_hog_features(path)

    assert np.isfinite(features).all()
    np.testing.assert_array_equal(features, np.zeros(8100, dtype=np.float32))


def test_textured_image_produces_nonzero_features(textured_image_path):
    features = extract_hog_features(textured_image_path)

    assert np.isfinite(features).all()
    assert np.any(features > 0)


def test_different_gradient_patterns_produce_different_features(tmp_path):
    ramp = np.arange(128, dtype=np.uint8)
    horizontal = np.tile(ramp, (128, 1))
    vertical = horizontal.T
    horizontal_path = tmp_path / "horizontal.png"
    vertical_path = tmp_path / "vertical.png"
    with Image.fromarray(horizontal) as image:
        image.save(horizontal_path)
    with Image.fromarray(vertical) as image:
        image.save(vertical_path)

    horizontal_features = extract_hog_features(horizontal_path)
    vertical_features = extract_hog_features(vertical_path)

    assert np.any(horizontal_features > 0)
    assert np.any(vertical_features > 0)
    assert not np.allclose(horizontal_features, vertical_features)


def test_missing_image_error_includes_path(tmp_path):
    path = tmp_path / "missing.png"

    with pytest.raises(FileNotFoundError) as error:
        extract_hog_features(path)

    assert str(path) in str(error.value)


def test_corrupted_image_error_includes_path(tmp_path):
    path = tmp_path / "corrupted.png"
    path.write_bytes(b"invalid image contents")

    with pytest.raises(OSError) as error:
        extract_hog_features(path)

    assert str(path) in str(error.value)


@pytest.fixture
def editable_config(monkeypatch):
    config = load_config()
    monkeypatch.setattr("models.hog_svm.load_config", lambda path: config)
    return config


@pytest.fixture
def synthetic_features():
    rng = np.random.default_rng(42)
    labels = np.repeat(load_config()["class_order"], 3)
    training = rng.normal(size=(len(labels), 4))
    validation = rng.normal(loc=5, size=(5, 4))
    return training, labels, validation


def test_pipeline_steps_and_approved_configuration():
    pipeline = build_hog_svm_pipeline()
    assert isinstance(pipeline, Pipeline)
    assert len(pipeline.steps) == 2
    scaler, classifier = [estimator for _, estimator in pipeline.steps]
    assert isinstance(scaler, StandardScaler)
    assert isinstance(classifier, SVC)
    assert classifier.kernel == "rbf"
    assert classifier.C == 1.0
    assert classifier.gamma == "scale"
    assert classifier.probability is False
    assert classifier.random_state == 42
    assert classifier.class_weight == load_config()["class_weights"]


def test_pipeline_and_its_steps_are_unfitted():
    pipeline = build_hog_svm_pipeline()
    for estimator in (pipeline, *pipeline.named_steps.values()):
        with pytest.raises(NotFittedError):
            check_is_fitted(estimator)


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_pipeline_rejects_incorrect_class_weight_keys(editable_config, change):
    weights = editable_config["class_weights"]
    if change == "missing":
        del weights[editable_config["class_order"][0]]
    else:
        weights["unexpected"] = 1.0

    with pytest.raises(ValueError, match="class_weights must cover exactly"):
        build_hog_svm_pipeline()


@pytest.mark.parametrize("weight", [0, -1, float("nan"), float("inf"), True, "invalid"])
def test_pipeline_rejects_invalid_class_weight(editable_config, weight):
    diagnosis = editable_config["class_order"][0]
    editable_config["class_weights"][diagnosis] = weight

    with pytest.raises(ValueError, match="must be finite and strictly positive"):
        build_hog_svm_pipeline()


@pytest.mark.parametrize("change", ["duplicate", "wrong_count"])
def test_pipeline_rejects_invalid_class_order(editable_config, change):
    diagnoses = editable_config["class_order"]
    if change == "duplicate":
        diagnoses[-1] = diagnoses[0]
    else:
        diagnoses.pop()

    with pytest.raises(ValueError, match="class_order must list seven distinct"):
        build_hog_svm_pipeline()


def test_pipeline_predicts_diagnoses_without_refitting_scaler(synthetic_features):
    training, labels, validation = synthetic_features
    pipeline = build_hog_svm_pipeline().fit(training, labels)
    scaler = pipeline.steps[0][1]
    mean_before_prediction = scaler.mean_.copy()
    np.testing.assert_allclose(mean_before_prediction, training.mean(axis=0))

    predictions = pipeline.predict(validation)

    assert predictions.shape == (len(validation),)
    assert set(predictions) <= set(labels)
    np.testing.assert_array_equal(scaler.mean_, mean_before_prediction)


def test_joblib_round_trip_preserves_predictions(tmp_path, synthetic_features):
    training, labels, validation = synthetic_features
    pipeline = build_hog_svm_pipeline().fit(training, labels)
    expected_predictions = pipeline.predict(validation)
    path = tmp_path / "hog_svm.joblib"

    joblib.dump(pipeline, path)
    restored = joblib.load(path)

    np.testing.assert_array_equal(restored.predict(validation), expected_predictions)

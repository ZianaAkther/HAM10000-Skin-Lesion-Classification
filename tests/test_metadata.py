"""Unit tests for data_pipeline/metadata.py, using small fake patients (no dataset)."""

import numpy as np
import pandas as pd

from data_pipeline.metadata import encode_metadata, load_config

CONFIG = load_config()


def make_patients(ages, sexes, locations):
    """Build a small fake metadata table."""
    return pd.DataFrame({"age": ages, "sex": sexes, "localization": locations})


def test_zero_and_missing_ages_are_flagged_and_filled_with_train_median():
    feats = encode_metadata(make_patients([0, None, 50], ["male"] * 3, ["face"] * 3))
    assert list(feats["age_missing"]) == [1, 1, 0]
    median_scaled = (CONFIG["age"]["train_median"] - CONFIG["age"]["train_mean"]) / CONFIG["age"]["train_std"]
    assert np.allclose(feats["age_scaled"], median_scaled)


def test_unseen_or_empty_categories_become_unknown():
    feats = encode_metadata(make_patients([40, 40, 40], ["robot", None, "Female"], ["elbow", None, " Face "]))
    assert list(feats["sex_unknown"]) == [1, 1, 0]
    assert list(feats["sex_female"]) == [0, 0, 1]
    assert list(feats["loc_unknown"]) == [1, 1, 0]
    assert list(feats["loc_face"]) == [0, 0, 1]


def test_output_has_20_numeric_columns_in_saved_order():
    feats = encode_metadata(make_patients([30], ["female"], ["back"]))
    assert feats.shape == (1, 20)
    assert list(feats.columns) == CONFIG["meta_cols"]
    assert all(pd.api.types.is_numeric_dtype(feats[col]) for col in feats.columns)


def test_no_nan_or_infinity_in_output():
    metadata = make_patients(
        [0, None, 85, "abc", float("inf"), float("-inf")],
        ["male", None, "x", "female", "male", "male"],
        [None, "back", "y", "foot", "back", "back"],
    )
    feats = encode_metadata(metadata)
    assert feats["age_missing"].tolist() == [1, 1, 0, 1, 1, 1]
    age_cfg = CONFIG["age"]
    median_scaled = (age_cfg["train_median"] - age_cfg["train_mean"]) / age_cfg["train_std"]
    np.testing.assert_allclose(feats["age_scaled"].iloc[-2:], median_scaled)
    assert np.isfinite(feats.to_numpy()).all()


def test_uses_saved_train_values_not_statistics_of_the_input():
    feats = encode_metadata(make_patients([80, 80], ["male", "male"], ["back", "back"]))
    expected = (80 - CONFIG["age"]["train_mean"]) / CONFIG["age"]["train_std"]
    assert np.allclose(feats["age_scaled"], expected)


def test_dx_and_dx_type_are_ignored():
    patients = make_patients([60], ["male"], ["back"])
    with_labels = patients.assign(dx="mel", dx_type="histo")
    assert encode_metadata(with_labels).equals(encode_metadata(patients))


if __name__ == "__main__":
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print(f"All {len(tests)} tests passed.")

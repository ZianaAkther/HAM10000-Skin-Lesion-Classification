"""Turn HAM10000 metadata (age, sex, localization) into the 20 model features.

All values come from configs/preprocessing_config.json, which was fitted on the
official training split only. Nothing is learned from the data passed in here.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "preprocessing_config.json"


def load_config(path=DEFAULT_CONFIG_PATH):
    """Read the saved preprocessing config (JSON file) into a dictionary."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _to_known_category(values, known_categories):
    """Clean text values; anything not in the saved list (or empty) becomes "unknown"."""
    text = values.astype(str).str.strip().str.lower()
    return text.where(text.isin(known_categories), "unknown")


def encode_metadata(metadata, config=None):
    """Return the 20 numeric metadata features in the order of config["meta_cols"].

    `metadata` is a DataFrame with the columns age, sex and localization.
    Other columns (for example dx or dx_type) are ignored, never used as inputs.
    Only the saved training values in the config are used.
    """
    if config is None:
        config = load_config()
    age_cfg = config["age"]

    # 1. Age: flag infinite and missing ages, then fill with the TRAIN median
    age = pd.to_numeric(metadata["age"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if age_cfg["zero_means_missing"]:
        age = age.replace(0, np.nan)
    age_missing = age.isna().astype(int)
    age = age.fillna(age_cfg["train_median"])

    # 2. Sex and localization: unseen or empty values become "unknown"
    sex = _to_known_category(metadata["sex"], config["sex_categories"])
    loc = _to_known_category(metadata["localization"], config["localization_categories"])

    # 3. Build the features with the saved TRAIN mean/std and category lists
    feats = pd.DataFrame(index=metadata.index)
    feats["age_scaled"] = (age - age_cfg["train_mean"]) / age_cfg["train_std"]
    feats["age_missing"] = age_missing
    for cat in config["sex_categories"]:
        feats[f"sex_{cat}"] = (sex == cat).astype(int)
    for cat in config["localization_categories"]:
        feats[f"loc_{cat}"] = (loc == cat).astype(int)

    # 4. Return exactly the saved column order, all as numbers
    return feats[config["meta_cols"]].astype(float)

"""Candidate splitter that balances diagnosis and lesion size together."""

import random
import warnings

import pandas as pd


SPLIT_NAMES = ("train", "val", "test")
FRACTIONS = (0.70, 0.15, 0.15)


def split_by_lesion_size(
    metadata: pd.DataFrame, *, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return train, validation, and test rows, keeping each lesion together.

    Aim for 70/15/15 of lesions in each diagnosis and size band (1, 2, or
    3+ images). Each band with enough lesions covers all three splits.
    Small bands favor diagnosis coverage and report any missing bands.
    The seed controls lesion assignments independently of input row order.
    Returned frames preserve the input columns, index, and within-split order.
    """
    columns = ("lesion_id", "image_id", "dx")
    if not isinstance(metadata, pd.DataFrame):
        raise TypeError("metadata must be a pandas DataFrame.")
    if not metadata.columns.is_unique:
        raise ValueError("Metadata column names must be unique.")
    for column in columns:
        if column not in metadata:
            raise ValueError(f"Missing required column: {column}.")
        if metadata[column].isna().any() or metadata[column].map(
            lambda value: isinstance(value, str) and not value.strip()
        ).any():
            raise ValueError(f"Column '{column}' contains missing or blank values.")
    if metadata["image_id"].duplicated().any():
        raise ValueError("Duplicate image_id values found.")

    grouped = metadata.groupby("lesion_id", sort=True, observed=True)
    conflicts = grouped["dx"].nunique()
    if conflicts.gt(1).any():
        raise ValueError(f"Conflicting diagnosis labels for lesion_id {conflicts.idxmax()!r}.")
    if grouped.ngroups < 3:
        raise ValueError("At least three distinct lesions are required.")
    lesions = grouped.agg(dx=("dx", "first"), image_count=("image_id", "size"))
    lesions["size_band"] = lesions["image_count"].clip(upper=3)
    assignments = {}
    total_counts = [0, 0, 0]
    remaining = len(lesions)
    limitations = []
    rng = random.Random(seed)

    for diagnosis, diagnosis_lesions in lesions.groupby("dx", sort=True, observed=True):
        diagnosis_counts = [0, 0, 0]
        bands = diagnosis_lesions.groupby("size_band", sort=True)
        # Larger bands first so small bands can fill gaps in diagnosis coverage.
        for band, stratum in sorted(bands, key=lambda item: -len(item[1])):
            lesion_ids = stratum.index.tolist()
            rng.shuffle(lesion_ids)
            band_counts = [0, 0, 0]
            targets = [fraction * len(lesion_ids) for fraction in FRACTIONS]
            for position, lesion_id in enumerate(lesion_ids):
                empty = [i for i, count in enumerate(total_counts) if count == 0]
                if len(lesion_ids) >= 3 and position < 3:
                    split = position
                else:
                    # Reserve the last lesions for empty splits if needed.
                    candidates = empty if remaining == len(empty) else range(3)
                    split = max(
                        candidates,
                        key=lambda i: (
                            # A small band cannot cover every split. Prefer a
                            # split still missing this diagnosis, then this band.
                            len(lesion_ids) < 3 and diagnosis_counts[i] == 0,
                            len(lesion_ids) < 3 and band_counts[i] == 0,
                            targets[i] - band_counts[i],
                            FRACTIONS[i] * len(diagnosis_lesions) - diagnosis_counts[i],
                            FRACTIONS[i] * len(lesions) - total_counts[i],
                        ),
                    )
                assignments[lesion_id] = split
                band_counts[split] += 1
                diagnosis_counts[split] += 1
                total_counts[split] += 1
                remaining -= 1

            missing = [name for name, count in zip(SPLIT_NAMES, band_counts) if count == 0]
            if missing:
                label = "3+" if band == 3 else str(band)
                limitations.append(
                    f"{diagnosis} / {label} images ({len(stratum)} lesions): "
                    f"missing from {', '.join(missing)}"
                )
        missing = [name for name, count in zip(SPLIT_NAMES, diagnosis_counts) if count == 0]
        if missing:
            limitations.append(f"{diagnosis} overall: missing from {', '.join(missing)}")

    if limitations:
        warnings.warn("Limited coverage in small strata: " + "; ".join(limitations), stacklevel=2)

    split_ids = metadata["lesion_id"].map(assignments)
    train, validation, test = (metadata.loc[split_ids == i].copy() for i in range(3))
    return train, validation, test

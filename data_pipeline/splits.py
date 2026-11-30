"""Split image metadata while keeping photos of each lesion together."""

import random
import warnings

import pandas as pd


def split_by_lesion(
    metadata: pd.DataFrame, *, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return independent train, validation, and test DataFrames.

    Aim for 70%, 15%, and 15% of image rows, respectively. Every image
    of a lesion goes into the same split. A diagnosis with at least three
    lesions is represented in all three splits. If any diagnosis is absent
    from a split, emit a UserWarning that names the diagnosis and split.

    The input must contain lesion_id, image_id, and dx. At least three
    distinct lesions are needed. Each output keeps all input columns,
    row labels, and the original order of its rows.
    """
    if not isinstance(metadata, pd.DataFrame):
        raise TypeError("metadata must be a pandas DataFrame.")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer.")
    if not metadata.columns.is_unique:
        raise ValueError("Metadata column names must be unique.")

    required_columns = ["lesion_id", "image_id", "dx"]
    missing_columns = set(required_columns) - set(metadata.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing_columns))}.")
    for column in required_columns:
        values = metadata[column]
        if values.isna().any() or values.map(_is_blank).any():
            raise ValueError(f"Column '{column}' contains missing or blank values.")
    if metadata["image_id"].duplicated().any():
        raise ValueError("Duplicate image_id values found. Each image must appear once.")

    lesions = metadata.groupby("lesion_id", sort=False, observed=True)
    conflicts = lesions["dx"].nunique()
    if (conflicts > 1).any():
        lesion_id = conflicts[conflicts > 1].index[0]
        raise ValueError(f"Conflicting diagnosis labels for lesion_id {lesion_id!r}.")
    if lesions.ngroups < 3:
        raise ValueError("At least three distinct lesions are required for three nonempty splits.")

    lesion_table = lesions.agg(diagnosis=("dx", "first"), image_count=("image_id", "size"))
    split_names = ("train", "validation", "test")
    fractions = (0.70, 0.15, 0.15)
    total_targets = [fraction * len(metadata) for fraction in fractions]
    total_counts = [0, 0, 0]
    assignments = {}
    missing_coverage = []
    remaining_lesions = len(lesion_table)
    rng = random.Random(seed)

    # Process diagnoses with more lesions first so those that can cover every
    # split establish that coverage before the rarest diagnoses are assigned.
    diagnoses = lesion_table.groupby("diagnosis", sort=False, observed=True)
    for diagnosis, group in sorted(diagnoses, key=lambda item: len(item[1]), reverse=True):
        groups = list(group["image_count"].items())
        rng.shuffle(groups)
        groups.sort(key=lambda item: item[1], reverse=True)
        class_targets = [fraction * group["image_count"].sum() for fraction in fractions]
        class_counts = [0, 0, 0]

        for position, (lesion_id, image_count) in enumerate(groups):
            empty_splits = [i for i, count in enumerate(total_counts) if count == 0]
            if len(groups) >= 3 and position < 3:
                # Give each split one whole lesion of this diagnosis.
                split = position
            else:
                # If we are running out of lesions, fill the remaining empty
                # splits before optimizing the class proportions.
                candidates = range(3)
                if remaining_lesions == len(empty_splits):
                    candidates = empty_splits
                elif len(groups) == 2 and position == 1:
                    # Two lesions can cover two splits, even when their class
                    # is too rare to appear in all three.
                    candidates = [i for i, count in enumerate(class_counts) if count == 0]
                split = max(
                    candidates,
                    key=lambda i: (
                        class_targets[i] - class_counts[i],
                        total_targets[i] - total_counts[i],
                    ),
                )

            assignments[lesion_id] = split
            class_counts[split] += image_count
            total_counts[split] += image_count
            remaining_lesions -= 1

        absent = [name for name, count in zip(split_names, class_counts) if count == 0]
        if absent:
            missing_coverage.append(f"{diagnosis!r} (missing from {', '.join(absent)})")

    if missing_coverage:
        warnings.warn(
            "Full class coverage is impossible with fewer than three lesions per diagnosis: "
            + "; ".join(missing_coverage),
            UserWarning,
            stacklevel=2,
        )

    # Apply the assignment back to the original rows without dropping any metadata.
    split_ids = metadata["lesion_id"].map(assignments)
    train, validation, test = (metadata.loc[split_ids == i].copy() for i in range(3))
    return train, validation, test


def _is_blank(value: object) -> bool:
    """Catch empty strings and whitespace as well as pandas missing values."""
    return isinstance(value, str) and not value.strip()

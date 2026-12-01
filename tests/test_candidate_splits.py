"""Test the candidate splitter with synthetic diagnoses and lesion sizes."""

import pandas as pd
import pytest

from data_pipeline.candidate_splits import split_by_lesion_size


def _metadata(sizes_by_diagnosis):
    rows = []
    for dx, sizes in sizes_by_diagnosis.items():
        for lesion_number, size in enumerate(sizes):
            lesion_id = f"{dx}-{lesion_number}"
            for photo in range(size):
                rows.append((lesion_id, f"{lesion_id}-{photo}", dx, 40))
    return pd.DataFrame(rows, columns=["lesion_id", "image_id", "dx", "age"])


def test_balances_diagnosis_and_size_without_splitting_lesions():
    metadata = _metadata({"nv": [1, 2, 3, 6] * 40, "mel": [1, 2, 3, 5] * 20})
    splits = split_by_lesion_size(metadata)
    combined = pd.concat(splits)
    assert combined["image_id"].is_unique
    pd.testing.assert_frame_equal(combined.sort_index(), metadata)
    assert sum(split["lesion_id"].nunique() for split in splits) == metadata["lesion_id"].nunique()

    def band_counts(frame):
        lesions = frame.groupby("lesion_id").agg(dx=("dx", "first"), size=("image_id", "size"))
        return lesions.groupby(["dx", lesions["size"].clip(upper=3)]).size()

    for split, fraction in zip(splits, (0.70, 0.15, 0.15)):
        assert band_counts(split).to_dict() == (band_counts(metadata) * fraction).to_dict()


def test_seed_42_assignments_survive_row_reordering():
    metadata = _metadata({"nv": [1, 2, 3] * 20, "mel": [1, 2, 4] * 20})
    first = split_by_lesion_size(metadata, seed=42)
    shuffled = split_by_lesion_size(metadata.sample(frac=1, random_state=7), seed=42)
    assert [set(split["image_id"]) for split in first] == [
        set(split["image_id"]) for split in shuffled
    ]


def test_small_bands_warn_and_keep_feasible_diagnosis_coverage():
    metadata = _metadata({"mel": [1, 2, 5], "nv": [1] * 20, "df": [2]})
    with pytest.warns(UserWarning, match="Limited coverage in small strata.*df overall"):
        splits = split_by_lesion_size(metadata)
    assert all({"mel", "nv"} <= set(split["dx"]) for split in splits)
    assert sum("df" in set(split["dx"]) for split in splits) == 1


def test_three_rare_diagnoses_still_produce_three_nonempty_splits():
    metadata = _metadata({"mel": [1], "nv": [2], "df": [3]})
    with pytest.warns(UserWarning, match="Limited coverage in small strata"):
        splits = split_by_lesion_size(metadata)
    assert [split["lesion_id"].nunique() for split in splits] == [1, 1, 1]


def test_conflicting_lesion_labels_are_rejected():
    metadata = _metadata({"nv": [2, 2, 2]})
    metadata.loc[0, "dx"] = "mel"
    with pytest.raises(ValueError, match="Conflicting diagnosis labels.*nv-0"):
        split_by_lesion_size(metadata)

"""Exercise grouped splitting with synthetic metadata and no image files."""

import pandas as pd
import pytest

from data_pipeline.splits import split_by_lesion


@pytest.fixture
def metadata():
    """Give each diagnosis 20 lesions with one to three photos per lesion."""
    rows = []
    for diagnosis in ("nv", "mel", "df"):
        for lesion_number in range(20):
            lesion_id = f"{diagnosis}-{lesion_number}"
            for photo in range(1 + lesion_number % 3):
                rows.append((lesion_id, f"{lesion_id}-{photo}", diagnosis, 40))
    return pd.DataFrame(rows, columns=["lesion_id", "image_id", "dx", "age"])


def test_splits_keep_lesions_together_and_preserve_every_row(metadata):
    # Repeated row indices should have no bearing on image identity.
    metadata.index = metadata.index // 2
    original = metadata.copy()
    train, validation, test = split_by_lesion(metadata)
    assert all(len(split) > 0 for split in (train, validation, test))
    train_ids, validation_ids, test_ids = (
        set(split["lesion_id"]) for split in (train, validation, test)
    )
    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)

    combined = pd.concat([train, validation, test])
    assert combined["image_id"].is_unique
    pd.testing.assert_frame_equal(
        combined.sort_values("image_id"), original.sort_values("image_id")
    )
    pd.testing.assert_frame_equal(metadata, original)


def test_seed_reproduces_assignments(metadata):
    default = split_by_lesion(metadata)
    explicit = split_by_lesion(metadata, seed=42)
    for first, second in zip(default, explicit):
        pd.testing.assert_frame_equal(first, second)
    assert set(default[0]["lesion_id"]) != set(split_by_lesion(metadata, seed=7)[0]["lesion_id"])


def test_size_and_class_proportions(metadata):
    splits = split_by_lesion(metadata)
    total_class_counts = metadata["dx"].value_counts()
    largest_lesion = metadata.groupby("lesion_id").size().max()
    for split, fraction in zip(splits, (0.70, 0.15, 0.15)):
        assert abs(len(split) - fraction * len(metadata)) <= 3 * largest_lesion
        class_counts = split["dx"].value_counts().reindex(total_class_counts.index, fill_value=0)
        assert (class_counts > 0).all()
        assert ((class_counts - fraction * total_class_counts).abs() <= largest_lesion).all()


def _metadata_from_lesion_sizes(sizes_by_diagnosis):
    """Make one row per image from a list of lesion sizes for each diagnosis."""
    rows = []
    for diagnosis, sizes in sizes_by_diagnosis.items():
        for lesion_number, size in enumerate(sizes):
            lesion_id = f"{diagnosis}-{lesion_number}"
            for photo in range(size):
                rows.append((lesion_id, f"{lesion_id}-{photo}", diagnosis))
    return pd.DataFrame(rows, columns=["lesion_id", "image_id", "dx"])


def _check_integrity_and_report(metadata, splits, scenario):
    """Check grouping, exact row preservation, and feasible class coverage."""
    by_split = dict(zip(("Train", "Validation", "Test"), splits))
    combined = pd.concat(
        [split.assign(split_name=name) for name, split in by_split.items()]
    )
    assert all(not split.empty for split in splits)
    assert combined.groupby("lesion_id")["split_name"].nunique().eq(1).all()
    assert combined["image_id"].is_unique
    pd.testing.assert_frame_equal(
        combined.drop(columns="split_name").sort_values("image_id"),
        metadata.sort_values("image_id"),
    )

    class_counts = pd.crosstab(combined["dx"], combined["split_name"])
    class_counts = class_counts.reindex(columns=list(by_split), fill_value=0)
    lesions_per_class = metadata.groupby("dx")["lesion_id"].nunique()
    eligible_classes = lesions_per_class[lesions_per_class >= 3].index
    assert class_counts.loc[eligible_classes].gt(0).all().all()

    percentages = class_counts.sum() * 100 / len(metadata)
    print(f"\n{scenario} image percentages: {percentages.round(2).to_dict()}")
    print(class_counts.to_string())
    return class_counts, percentages


def test_uneven_lesions_limit_how_close_splits_can_get():
    metadata = _metadata_from_lesion_sizes({"nv": [1, 2, 5, 10]})
    splits = split_by_lesion(metadata)
    _, percentages = _check_integrity_and_report(metadata, splits, "Uneven lesions")

    # With 18 images, putting either large lesion in an evaluation split puts
    # that split at 27.78% or more. Putting both in training makes it at least
    # 83.33%. Even a 10 percentage point tolerance is therefore impossible.
    target_percentages = pd.Series({"Train": 70, "Validation": 15, "Test": 15})
    largest_deviation = (percentages - target_percentages).abs().max()
    unavoidable_deviation = min(5 / 18 * 100 - 15, 15 / 18 * 100 - 70)
    assert largest_deviation == pytest.approx(unavoidable_deviation)


def test_severely_imbalanced_seven_class_metadata():
    metadata = _metadata_from_lesion_sizes(
        {
            "nv": [1, 2, 5, 10] * 100,
            "mel": [1, 2, 5] * 15,
            "bkl": [1, 2, 5] * 10,
            "bcc": [1, 2] * 10,
            "akiec": [1, 2, 5],
            "vasc": [1, 2],
            "df": [1],
        }
    )
    with pytest.warns(UserWarning, match="Full class coverage is impossible") as messages:
        splits = split_by_lesion(metadata)
    warning = str(messages[0].message)
    assert "'vasc' (missing from" in warning
    assert "'df' (missing from" in warning

    class_counts, percentages = _check_integrity_and_report(
        metadata, splits, "Imbalanced seven classes"
    )
    assert class_counts.loc["vasc"].gt(0).sum() == 2
    assert class_counts.loc["df"].gt(0).sum() == 1
    target_percentages = pd.Series({"Train": 70, "Validation": 15, "Test": 15})
    assert (percentages - target_percentages).abs().le(1).all()


def test_rare_class_warning_and_nonempty_splits():
    metadata = pd.DataFrame(
        [("a", "a1", "nv"), ("a", "a2", "nv"), ("b", "b1", "mel"), ("c", "c1", "df")],
        columns=["lesion_id", "image_id", "dx"],
    )
    with pytest.warns(UserWarning, match="Full class coverage is impossible.*'df'"):
        splits = split_by_lesion(metadata)
    assert [split["lesion_id"].nunique() for split in splits] == [1, 1, 1]
    assert sum(len(split) for split in splits) == len(metadata)


def test_two_lesions_cover_two_splits(metadata):
    keep = (metadata["dx"] != "df") | metadata["lesion_id"].isin(["df-2", "df-5"])
    with pytest.warns(UserWarning, match="Full class coverage is impossible.*'df'"):
        splits = split_by_lesion(metadata.loc[keep])
    assert sum("df" in set(split["dx"]) for split in splits) == 2


@pytest.mark.parametrize("column", ["lesion_id", "image_id", "dx"])
@pytest.mark.parametrize("value", [None, "", "  "])
def test_missing_values_are_rejected(metadata, column, value):
    metadata.loc[0, column] = value
    with pytest.raises(ValueError, match=f"Column '{column}' contains missing or blank"):
        split_by_lesion(metadata)


def test_missing_column_is_rejected(metadata):
    with pytest.raises(ValueError, match="Missing required columns: dx"):
        split_by_lesion(metadata.drop(columns="dx"))


def test_duplicate_image_id_is_rejected(metadata):
    with pytest.raises(ValueError, match="Duplicate image_id"):
        split_by_lesion(pd.concat([metadata, metadata.iloc[[0]]]))


def test_conflicting_diagnoses_are_rejected(metadata):
    same_lesion = metadata["lesion_id"] == "nv-1"
    metadata.loc[metadata.index[same_lesion][0], "dx"] = "mel"
    with pytest.raises(ValueError, match="Conflicting diagnosis labels.*nv-1"):
        split_by_lesion(metadata)


def test_too_few_lesions_are_rejected(metadata):
    with pytest.raises(ValueError, match="At least three distinct lesions"):
        split_by_lesion(metadata.iloc[:3])


def test_wrong_input_type_is_rejected():
    with pytest.raises(TypeError, match="metadata must be a pandas DataFrame"):
        split_by_lesion([])


def test_wrong_seed_type_is_rejected(metadata):
    with pytest.raises(TypeError, match="seed must be an integer"):
        split_by_lesion(metadata, seed="42")

"""Generate HAM10000 split CSVs with python -m data_pipeline.make_splits."""

import argparse
from pathlib import Path
import warnings

import pandas as pd

from data_pipeline.splits import split_by_lesion


EXPECTED_IMAGES = 10_015
DIAGNOSES = {"akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"}


def _validate_splits(metadata: pd.DataFrame, splits: dict[str, pd.DataFrame]) -> None:
    """Check that every original image belongs to exactly one valid split."""
    if any(split.empty for split in splits.values()):
        raise ValueError("Train, validation, and test must all contain images.")

    combined = pd.concat(splits.values(), ignore_index=True)
    if len(combined) != EXPECTED_IMAGES:
        raise ValueError(f"Expected {EXPECTED_IMAGES:,} output images, got {len(combined):,}.")
    if combined["image_id"].duplicated().any():
        raise ValueError("An image_id occurs more than once across the splits.")

    lesions_per_split = sum(split["lesion_id"].nunique() for split in splits.values())
    if lesions_per_split != combined["lesion_id"].nunique():
        raise ValueError("A lesion_id occurs in multiple splits.")

    # Sorting by image ID lets us compare every metadata field independently
    # of the order in which the split DataFrames were combined.
    if not combined.set_index("image_id").sort_index().equals(
        metadata.set_index("image_id").sort_index()
    ):
        raise ValueError("Split output has missing, unexpected, or changed image records.")

    lesion_counts = metadata.groupby("dx")["lesion_id"].nunique()
    feasible_classes = set(lesion_counts[lesion_counts >= len(splits)].index)
    for name, split in splits.items():
        missing = feasible_classes - set(split["dx"])
        if missing:
            raise ValueError(f"{name} is missing diagnoses with enough lesions: {sorted(missing)}.")


def _print_summary(splits: dict[str, pd.DataFrame], coverage_warnings: list) -> None:
    """Print image and lesion totals, plus counts and percentages by diagnosis."""
    total_images = sum(len(split) for split in splits.values())
    print("HAM10000 split summary (seed 42)")
    total_lesions = 0
    for name, split in splits.items():
        lesions = split["lesion_id"].nunique()
        total_lesions += lesions
        print(f"{name:5}  {len(split):5,} images ({len(split) / total_images:6.2%})  {lesions:5,} lesions")
    print(f"Total  {total_images:,} images, {total_lesions:,} unique lesions")
    print("Validation passed: all original records preserved, zero duplicate images, zero lesion overlap.")

    counts = pd.DataFrame({name: split["dx"].value_counts() for name, split in splits.items()})
    counts = counts.fillna(0).astype(int).sort_index()
    percentages = counts.div(counts.sum(axis=1), axis=0) * 100
    print("\nImages per diagnosis")
    print(counts.to_string())
    print("\nPercentage of each diagnosis assigned to each split")
    print(percentages.to_string(float_format=lambda value: f"{value:.2f}%"))
    if coverage_warnings:
        for warning in coverage_warnings:
            print(f"Warning: {warning.message}")
    else:
        print("\nClass coverage: all seven diagnoses are represented in every split.")


def make_splits(input_csv: Path, output_dir: Path) -> None:
    """Read HAM10000 metadata, validate the grouped splits, and write three CSVs."""
    output_paths = {name: output_dir / f"{name}.csv" for name in ("train", "val", "test")}
    existing = [str(path) for path in output_paths.values() if path.exists()]
    if existing:
        raise FileExistsError(f"Split CSVs already exist: {', '.join(existing)}. Choose another output directory.")

    # Keep CSV values as text, including empty optional fields such as age.
    metadata = pd.read_csv(input_csv, dtype=str, keep_default_na=False)
    missing = {"image_id", "lesion_id", "dx"} - set(metadata.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}.")
    if len(metadata) != EXPECTED_IMAGES:
        raise ValueError(f"Expected {EXPECTED_IMAGES:,} input images, got {len(metadata):,}.")
    if set(metadata["dx"]) != DIAGNOSES:
        raise ValueError("The input dx column must contain the seven HAM10000 diagnosis codes.")
    absolute_path = r"^(?:[A-Za-z]:[\\/]|[\\/])"
    if any(metadata[column].str.match(absolute_path).any() for column in metadata):
        raise ValueError("Input metadata contains absolute paths. Use the original metadata CSV.")

    with warnings.catch_warnings(record=True) as coverage_warnings:
        warnings.simplefilter("always", UserWarning)
        train, validation, test = split_by_lesion(metadata, seed=42)
    splits = {"train": train, "val": validation, "test": test}
    _validate_splits(metadata, splits)

    output_dir.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for name, path in output_paths.items():
            # Exclusive mode also prevents an overwrite after the initial check.
            with path.open("x", encoding="utf-8", newline="") as output:
                created.append(path)
                splits[name].to_csv(output, index=False)
    except (OSError, ValueError, KeyboardInterrupt):
        # Remove only files opened by this run if writing stopped partway.
        for path in created:
            path.unlink(missing_ok=True)
        raise

    _print_summary(splits, coverage_warnings)
    print(f"\nSaved train.csv, val.csv, and test.csv to {output_dir}")


def main() -> None:
    """Parse command-line paths and display a short message when validation fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/HAM10000_metadata.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    try:
        make_splits(args.input, args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()

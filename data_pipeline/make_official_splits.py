"""Reproduce the approved HAM10000 split with python -m data_pipeline.make_official_splits."""

import argparse
from hashlib import sha256
from pathlib import Path

import pandas as pd

from data_pipeline.candidate_splits import SPLIT_NAMES, split_by_lesion_size
from data_pipeline.make_splits import DIAGNOSES, _validate_splits


OFFICIAL_SPLITS = {
    "train": (7004, 5228, "c961f9f4804f7c8db88d8256b4a1a880588c497f0eba4188277521336df4d2c6"),
    "val": (1506, 1121, "d73f44ac6dab12422955f030b8a7d035f80d83081a702d575745f0380f2b4392"),
    "test": (1505, 1121, "e5abdaec099ea6562c0f6ae02090334a12161e95487a7228075ca95213972326"),
}


def make_official_splits(input_csv: Path, output_dir: Path) -> None:
    """Validate the approved split and write it to unused output paths."""
    paths = {name: output_dir / f"{name}.csv" for name in SPLIT_NAMES}
    for path in paths.values():
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Output already exists: {path}. Choose a fresh output directory.")

    metadata = pd.read_csv(input_csv, dtype=str, keep_default_na=False)
    splits = dict(zip(SPLIT_NAMES, split_by_lesion_size(metadata, seed=42)))
    _validate_splits(metadata, splits)

    csv_bytes = {}
    for name, split in splits.items():
        images, lesions, expected_hash = OFFICIAL_SPLITS[name]
        if (len(split), split["lesion_id"].nunique()) != (images, lesions):
            raise ValueError(f"{name}.csv does not match the approved image and lesion counts.")
        if set(split["dx"]) != DIAGNOSES:
            raise ValueError(f"{name}.csv must contain all seven HAM10000 diagnoses.")

        # The approved files use Windows line endings. Set them explicitly so
        # the same metadata produces identical bytes on Windows and Colab.
        data = split.to_csv(index=False, lineterminator="\r\n").encode("utf-8")
        if sha256(data).hexdigest() != expected_hash:
            raise ValueError(
                f"{name}.csv does not match the approved SHA-256. "
                "Check the source metadata, its row order, and the pandas version."
            )
        csv_bytes[name] = data

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, path in paths.items():
        # Exclusive creation also protects a file created after the initial check.
        with path.open("xb") as output:
            output.write(csv_bytes[name])
        print(f"{path}  SHA-256 {OFFICIAL_SPLITS[name][2]}")


def main() -> None:
    """Run the generator from the repository root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/HAM10000_metadata.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    try:
        make_official_splits(args.input, args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()

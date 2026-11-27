"""Generate candidate CSVs with python -m data_pipeline.make_candidate_splits."""

from pathlib import Path

import pandas as pd

from data_pipeline.candidate_splits import SPLIT_NAMES, split_by_lesion_size
from data_pipeline.make_splits import _validate_splits


def main() -> None:
    """Validate the candidate and write it under its own output directory."""
    metadata = pd.read_csv("data/raw/HAM10000_metadata.csv", dtype=str, keep_default_na=False)
    output_dir = Path("data/processed/candidate_v2")
    paths = {name: output_dir / f"{name}.csv" for name in SPLIT_NAMES}
    existing = [path for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError(f"Candidate CSV already exists: {existing[0]}")

    splits = dict(zip(SPLIT_NAMES, split_by_lesion_size(metadata, seed=42)))
    _validate_splits(metadata, splits)
    output_dir.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for name, path in paths.items():
            with path.open("x", encoding="utf-8", newline="") as output:
                created.append(path)
                splits[name].to_csv(output, index=False)
    except (OSError, ValueError, KeyboardInterrupt):
        for path in created:
            path.unlink(missing_ok=True)
        raise
    print(f"Saved validated candidate split CSVs to {output_dir}")


if __name__ == "__main__":
    main()

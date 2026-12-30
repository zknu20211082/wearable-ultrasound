"""Validate input paths and file counts before preprocessing."""

from pathlib import Path

import pandas as pd


def check(base):
    expected = {
        "D1/dataset.csv": 1,
        "D1/hdf5_files/*.h5": 36,
        "D1/us_videos/*.mp4": 36,
        "D2/ProcessedData/P*.mat": 42,
        "D3/Processed_update/P*.mat": 26,
        "D4/ScientificData/Task 3/*/*FL*mat": 45,
    }
    for pattern, n in expected.items():
        paths = list(base.glob(pattern))
        if len(paths) != n or any(p.stat().st_size == 0 for p in paths):
            raise ValueError(
                f"{pattern} requires {n} nonempty files, found {len(paths)}"
            )
    participants = pd.read_csv(base / "D1/dataset.csv").participant_id
    for folder in ("hdf5_files", "us_videos"):
        if set(participants) != {
            f.stem
            for f in (base / "D1" / folder).glob("*")
            if f.suffix in (".mp4", ".h5")
        }:
            raise ValueError(f"Unmatched identifiers in {folder}")
    print("All four input collections passed file count and path checks.")


if __name__ == "__main__":
    check(Path("data/raw"))

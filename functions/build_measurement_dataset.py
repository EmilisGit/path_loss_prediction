from __future__ import annotations

import os
from pathlib import Path

def combine_zipped_csvs_to_parquet(
    input_dir: str | os.PathLike,
    output_parquet_path: str | os.PathLike,
    *,
    csv_suffix: str = ".csv",
    encoding: str = "utf-8",
    errors: str = "replace",
    delimiter: str = ",",
    engine: str = "pyarrow",
) -> Path:
    """
    Combines the first CSV found inside each .zip in input_dir into one Parquet file.
    """
    from zipfile import ZipFile
    import pandas as pd

    input_dir = Path(input_dir)
    output_parquet_path = Path(output_parquet_path)
    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)

    zip_paths = sorted(input_dir.glob("*.zip"))
    if not zip_paths:
        raise FileNotFoundError(f"No .zip files found in: {input_dir}")

    dfs: list[pd.DataFrame] = []
    for zpath in zip_paths:
        print(f"Reading {zpath}")
        with ZipFile(zpath) as zf:
            members = [n for n in zf.namelist() if n.lower().endswith(csv_suffix)]
            if not members:
                continue
            with zf.open(members[0], "r") as f:
                dfs.append(pd.read_csv(f, encoding=encoding, sep=delimiter))

    if not dfs:
        raise ValueError("No CSVs found inside zip files.")

    pd.concat(dfs, ignore_index=True).to_parquet(output_parquet_path, index=False, engine=engine)
    return output_parquet_path

if __name__ == "__main__":
    combine_zipped_csvs_to_parquet("datasets", "netztest2025-2026.parquet")
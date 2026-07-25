"""
Create a smaller working sample from the raw CICIoT2023 files.

Run from the project root:

    python -m src.preprocessing.create_sample
"""

from pathlib import Path

import pandas as pd

from .load_data import (
    build_dtype_map,
    find_ciciot_files,
    read_ciciot_csv,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "CICIoT2023"
)

DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ciciot_sample.csv"
)

RANDOM_STATE = 42


def create_sample(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    sample_size: int = 500_000,
) -> pd.DataFrame:
    """
    Create a smaller dataset sample from CICIoT2023 raw data.

    Rows are drawn evenly from every merged file, so the sample keeps
    the natural class balance of the full dataset rather than
    rebalancing it. The heavy skew towards attack traffic is a property
    of the problem and belongs in the modelling stage, not here.

    Parameters:
        input_path: folder containing Merged*.csv files
        output_path: destination CSV
        sample_size: approximate total number of rows

    Returns:
        the sampled DataFrame
    """
    output_path = Path(output_path)

    csv_files = find_ciciot_files(input_path)

    print(f"Found {len(csv_files)} files")

    rows_per_file = sample_size // len(csv_files)

    if rows_per_file < 1:
        raise ValueError(
            f"sample_size={sample_size:,} is too small to draw at "
            f"least one row from each of {len(csv_files)} files."
        )

    dtype_map = build_dtype_map(csv_files[0])

    samples = []

    for file in csv_files:
        print(f"Processing {file.name}")

        df = read_ciciot_csv(file, dtype_map=dtype_map)

        sample = df.sample(
            n=min(rows_per_file, len(df)),
            random_state=RANDOM_STATE,
        )

        samples.append(sample)

    result = pd.concat(
        samples,
        ignore_index=True,
    )

    result = result.sample(
        frac=1,
        random_state=RANDOM_STATE,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        output_path,
        index=False,
    )

    print("Sample created")
    print(f"Shape:  {result.shape}")
    print(f"Output: {output_path}")

    return result


if __name__ == "__main__":

    create_sample(sample_size=500_000)

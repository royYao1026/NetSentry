from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd


LABEL_COLUMN = "Label"

# CICIoT2023 features are flow statistics and protocol flags. None of
# them need 64-bit precision, and float32 halves the memory footprint
# of a full load.
FEATURE_DTYPE = np.float32

DEFAULT_CHUNK_SIZE = 500_000


def find_ciciot_files(data_path: str | Path) -> list[Path]:
    """
    List the merged CICIoT2023 CSV files in sorted order.

    Raises:
        FileNotFoundError: if the folder holds no Merged*.csv files.
    """
    data_path = Path(data_path)

    csv_files = sorted(data_path.glob("Merged*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No Merged*.csv files found in {data_path}"
        )

    return csv_files


def build_dtype_map(csv_file: str | Path) -> dict[str, object]:
    """
    Build a memory efficient dtype map from a file header.

    Every column except the label is read as float32.
    """
    header = pd.read_csv(csv_file, nrows=0)

    return {
        column: (
            "str"
            if column == LABEL_COLUMN
            else FEATURE_DTYPE
        )
        for column in header.columns
    }


def read_ciciot_csv(
    csv_file: str | Path,
    dtype_map: dict[str, object] | None = None,
    **read_csv_kwargs,
) -> pd.DataFrame:
    """
    Read a single CICIoT2023 CSV with the compact dtypes applied.

    Parameters:
        csv_file: path to one Merged*.csv file
        dtype_map: reuse a map from build_dtype_map to skip re-reading
            the header for every file
        read_csv_kwargs: forwarded to pandas.read_csv
    """
    if dtype_map is None:
        dtype_map = build_dtype_map(csv_file)

    return pd.read_csv(
        csv_file,
        dtype=dtype_map,
        **read_csv_kwargs,
    )


def iter_ciciot_chunks(
    data_path: str | Path,
    chunksize: int = DEFAULT_CHUNK_SIZE,
    max_files: int | None = None,
) -> Iterator[pd.DataFrame]:
    """
    Stream CICIoT2023 in bounded chunks.

    The full dataset is roughly 8.7 GB on disk and does not fit
    comfortably in memory. Use this for aggregation, sampling and any
    other single pass over every record.

    Example:
        counts = Counter()

        for chunk in iter_ciciot_chunks(DATA_PATH):
            counts.update(chunk["Label"].value_counts().to_dict())

    Yields:
        pandas.DataFrame of at most chunksize rows
    """
    csv_files = find_ciciot_files(data_path)[:max_files]

    dtype_map = build_dtype_map(csv_files[0])

    for file in csv_files:
        reader = read_ciciot_csv(
            file,
            dtype_map=dtype_map,
            chunksize=chunksize,
        )

        for chunk in reader:
            yield chunk


def load_ciciot_data(
    data_path: str | Path,
    max_files: int | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load CICIoT2023 merged CSV files into a single DataFrame.

    The complete dataset needs well over 8 GB of RAM even with float32
    features. Pass max_files to bound the load, or use
    iter_ciciot_chunks when a single streaming pass is enough.

    Parameters:
        data_path: folder containing Merged*.csv files
        max_files: read only the first N files
        verbose: print per-file progress

    Returns:
        pandas.DataFrame
    """
    csv_files = find_ciciot_files(data_path)

    total_files = len(csv_files)
    csv_files = csv_files[:max_files]

    print(
        f"Found {total_files} files, "
        f"loading {len(csv_files)}"
    )

    dtype_map = build_dtype_map(csv_files[0])

    dataframes = []

    for file in csv_files:
        if verbose:
            print(f"Loading {file.name}")

        dataframes.append(
            read_ciciot_csv(file, dtype_map=dtype_map)
        )

    data = pd.concat(
        dataframes,
        ignore_index=True,
    )

    # Free the per-file frames before reporting memory.
    dataframes.clear()

    # Applied after concat: categories differ per file, and pandas
    # falls back to object dtype when concatenating mismatched ones.
    data[LABEL_COLUMN] = data[LABEL_COLUMN].astype("category")

    memory_gb = (
        data.memory_usage(deep=True).sum() / 1024**3
    )

    print("Dataset loaded")
    print(f"Shape:  {data.shape}")
    print(f"Memory: {memory_gb:.2f} GB")

    return data


if __name__ == "__main__":

    DATA_PATH = "data/raw/CICIoT2023"

    # Only the first few files by default: loading all 63 exhausts
    # memory on most machines.
    df = load_ciciot_data(DATA_PATH, max_files=2)

    print(df.head())

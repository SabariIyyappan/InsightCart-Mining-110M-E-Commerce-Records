"""Data loading utilities for the CMPE-255 e-commerce project."""

import os
from pathlib import Path
from typing import Iterator, Optional, Union

import duckdb
import pandas as pd

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
WAREHOUSE_PATH = PROCESSED_DIR / "warehouse.duckdb"

RAW_COLS = [
    "event_time", "event_type", "product_id", "category_id",
    "category_code", "brand", "price", "user_id", "user_session",
]

DTYPE_MAP = {
    "event_type": "category",
    "product_id": str,
    "category_id": str,
    "category_code": str,
    "brand": str,
    "price": "float32",
    "user_id": str,
    "user_session": str,
}


def load_raw_csv(
    month: str,
    chunksize: int = 500_000,
    nrows: Optional[int] = None,
) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
    """Load a raw monthly CSV via chunked DuckDB read.

    Args:
        month: "Oct" or "Nov" (matches filename prefix 2019-Oct.csv / 2019-Nov.csv).
        chunksize: Rows per chunk. Pass None to load the full file as one DataFrame.
        nrows: If set, load only this many rows total (useful for sampling).

    Returns:
        A single DataFrame when chunksize is None, otherwise a pandas chunk iterator.
    """
    csv_path = RAW_DIR / f"2019-{month}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV not found at {csv_path}. "
            "Run: kaggle datasets download -d mkechinov/ecommerce-behavior-data-from-multi-category-store"
            f" -p {RAW_DIR}/ --unzip"
        )

    if chunksize is None:
        limit_clause = f"LIMIT {nrows}" if nrows else ""
        con = duckdb.connect()
        df = con.execute(
            f"SELECT * FROM read_csv_auto('{csv_path}', header=True) {limit_clause}"
        ).df()
        con.close()
        return _cast_dtypes(df)

    return _chunked_read(csv_path, chunksize=chunksize, nrows=nrows)


def _chunked_read(
    csv_path: Path, chunksize: int, nrows: Optional[int]
) -> Iterator[pd.DataFrame]:
    """Yield DataFrames in chunks using pandas (DuckDB lacks a native chunk iterator)."""
    rows_read = 0
    for chunk in pd.read_csv(
        csv_path,
        chunksize=chunksize,
        dtype=DTYPE_MAP,
        parse_dates=["event_time"],
        nrows=nrows,
    ):
        yield _cast_dtypes(chunk)
        rows_read += len(chunk)
        if nrows and rows_read >= nrows:
            break


def _cast_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure consistent dtypes after loading."""
    if "event_time" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["event_time"]):
        df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
    for col in ("product_id", "category_id", "user_id", "user_session"):
        if col in df.columns:
            df[col] = df[col].astype(str)
    if "price" in df.columns:
        df["price"] = df["price"].astype("float32")
    return df


def get_warehouse_connection(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Return a DuckDB connection to the project warehouse.

    Args:
        read_only: Open the database in read-only mode (safe for concurrent reads).

    Returns:
        An open DuckDBPyConnection. Caller is responsible for closing it.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(WAREHOUSE_PATH), read_only=read_only)

"""Validation and loading for user-supplied sales CSVs.

The pipeline only trusts a frame after it passes these checks: required
columns present, parseable dates, non-negative units and prices, binary
flags, no duplicate store/SKU/day rows, and enough history per series for
lags plus a backtest. Optional columns get sensible defaults so a minimal
real export (date, store, SKU, units, price) still works.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("date", "store_id", "sku", "units_sold", "price_rs")
OPTIONAL_DEFAULTS = {
    "store_name": "",
    "city": "",
    "product": "",
    "category": "",
    "promo": 0,
    "is_holiday": 0,
    "stockout": 0,
    "on_hand": 0,
}
MIN_DAYS_PER_SERIES = 90


class SalesDataError(ValueError):
    """Raised when a sales frame cannot be trusted by the pipeline."""


def validate_sales(frame: pd.DataFrame, min_days: int = MIN_DAYS_PER_SERIES) -> pd.DataFrame:
    """Return a cleaned copy of ``frame`` or raise :class:`SalesDataError`."""
    if frame is None or len(frame) == 0:
        raise SalesDataError("sales data is empty")
    df = frame.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SalesDataError(f"missing required column(s): {', '.join(missing)}")

    for column, default in OPTIONAL_DEFAULTS.items():
        if column not in df.columns:
            df[column] = default

    df["date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed")
    if df["date"].isna().any():
        raise SalesDataError("some dates could not be parsed")
    df["date"] = df["date"].dt.normalize()

    for column in ("units_sold", "price_rs", "on_hand"):
        df[column] = pd.to_numeric(df[column], errors="coerce")
        if df[column].isna().any():
            raise SalesDataError(f"column {column!r} contains non-numeric values")
    if (df["units_sold"] < 0).any():
        raise SalesDataError("units_sold must not be negative")
    if (df["price_rs"] <= 0).any():
        raise SalesDataError("price_rs must be positive")
    if (df["on_hand"] < 0).any():
        raise SalesDataError("on_hand must not be negative")

    for column in ("promo", "is_holiday", "stockout"):
        values = pd.to_numeric(df[column], errors="coerce")
        if values.isna().any() or not set(values.unique()) <= {0, 1}:
            raise SalesDataError(f"column {column!r} must contain only 0 or 1")
        df[column] = values.astype(int)

    for column in ("store_id", "sku"):
        df[column] = df[column].astype(str).str.strip()
        if (df[column] == "").any() or (df[column].str.lower() == "nan").any():
            raise SalesDataError(f"column {column!r} contains blank values")

    if df.duplicated(subset=["date", "store_id", "sku"]).any():
        raise SalesDataError("duplicate rows for the same date, store and SKU")

    days_per_series = df.groupby(["store_id", "sku"])["date"].nunique()
    short = days_per_series[days_per_series < min_days]
    if len(short) > 0:
        raise SalesDataError(
            f"{len(short)} store/SKU series have fewer than {min_days} days of "
            f"history (shortest: {int(days_per_series.min())} days)"
        )

    df = df.sort_values(["date", "store_id", "sku"]).reset_index(drop=True)
    logger.info(
        "Validated %d rows, %d series, %s to %s",
        len(df), len(days_per_series),
        df["date"].min().date(), df["date"].max().date(),
    )
    return df


def load_sales_csv(path: str | Path, min_days: int = MIN_DAYS_PER_SERIES) -> pd.DataFrame:
    """Load a CSV from disk and validate it."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise SalesDataError(f"input file not found: {csv_path}")
    try:
        frame = pd.read_csv(csv_path)
    except Exception as exc:  # pandas raises several parse error types
        raise SalesDataError(f"could not read CSV {csv_path}: {exc}") from exc
    return validate_sales(frame, min_days=min_days)

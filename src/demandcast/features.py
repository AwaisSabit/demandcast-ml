"""Leakage-safe feature engineering.

Every demand-derived feature for a row uses only days strictly before that
row: lags are shifted, rolling windows are computed on the shifted series,
and price comparisons use a trailing window. That is what makes a
time-based backtest honest — the model never sees the day it predicts or
anything after it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DemandCastConfig

GROUP_COLUMNS = ["store_id", "sku"]
TARGET = "units_sold"


def add_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Day-of-week, month and cyclical encodings from the date column."""
    df = frame.copy()
    dates = df["date"]
    weekday = dates.map(lambda d: d.weekday())
    df["day_of_week"] = weekday
    df["is_weekend"] = (weekday >= 5).astype(int)
    df["day_of_month"] = dates.dt.day
    df["month"] = dates.dt.month
    df["week_of_year"] = dates.dt.isocalendar().week.astype(int)
    df["dow_sin"] = np.sin(2 * np.pi * weekday / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * weekday / 7.0)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)
    return df


def add_lag_features(frame: pd.DataFrame, config: DemandCastConfig) -> pd.DataFrame:
    """Lagged units per store/SKU series, e.g. same day last week (lag 7)."""
    df = frame.sort_values(GROUP_COLUMNS + ["date"]).copy()
    grouped = df.groupby(GROUP_COLUMNS, sort=False)[TARGET]
    for lag in config.lags:
        df[f"lag_{lag}"] = grouped.shift(lag)
    df["stockout_lag_1"] = (
        df.groupby(GROUP_COLUMNS, sort=False)["stockout"].shift(1).fillna(0).astype(int)
    )
    return df


def calendar_columns() -> list[str]:
    return [
        "day_of_week", "is_weekend", "day_of_month", "month", "week_of_year",
        "dow_sin", "dow_cos", "month_sin", "month_cos",
    ]


def lag_columns(config: DemandCastConfig) -> list[str]:
    return [f"lag_{lag}" for lag in config.lags] + ["stockout_lag_1"]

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


def add_rolling_features(frame: pd.DataFrame, config: DemandCastConfig) -> pd.DataFrame:
    """Trailing mean/std of demand and trailing price level, all shifted."""
    df = frame.sort_values(GROUP_COLUMNS + ["date"]).copy()
    shifted = df.groupby(GROUP_COLUMNS, sort=False)[TARGET].shift(1)
    df["_shifted_units"] = shifted
    grouped_shifted = df.groupby(GROUP_COLUMNS, sort=False)["_shifted_units"]
    for window in config.rolling_windows:
        df[f"rolling_mean_{window}"] = grouped_shifted.transform(
            lambda s: s.rolling(window, min_periods=window).mean()
        )
        df[f"rolling_std_{window}"] = grouped_shifted.transform(
            lambda s: s.rolling(window, min_periods=window).std()
        )
    shortest = min(config.rolling_windows)
    longest = max(config.rolling_windows)
    df["rolling_mean_ratio"] = df[f"rolling_mean_{shortest}"] / df[f"rolling_mean_{longest}"]

    # Price relative to its own trailing average: captures a discount or a
    # price rise without ever looking at future prices.
    df["_shifted_price"] = df.groupby(GROUP_COLUMNS, sort=False)["price_rs"].shift(1)
    trailing_price = df.groupby(GROUP_COLUMNS, sort=False)["_shifted_price"].transform(
        lambda s: s.rolling(28, min_periods=7).mean()
    )
    df["price_vs_trailing"] = df["price_rs"] / trailing_price
    df["log_price"] = np.log(df["price_rs"])
    return df.drop(columns=["_shifted_units", "_shifted_price"])


def add_series_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    """One-hot store and SKU columns so models can learn series levels."""
    df = frame.copy()
    for store_id in sorted(df["store_id"].unique()):
        df[f"store__{store_id}"] = (df["store_id"] == store_id).astype(int)
    for sku in sorted(df["sku"].unique()):
        df[f"sku__{sku}"] = (df["sku"] == sku).astype(int)
    return df


def rolling_columns(config: DemandCastConfig) -> list[str]:
    columns: list[str] = []
    for window in config.rolling_windows:
        columns += [f"rolling_mean_{window}", f"rolling_std_{window}"]
    return columns + ["rolling_mean_ratio", "price_vs_trailing", "log_price"]


def feature_columns(frame: pd.DataFrame, config: DemandCastConfig) -> list[str]:
    """Ordered model input columns present in a built feature frame."""
    base = (
        calendar_columns()
        + lag_columns(config)
        + rolling_columns(config)
        + ["price_rs", "promo", "is_holiday"]
    )
    indicators = [c for c in frame.columns if c.startswith(("store__", "sku__"))]
    return base + sorted(indicators)


def build_features(
    frame: pd.DataFrame,
    config: DemandCastConfig | None = None,
    drop_incomplete: bool = True,
) -> pd.DataFrame:
    """Build the full feature frame, sorted by date, store and SKU.

    Rows without enough history for every lag/rolling window are dropped
    unless ``drop_incomplete`` is False (used when forecasting, where the
    future rows are appended to real history first).
    """
    cfg = config or DemandCastConfig()
    df = add_calendar_features(frame)
    df = add_lag_features(df, cfg)
    df = add_rolling_features(df, cfg)
    df = add_series_indicators(df)
    if drop_incomplete:
        df = df.dropna(subset=lag_columns(cfg) + rolling_columns(cfg))
    return df.sort_values(["date", "store_id", "sku"]).reset_index(drop=True)

"""Recursive multi-day demand forecasting.

The chosen model is refitted on all available history, then stepped
forward one day at a time: each day's forecast is fed back in as that
day's "units sold" so lag and rolling features for the next day are built
exactly the way they were during training. Future price is held at the
last observed price and no promotion or holiday is assumed — those are
planning assumptions, stated in the output, not hidden guesses.
"""

from __future__ import annotations

import logging

import pandas as pd

from .backtest import run_backtest
from .config import DemandCastConfig
from .features import GROUP_COLUMNS, build_features, feature_columns
from .models import MODEL_NAMES, fit_model, predict

logger = logging.getLogger(__name__)


def choose_model(sales: pd.DataFrame, config: DemandCastConfig) -> str:
    """Resolve ``auto`` by running the backtest and taking its winner."""
    if config.model != "auto":
        return config.model
    result = run_backtest(sales, config)
    logger.info("Auto model choice from backtest: %s", result.best_model)
    return result.best_model


def forecast_demand(
    sales: pd.DataFrame,
    config: DemandCastConfig | None = None,
    model_name: str | None = None,
) -> pd.DataFrame:
    """Forecast the next ``forecast_horizon`` days for every series."""
    cfg = config or DemandCastConfig()
    chosen = model_name or choose_model(sales, cfg)
    if chosen not in MODEL_NAMES:
        raise ValueError(f"unknown model {chosen!r}; choose from {MODEL_NAMES}")

    history = sales.copy()
    for column, default in (("promo", 0), ("is_holiday", 0), ("stockout", 0), ("on_hand", 0)):
        if column not in history.columns:
            history[column] = default

    featured = build_features(history, cfg)
    columns = feature_columns(featured, cfg)
    model = fit_model(chosen, featured, columns, cfg)

    last_rows = (
        history.sort_values("date").groupby(GROUP_COLUMNS, sort=False).tail(1)
    )
    last_date = history["date"].max()
    records: list[dict] = []

    for step in range(1, cfg.forecast_horizon + 1):
        future_date = last_date + pd.Timedelta(days=step)
        future = last_rows.copy()
        future["date"] = future_date
        future["units_sold"] = float("nan")
        future["promo"] = 0
        future["is_holiday"] = 0
        future["stockout"] = 0
        # price_rs and on_hand stay at their last observed values.

        combined = pd.concat([history, future], ignore_index=True)
        built = build_features(combined, cfg, drop_incomplete=False)
        todays = built[built["date"] == future_date].sort_values(GROUP_COLUMNS)
        values = predict(model, todays, columns)

        future = future.sort_values(GROUP_COLUMNS).reset_index(drop=True)
        future["units_sold"] = values
        history = pd.concat([history, future], ignore_index=True)

        for (_, row), value in zip(future.iterrows(), values):
            records.append(
                {
                    "date": future_date,
                    "store_id": row["store_id"],
                    "store_name": row.get("store_name", ""),
                    "city": row.get("city", ""),
                    "sku": row["sku"],
                    "product": row.get("product", ""),
                    "category": row.get("category", ""),
                    "forecast_units": round(float(value), 2),
                    "forecast_rounded": int(round(float(value))),
                    "assumed_price_rs": float(row["price_rs"]),
                    "assumed_promo": 0,
                    "model": chosen,
                }
            )
        logger.info("Forecast %s: %.1f total units", future_date.date(), float(values.sum()))

    return pd.DataFrame(records).sort_values(["date", "store_id", "sku"]).reset_index(drop=True)

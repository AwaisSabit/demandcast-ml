"""Seeded synthetic retail demand generator.

IMPORTANT — data honesty: everything produced here is synthetic demo data
invented by this module. It is *not* real sales data and *not* a licensed
dataset. It exists so the forecasting pipeline can be demonstrated and
tested end to end. Real use means feeding the CLI a real sales CSV with
the same columns (see ``validation.py``).

The generator bakes in the effects a forecaster should be able to learn:
weekly seasonality, annual seasonality per product, a slow growth trend,
price elasticity, promotion lift, festival-window spikes, occasional
stockouts that censor observed sales, and over-dispersed count noise
(gamma-Poisson) so demand is lumpier than a plain Poisson.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .catalog import PRODUCTS, STORES
from .config import DemandCastConfig

logger = logging.getLogger(__name__)

# Day-of-week multipliers, Monday first. Weekend grocery shopping peaks on
# Saturday; Friday is a shorter trading day for many shops.
DOW_MULTIPLIERS = np.array([0.92, 0.94, 0.97, 1.00, 0.95, 1.28, 1.15])

# Generic festival windows (month, day) where staple demand spikes. These
# are illustrative fixed windows, not a real religious calendar.
FESTIVAL_WINDOWS = ((3, 10, 3, 31), (6, 1, 6, 12), (12, 20, 12, 31))


def _is_festival(dates: pd.DatetimeIndex) -> np.ndarray:
    flags = np.zeros(len(dates), dtype=bool)
    for start_month, start_day, end_month, end_day in FESTIVAL_WINDOWS:
        after_start = (dates.month > start_month) | (
            (dates.month == start_month) & (dates.day >= start_day)
        )
        before_end = (dates.month < end_month) | (
            (dates.month == end_month) & (dates.day <= end_day)
        )
        flags |= np.asarray(after_start & before_end)
    return flags


def generate_sales(config: DemandCastConfig | None = None) -> pd.DataFrame:
    """Generate a tidy daily sales frame: one row per store, SKU and day."""
    cfg = config or DemandCastConfig()
    rng = np.random.default_rng(cfg.seed)
    dates = pd.date_range(cfg.start_date, periods=cfg.days, freq="D")
    day_index = np.arange(cfg.days)
    festival = _is_festival(dates)
    dow_factor = DOW_MULTIPLIERS[np.array([d.weekday() for d in dates])]

    frames: list[pd.DataFrame] = []
    for store in STORES:
        for product in PRODUCTS:
            trend = 1.0 + 0.00045 * day_index  # ~18% growth over the window
            annual = 1.0 + product.seasonal_amplitude * np.cos(
                2 * np.pi * (dates.month.to_numpy() - product.seasonal_peak_month) / 12.0
            )
            promo = (rng.random(cfg.days) < 0.09).astype(int)
            # Price drifts up slowly, wobbles weekly, drops during promos.
            inflation = 1.0 + 0.00035 * day_index
            wobble = 1.0 + rng.normal(0.0, 0.015, cfg.days)
            price = product.base_price_rs * inflation * wobble * (1.0 - 0.12 * promo)
            price_factor = (price / product.base_price_rs) ** product.price_elasticity
            festival_factor = np.where(festival, 1.45 if product.category == "Staples" else 1.2, 1.0)

            mean_demand = (
                product.base_daily_units
                * store.demand_multiplier
                * trend
                * annual
                * dow_factor
                * price_factor
                * (1.0 + product.promo_lift * promo)
                * festival_factor
            )
            # Gamma-Poisson: over-dispersed counts, like real till data.
            shape = 14.0
            lam = rng.gamma(shape, mean_demand / shape)
            true_demand = rng.poisson(lam)

            # Occasional stockouts censor what the till records.
            stockout = (rng.random(cfg.days) < 0.02).astype(int)
            cap = np.maximum(1, np.round(mean_demand * rng.uniform(0.2, 0.6, cfg.days)))
            units_sold = np.where(stockout == 1, np.minimum(true_demand, cap), true_demand)

            # A plausible end-of-day shelf count for the reorder report.
            on_hand = np.maximum(
                0, np.round(mean_demand * rng.uniform(2.0, 17.0, cfg.days) - units_sold)
            ).astype(int)

            frames.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "store_id": store.store_id,
                        "store_name": store.name,
                        "city": store.city,
                        "sku": product.sku,
                        "product": product.name,
                        "category": product.category,
                        "units_sold": units_sold.astype(int),
                        "price_rs": np.round(price, 2),
                        "promo": promo,
                        "is_holiday": festival.astype(int),
                        "stockout": stockout,
                        "on_hand": on_hand,
                    }
                )
            )

    sales = pd.concat(frames, ignore_index=True)
    sales = sales.sort_values(["date", "store_id", "sku"]).reset_index(drop=True)
    logger.info(
        "Generated %d synthetic rows (%d stores x %d SKUs x %d days), seed=%d",
        len(sales), len(STORES), len(PRODUCTS), cfg.days, cfg.seed,
    )
    return sales

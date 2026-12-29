"""Reorder-point and suggested-order calculations.

Classic inventory maths, kept transparent:

- safety stock  = z(service level) * daily demand std * sqrt(lead time)
- reorder point = expected lead-time demand + safety stock
- order-up-to   = reorder point + expected demand over the review period
- suggested qty = max(0, order-up-to - on hand), rounded up to pack size

Expected demand comes from the forecast when one is supplied (summed over
the lead time / review period), otherwise from the recent daily average.
Demand variability always comes from recent observed sales.
"""

from __future__ import annotations

import logging
import math
from statistics import NormalDist

import pandas as pd

from .catalog import pack_size_for
from .config import DemandCastConfig
from .features import GROUP_COLUMNS

logger = logging.getLogger(__name__)


def z_for_service_level(service_level: float) -> float:
    """Standard-normal quantile for a cycle service level, e.g. 0.95 -> 1.645."""
    if not 0.5 < service_level < 1.0:
        raise ValueError("service_level must be between 0.5 and 1.0 (exclusive)")
    return NormalDist().inv_cdf(service_level)


def safety_stock(daily_std: float, lead_time_days: int, service_level: float) -> float:
    if daily_std < 0:
        raise ValueError("daily_std must not be negative")
    if lead_time_days < 1:
        raise ValueError("lead_time_days must be at least 1")
    return z_for_service_level(service_level) * daily_std * math.sqrt(lead_time_days)


def round_up_to_pack(quantity: float, pack_size: int) -> int:
    if pack_size < 1:
        raise ValueError("pack_size must be at least 1")
    if quantity <= 0:
        return 0
    return int(math.ceil(quantity / pack_size) * pack_size)


def _forecast_sum(forecast: pd.DataFrame | None, store_id: str, sku: str, days: int) -> float | None:
    if forecast is None or len(forecast) == 0:
        return None
    series = forecast[(forecast["store_id"] == store_id) & (forecast["sku"] == sku)]
    if len(series) == 0:
        return None
    return float(series.sort_values("date").head(days)["forecast_units"].sum())


def build_reorder_report(
    sales: pd.DataFrame,
    config: DemandCastConfig | None = None,
    forecast: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per store/SKU with stock position and a suggested order."""
    cfg = config or DemandCastConfig()
    recent_cutoff = sales["date"].max() - pd.Timedelta(days=cfg.recent_window_days - 1)
    recent = sales[sales["date"] >= recent_cutoff]
    last_rows = sales.sort_values("date").groupby(GROUP_COLUMNS, sort=False).tail(1)
    last_by_series = {(r.store_id, r.sku): r for r in last_rows.itertuples()}

    records: list[dict] = []
    for (store_id, sku), group in recent.groupby(GROUP_COLUMNS, sort=True):
        daily_mean = float(group["units_sold"].mean())
        daily_std = float(group["units_sold"].std(ddof=1)) if len(group) > 1 else 0.0
        if math.isnan(daily_std):
            daily_std = 0.0
        last = last_by_series[(store_id, sku)]
        on_hand = float(getattr(last, "on_hand", 0) or 0)
        price = float(last.price_rs)

        lead_demand = _forecast_sum(forecast, store_id, sku, cfg.lead_time_days)
        if lead_demand is None:
            lead_demand = daily_mean * cfg.lead_time_days
        review_demand = _forecast_sum(
            forecast, store_id, sku, cfg.lead_time_days + cfg.review_period_days
        )
        if review_demand is None:
            review_demand = daily_mean * (cfg.lead_time_days + cfg.review_period_days)
        review_only = max(0.0, review_demand - lead_demand)

        buffer_stock = safety_stock(daily_std, cfg.lead_time_days, cfg.service_level)
        reorder_point = lead_demand + buffer_stock
        order_up_to = reorder_point + review_only
        pack = pack_size_for(sku)
        suggested = round_up_to_pack(order_up_to - on_hand, pack)
        days_of_cover = on_hand / daily_mean if daily_mean > 0 else float("inf")

        if on_hand <= reorder_point:
            status = "order_now"
        elif on_hand <= order_up_to:
            status = "watch"
        else:
            status = "ok"

        records.append(
            {
                "store_id": store_id,
                "store_name": getattr(last, "store_name", ""),
                "city": getattr(last, "city", ""),
                "sku": sku,
                "product": getattr(last, "product", ""),
                "category": getattr(last, "category", ""),
                "on_hand": int(on_hand),
                "avg_daily_units": round(daily_mean, 2),
                "daily_std_units": round(daily_std, 2),
                "lead_time_days": cfg.lead_time_days,
                "expected_lead_demand": round(lead_demand, 1),
                "safety_stock": round(buffer_stock, 1),
                "reorder_point": round(reorder_point, 1),
                "order_up_to": round(order_up_to, 1),
                "days_of_cover": round(days_of_cover, 1) if math.isfinite(days_of_cover) else None,
                "pack_size": pack,
                "suggested_order_qty": suggested,
                "unit_price_rs": price,
                "estimated_order_cost_rs": round(suggested * price, 2),
                "status": status,
            }
        )

    report = pd.DataFrame(records)
    status_order = {"order_now": 0, "watch": 1, "ok": 2}
    report = report.sort_values(
        by=["status", "days_of_cover"],
        key=lambda s: s.map(status_order) if s.name == "status" else s,
    ).reset_index(drop=True)
    logger.info(
        "Reorder report: %d series, %d order_now, %d watch, %d ok",
        len(report),
        int((report["status"] == "order_now").sum()),
        int((report["status"] == "watch").sum()),
        int((report["status"] == "ok").sum()),
    )
    return report

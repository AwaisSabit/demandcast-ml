import math

import pandas as pd
import pytest

from demandcast.config import DemandCastConfig
from demandcast.data_gen import generate_sales
from demandcast.reorder import (
    build_reorder_report,
    round_up_to_pack,
    safety_stock,
    z_for_service_level,
)


def test_z_values_match_standard_table():
    assert z_for_service_level(0.95) == pytest.approx(1.645, abs=0.001)
    assert z_for_service_level(0.90) == pytest.approx(1.282, abs=0.001)
    assert z_for_service_level(0.99) == pytest.approx(2.326, abs=0.001)


def test_z_rejects_out_of_range_service_level():
    with pytest.raises(ValueError):
        z_for_service_level(1.0)


def test_safety_stock_scales_with_sqrt_lead_time():
    one_day = safety_stock(10.0, 1, 0.95)
    four_days = safety_stock(10.0, 4, 0.95)
    assert four_days == pytest.approx(2 * one_day)


def test_safety_stock_zero_when_demand_is_steady():
    assert safety_stock(0.0, 7, 0.95) == 0.0


@pytest.mark.parametrize("qty,pack,expected", [(0, 12, 0), (-5, 12, 0), (1, 12, 12),
                                                (12, 12, 12), (13, 12, 24), (25, 1, 25)])
def test_round_up_to_pack(qty, pack, expected):
    assert round_up_to_pack(qty, pack) == expected


@pytest.fixture(scope="module")
def report():
    return build_reorder_report(generate_sales(DemandCastConfig(days=240)))


def test_report_has_one_row_per_series(report):
    assert len(report) == 32
    assert not report.duplicated(subset=["store_id", "sku"]).any()


def test_reorder_point_covers_lead_demand_plus_buffer(report):
    expected = report["expected_lead_demand"] + report["safety_stock"]
    assert (report["reorder_point"] - expected).abs().max() < 0.2


def test_suggested_qty_is_pack_multiple(report):
    assert (report["suggested_order_qty"] % report["pack_size"] == 0).all()


def test_status_matches_stock_position(report):
    for row in report.itertuples():
        if row.on_hand <= row.reorder_point:
            assert row.status == "order_now"
        elif row.on_hand <= row.order_up_to:
            assert row.status == "watch"
        else:
            assert row.status == "ok"
            assert row.suggested_order_qty == 0


def test_order_cost_is_qty_times_price(report):
    expected = report["suggested_order_qty"] * report["unit_price_rs"]
    assert (report["estimated_order_cost_rs"] - expected).abs().max() < 0.01


def test_higher_service_level_means_more_safety_stock():
    sales = generate_sales(DemandCastConfig(days=240))
    low = build_reorder_report(sales, DemandCastConfig(days=240, service_level=0.85))
    high = build_reorder_report(sales, DemandCastConfig(days=240, service_level=0.99))
    assert high["safety_stock"].sum() > low["safety_stock"].sum()


def test_forecast_drives_expected_lead_demand():
    sales = generate_sales(DemandCastConfig(days=240))
    series = sales[["store_id", "sku"]].drop_duplicates()
    forecast = pd.DataFrame(
        [
            {"date": sales["date"].max() + pd.Timedelta(days=d),
             "store_id": row.store_id, "sku": row.sku, "forecast_units": 10.0}
            for row in series.itertuples() for d in range(1, 15)
        ]
    )
    report = build_reorder_report(sales, DemandCastConfig(days=240), forecast=forecast)
    assert (report["expected_lead_demand"] == 70.0).all()  # 10/day x 7 lead days
    assert math.isclose(report["order_up_to"].iloc[0],
                        report["reorder_point"].iloc[0] + 70.0, abs_tol=0.2)

import pandas as pd
import pytest

from demandcast.catalog import PRODUCTS, STORES, pack_size_for, product_by_sku
from demandcast.config import DemandCastConfig
from demandcast.data_gen import generate_sales


@pytest.fixture(scope="module")
def sales():
    return generate_sales(DemandCastConfig(days=180))


def test_shape_is_stores_times_skus_times_days(sales):
    assert len(sales) == len(STORES) * len(PRODUCTS) * 180


def test_expected_columns(sales):
    for column in ["date", "store_id", "sku", "units_sold", "price_rs",
                   "promo", "is_holiday", "stockout", "on_hand"]:
        assert column in sales.columns


def test_same_seed_reproduces_exactly():
    a = generate_sales(DemandCastConfig(days=150, seed=7))
    b = generate_sales(DemandCastConfig(days=150, seed=7))
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_changes_demand():
    a = generate_sales(DemandCastConfig(days=150, seed=7))
    b = generate_sales(DemandCastConfig(days=150, seed=8))
    assert not a["units_sold"].equals(b["units_sold"])


def test_units_and_prices_are_non_negative(sales):
    assert (sales["units_sold"] >= 0).all()
    assert (sales["price_rs"] > 0).all()
    assert (sales["on_hand"] >= 0).all()


def test_flags_are_binary(sales):
    for column in ["promo", "is_holiday", "stockout"]:
        assert set(sales[column].unique()) <= {0, 1}


def test_every_series_covers_every_day(sales):
    counts = sales.groupby(["store_id", "sku"])["date"].nunique()
    assert (counts == 180).all()


def test_no_duplicate_series_days(sales):
    assert not sales.duplicated(subset=["date", "store_id", "sku"]).any()


def test_weekend_demand_beats_monday(sales):
    by_dow = sales.groupby(sales["date"].map(lambda d: d.weekday()))["units_sold"].mean()
    assert by_dow.loc[5] > by_dow.loc[0]  # Saturday > Monday


def test_promo_days_sell_more(sales):
    assert sales.loc[sales.promo == 1, "units_sold"].mean() > \
        sales.loc[sales.promo == 0, "units_sold"].mean()


def test_catalogue_lookups():
    assert product_by_sku("SKU-RICE-5KG").name.startswith("Basmati")
    assert product_by_sku("NOPE") is None
    assert pack_size_for("SKU-BISC-800") == 24
    assert pack_size_for("UNKNOWN-SKU") == 1

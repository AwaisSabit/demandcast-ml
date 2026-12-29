import numpy as np
import pandas as pd
import pytest

from demandcast.config import DemandCastConfig
from demandcast.data_gen import generate_sales
from demandcast.features import build_features, feature_columns


@pytest.fixture(scope="module")
def cfg():
    return DemandCastConfig(days=180)


@pytest.fixture(scope="module")
def featured(cfg):
    return build_features(generate_sales(cfg), cfg)


def test_incomplete_history_rows_are_dropped(cfg, featured):
    # 180 days minus the 28-day look-back, for every series.
    assert len(featured) == 32 * (180 - 28)
    assert featured["date"].min() == pd.Timestamp(cfg.start_date) + pd.Timedelta(days=28)


def test_no_missing_feature_values(cfg, featured):
    assert not featured[feature_columns(featured, cfg)].isna().any().any()


def test_lag_7_is_same_series_last_week(cfg):
    sales = generate_sales(cfg)
    featured = build_features(sales, cfg)
    row = featured.iloc[100]
    expected = sales[
        (sales.store_id == row.store_id)
        & (sales.sku == row.sku)
        & (sales.date == row.date - pd.Timedelta(days=7))
    ]["units_sold"].iloc[0]
    assert row["lag_7"] == expected


def test_rolling_mean_excludes_today(cfg):
    sales = generate_sales(cfg)
    featured = build_features(sales, cfg)
    row = featured.iloc[200]
    history = sales[
        (sales.store_id == row.store_id)
        & (sales.sku == row.sku)
        & (sales.date < row.date)
        & (sales.date >= row.date - pd.Timedelta(days=7))
    ]["units_sold"]
    assert row["rolling_mean_7"] == pytest.approx(history.mean())


def test_future_values_cannot_leak_into_past_features(cfg):
    sales = generate_sales(cfg)
    cutoff = sales["date"].min() + pd.Timedelta(days=100)
    tampered = sales.copy()
    tampered.loc[tampered.date > cutoff, "units_sold"] = 9999
    columns = feature_columns(build_features(sales, cfg), cfg)
    before = build_features(sales, cfg)
    after = build_features(tampered, cfg)
    past_before = before[before.date <= cutoff][columns].reset_index(drop=True)
    past_after = after[after.date <= cutoff][columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(past_before, past_after)


def test_calendar_encodings_are_bounded(featured):
    for column in ["dow_sin", "dow_cos", "month_sin", "month_cos"]:
        assert featured[column].between(-1, 1).all()
    assert set(featured["day_of_week"].unique()) == set(range(7))
    weekend = featured[featured.day_of_week >= 5]
    assert (weekend["is_weekend"] == 1).all()


def test_series_indicators_sum_to_one(featured):
    store_cols = [c for c in featured.columns if c.startswith("store__")]
    sku_cols = [c for c in featured.columns if c.startswith("sku__")]
    assert (featured[store_cols].sum(axis=1) == 1).all()
    assert (featured[sku_cols].sum(axis=1) == 1).all()


def test_price_features_are_positive(featured):
    assert (featured["price_vs_trailing"] > 0).all()
    assert np.allclose(featured["log_price"], np.log(featured["price_rs"]))

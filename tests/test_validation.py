import pandas as pd
import pytest

from demandcast.config import DemandCastConfig
from demandcast.data_gen import generate_sales
from demandcast.validation import SalesDataError, load_sales_csv, validate_sales


@pytest.fixture(scope="module")
def good():
    return generate_sales(DemandCastConfig(days=150))


def test_generated_data_passes_validation(good):
    cleaned = validate_sales(good)
    assert len(cleaned) == len(good)


def test_minimal_columns_get_defaults(good):
    minimal = good[["date", "store_id", "sku", "units_sold", "price_rs"]]
    cleaned = validate_sales(minimal)
    assert (cleaned["promo"] == 0).all()
    assert (cleaned["on_hand"] == 0).all()


def test_missing_column_is_named(good):
    with pytest.raises(SalesDataError, match="price_rs"):
        validate_sales(good.drop(columns=["price_rs"]))


def test_empty_frame_rejected():
    with pytest.raises(SalesDataError, match="empty"):
        validate_sales(pd.DataFrame())


def test_unparseable_date_rejected(good):
    bad = good.copy()
    bad["date"] = bad["date"].astype(str)
    bad.loc[0, "date"] = "not-a-date"
    with pytest.raises(SalesDataError, match="dates"):
        validate_sales(bad)


def test_negative_units_rejected(good):
    bad = good.copy()
    bad.loc[0, "units_sold"] = -3
    with pytest.raises(SalesDataError, match="units_sold"):
        validate_sales(bad)


def test_non_positive_price_rejected(good):
    bad = good.copy()
    bad.loc[0, "price_rs"] = 0
    with pytest.raises(SalesDataError, match="price_rs"):
        validate_sales(bad)


def test_non_binary_flag_rejected(good):
    bad = good.copy()
    bad.loc[0, "promo"] = 2
    with pytest.raises(SalesDataError, match="promo"):
        validate_sales(bad)


def test_duplicate_series_day_rejected(good):
    bad = pd.concat([good, good.iloc[[0]]], ignore_index=True)
    with pytest.raises(SalesDataError, match="duplicate"):
        validate_sales(bad)


def test_short_history_rejected():
    short = generate_sales(DemandCastConfig(days=120))
    short = short[short["date"] < short["date"].min() + pd.Timedelta(days=40)]
    with pytest.raises(SalesDataError, match="history"):
        validate_sales(short)


def test_blank_sku_rejected(good):
    bad = good.copy()
    bad.loc[0, "sku"] = "  "
    with pytest.raises(SalesDataError, match="sku"):
        validate_sales(bad)


def test_csv_round_trip(good, tmp_path):
    path = tmp_path / "sales.csv"
    good.to_csv(path, index=False)
    loaded = load_sales_csv(path)
    assert len(loaded) == len(good)


def test_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(SalesDataError, match="not found"):
        load_sales_csv(tmp_path / "nope.csv")

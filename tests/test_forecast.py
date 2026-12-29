import pandas as pd
import pytest

from demandcast.config import DemandCastConfig
from demandcast.data_gen import generate_sales
from demandcast.forecast import choose_model, forecast_demand


@pytest.fixture(scope="module")
def cfg():
    return DemandCastConfig(days=240, forecast_horizon=14)


@pytest.fixture(scope="module")
def sales(cfg):
    return generate_sales(cfg)


@pytest.fixture(scope="module")
def forecast(sales, cfg):
    return forecast_demand(sales, cfg, model_name="ridge")


def test_forecast_covers_every_series_and_day(forecast, sales):
    assert len(forecast) == 32 * 14
    assert forecast["date"].nunique() == 14
    assert forecast["date"].min() == sales["date"].max() + pd.Timedelta(days=1)


def test_forecast_values_are_sane(forecast):
    assert (forecast["forecast_units"] >= 0).all()
    assert (forecast["forecast_rounded"] >= 0).all()
    assert forecast["forecast_units"].notna().all()


def test_assumptions_are_stated_in_output(forecast):
    assert (forecast["assumed_promo"] == 0).all()
    assert (forecast["assumed_price_rs"] > 0).all()
    assert set(forecast["model"]) == {"ridge"}


def test_weekend_forecast_beats_weekday(forecast):
    daily = forecast.groupby("date")["forecast_units"].sum()
    weekend = [total for day, total in daily.items() if day.weekday() == 5]
    monday = [total for day, total in daily.items() if day.weekday() == 0]
    assert min(weekend) > max(monday)


def test_shorter_horizon_respected(sales):
    cfg = DemandCastConfig(days=240, forecast_horizon=3)
    result = forecast_demand(sales, cfg, model_name="ridge")
    assert result["date"].nunique() == 3
    assert len(result) == 32 * 3


def test_unknown_model_rejected(sales, cfg):
    with pytest.raises(ValueError, match="unknown model"):
        forecast_demand(sales, cfg, model_name="tea_leaves")


def test_explicit_model_choice_skips_backtest(sales):
    cfg = DemandCastConfig(days=240, model="random_forest")
    assert choose_model(sales, cfg) == "random_forest"

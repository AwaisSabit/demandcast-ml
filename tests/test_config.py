import pytest

from demandcast.config import DemandCastConfig


def test_defaults_are_sensible():
    cfg = DemandCastConfig()
    assert cfg.seed == 42
    assert cfg.backtest_horizon == 28
    assert cfg.forecast_horizon == 14
    assert cfg.service_level == 0.95


def test_max_lag_uses_largest_lookback():
    assert DemandCastConfig().max_lag == 28
    assert DemandCastConfig(lags=(1, 7), rolling_windows=(7, 56)).max_lag == 56


@pytest.mark.parametrize(
    "kwargs",
    [
        {"days": 30},
        {"backtest_horizon": 3},
        {"forecast_horizon": 0},
        {"lead_time_days": 0},
        {"service_level": 1.0},
        {"service_level": 0.5},
        {"review_period_days": 0},
        {"recent_window_days": 7},
        {"lags": ()},
        {"lags": (7, 1)},
        {"lags": (7, 7)},
        {"rolling_windows": (1,)},
        {"model": "magic"},
    ],
)
def test_invalid_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        DemandCastConfig(**kwargs)


def test_config_is_frozen():
    cfg = DemandCastConfig()
    with pytest.raises(Exception):
        cfg.seed = 7  # type: ignore[misc]

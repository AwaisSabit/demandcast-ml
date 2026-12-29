"""Central configuration for DemandCast.

One frozen dataclass carries every knob the pipeline needs, so a run can be
described (and reproduced) from a single object instead of scattered
constants. Validation happens once, at construction time.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DemandCastConfig:
    """Settings for data generation, backtesting, forecasting and reordering."""

    seed: int = 42
    days: int = 540
    start_date: str = "2024-07-01"
    backtest_horizon: int = 28
    forecast_horizon: int = 14
    lead_time_days: int = 7
    service_level: float = 0.95
    review_period_days: int = 7
    recent_window_days: int = 56
    model: str = "auto"
    lags: tuple[int, ...] = field(default=(1, 7, 14, 28))
    rolling_windows: tuple[int, ...] = field(default=(7, 28))

    def __post_init__(self) -> None:
        if self.days < 120:
            raise ValueError("days must be at least 120 so lags and a backtest fit")
        if self.backtest_horizon < 7:
            raise ValueError("backtest_horizon must be at least 7 days")
        if self.forecast_horizon < 1:
            raise ValueError("forecast_horizon must be at least 1 day")
        if self.lead_time_days < 1:
            raise ValueError("lead_time_days must be at least 1")
        if not 0.5 < self.service_level < 1.0:
            raise ValueError("service_level must be between 0.5 and 1.0 (exclusive)")
        if self.review_period_days < 1:
            raise ValueError("review_period_days must be at least 1")
        if self.recent_window_days < 14:
            raise ValueError("recent_window_days must be at least 14")
        if not self.lags or any(lag < 1 for lag in self.lags):
            raise ValueError("lags must be positive integers")
        if tuple(sorted(set(self.lags))) != tuple(self.lags):
            raise ValueError("lags must be unique and sorted ascending")
        if not self.rolling_windows or any(w < 2 for w in self.rolling_windows):
            raise ValueError("rolling_windows must be integers of at least 2")
        if self.model not in {"auto", "ridge", "random_forest", "hist_gradient_boosting"}:
            raise ValueError(f"unknown model: {self.model!r}")

    @property
    def max_lag(self) -> int:
        """Largest look-back the feature builder needs before a row is usable."""
        return max(max(self.lags), max(self.rolling_windows))

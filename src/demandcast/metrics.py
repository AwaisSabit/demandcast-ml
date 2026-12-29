"""Forecast accuracy metrics.

WAPE (weighted absolute percentage error) is the headline metric: total
absolute error over total actual units. Unlike plain MAPE it stays sane
when a day sells zero units, and it weights busy series more than quiet
ones, which matches how stock money is actually spent.
"""

from __future__ import annotations

import numpy as np


def _as_arrays(actual, predicted) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if y.shape != p.shape:
        raise ValueError(f"shape mismatch: actual {y.shape} vs predicted {p.shape}")
    if y.size == 0:
        raise ValueError("cannot score empty arrays")
    if np.isnan(y).any() or np.isnan(p).any():
        raise ValueError("actual and predicted must not contain NaN")
    return y, p


def mae(actual, predicted) -> float:
    y, p = _as_arrays(actual, predicted)
    return float(np.mean(np.abs(y - p)))


def rmse(actual, predicted) -> float:
    y, p = _as_arrays(actual, predicted)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def wape(actual, predicted) -> float:
    """Weighted absolute percentage error, as a percentage."""
    y, p = _as_arrays(actual, predicted)
    denominator = np.sum(np.abs(y))
    if denominator == 0:
        raise ValueError("WAPE is undefined when total actual demand is zero")
    return float(100.0 * np.sum(np.abs(y - p)) / denominator)


def smape(actual, predicted) -> float:
    """Symmetric mean absolute percentage error, as a percentage."""
    y, p = _as_arrays(actual, predicted)
    denominator = (np.abs(y) + np.abs(p)) / 2.0
    terms = np.where(denominator == 0, 0.0, np.abs(y - p) / np.maximum(denominator, 1e-12))
    return float(100.0 * np.mean(terms))


def bias(actual, predicted) -> float:
    """Mean signed error; positive means systematic over-forecasting."""
    y, p = _as_arrays(actual, predicted)
    return float(np.mean(p - y))


def score_all(actual, predicted) -> dict[str, float]:
    return {
        "mae": mae(actual, predicted),
        "rmse": rmse(actual, predicted),
        "wape_pct": wape(actual, predicted),
        "smape_pct": smape(actual, predicted),
        "bias": bias(actual, predicted),
    }

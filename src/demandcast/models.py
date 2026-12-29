"""Learned models compared by the backtest.

Three deliberately different families: Ridge (linear, scaled), Random
Forest (bagged trees) and HistGradientBoosting (boosted trees). All are
seeded from the config so a rerun gives identical numbers. Predictions are
clipped at zero because negative demand is meaningless.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import DemandCastConfig
from .features import TARGET

MODEL_NAMES = ("ridge", "random_forest", "hist_gradient_boosting")


def make_model(name: str, config: DemandCastConfig):
    """Create a fresh, unfitted estimator by name."""
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=160,
            min_samples_leaf=2,
            max_features="sqrt",
            n_jobs=-1,
            random_state=config.seed,
        )
    if name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(
            max_iter=280,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=0.1,
            random_state=config.seed,
        )
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")


def fit_model(name: str, train: pd.DataFrame, columns: list[str], config: DemandCastConfig):
    model = make_model(name, config)
    model.fit(train[columns], train[TARGET])
    return model


def predict(model, frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Predict demand, clipped at zero."""
    return np.maximum(0.0, np.asarray(model.predict(frame[columns]), dtype=float))

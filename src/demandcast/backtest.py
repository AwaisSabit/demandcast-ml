"""Time-based backtest: train on the past, score on the held-out future.

The split is by date, never shuffled. The last ``backtest_horizon`` days
are held out, every baseline and model is scored on exactly those same
rows, and the winner is picked by WAPE. Feature rows for the held-out days
only use earlier days (see ``features.py``), so nothing leaks.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from .baselines import baseline_predictions
from .config import DemandCastConfig
from .features import TARGET, build_features, feature_columns
from .metrics import score_all
from .models import MODEL_NAMES, fit_model, predict

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    scores: pd.DataFrame          # one row per baseline/model, best first
    predictions: pd.DataFrame     # held-out rows with every prediction
    cutoff: pd.Timestamp          # first held-out date
    train_rows: int
    test_rows: int
    best_model: str               # best learned model by WAPE

    def score_for(self, name: str) -> dict:
        row = self.scores.loc[self.scores["model"] == name].iloc[0]
        return row.to_dict()


def time_split(
    featured: pd.DataFrame, horizon: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Split a featured frame into train/test by date at the horizon."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1 day")
    max_date = featured["date"].max()
    cutoff = max_date - pd.Timedelta(days=horizon - 1)
    train = featured[featured["date"] < cutoff]
    test = featured[featured["date"] >= cutoff]
    if len(train) == 0 or len(test) == 0:
        raise ValueError("not enough history for the requested backtest horizon")
    if train["date"].max() >= test["date"].min():
        raise AssertionError("train and test periods overlap")
    return train.reset_index(drop=True), test.reset_index(drop=True), cutoff


def run_backtest(sales: pd.DataFrame, config: DemandCastConfig | None = None) -> BacktestResult:
    cfg = config or DemandCastConfig()
    featured = build_features(sales, cfg)
    columns = feature_columns(featured, cfg)
    train, test, cutoff = time_split(featured, cfg.backtest_horizon)
    logger.info(
        "Backtest: %d train rows before %s, %d held-out rows from %s",
        len(train), cutoff.date(), len(test), cutoff.date(),
    )

    predictions = test[["date", "store_id", "sku", TARGET]].copy()
    score_rows: list[dict] = []

    for name, values in baseline_predictions(test).items():
        predictions[f"pred_{name}"] = values
        score_rows.append({"model": name, "kind": "baseline", **score_all(test[TARGET], values)})

    for name in MODEL_NAMES:
        model = fit_model(name, train, columns, cfg)
        values = predict(model, test, columns)
        predictions[f"pred_{name}"] = values
        score_rows.append({"model": name, "kind": "model", **score_all(test[TARGET], values)})
        logger.info("Scored %s on %d held-out rows", name, len(test))

    scores = (
        pd.DataFrame(score_rows)
        .sort_values("wape_pct")
        .reset_index(drop=True)
    )
    learned = scores[scores["kind"] == "model"]
    best_model = str(learned.iloc[0]["model"])
    return BacktestResult(
        scores=scores,
        predictions=predictions,
        cutoff=cutoff,
        train_rows=len(train),
        test_rows=len(test),
        best_model=best_model,
    )

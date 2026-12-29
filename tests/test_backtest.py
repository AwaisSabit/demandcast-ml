import pandas as pd
import pytest

from demandcast.backtest import run_backtest, time_split
from demandcast.config import DemandCastConfig
from demandcast.data_gen import generate_sales
from demandcast.features import build_features
from demandcast.models import make_model


@pytest.fixture(scope="module")
def cfg():
    return DemandCastConfig(days=240, backtest_horizon=28)


@pytest.fixture(scope="module")
def result(cfg):
    return run_backtest(generate_sales(cfg), cfg)


def test_split_is_by_date_with_no_overlap(cfg):
    featured = build_features(generate_sales(cfg), cfg)
    train, test, cutoff = time_split(featured, 28)
    assert train["date"].max() < cutoff <= test["date"].min()
    assert test["date"].nunique() == 28
    assert len(train) + len(test) == len(featured)


def test_split_rejects_bad_horizon(cfg):
    featured = build_features(generate_sales(cfg), cfg)
    with pytest.raises(ValueError):
        time_split(featured, 0)


def test_every_contender_scored_on_same_rows(result):
    assert set(result.scores["model"]) == {
        "naive_lag_1", "seasonal_naive_lag_7", "rolling_mean_28",
        "ridge", "random_forest", "hist_gradient_boosting",
    }
    assert result.test_rows == 32 * 28
    assert len(result.predictions) == result.test_rows
    for name in result.scores["model"]:
        assert result.predictions[f"pred_{name}"].notna().all()


def test_scores_sorted_by_wape(result):
    wapes = result.scores["wape_pct"].tolist()
    assert wapes == sorted(wapes)


def test_best_learned_model_beats_seasonal_naive(result):
    best = result.score_for(result.best_model)
    seasonal = result.score_for("seasonal_naive_lag_7")
    assert best["wape_pct"] < seasonal["wape_pct"]


def test_predictions_are_never_negative(result):
    pred_cols = [c for c in result.predictions.columns if c.startswith("pred_")]
    assert (result.predictions[pred_cols] >= 0).all().all()


def test_cutoff_is_first_held_out_day(result, cfg):
    expected = pd.Timestamp(cfg.start_date) + pd.Timedelta(days=cfg.days - 28)
    assert result.cutoff == expected


def test_unknown_model_name_rejected(cfg):
    with pytest.raises(ValueError, match="unknown model"):
        make_model("crystal_ball", cfg)

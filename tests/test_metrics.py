import pytest

from demandcast.metrics import bias, mae, rmse, score_all, smape, wape


def test_perfect_forecast_scores_zero():
    scores = score_all([3, 5, 8], [3, 5, 8])
    assert scores == {"mae": 0.0, "rmse": 0.0, "wape_pct": 0.0,
                      "smape_pct": 0.0, "bias": 0.0}


def test_mae_and_rmse_hand_checked():
    assert mae([10, 20], [12, 16]) == 3.0
    assert rmse([10, 20], [12, 16]) == pytest.approx(10 ** 0.5)


def test_wape_weights_by_volume():
    # Missing 10 units on a 100-unit day matters more than on a 10-unit day.
    assert wape([100, 10], [90, 10]) == pytest.approx(100 * 10 / 110)
    assert wape([100, 10], [100, 0]) == pytest.approx(100 * 10 / 110)


def test_wape_handles_zero_actual_days():
    assert wape([0, 10], [2, 10]) == pytest.approx(20.0)


def test_smape_zero_when_both_zero():
    assert smape([0, 10], [0, 10]) == 0.0


def test_bias_sign_shows_direction():
    assert bias([10, 10], [12, 13]) == 2.5
    assert bias([10, 10], [8, 9]) == -1.5


@pytest.mark.parametrize("actual,predicted", [([1, 2], [1]), ([], []), ([1, float("nan")], [1, 2])])
def test_invalid_inputs_rejected(actual, predicted):
    with pytest.raises(ValueError):
        mae(actual, predicted)


def test_wape_undefined_for_all_zero_actual():
    with pytest.raises(ValueError):
        wape([0, 0], [1, 1])

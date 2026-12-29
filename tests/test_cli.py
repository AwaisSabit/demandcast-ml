import json

import pandas as pd
import pytest

from demandcast.cli import main


def test_generate_writes_seeded_csv(tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["generate", "--days", "150", "--output-dir", str(out)]) == 0
    sales = pd.read_csv(out / "sales.csv")
    assert len(sales) == 32 * 150
    assert "synthetic" in capsys.readouterr().out.lower()


def test_evaluate_writes_scores(tmp_path):
    out = tmp_path / "out"
    assert main(["evaluate", "--days", "200", "--output-dir", str(out)]) == 0
    scores = pd.read_csv(out / "backtest_scores.csv")
    assert len(scores) == 6
    assert (out / "backtest_predictions.csv").exists()


def test_train_writes_model_card(tmp_path):
    out = tmp_path / "out"
    assert main(["train", "--days", "200", "--model", "ridge",
                 "--output-dir", str(out)]) == 0
    card = json.loads((out / "model_card.json").read_text())
    assert card["model"] == "ridge"
    assert card["training_rows"] > 0
    assert "lag_7" in card["features"]


def test_forecast_and_report_outputs(tmp_path):
    out = tmp_path / "out"
    assert main(["forecast", "--days", "200", "--model", "ridge",
                 "--output-dir", str(out)]) == 0
    forecast = pd.read_csv(out / "forecast.csv")
    assert len(forecast) == 32 * 14

    assert main(["report", "--days", "200", "--model", "ridge",
                 "--output-dir", str(out)]) == 0
    report = pd.read_csv(out / "reorder_report.csv")
    assert len(report) == 32
    assert "Reorder report" in (out / "reorder_report.md").read_text()


def test_all_pipeline_writes_summary(tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["all", "--days", "220", "--output-dir", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["sales_rows"] == 32 * 220
    assert summary["test_rows"] == 32 * 28
    assert summary["best_model_scores"]["wape_pct"] < summary["seasonal_naive_wape_pct"]
    assert "DemandCast run summary" in (out / "summary.md").read_text()
    assert "Best model" in capsys.readouterr().out


def test_bad_input_file_returns_error_code(tmp_path, capsys):
    code = main(["evaluate", "--input", str(tmp_path / "missing.csv"),
                 "--output-dir", str(tmp_path / "out")])
    assert code == 2
    assert "not found" in capsys.readouterr().err


def test_invalid_config_returns_error_code(tmp_path, capsys):
    code = main(["evaluate", "--service-level", "1.5",
                 "--output-dir", str(tmp_path / "out")])
    assert code == 2
    assert "service_level" in capsys.readouterr().err


def test_user_csv_input_is_used(tmp_path):
    generated = tmp_path / "gen"
    assert main(["generate", "--days", "200", "--output-dir", str(generated)]) == 0
    out = tmp_path / "out"
    assert main(["evaluate", "--input", str(generated / "sales.csv"),
                 "--output-dir", str(out)]) == 0
    assert (out / "backtest_scores.csv").exists()


@pytest.mark.parametrize("command", ["generate", "train", "evaluate",
                                     "forecast", "report", "all"])
def test_every_command_is_registered(command):
    from demandcast.cli import build_parser

    args = build_parser().parse_args([command])
    assert args.command == command

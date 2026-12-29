"""Write pipeline outputs as CSV, JSON and a readable Markdown summary."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from .backtest import BacktestResult
from .config import DemandCastConfig

logger = logging.getLogger(__name__)


def _ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_backtest_outputs(result: BacktestResult, output_dir: str | Path) -> dict[str, Path]:
    directory = _ensure_dir(output_dir)
    scores_path = directory / "backtest_scores.csv"
    predictions_path = directory / "backtest_predictions.csv"
    result.scores.to_csv(scores_path, index=False)
    result.predictions.to_csv(predictions_path, index=False)
    return {"scores": scores_path, "predictions": predictions_path}


def write_forecast_csv(forecast: pd.DataFrame, output_dir: str | Path) -> Path:
    path = _ensure_dir(output_dir) / "forecast.csv"
    forecast.to_csv(path, index=False)
    return path


def write_reorder_outputs(report: pd.DataFrame, output_dir: str | Path) -> dict[str, Path]:
    directory = _ensure_dir(output_dir)
    csv_path = directory / "reorder_report.csv"
    md_path = directory / "reorder_report.md"
    report.to_csv(csv_path, index=False)
    md_path.write_text(reorder_markdown(report), encoding="utf-8")
    return {"csv": csv_path, "markdown": md_path}


def reorder_markdown(report: pd.DataFrame) -> str:
    order_now = report[report["status"] == "order_now"]
    lines = [
        "# Reorder report",
        "",
        f"- Series checked: {len(report)}",
        f"- Order now: {len(order_now)}",
        f"- Watch: {int((report['status'] == 'watch').sum())}",
        f"- OK: {int((report['status'] == 'ok').sum())}",
        f"- Total suggested units: {int(report['suggested_order_qty'].sum()):,}",
        f"- Estimated order cost: Rs {report['estimated_order_cost_rs'].sum():,.2f}",
        "",
        "## Order now",
        "",
        "| Store | SKU | Product | On hand | Reorder point | Days of cover | Suggested qty | Est. cost (Rs) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in order_now.itertuples():
        lines.append(
            f"| {row.store_id} | {row.sku} | {row.product} | {row.on_hand} | "
            f"{row.reorder_point:.1f} | {row.days_of_cover} | "
            f"{row.suggested_order_qty} | {row.estimated_order_cost_rs:,.2f} |"
        )
    if len(order_now) == 0:
        lines.append("| - | - | Nothing needs ordering today | - | - | - | - | - |")
    lines += ["", "Full detail for every series is in `reorder_report.csv`.", ""]
    return "\n".join(lines)


def summary_markdown(
    config: DemandCastConfig,
    sales_rows: int,
    series_count: int,
    result: BacktestResult,
    forecast: pd.DataFrame,
    report: pd.DataFrame,
    data_source: str,
) -> str:
    best = result.score_for(result.best_model)
    seasonal = result.score_for("seasonal_naive_lag_7")
    improvement = seasonal["wape_pct"] - best["wape_pct"]
    lines = [
        "# DemandCast run summary",
        "",
        f"- Data source: {data_source}",
        f"- Sales rows: {sales_rows:,} across {series_count} store/SKU series",
        f"- Backtest: trained before {result.cutoff.date()}, scored on the "
        f"held-out {config.backtest_horizon} days ({result.test_rows:,} rows, "
        f"same rows for every model and baseline)",
        f"- Best model: {result.best_model} "
        f"(MAE {best['mae']:.2f}, RMSE {best['rmse']:.2f}, WAPE {best['wape_pct']:.2f}%)",
        f"- Seasonal-naive baseline WAPE: {seasonal['wape_pct']:.2f}% "
        f"(best model is {improvement:.2f} points better)",
        f"- Forecast: {config.forecast_horizon} days, "
        f"{forecast['forecast_units'].sum():,.1f} total units",
        f"- Reorder: {int((report['status'] == 'order_now').sum())} of {len(report)} "
        f"series at or below reorder point; suggested "
        f"{int(report['suggested_order_qty'].sum()):,} units, "
        f"Rs {report['estimated_order_cost_rs'].sum():,.2f}",
        "",
        "## Backtest scores (held-out period, lower is better)",
        "",
        "| Model | Kind | MAE | RMSE | WAPE % | sMAPE % | Bias |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in result.scores.itertuples():
        lines.append(
            f"| {row.model} | {row.kind} | {row.mae:.2f} | {row.rmse:.2f} | "
            f"{row.wape_pct:.2f} | {row.smape_pct:.2f} | {row.bias:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_summary(
    config: DemandCastConfig,
    sales: pd.DataFrame,
    result: BacktestResult,
    forecast: pd.DataFrame,
    report: pd.DataFrame,
    output_dir: str | Path,
    data_source: str,
) -> dict[str, Path]:
    directory = _ensure_dir(output_dir)
    series_count = int(sales.groupby(["store_id", "sku"]).ngroups)
    md_path = directory / "summary.md"
    md_path.write_text(
        summary_markdown(config, len(sales), series_count, result, forecast, report, data_source),
        encoding="utf-8",
    )
    best = result.score_for(result.best_model)
    seasonal = result.score_for("seasonal_naive_lag_7")
    payload = {
        "data_source": data_source,
        "sales_rows": int(len(sales)),
        "series": series_count,
        "backtest_cutoff": str(result.cutoff.date()),
        "backtest_horizon_days": config.backtest_horizon,
        "train_rows": result.train_rows,
        "test_rows": result.test_rows,
        "best_model": result.best_model,
        "best_model_scores": {k: float(best[k]) for k in ("mae", "rmse", "wape_pct", "smape_pct", "bias")},
        "seasonal_naive_wape_pct": float(seasonal["wape_pct"]),
        "forecast_horizon_days": config.forecast_horizon,
        "forecast_total_units": round(float(forecast["forecast_units"].sum()), 1),
        "reorder_order_now": int((report["status"] == "order_now").sum()),
        "reorder_series": int(len(report)),
        "suggested_order_units": int(report["suggested_order_qty"].sum()),
        "estimated_order_cost_rs": round(float(report["estimated_order_cost_rs"].sum()), 2),
    }
    json_path = directory / "summary.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote %s and %s", md_path, json_path)
    return {"markdown": md_path, "json": json_path}

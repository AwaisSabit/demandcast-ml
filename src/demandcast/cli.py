"""Command-line interface.

Subcommands:
    generate   write the seeded synthetic demo sales CSV
    train      fit the chosen model on all history, write a model card
    evaluate   time-based backtest of baselines vs models
    forecast   recursive forecast for the next horizon days
    report     reorder-point report (uses a fresh forecast)
    all        generate (if needed) + evaluate + forecast + report + summary

Without ``--input`` every command uses the seeded synthetic demo data and
says so. With ``--input`` it reads and validates a real sales CSV.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from .backtest import run_backtest
from .config import DemandCastConfig
from .data_gen import generate_sales
from .features import build_features, feature_columns
from .forecast import choose_model, forecast_demand
from .logging_utils import configure_logging
from .models import MODEL_NAMES, fit_model
from .reorder import build_reorder_report
from .report import (
    write_backtest_outputs,
    write_forecast_csv,
    write_reorder_outputs,
    write_summary,
)
from .validation import SalesDataError, load_sales_csv, validate_sales

logger = logging.getLogger(__name__)

SYNTHETIC_LABEL = "seeded synthetic demo data (not real sales)"


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", help="sales CSV to read (default: synthetic demo data)")
    parser.add_argument("--output-dir", default="outputs", help="where outputs are written")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--days", type=int, default=540, help="synthetic history length")
    parser.add_argument("--model", default="auto", choices=["auto", *MODEL_NAMES])
    parser.add_argument("--backtest-horizon", type=int, default=28)
    parser.add_argument("--forecast-horizon", type=int, default=14)
    parser.add_argument("--lead-time", type=int, default=7)
    parser.add_argument("--service-level", type=float, default=0.95)
    parser.add_argument("--verbose", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="demandcast",
        description="Retail demand forecasting with a time-based backtest "
        "and reorder-point report.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("generate", "write the seeded synthetic demo sales CSV"),
        ("train", "fit the chosen model and write a model card"),
        ("evaluate", "backtest baselines and models on held-out days"),
        ("forecast", "forecast the next horizon days"),
        ("report", "write the reorder-point report"),
        ("all", "run evaluate + forecast + report and write a summary"),
    ]:
        _add_common(sub.add_parser(name, help=help_text))
    return parser


def config_from_args(args: argparse.Namespace) -> DemandCastConfig:
    return DemandCastConfig(
        seed=args.seed,
        days=args.days,
        backtest_horizon=args.backtest_horizon,
        forecast_horizon=args.forecast_horizon,
        lead_time_days=args.lead_time,
        service_level=args.service_level,
        model=args.model,
    )


def load_input(args: argparse.Namespace, config: DemandCastConfig) -> tuple[pd.DataFrame, str]:
    """Return (sales, source label) from --input or the synthetic generator."""
    if args.input:
        return load_sales_csv(args.input), f"user CSV: {args.input}"
    sales = validate_sales(generate_sales(config))
    logger.info("Using %s", SYNTHETIC_LABEL)
    return sales, SYNTHETIC_LABEL


def cmd_generate(args: argparse.Namespace, config: DemandCastConfig) -> int:
    sales = generate_sales(config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "sales.csv"
    sales.to_csv(path, index=False)
    print(f"Wrote {len(sales):,} synthetic rows to {path} "
          f"({sales['date'].min().date()} to {sales['date'].max().date()}, seed {config.seed})")
    print("Note: this is synthetic demo data, not real sales.")
    return 0


def cmd_train(args: argparse.Namespace, config: DemandCastConfig) -> int:
    sales, source = load_input(args, config)
    chosen = choose_model(sales, config)
    featured = build_features(sales, config)
    columns = feature_columns(featured, config)
    fit_model(chosen, featured, columns, config)  # fitted to prove it trains
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    card = {
        "model": chosen,
        "data_source": source,
        "training_rows": int(len(featured)),
        "series": int(sales.groupby(["store_id", "sku"]).ngroups),
        "history_start": str(sales["date"].min().date()),
        "history_end": str(sales["date"].max().date()),
        "features": columns,
        "config": dataclasses.asdict(config),
        "note": "No binary model file is saved; training is fast and seeded, "
                "so the model is refitted on demand.",
    }
    path = output_dir / "model_card.json"
    path.write_text(json.dumps(card, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Trained {chosen} on {len(featured):,} rows ({len(columns)} features).")
    print(f"Model card: {path}")
    return 0


def cmd_evaluate(args: argparse.Namespace, config: DemandCastConfig) -> int:
    sales, source = load_input(args, config)
    result = run_backtest(sales, config)
    paths = write_backtest_outputs(result, args.output_dir)
    print(f"Data: {source}")
    print(f"Backtest: trained before {result.cutoff.date()}, scored on held-out "
          f"{config.backtest_horizon} days ({result.test_rows:,} rows, same rows for all).")
    print(result.scores.round(2).to_string(index=False))
    print(f"Best learned model: {result.best_model}")
    print(f"Scores: {paths['scores']}  Predictions: {paths['predictions']}")
    return 0


def cmd_forecast(args: argparse.Namespace, config: DemandCastConfig) -> int:
    sales, source = load_input(args, config)
    forecast = forecast_demand(sales, config)
    path = write_forecast_csv(forecast, args.output_dir)
    daily = forecast.groupby("date")["forecast_units"].sum()
    print(f"Data: {source}")
    print(f"Forecast ({forecast['model'].iloc[0]}), {config.forecast_horizon} days, "
          f"{forecast['forecast_units'].sum():,.1f} total units:")
    for day, total in daily.items():
        print(f"  {day.date()}  {total:8.1f} units")
    print(f"Forecast CSV: {path}")
    return 0


def cmd_report(args: argparse.Namespace, config: DemandCastConfig) -> int:
    sales, source = load_input(args, config)
    # The reorder maths needs at least lead + review days of forecast.
    needed = config.lead_time_days + config.review_period_days
    forecast_config = dataclasses.replace(
        config, forecast_horizon=max(config.forecast_horizon, needed)
    )
    forecast = forecast_demand(sales, forecast_config)
    report = build_reorder_report(sales, config, forecast=forecast)
    paths = write_reorder_outputs(report, args.output_dir)
    write_forecast_csv(forecast, args.output_dir)
    print(f"Data: {source}")
    print(f"Reorder report: {int((report['status'] == 'order_now').sum())} order now, "
          f"{int((report['status'] == 'watch').sum())} watch, "
          f"{int((report['status'] == 'ok').sum())} ok "
          f"(lead time {config.lead_time_days} days, service level {config.service_level:.0%})")
    print(f"Suggested: {int(report['suggested_order_qty'].sum()):,} units, "
          f"Rs {report['estimated_order_cost_rs'].sum():,.2f}")
    print(f"CSV: {paths['csv']}  Markdown: {paths['markdown']}")
    return 0


def cmd_all(args: argparse.Namespace, config: DemandCastConfig) -> int:
    sales, source = load_input(args, config)
    result = run_backtest(sales, config)
    write_backtest_outputs(result, args.output_dir)

    needed = config.lead_time_days + config.review_period_days
    forecast_config = dataclasses.replace(
        config, forecast_horizon=max(config.forecast_horizon, needed)
    )
    forecast = forecast_demand(sales, forecast_config, model_name=result.best_model)
    write_forecast_csv(forecast, args.output_dir)

    report = build_reorder_report(sales, config, forecast=forecast)
    write_reorder_outputs(report, args.output_dir)
    summary_paths = write_summary(
        config, sales, result, forecast, report, args.output_dir, source
    )

    best = result.score_for(result.best_model)
    seasonal = result.score_for("seasonal_naive_lag_7")
    print(f"Data: {source}")
    print(f"Sales: {len(sales):,} rows, {sales.groupby(['store_id', 'sku']).ngroups} series, "
          f"{sales['date'].min().date()} to {sales['date'].max().date()}")
    print(f"Backtest: held-out {config.backtest_horizon} days from {result.cutoff.date()} "
          f"({result.test_rows:,} rows, same rows for every contender)")
    print(result.scores.round(2).to_string(index=False))
    print(f"Best model: {result.best_model} (WAPE {best['wape_pct']:.2f}% vs "
          f"seasonal-naive {seasonal['wape_pct']:.2f}%)")
    print(f"Forecast: {len(forecast) // max(1, forecast['date'].nunique())} series x "
          f"{forecast['date'].nunique()} days, {forecast['forecast_units'].sum():,.1f} units")
    print(f"Reorder: {int((report['status'] == 'order_now').sum())} of {len(report)} series "
          f"order now; suggested {int(report['suggested_order_qty'].sum()):,} units, "
          f"Rs {report['estimated_order_cost_rs'].sum():,.2f}")
    print(f"Summary: {summary_paths['markdown']}  Outputs in {args.output_dir}/")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(verbose=getattr(args, "verbose", False))
    try:
        config = config_from_args(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    handlers = {
        "generate": cmd_generate,
        "train": cmd_train,
        "evaluate": cmd_evaluate,
        "forecast": cmd_forecast,
        "report": cmd_report,
        "all": cmd_all,
    }
    handler = handlers[args.command]
    try:
        return handler(args, config)
    except SalesDataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

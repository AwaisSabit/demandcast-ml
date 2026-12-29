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
from .forecast import choose_model
from .logging_utils import configure_logging
from .models import MODEL_NAMES, fit_model
from .report import write_backtest_outputs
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
    }
    handler = handlers.get(args.command)
    if handler is None:  # forecast/report/all are added with their commands
        print(f"error: command {args.command!r} is not available yet", file=sys.stderr)
        return 2
    try:
        return handler(args, config)
    except SalesDataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

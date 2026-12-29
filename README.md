# DemandCast

Retail demand forecasting with a time-based backtest and a reorder-point
report. Built as part of a 30-day portfolio challenge, Nov–Dec 2026.

DemandCast answers two questions for a small retail chain: *how much will
each store sell of each product over the next two weeks?* and *what should
be ordered now so shelves do not empty during the supplier lead time?*

## Data honesty

The bundled demo data is **synthetic**: a seeded generator invents daily
sales for 4 generic stores (Lahore, Karachi, Islamabad, Faisalabad) and
8 everyday grocery SKUs, with weekly and annual seasonality, price
elasticity, promotion lift, festival-window spikes, occasional stockouts
and over-dispersed count noise. It is not real sales data and not a
licensed dataset, and the metrics below describe performance on that
synthetic data only. For real use, pass your own sales CSV with
`--input`; it is validated before anything is trained on it.

## What it does

- **Leakage-safe features** — lags (1/7/14/28 days), trailing rolling
  mean/std, calendar encodings, price vs its trailing average, promotion
  and holiday flags, store/SKU indicators. Every feature uses only days
  strictly before the row it describes; a test proves future values
  cannot change past features.
- **Time-based backtest** — train on the past, score on the held-out
  final 28 days. Never shuffled. Three baselines (naive, seasonal-naive,
  rolling mean) and three learned models (Ridge, Random Forest,
  HistGradientBoosting) are scored on exactly the same held-out rows.
- **Honest metrics** — MAE, RMSE, WAPE (headline), sMAPE and bias.
- **Recursive forecast** — the winning model is refitted on all history
  and stepped forward day by day, feeding each forecast back in so lag
  features stay consistent. Future price is held at the last observed
  price and no promotion is assumed; both assumptions are columns in the
  output, not hidden.
- **Reorder report** — safety stock from a service level
  (`z × daily std × sqrt(lead time)`), reorder point, order-up-to level,
  days of cover, suggested order quantity rounded up to supplier pack
  size, estimated cost in Rs, and an `order_now` / `watch` / `ok` status
  per store/SKU, as CSV and Markdown.
- **Input validation** — required columns, parseable dates, non-negative
  units, positive prices, binary flags, no duplicate store/SKU/days, and
  at least 90 days of history per series, each with a clear error message.

## First-run results (seeded demo data, default settings)

17,280 rows (4 stores × 8 SKUs × 540 days, 2024-07-01 to 2025-12-22).
Backtest trained on 15,488 rows before 2025-11-25 and scored on the
held-out 28 days (896 rows, identical for every contender):

| Model | Kind | MAE | RMSE | WAPE % | sMAPE % | Bias |
|---|---|---:|---:|---:|---:|---:|
| ridge | model | 5.73 | 8.04 | 28.84 | 32.63 | 0.06 |
| hist_gradient_boosting | model | 5.82 | 8.21 | 29.26 | 32.66 | −0.31 |
| random_forest | model | 5.84 | 8.22 | 29.36 | 32.83 | −0.24 |
| rolling_mean_28 | baseline | 6.31 | 8.98 | 31.75 | 35.32 | −0.62 |
| seasonal_naive_lag_7 | baseline | 7.88 | 11.28 | 39.61 | 44.28 | −0.80 |
| naive_lag_1 | baseline | 8.66 | 12.28 | 43.55 | 47.45 | −0.15 |

Ridge wins on this synthetic data, 10.77 WAPE points better than the
seasonal-naive baseline. The 14-day forecast totals 8,656.0 units across
all series. The reorder report flags 20 of 32 series as `order_now`
(lead time 7 days, 95% service level), suggesting 4,891 units at an
estimated Rs 3,311,431.35. These numbers are reproducible: the generator
and every model are seeded.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

demandcast all                    # backtest + forecast + reorder + summary
demandcast generate               # just the synthetic sales CSV
demandcast evaluate               # just the backtest
demandcast forecast --forecast-horizon 21
demandcast report --lead-time 5 --service-level 0.90
demandcast train --model ridge    # fit and write a model card
```

Use your own data (columns: `date, store_id, sku, units_sold, price_rs`,
optional `store_name, city, product, category, promo, is_holiday,
stockout, on_hand`):

```bash
demandcast all --input path/to/sales.csv --output-dir outputs
```

Outputs land in `outputs/`: `backtest_scores.csv`,
`backtest_predictions.csv`, `forecast.csv`, `reorder_report.csv`,
`reorder_report.md`, `summary.md`, `summary.json`.

## Tests

```bash
pip install pytest
python -m pytest
```

The suite covers configuration validation, generator seeding and
effects, CSV validation failure modes, feature correctness and leakage
safety, hand-checked metrics, the backtest split, forecast shape and
seasonality, reorder maths, and every CLI command end to end.

## Honest limits

- Demo metrics are on synthetic data with known, learnable structure;
  real till data is messier and scores will differ.
- One held-out window, not rolling-origin evaluation across many cutoffs.
- Recursive forecasts compound their own errors over the horizon, and
  assume flat future prices with no promotions or holidays.
- Stockout days censor observed sales; the model gets a lagged stockout
  flag but demand on those days is not corrected upward.
- Safety stock uses a normal approximation and a fixed lead time; it
  ignores lead-time variability, perishability, minimum order values and
  supplier calendars.
- No binary model file is saved: training is fast and seeded, so models
  are refitted on demand and described by `model_card.json`.

See `docs/method.md` for the method in more detail.

## License

MIT — see `LICENSE`.

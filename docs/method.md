# Method notes

## Why a time-based split

Random shuffling would let the model train on days after the days it is
scored on, inflating every metric. DemandCast holds out the final
`backtest_horizon` days (28 by default) and trains only on what came
before. Baselines and learned models are scored on the identical
held-out rows, so the comparison is like for like in period and scope.

## Why features cannot leak

Lag features are shifted by at least one day. Rolling means and standard
deviations are computed on the already-shifted series. Price is compared
with its trailing 28-day average, again shifted. Nothing is normalised
using whole-series statistics. `tests/test_features.py` contains a
leakage test: replacing all future demand with 9999 leaves every past
feature row unchanged.

## Why WAPE is the headline

MAPE breaks on zero-sales days and weights a quiet SKU the same as a busy
one. WAPE — total absolute error divided by total actual units — stays
defined, and weights series by volume, which is how stock money is
actually spent. MAE, RMSE, sMAPE and bias are reported alongside it.

## Forecasting

The backtest winner (or the model named with `--model`) is refitted on
all history and stepped forward one day at a time. Each forecast is fed
back as that day's units so lag and rolling features for the next day are
built exactly as in training. Future price is held at the last observed
price; promotion and holiday flags are assumed off. Both assumptions are
explicit columns in `forecast.csv`.

## Reorder maths

- safety stock = z(service level) × daily demand std × sqrt(lead time)
- reorder point = expected lead-time demand + safety stock
- order-up-to = reorder point + expected review-period demand
- suggested quantity = max(0, order-up-to − on hand), rounded up to the
  supplier pack size for known SKUs (1 for unknown user SKUs)

Expected demand comes from the forecast when available; demand
variability comes from the most recent 56 days of observed sales.
Status is `order_now` at or below the reorder point, `watch` at or below
the order-up-to level, otherwise `ok`.

## Synthetic data

The generator is seeded and documented in `src/demandcast/data_gen.py`.
It is demo data with invented stores, products and prices — useful for
demonstrating and testing the pipeline, not evidence about any real
shop. Festival windows are illustrative fixed dates, not a real
religious calendar.

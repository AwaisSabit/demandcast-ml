# Sales CSV columns

Required:

| Column | Meaning |
|---|---|
| `date` | Trading day, e.g. `2025-12-01` |
| `store_id` | Store identifier, e.g. `ST-LHR-01` |
| `sku` | Product identifier |
| `units_sold` | Units sold that day (0 or more) |
| `price_rs` | Selling price in rupees (above 0) |

Optional (defaults in brackets):

| Column | Meaning |
|---|---|
| `store_name`, `city` | Labels for reports (`""`) |
| `product`, `category` | Labels for reports (`""`) |
| `promo` | 1 if the product was on promotion that day (0) |
| `is_holiday` | 1 if a holiday/festival day (0) |
| `stockout` | 1 if the shelf emptied that day (0) |
| `on_hand` | Units on hand at end of day (0) |

Rules enforced on load: no duplicate date/store/SKU rows, flags are only
0 or 1, and every store/SKU series has at least 90 days of history.
Generate a full example with `demandcast generate`.

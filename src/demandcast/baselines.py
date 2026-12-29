"""Simple baselines every ML model has to beat.

A forecast that cannot beat "same day last week" is not worth deploying,
so these three rules are scored on exactly the same held-out rows as the
learned models.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BASELINE_NAMES = ("naive_lag_1", "seasonal_naive_lag_7", "rolling_mean_28")


def baseline_predictions(featured: pd.DataFrame) -> dict[str, np.ndarray]:
    """Predictions for each baseline, aligned with the rows of ``featured``."""
    return {
        "naive_lag_1": featured["lag_1"].to_numpy(dtype=float),
        "seasonal_naive_lag_7": featured["lag_7"].to_numpy(dtype=float),
        "rolling_mean_28": featured["rolling_mean_28"].to_numpy(dtype=float),
    }

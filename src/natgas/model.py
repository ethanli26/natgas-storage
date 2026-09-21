"""Stage 3: model. Forecast the first-reported weekly storage change.

Models, simplest first. A fancier model has to beat the simple ones out of
sample to earn its place:

  1. naive_same_week_last_year   forecast(t) = target(t - 52 weeks)
  2. naive_with_trend            same week last year + the average
                                 (this year - last year) gap over the last
                                 ``lookback_weeks`` reports. The gap soaks
                                 up structural shifts such as higher
                                 production or new LNG capacity.
  3. XGBoost                     weather + supply + storage-state features
                                 -> storage change

Validation is walk-forward only. For each test week, train on every week
whose number was *released before* the test week's release, predict the one
test week, then step forward. Never use a random K-fold split: neighbouring
weeks share weather regimes, so a random split lets the model learn from
the weeks around the test week and overstates skill badly.

LOOKAHEAD RISKS in this stage:
  * Tuning hyperparameters on the full sample and then reporting walk-forward
    results. That leaks through the researcher. Tune inside each training
    window, or on a pre-period you never report on.
  * Early stopping on the test week. If you early-stop, hold out the *end*
    of the training window.
  * The "recent trend" in naive_with_trend must only use reports released
    before the test release.
  * Train/test by release_at, not week_ending. Holiday shifts can make them
    disagree near year-end.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd

from natgas.config import Settings

WEEKS_PER_YEAR = 52  # same storage week last year = week_ending - 364 days (keeps the Friday)


def naive_same_week_last_year(target: pd.DataFrame) -> pd.DataFrame:
    """forecast_bcf(t) = target_bcf at week_ending - 364 days. Returns week_ending, forecast_bcf."""
    raise NotImplementedError("model.naive_same_week_last_year: next phase")


def naive_with_trend(target: pd.DataFrame, lookback_weeks: int = 4) -> pd.DataFrame:
    """Same week last year plus the mean year-over-year gap of the last ``lookback_weeks`` *released* reports."""
    raise NotImplementedError("model.naive_with_trend: next phase")


def walk_forward_splits(
    release_at: pd.Series, min_train_weeks: int = 156, step_weeks: int = 1
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, test_idx) with an expanding window.

    Guarantee (tested in tests/test_pit.py): every training row's release_at
    is strictly before every test row's release_at. ``min_train_weeks=156``
    (3 years) means the model has seen each season a few times before it is
    scored.
    """
    raise NotImplementedError("model.walk_forward_splits: next phase")


def fit_gbm(X: pd.DataFrame, y: pd.Series, params: dict | None = None):
    """Fit an ``xgboost.XGBRegressor``. Shallow trees plus a small learning rate:
    about 300 weekly rows can't support a deep model.
    """
    raise NotImplementedError("model.fit_gbm: next phase")


def walk_forward_forecast(features: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Run the three models through ``walk_forward_splits``. Writes data/processed/forecasts.parquet
    with week_ending, release_at, actual_bcf, and one forecast column per model.
    """
    raise NotImplementedError("model.walk_forward_forecast: next phase")


def run(settings: Settings) -> pd.DataFrame:
    """Stage entry point."""
    raise NotImplementedError("model stage: next phase")

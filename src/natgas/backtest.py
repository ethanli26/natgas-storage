"""Stage 4: backtest. Two separate questions.

A. Forecast accuracy. Does our forecast beat the naive baselines, and how
   close does it get to consensus?
   * MAE, RMSE, and bias per model, overall and by season (withdrawal
     Nov-Mar vs injection Apr-Oct; winter errors are several times larger)
   * Diebold-Mariano style test on the loss difference (OLS of
     d_t = e1^2 - e2^2 on a constant with Newey-West errors, via statsmodels)
   * vs consensus: MAE of ours vs consensus on weeks that have both, and
     whether (ours - consensus) predicts the sign of (actual - consensus).
     That second test is what matters for trading.

B. Price reaction. How does Henry Hub move against the surprise?
       reaction_t = a + b * surprise_t + e_t    (HC3-robust errors)
   Expect b < 0: a bigger injection than expected (positive surprise) is bearish.

MEASUREMENT RISKS in the price window (these bite harder than modeling choices):
  * Spot vs futures timing. Henry Hub spot (RNGWHHD) is next-day gas traded
    mostly in the morning, largely *before* the 10:30 release, so Thursday's
    spot mostly does not reflect the report. Futures settle at 2:30 pm ET,
    after the release. With futures: prior settle -> release-day settle.
    With spot only: prior day -> the next trading day after release.
  * EIA futures end 2024-04-05. Use nymex_c1 before that; after it, spot or
    user-supplied settles (ingest.manual.load_futures_settles).
  * Contract rolls. nymex_c1 is continuous, so it jumps contracts at expiry.
    Drop (or switch to c2 for) any window that straddles a roll.
  * Friday spot is usually for weekend-plus-Monday delivery and trades at a
    weekend discount that has nothing to do with storage.
  * Holiday releases (Wed noon, Fri, Mon). Build every window from
    ``release_at``, never from "Thursday".
  * Daily data also carries every other piece of news that day (weather-model
    updates above all), so expect a modest R^2 even if the effect is real.
"""
from __future__ import annotations

import pandas as pd

from natgas.config import Settings


def forecast_accuracy(forecasts: pd.DataFrame, consensus: pd.DataFrame | None = None) -> pd.DataFrame:
    """Error metrics per model (and per season), including consensus where available."""
    raise NotImplementedError("backtest.forecast_accuracy: next phase")


def reaction_window(prices: pd.DataFrame, calendar: pd.DataFrame, series: str = "nymex_c1") -> pd.DataFrame:
    """Per release: price just before the release and at the first close after it, plus the change.

    Returns week_ending, release_at, series, px_before, px_after, reaction (px_after - px_before),
    and a flag for windows that straddle a contract roll.
    """
    raise NotImplementedError("backtest.reaction_window: next phase")


def price_reaction_regression(df: pd.DataFrame, surprise_col: str = "surprise_bcf", reaction_col: str = "reaction"):
    """OLS of price reaction on surprise with HC3 errors (statsmodels). Returns the fitted results."""
    raise NotImplementedError("backtest.price_reaction_regression: next phase")


def run(settings: Settings) -> None:
    """Stage entry point: writes reports/backtest_accuracy.csv and reports/backtest_price_reaction.md."""
    raise NotImplementedError("backtest stage: next phase")

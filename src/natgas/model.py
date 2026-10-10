"""Stage 3: model. Forecast the weekly storage change as printed on release day.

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

The main model is BLIND to consensus. Consensus is the benchmark it is
scored against in the backtest (``pit.assert_no_target_leak`` enforces this).
A consensus-blend model is a separate, optional phase two.

Hyperparameters are FIXED below, chosen once before any walk-forward result
was seen, and are not tuned on the scored period.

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

import logging
from typing import Iterator

import numpy as np
import pandas as pd

from natgas import pit
from natgas.config import Settings
from natgas.features import feature_columns

WEEKS_PER_YEAR = 52  # same storage week last year = week_ending - 364 days (keeps the Friday)
YEAR = pd.Timedelta(days=7 * WEEKS_PER_YEAR)
GBM_PARAMS = dict(
    objective="reg:squarederror", max_depth=3, eta=0.03, subsample=0.8, colsample_bytree=0.8,
    min_child_weight=5, reg_lambda=1.0, seed=0, nthread=1,
)
GBM_ROUNDS = 400
MODELS = ["naive_ly", "naive_trend", "gbm"]
# The model may not forecast a week without these. XGBoost would happily route NaN down a default
# branch and return a number (it returned -308 Bcf for a week missing its last day of weather).
REQUIRED_INPUTS = ["hdd_l48", "cdd_l48"]
log = logging.getLogger(__name__)


def naive_same_week_last_year(target: pd.DataFrame) -> pd.DataFrame:
    """forecast_bcf(t) = target_bcf at week_ending - 364 days. Returns week_ending, forecast_bcf."""
    y = target.set_index("week_ending")["target_bcf"]
    return pd.DataFrame({"week_ending": target["week_ending"].values,
                         "forecast_bcf": (target["week_ending"] - YEAR).map(y).values})


def naive_with_trend(target: pd.DataFrame, lookback_weeks: int = 4) -> pd.DataFrame:
    """Same week last year plus the mean year-over-year gap of the last ``lookback_weeks`` *released* reports.

    The gap is attached with ``pit.asof_before`` on release_at, so a report
    published at the same moment as the test week (2023-11-16) is not used.
    """
    t = target.sort_values("release_at").reset_index(drop=True)
    ly = naive_same_week_last_year(t)["forecast_bcf"]
    gaps = pd.DataFrame({"available_at": t["release_at"],
                         "gap": (t["target_bcf"] - ly).rolling(lookback_weeks, min_periods=lookback_weeks).mean()})
    # rolling() above runs over a row and its predecessors; every value is stamped at its own release
    joined = pit.asof_before(t[["week_ending", "release_at"]], gaps.dropna(), prefix="trend_")
    pit.assert_no_lookahead(joined, "trend_available_at", context="naive_with_trend")
    fc = joined["week_ending"].map(dict(zip(t["week_ending"], ly))) + joined["trend_gap"]
    return pd.DataFrame({"week_ending": joined["week_ending"].values, "forecast_bcf": fc.values})


def walk_forward_splits(
    release_at: pd.Series, min_train_weeks: int = 156, step_weeks: int = 1
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, test_idx) positions with an expanding window.

    Guarantee (tested in tests/test_pit.py): every training row's release_at
    is strictly before every test row's release_at. ``min_train_weeks=156``
    (3 years) means the model has seen each season a few times before it is
    scored. Rows released at the same moment (2023-11-16) never train each other.
    """
    r = pd.Series(release_at).reset_index(drop=True)
    order = np.argsort(r.values, kind="stable")
    for start in range(min_train_weeks, len(order), step_weeks):
        test_idx = order[start:start + step_weeks]
        cutoff = r.iloc[test_idx].min()
        train_idx = order[(r.iloc[order] < cutoff).values]
        yield train_idx, test_idx


def fit_gbm(X: pd.DataFrame, y: pd.Series, params: dict | None = None, rounds: int = GBM_ROUNDS):
    """Fit an xgboost ``Booster`` (native API, so no scikit-learn dependency).

    Shallow trees plus a small learning rate: a few hundred weekly rows can't
    support a deep model. NaN features are handled natively (xgboost learns a
    default branch).
    """
    import xgboost as xgb

    return xgb.train(params or GBM_PARAMS, xgb.DMatrix(X, label=y), num_boost_round=rounds)


def predict_gbm(booster, X: pd.DataFrame) -> np.ndarray:
    import xgboost as xgb

    return booster.predict(xgb.DMatrix(X))


def walk_forward_forecast(
    features: pd.DataFrame, feature_cols: list[str], min_train_weeks: int = 156,
    params: dict | None = None, rounds: int = GBM_ROUNDS,
) -> pd.DataFrame:
    """Retrain every week on all reports released before it, predict that week.

    Returns week_ending, release_at, gbm, n_train (rows before the first
    scored week are absent).
    """
    pit.assert_no_target_leak(feature_cols)
    f = features.reset_index(drop=True)
    rows = []
    for train_idx, test_idx in walk_forward_splits(f["release_at"], min_train_weeks):
        train = f.iloc[train_idx]
        train = train[train["target_bcf"].notna()]
        m = fit_gbm(train[feature_cols], train["target_bcf"], params, rounds)
        test = f.iloc[test_idx]
        for (_, row), pred in zip(test.iterrows(), predict_gbm(m, test[feature_cols])):
            rows.append({"week_ending": row["week_ending"], "release_at": row["release_at"],
                         "gbm": float(pred), "n_train": len(train)})
    return pd.DataFrame(rows)


def run(settings: Settings) -> pd.DataFrame:
    """Stage entry point: writes data/processed/forecasts.parquet.

    Columns: week_ending, release_at, actual_bcf, naive_ly, naive_trend, gbm, n_train.
    The naive baselines use the whole printed history (2003 on), which is all
    information from before each release.
    """
    d = settings.processed_dir
    features = pd.read_parquet(d / "features_weekly.parquet")
    history = pd.read_parquet(d / "target_weekly.parquet")  # Bloomberg prints + newer EIA prints + pending weeks
    cols = feature_columns(features)
    log.info("walk-forward: %d weeks, %d features, first %d weeks train-only", len(features), len(cols), settings.min_train_weeks)

    wf = walk_forward_forecast(features, cols, settings.min_train_weeks)
    out = features[["week_ending", "release_at", "target_bcf"]].rename(columns={"target_bcf": "actual_bcf"})
    for name, fc in (("naive_ly", naive_same_week_last_year(history)), ("naive_trend", naive_with_trend(history))):
        out = out.merge(fc.rename(columns={"forecast_bcf": name}), on="week_ending", how="left")
    out = out.merge(wf.drop(columns="release_at"), on="week_ending", how="left")
    incomplete = features[REQUIRED_INPUTS].isna().any(axis=1).values
    if incomplete.any():
        log.warning("no gbm forecast for %d week(s) missing %s: %s", incomplete.sum(), REQUIRED_INPUTS,
                    [str(w.date()) for w in out.loc[incomplete, "week_ending"]])
        out.loc[incomplete, "gbm"] = np.nan
    out.to_parquet(d / "forecasts.parquet", index=False)
    log.info("wrote forecasts.parquet (%d rows, %d scored by gbm)", len(out), out["gbm"].notna().sum())
    return out

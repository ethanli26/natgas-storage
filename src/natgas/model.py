"""Stage 3: walk-forward forecasts. Main model: ridge, then shallow XGBoost on ridge's residuals,
plus a recent-error correction. Baselines: same week last year, + trend, 5-year average, frozen pre-Northern model.
Settings were chosen on 2013-2018, which is inside the scored window; 2019-2026 is outside that choice."""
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
RIDGE_ALPHA = 10.0        # the frozen baseline's single penalty (and the scikit-learn cross-check)
# Penalty per feature group (official model). Chosen 2026-10-13 on 2013-18 only from {3,10,30}^3, a broad plateau
# (weather 0.3-3 x balance 30-100 all within 0.07 RMSE); frozen before Northern was added.
RIDGE_GROUP_ALPHAS = {"weather": 3.0, "balance": 30.0, "flows": 10.0}
BASELINE_RIDGE_ALPHAS = {"weather": RIDGE_ALPHA, "balance": RIDGE_ALPHA, "flows": RIDGE_ALPHA}
RIDGE_MIN_OBS = 52       # a feature enters ridge only with a year of non-missing training data
RIDGE_CLIP = 6.0          # standardized test values clipped so a value far outside training can't explode
SEASON_INTERACT = ["hdd_l48", "cdd_l48", "hdd_l48_yoy", "cdd_l48_yoy"]
HYBRID_TREE_PARAMS = dict(GBM_PARAMS, max_depth=2, eta=0.03)
HYBRID_TREE_ROUNDS = 300
# Recent-error correction: forecast += LAMBDA * EWMA(misses of reports released earlier), half-life in weeks.
# The model's own misses persist (lag-1 autocorrelation 0.21): slow, unseen supply/demand shifts. Chosen
# 2026-10-13 on 2013-2018 from lambda {0,.25,.5,.75,1} x half-life {1,2,4,8}; improved both 2013-18
# (12.97 -> 12.67) and 2019-26 (12.96 -> 12.24, DM p = 0.006).
CORRECTION_LAMBDA = 0.5
CORRECTION_HALFLIFE_WEEKS = 2.0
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
    """Same week last year plus the mean year-over-year gap of the last ``lookback_weeks`` released reports."""
    t = target.sort_values("release_at").reset_index(drop=True)
    ly = naive_same_week_last_year(t)["forecast_bcf"]
    gaps = pd.DataFrame({"available_at": t["release_at"],
                         "gap": (t["target_bcf"] - ly).rolling(lookback_weeks, min_periods=lookback_weeks).mean()})
    # rolling() above runs over a row and its predecessors; every value is stamped at its own release
    joined = pit.asof_before(t[["week_ending", "release_at"]], gaps.dropna(), prefix="trend_")
    pit.assert_no_lookahead(joined, "trend_available_at", context="naive_with_trend")
    fc = joined["week_ending"].map(dict(zip(t["week_ending"], ly))) + joined["trend_gap"]
    return pd.DataFrame({"week_ending": joined["week_ending"].values, "forecast_bcf": fc.values})


FIVE_YEARS = 5


def naive_five_year_average(target: pd.DataFrame) -> pd.DataFrame:
    """Mean printed change of the same storage week in each of the 5 prior years (all 5 required).
    Prior weeks are matched by nearest calendar date, not 364-day steps, which drift."""
    t = target.sort_values("week_ending").reset_index(drop=True)
    hist = (t.dropna(subset=["target_bcf"])
             .rename(columns={"week_ending": "hist_week", "release_at": "hist_release", "target_bcf": "hist_bcf"})
             [["hist_week", "hist_release", "hist_bcf"]])
    years = []
    for k in range(1, FIVE_YEARS + 1):
        q = pd.DataFrame({"week_ending": t["week_ending"], "release_at": t["release_at"],
                          "lookup": t["week_ending"] - pd.DateOffset(years=k)}).sort_values("lookup")
        m = pd.merge_asof(q, hist, left_on="lookup", right_on="hist_week",
                          direction="nearest", tolerance=pd.Timedelta(days=3))
        used = m["hist_bcf"].notna()
        if not (m.loc[used, "hist_release"] < m.loc[used, "release_at"]).all():
            raise pit.LookaheadError("naive_five_year_average used a report not released before the test week")
        years.append(m.set_index("week_ending")["hist_bcf"].rename(k))
    avg = pd.concat(years, axis=1)
    fc = avg.mean(axis=1).where(avg.notna().all(axis=1))
    return pd.DataFrame({"week_ending": t["week_ending"].values,
                         "forecast_bcf": t["week_ending"].map(fc).values})


def walk_forward_splits(
    release_at: pd.Series, min_train_weeks: int = 156, step_weeks: int = 1
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window splits: every training row is released strictly before the test row (tested)."""
    r = pd.Series(release_at).reset_index(drop=True)
    order = np.argsort(r.values, kind="stable")
    for start in range(min_train_weeks, len(order), step_weeks):
        test_idx = order[start:start + step_weeks]
        cutoff = r.iloc[test_idx].min()
        train_idx = order[(r.iloc[order] < cutoff).values]
        yield train_idx, test_idx


def fit_gbm(X: pd.DataFrame, y: pd.Series, params: dict | None = None, rounds: int = GBM_ROUNDS):
    """Fit an xgboost Booster with the native API. NaN features go down a learned default branch."""
    import xgboost as xgb

    return xgb.train(params or GBM_PARAMS, xgb.DMatrix(X, label=y), num_boost_round=rounds)


def predict_gbm(booster, X: pd.DataFrame) -> np.ndarray:
    import xgboost as xgb

    return booster.predict(xgb.DMatrix(X))


def ridge_group(col: str) -> str:
    """Penalty group of a (possibly expanded) ridge column: flows (pipelines, power, Northern), balance
    (STEO, storage history), else weather (degree days, calendar). Missing flags and winter interactions
    share their parent's prefix, so they land in the parent's group."""
    if col.startswith(("flow_", "power_", "nng_")):
        return "flows"
    if col.startswith(("steo_", "prev_change", "ly_change", "level_")):
        return "balance"
    return "weather"


class Ridge:
    """Standardized ridge with winter interactions, one penalty per feature group, intercept unpenalized.
    Fit on the training window: sparse features dropped, gaps median-filled with a flag, test values clipped."""

    def __init__(self, alphas: dict[str, float] | None = None):
        self.alphas = alphas or RIDGE_GROUP_ALPHAS

    def fit(self, X: pd.DataFrame, y, winter, X_test: pd.DataFrame | None = None) -> "Ridge":
        Z = self._expand(X, winter)
        self.keep = [c for c in Z.columns if Z[c].notna().sum() >= RIDGE_MIN_OBS]
        Z = Z[self.keep]
        test_na = self._expand(X_test, np.zeros(len(X_test)))[self.keep].isna().any() if X_test is not None else False
        self.flags = [c for c in self.keep if Z[c].isna().any() or (X_test is not None and test_na[c])]
        self.med = Z.median()
        A = self._fill(Z)
        self.mu, sd = A.mean(), A.std()
        self.sd = sd.where(sd > 1e-9, 1.0)
        A = (A - self.mu) / self.sd
        Am = np.column_stack([np.ones(len(A)), A.values])
        pen = np.diag([0.0] + [self.alphas[ridge_group(c)] for c in A.columns])  # intercept not penalized
        self.beta = np.linalg.solve(Am.T @ Am + pen, Am.T @ np.asarray(y, dtype=float))
        self.fitted = Am @ self.beta
        return self

    def predict(self, X: pd.DataFrame, winter) -> np.ndarray:
        B = ((self._fill(self._expand(X, winter)[self.keep]) - self.mu) / self.sd).clip(-RIDGE_CLIP, RIDGE_CLIP)
        return np.column_stack([np.ones(len(B)), B.values]) @ self.beta

    @staticmethod
    def _expand(X: pd.DataFrame, winter) -> pd.DataFrame:
        Z = X.copy()
        for c in SEASON_INTERACT:
            if c in Z:
                Z[f"{c}_x_winter"] = Z[c] * np.asarray(winter, dtype=float)
        return Z

    def _fill(self, Z: pd.DataFrame) -> pd.DataFrame:
        out = Z.fillna(self.med).fillna(0.0)
        for c in self.flags:
            out[f"{c}_na"] = Z[c].isna().astype(float)
        return out


def is_winter(week_ending: pd.Series) -> np.ndarray:
    return week_ending.dt.month.isin([11, 12, 1, 2, 3]).to_numpy(dtype=float)


def walk_forward_forecast(
    features: pd.DataFrame, feature_cols: list[str], min_train_weeks: int = 156,
    params: dict | None = None, rounds: int | None = None, kind: str = "hybrid",
    ridge_alphas: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Retrain every week on all reports released before it and predict that week.
    ``kind``: "hybrid" (main) or "gbm" (plain XGBoost, kept for the extrapolation test)."""
    if kind not in ("hybrid", "gbm"):
        raise ValueError(f"unknown model kind {kind!r}")
    pit.assert_no_target_leak(feature_cols)
    f = features.reset_index(drop=True)
    winter = is_winter(f["week_ending"])
    rows = []
    for train_idx, test_idx in walk_forward_splits(f["release_at"], min_train_weeks):
        train = f.iloc[train_idx]
        keep = train["target_bcf"].notna().to_numpy()
        train, w_tr = train[keep], winter[train_idx][keep]
        test, w_te = f.iloc[test_idx], winter[test_idx]
        y = train["target_bcf"]
        if kind == "gbm":
            pred = predict_gbm(fit_gbm(train[feature_cols], y, params, rounds or GBM_ROUNDS), test[feature_cols])
        else:
            ridge = Ridge(ridge_alphas).fit(train[feature_cols], y, w_tr, X_test=test[feature_cols])
            trees = fit_gbm(train[feature_cols], pd.Series(y.to_numpy() - ridge.fitted),
                            params or HYBRID_TREE_PARAMS, rounds or HYBRID_TREE_ROUNDS)
            pred = ridge.predict(test[feature_cols], w_te) + predict_gbm(trees, test[feature_cols])
        for (_, row), p in zip(test.iterrows(), pred):
            rows.append({"week_ending": row["week_ending"], "release_at": row["release_at"],
                         "model": float(p), "n_train": len(train)})
    return pd.DataFrame(rows)


def recent_error_correction(fc: pd.DataFrame, raw_col: str = "model_raw", lam: float = CORRECTION_LAMBDA,
                            halflife: float = CORRECTION_HALFLIFE_WEEKS) -> pd.Series:
    """lam x exponentially weighted mean of the raw model's misses on reports released before this week.
    Returns the correction (0 where no earlier miss exists), aligned with ``fc``."""
    order = fc.sort_values("release_at")
    miss = (order["actual_bcf"] - order[raw_col]).to_numpy()
    rel = order["release_at"].to_numpy()
    decay = 0.5 ** (1.0 / halflife)
    out, ew, wsum, j = np.zeros(len(order)), 0.0, 0.0, 0
    for i in range(len(order)):
        while j < len(order) and rel[j] < rel[i]:  # fold in every report released before this one
            if not np.isnan(miss[j]):
                ew, wsum = decay * ew + miss[j], decay * wsum + 1.0
            j += 1
        out[i] = lam * ew / wsum if wsum > 0 else 0.0
    return pd.Series(out, index=order.index).reindex(fc.index)


def apply_northern_fallback(out: pd.DataFrame, features: pd.DataFrame, northern_start: str) -> pd.DataFrame:
    """model = baseline (model_source "fallback") for weeks whose gas days all fall on or after Northern's start
    but that have no Northern value (a missing or late gas day). Earlier weeks keep the official model, which
    was trained and scored with Northern missing there. ``out`` and ``features`` must be row-aligned."""
    out = out.copy()
    expected = (features["week_ending"] - pd.Timedelta(days=7) >= pd.Timestamp(northern_start)).to_numpy()
    missing = features["nng_net_bcf"].isna().to_numpy() if "nng_net_bcf" in features else np.ones(len(features), bool)
    fallback = expected & missing
    out["model_source"] = np.where(fallback, "fallback", "main")
    if fallback.any():
        log.warning("Northern data missing or late for %d week(s), using the baseline: %s", fallback.sum(),
                    [str(w.date()) for w in out.loc[fallback, "week_ending"]])
        out.loc[fallback, "model"] = out.loc[fallback, "baseline"]
    return out


NORTHERN_COLS_PREFIX = "nng_"


def run(settings: Settings) -> pd.DataFrame:
    """Stage entry point: writes data/processed/forecasts.parquet (naive baselines, model, frozen baseline).
    If a week's Northern data is missing or late, ``model`` falls back to the baseline (``model_source`` = fallback)."""
    d = settings.processed_dir
    features = pd.read_parquet(d / "features_weekly.parquet")
    history = pd.read_parquet(d / "target_weekly.parquet")  # Bloomberg prints + newer EIA prints + pending weeks
    cols = feature_columns(features)
    base_cols = [c for c in cols if not c.startswith(NORTHERN_COLS_PREFIX)]
    log.info("walk-forward: %d weeks, %d features (baseline %d), first %d weeks train-only",
             len(features), len(cols), len(base_cols), settings.min_train_weeks)

    wf = walk_forward_forecast(features, cols, settings.min_train_weeks)
    wb = walk_forward_forecast(features, base_cols, settings.min_train_weeks, ridge_alphas=BASELINE_RIDGE_ALPHAS)
    out = features[["week_ending", "release_at", "target_bcf"]].rename(columns={"target_bcf": "actual_bcf"})
    for name, fc in (("naive_ly", naive_same_week_last_year(history)), ("naive_trend", naive_with_trend(history)),
                     ("naive_5y", naive_five_year_average(history))):
        out = out.merge(fc.rename(columns={"forecast_bcf": name}), on="week_ending", how="left")
    out = out.merge(wf.drop(columns="release_at").rename(columns={"model": "model_raw"}), on="week_ending", how="left")
    out = out.merge(wb[["week_ending", "model"]].rename(columns={"model": "baseline_raw"}), on="week_ending", how="left")
    out["correction"] = recent_error_correction(out)
    out["model"] = out["model_raw"] + out["correction"]  # the official forecast: hybrid + recent-error correction
    out["baseline"] = out["baseline_raw"] + recent_error_correction(out, raw_col="baseline_raw")

    out = apply_northern_fallback(out, features, settings.northern_start_date)

    incomplete = features[REQUIRED_INPUTS].isna().any(axis=1).values
    if incomplete.any():
        log.warning("no model forecast for %d week(s) missing %s: %s", incomplete.sum(), REQUIRED_INPUTS,
                    [str(w.date()) for w in out.loc[incomplete, "week_ending"]])
        out.loc[incomplete, ["model_raw", "model", "baseline_raw", "baseline"]] = np.nan
    out.to_parquet(d / "forecasts.parquet", index=False)
    log.info("wrote forecasts.parquet (%d rows, %d scored by the model)", len(out), out["model"].notna().sum())
    return out

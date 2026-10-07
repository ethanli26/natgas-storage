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

import logging

import numpy as np
import pandas as pd

from natgas.config import Settings

WITHDRAWAL_MONTHS = (11, 12, 1, 2, 3)  # Nov-Mar; the rest is injection season
log = logging.getLogger(__name__)


def season(week_ending: pd.Series) -> pd.Series:
    return np.where(week_ending.dt.month.isin(WITHDRAWAL_MONTHS), "withdrawal (Nov-Mar)", "injection (Apr-Oct)")


def _metrics(err: pd.Series) -> dict:
    return {"n": int(err.size), "bias": err.mean(), "std": err.std(), "mae": err.abs().mean(),
            "rmse": float(np.sqrt((err ** 2).mean()))}


def forecast_accuracy(forecasts: pd.DataFrame, consensus: pd.DataFrame | None = None) -> pd.DataFrame:
    """Error metrics per model, overall, by season and by year, on ONE common set of weeks.

    error = actual - forecast (positive = the print came in above the forecast).
    ``consensus`` (week_ending, consensus) is scored like any other forecast.
    Only weeks where every forecast exists are kept, so rows are comparable.
    Returns long format: model, group, bucket, n, bias, std, mae, rmse.
    """
    models = [c for c in ("naive_ly", "naive_trend", "gbm") if c in forecasts]
    df = forecasts.copy()
    if consensus is not None:
        df = df.merge(consensus[["week_ending", "consensus"]], on="week_ending", how="left")
        models.append("consensus")
    df = df.dropna(subset=["actual_bcf", *models])
    df["season"] = season(df["week_ending"])
    df["year"] = df["week_ending"].dt.year.astype(str)

    rows = []
    for m in models:
        err = df["actual_bcf"] - df[m]
        rows.append({"model": m, "group": "overall", "bucket": "all", **_metrics(err)})
        for group in ("season", "year"):
            for bucket, e in err.groupby(df[group]):
                rows.append({"model": m, "group": group, "bucket": bucket, **_metrics(e)})
    return pd.DataFrame(rows)


def diebold_mariano(e1: pd.Series, e2: pd.Series, lags: int = 4) -> dict:
    """Squared-error loss difference d = e1^2 - e2^2, regressed on a constant with Newey-West errors.

    Negative mean d means model 1 is more accurate. Returns mean_d, t, p.
    """
    import statsmodels.api as sm

    d = (e1 ** 2 - e2 ** 2).to_numpy()
    res = sm.OLS(d, np.ones_like(d)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"mean_d": float(res.params[0]), "t": float(res.tvalues[0]), "p": float(res.pvalues[0])}


def direction_vs_consensus(df: pd.DataFrame, model: str = "gbm") -> dict:
    """Does sign(model - consensus) call the sign of the surprise (actual - consensus)?

    This is the trading question: when we disagree with the street, are we right
    more often than a coin flip? Ties (either difference 0) are dropped.
    """
    from scipy.stats import binomtest

    lean = np.sign(df[model] - df["consensus"])
    surprise = np.sign(df["actual_bcf"] - df["consensus"])
    keep = (lean != 0) & (surprise != 0)
    hits = int((lean[keep] == surprise[keep]).sum())
    n = int(keep.sum())
    return {"n": n, "hits": hits, "hit_rate": hits / n if n else float("nan"),
            "p_vs_coin": binomtest(hits, n, 0.5, alternative="greater").pvalue if n else float("nan")}


def reaction_window(prices: pd.DataFrame, calendar: pd.DataFrame, series: str = "nymex_c1") -> pd.DataFrame:
    """Per release: price just before the release and at the first close after it, plus the change.

    Returns week_ending, release_at, series, px_before, px_after, reaction (px_after - px_before),
    and a flag for windows that straddle a contract roll.
    """
    raise NotImplementedError("backtest.reaction_window: next phase")


def price_reaction_regression(df: pd.DataFrame, surprise_col: str = "surprise_bcf", reaction_col: str = "reaction"):
    """OLS of price reaction on surprise with HC3 errors (statsmodels). Returns the fitted results."""
    raise NotImplementedError("backtest.price_reaction_regression: next phase")


def _fmt_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def accuracy_report(forecasts: pd.DataFrame, consensus: pd.DataFrame, settings: Settings) -> str:
    """Markdown: model vs consensus vs naive, overall / by season / by year, plus the two significance tests."""
    acc = forecast_accuracy(forecasts, consensus)
    df = forecasts.merge(consensus[["week_ending", "consensus"]], on="week_ending").dropna(
        subset=["actual_bcf", "naive_ly", "naive_trend", "gbm", "consensus"])
    err = {m: df["actual_bcf"] - df[m] for m in ("gbm", "consensus", "naive_ly", "naive_trend")}
    order = ["gbm", "consensus", "naive_ly", "naive_trend"]

    def pivot(group, stat):
        t = acc[acc["group"] == group].pivot(index="bucket", columns="model", values=stat)[order]
        return t.reset_index().rename(columns={"bucket": group})

    overall = acc[acc["group"] == "overall"].set_index("model").loc[order, ["n", "bias", "std", "mae", "rmse"]].reset_index()
    by_season = pivot("season", "rmse")
    by_year = pivot("year", "rmse").merge(
        acc[(acc["group"] == "year") & (acc["model"] == "gbm")][["bucket", "n"]].rename(columns={"bucket": "year"}), on="year")
    dm = pd.DataFrame([{"comparison": f"gbm vs {b}", **diebold_mariano(err["gbm"], err[b])}
                       for b in ("consensus", "naive_ly", "naive_trend")])
    dm["p"] = dm["p"].map(lambda v: "<0.001" if v < 0.001 else f"{v:.3f}")
    dirn = direction_vs_consensus(df)

    return "\n".join([
        "# Forecast accuracy: model vs consensus vs seasonal naive",
        "",
        f"Scored weeks: {len(df)} (week ending {df['week_ending'].min().date()} to {df['week_ending'].max().date()}), "
        f"the weeks where every forecast exists. Sample starts {settings.model_sample_start} (PLACEHOLDER start); "
        f"the first {settings.min_train_weeks} weeks are training only.",
        "",
        "error = actual - forecast, Bcf. Target = the change as printed on release day (Bloomberg `Actual`).",
        "`gbm` is blind to consensus; `consensus` is the survey median; `naive_ly` = same week last year; "
        "`naive_trend` = naive_ly + mean YoY gap of the last 4 released reports.",
        "",
        "Safeguards: (1) point-in-time features, every input published strictly before release "
        "(`assert_no_lookahead`, `assert_no_target_leak`); (2) expanding walk-forward, retrained every week "
        "on reports released before the test week only. Hyperparameters fixed, not tuned on this period.",
        "",
        "## Overall", "", _fmt_table(overall), "",
        "## RMSE by season", "", _fmt_table(by_season), "",
        "## RMSE by year", "", _fmt_table(by_year), "",
        "## Is the gap significant? (Diebold-Mariano, squared error, Newey-West 4 lags)", "",
        "mean_d < 0 means gbm is more accurate than the comparison.", "",
        _fmt_table(dm), "",
        "## When gbm disagrees with consensus, does it call the surprise direction?", "",
        f"sign(gbm - consensus) vs sign(actual - consensus): {dirn['hits']}/{dirn['n']} = "
        f"{dirn['hit_rate']:.1%}, one-sided binomial p vs 50% = {dirn['p_vs_coin']:.3f}.",
        "",
    ])


def run(settings: Settings) -> None:
    """Stage entry point: writes reports/backtest_accuracy.csv and reports/backtest_accuracy.md.

    The price-reaction half (B) is still a stub and is skipped with a warning.
    """
    d = settings.processed_dir
    forecasts = pd.read_parquet(d / "forecasts.parquet")
    consensus = pd.read_parquet(d / "consensus_weekly.parquet")
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    forecast_accuracy(forecasts, consensus).to_csv(settings.reports_dir / "backtest_accuracy.csv", index=False)
    (settings.reports_dir / "backtest_accuracy.md").write_text(accuracy_report(forecasts, consensus, settings))
    log.info("wrote reports/backtest_accuracy.csv and reports/backtest_accuracy.md")
    log.warning("price-reaction backtest (part B) is not built yet; skipped")

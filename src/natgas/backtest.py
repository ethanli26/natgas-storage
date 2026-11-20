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
    models = [c for c in ("naive_ly", "naive_trend", "baseline", "model") if c in forecasts]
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


def direction_vs_consensus(df: pd.DataFrame, model: str = "model") -> dict:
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


def front_month_expiries(start: str, end: str) -> pd.DatetimeIndex:
    """Last trading day of each NYMEX Henry Hub contract: 3 business days before the delivery month.

    Uses US federal holidays as the business-day calendar, a close (not exact)
    match to the exchange calendar. Only used to flag windows that may straddle
    a roll, so an occasional one-day miss costs a dropped or kept week, not a bias.
    """
    from pandas.tseries.holiday import USFederalHolidayCalendar
    from pandas.tseries.offsets import CustomBusinessDay

    bday = CustomBusinessDay(calendar=USFederalHolidayCalendar())
    firsts = pd.date_range(pd.Timestamp(start) - pd.DateOffset(months=1), pd.Timestamp(end) + pd.DateOffset(months=2), freq="MS")
    return pd.DatetimeIndex([f - 3 * bday for f in firsts])


def reaction_window(prices: pd.DataFrame, calendar: pd.DataFrame, series: str = "nymex_c1",
                    after_offset: int = 0) -> pd.DataFrame:
    """Per release: price at the last close before the release day and at a close after the release.

    ``after_offset=0`` uses the release-day close: right for futures, which
    settle at 2:30 pm ET, after a 10:30 or noon release. Use 1 for Henry Hub
    spot, which trades mostly before the release (the reaction shows next day).
    Windows are built from ``release_at``, so holiday releases (Wed noon, Mon) are handled.

    Returns week_ending, release_at, series, date_before, date_after, px_before,
    px_after, reaction (px_after - px_before, $/MMBtu), reaction_pct (log return, %),
    straddles_roll (the front-month contract changes inside the window).
    """
    px = prices.loc[prices["series"] == series].set_index("date")["price_usd_mmbtu"].sort_index()
    days = px.index
    rel_day = calendar["release_at"].dt.tz_localize(None).dt.normalize()
    i_after = days.searchsorted(rel_day, side="left") + after_offset  # first trading day >= release day
    i_before = days.searchsorted(rel_day, side="left") - 1           # last trading day < release day
    ok = (i_before >= 0) & (i_after < len(days))
    out = calendar.loc[ok, ["week_ending", "release_at"]].copy()
    out["series"] = series
    out["date_before"] = days[i_before[ok]]
    out["date_after"] = days[i_after[ok]]
    out = out[out["date_after"] - rel_day[ok] <= pd.Timedelta(days=4 + after_offset)]  # no data gap
    out["px_before"] = out["date_before"].map(px).values
    out["px_after"] = out["date_after"].map(px).values
    out["reaction"] = out["px_after"] - out["px_before"]
    out["reaction_pct"] = 100 * np.log(out["px_after"] / out["px_before"])
    exp = front_month_expiries(str(days.min().date()), str(days.max().date())).values
    out["straddles_roll"] = [bool(((exp >= b) & (exp < a)).any()) for b, a in zip(out["date_before"].values, out["date_after"].values)]
    return out.reset_index(drop=True)


INTRADAY_HORIZONS_MIN = (1, 5, 15, 30, 60)


def intraday_reaction(bars: pd.DataFrame, calendar: pd.DataFrame, series: str = "NG.c.0",
                      horizons: tuple[int, ...] = INTRADAY_HORIZONS_MIN, max_stale_min: int = 10) -> pd.DataFrame:
    """Minute-by-minute price reaction to each release, from 1-minute bars.

    ``bars``: index = bar start time (tz-aware), columns series, instrument_id, close. A bar
    stamped 10:29 covers 10:29:00-10:29:59, so its close is the last trade *before* a 10:30
    release; the price "k minutes after" is the close of the bar starting at release + k - 1.
    Missing minutes (no trades) fall back to the last earlier bar, at most ``max_stale_min`` old.

    Returns week_ending, release_at, px_pre, px_<k>m and ret_<k>m (log %, vs px_pre) per horizon,
    and ``roll`` (the continuous contract changed inside the window: drop those rows).
    """
    b = bars[bars["series"] == series].sort_index()
    t = b.index.tz_convert("UTC")
    close, inst = b["close"].to_numpy(), b["instrument_id"].to_numpy()
    rows = []
    for _, r in calendar.iterrows():
        rel = r["release_at"].tz_convert("UTC")
        def at(when):  # close of the last bar starting strictly before `when`, if fresh enough
            i = t.searchsorted(when, side="left") - 1
            return (close[i], inst[i]) if i >= 0 and when - t[i] <= pd.Timedelta(minutes=max_stale_min + 1) else (np.nan, None)
        pre, inst0 = at(rel)
        if np.isnan(pre):
            continue
        row = {"week_ending": r["week_ending"], "release_at": r["release_at"], "px_pre": pre, "roll": False}
        for k in horizons:
            px, ik = at(rel + pd.Timedelta(minutes=k))
            row[f"px_{k}m"], row[f"ret_{k}m"] = px, 100 * np.log(px / pre)
            row["roll"] |= ik is not None and ik != inst0
        rows.append(row)
    return pd.DataFrame(rows)


def intraday_report(react: pd.DataFrame, consensus: pd.DataFrame) -> str:
    """Markdown: how fast and how far NG futures move on the surprise, minute by minute."""
    d = react[~react["roll"]].merge(consensus[["week_ending", "surprise"]], on="week_ending").dropna(subset=["surprise"])
    hs = [int(c[4:-1]) for c in d.columns if c.startswith("ret_") and c.endswith("m")]
    rows = []
    for k in hs:
        r = price_reaction_regression(d, "surprise", f"ret_{k}m")
        rows.append({"minutes after": k, "n": int(r.nobs), "coef_pct_per_bcf": f"{r.params['surprise']:+.3f}",
                     "t": round(float(r.tvalues["surprise"]), 1), "r2": f"{r.rsquared:.3f}",
                     "median |move| %": f"{d[f'ret_{k}m'].abs().median():.2f}"})
    tab = pd.DataFrame(rows)
    lines = ["## Intraday: minutes after the release (NYMEX front month, 1-minute bars)", "",
             f"{len(d)} releases ({d['week_ending'].min().date()} to {d['week_ending'].max().date()}); "
             f"{int(react['roll'].sum())} roll windows dropped. Pre-release price = last trade before release_at.", "",
             _fmt_table(tab), ""]
    if {1, 60} <= set(hs):
        share = d["ret_1m"].abs().median() / d["ret_60m"].abs().median()
        late = price_reaction_regression(d.assign(drift=d["ret_60m"] - d["ret_5m"]), "surprise", "drift")
        follow = price_reaction_regression(d.assign(drift=d["ret_60m"] - d["ret_5m"]), "ret_5m", "drift")
        lines += [f"- Speed: the median 1-minute move is {share:.0%} of the median 60-minute move.",
                  f"- After the first 5 minutes, does price keep drifting with the surprise? "
                  f"drift(5->60m) on surprise: {late.params['surprise']:+.3f} %/Bcf (t {late.tvalues['surprise']:+.1f}).",
                  f"- Continuation vs reversal of the first 5 minutes: drift(5->60m) on ret_5m: "
                  f"{follow.params['ret_5m']:+.2f} (t {follow.tvalues['ret_5m']:+.1f}; >0 continues, <0 reverses).", ""]
    return "\n".join(lines)


def price_reaction_regression(df: pd.DataFrame, x_cols: list[str] | str = "surprise", reaction_col: str = "reaction_pct"):
    """OLS of the price reaction on one or more regressors, HC3-robust errors. Returns statsmodels results."""
    import statsmodels.api as sm

    x_cols = [x_cols] if isinstance(x_cols, str) else list(x_cols)
    d = df.dropna(subset=[*x_cols, reaction_col])
    return sm.OLS(d[reaction_col], sm.add_constant(d[x_cols])).fit(cov_type="HC3")


def price_reaction_report(prices: pd.DataFrame, consensus: pd.DataFrame) -> str:
    """Markdown: does Henry Hub futures react to the surprise, and does the survey skew predict the move?

    skew = survey average - survey median (positive: a few analysts guessed high).
    Futures (NYMEX front month, EIA data) end 2024-04-05, so this covers 2009 to then.
    Windows that straddle a contract roll are dropped.
    """
    from scipy.stats import binomtest

    cal = consensus.assign(skew=consensus["survey_avg"] - consensus["consensus"])
    w = reaction_window(prices, cal[["week_ending", "release_at"]], "nymex_c1")
    n_roll = int(w["straddles_roll"].sum())
    d = w[~w["straddles_roll"]].merge(cal[["week_ending", "surprise", "skew"]], on="week_ending")

    rows = []
    for label, sub in (("all", d), ("2009-2014", d[d["week_ending"] < "2015-01-01"]), ("2015-2024", d[d["week_ending"] >= "2015-01-01"])):
        for xs in (["surprise"], ["skew"], ["surprise", "skew"]):
            r = price_reaction_regression(sub, xs)
            for x in xs:
                rows.append({"period": label, "model": " + ".join(xs), "term": x, "n": int(r.nobs),
                             "coef_pct_per_bcf": float(r.params[x]), "t": float(r.tvalues[x]),
                             "p": float(r.pvalues[x]), "r2": float(r.rsquared)})
    reg = pd.DataFrame(rows)
    reg["p"] = reg["p"].map(lambda v: "<0.001" if v < 0.001 else f"{v:.3f}")
    reg["coef_pct_per_bcf"] = reg["coef_pct_per_bcf"].map(lambda v: f"{v:+.3f}")
    reg["r2"] = reg["r2"].map(lambda v: f"{v:.3f}")

    # trading view: positive skew -> actual tends to land below the median -> less gas than expected -> price up
    m = (d["skew"] != 0) & (d["reaction_pct"] != 0)
    hits = int((np.sign(d.loc[m, "skew"]) == np.sign(d.loc[m, "reaction_pct"])).sum())
    n = int(m.sum())
    p_hit = binomtest(hits, n, 0.5).pvalue if n else float("nan")

    return "\n".join([
        "# Price reaction: Henry Hub futures vs the storage surprise",
        "",
        f"Window: NYMEX front-month settle the trading day before the release -> release-day settle "
        f"(settles at 2:30 pm ET, after the release). {len(d)} releases "
        f"({d['week_ending'].min().date()} to {d['week_ending'].max().date()}); {n_roll} windows that straddle a "
        "contract roll dropped. EIA's futures series ends 2024-04-05.",
        "",
        "reaction_pct = 100 * log(after / before). surprise = actual - survey median (Bcf). "
        "skew = survey average - survey median (Bcf). HC3-robust OLS.",
        "Expected sign for surprise: negative (more gas than expected is bearish).",
        "",
        _fmt_table(reg), "",
        "## Skew as a direction call",
        "",
        "Rule: positive skew -> expect price up (outlier-high guesses tend to be wrong, so less gas than the median).",
        f"Right on {hits}/{n} = {hits / n:.1%} of releases (two-sided binomial p = {p_hit:.3f}).",
        "",
    ])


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
        subset=["actual_bcf", "naive_ly", "naive_trend", "baseline", "model", "consensus"])
    err = {m: df["actual_bcf"] - df[m] for m in ("model", "baseline", "consensus", "naive_ly", "naive_trend")}
    order = ["model", "baseline", "consensus", "naive_ly", "naive_trend"]

    def pivot(group, stat):
        t = acc[acc["group"] == group].pivot(index="bucket", columns="model", values=stat)[order]
        return t.reset_index().rename(columns={"bucket": group})

    overall = acc[acc["group"] == "overall"].set_index("model").loc[order, ["n", "bias", "std", "mae", "rmse"]].reset_index()
    by_season = pivot("season", "rmse")
    by_year = pivot("year", "rmse").merge(
        acc[(acc["group"] == "year") & (acc["model"] == "model")][["bucket", "n"]].rename(columns={"bucket": "year"}), on="year")
    dm = pd.DataFrame([{"comparison": f"model vs {b}", **diebold_mariano(err["model"], err[b])}
                       for b in ("baseline", "consensus", "naive_ly", "naive_trend")])
    dm["p"] = dm["p"].map(lambda v: "<0.001" if v < 0.001 else f"{v:.3f}")
    dirn = direction_vs_consensus(df)

    return "\n".join([
        "# Forecast accuracy: model vs consensus vs seasonal naive",
        "",
        f"Scored weeks: {len(df)} (week ending {df['week_ending'].min().date()} to {df['week_ending'].max().date()}), "
        f"the weeks where every forecast exists. Sample starts {settings.model_sample_start}; "
        f"the first {settings.min_train_weeks} weeks are training only.",
        "",
        "error = actual - forecast, Bcf. Target = the change as printed on release day (Bloomberg `Actual`).",
        "`model` = the official model (ridge with one penalty per feature group + XGBoost on its residuals, with Northern "
        "Natural Gas storage schedules, + recent-error correction), blind to consensus; `baseline` = the frozen "
        "pre-Northern model (one ridge penalty, no Northern), kept as the benchmark and the fallback; "
        "`consensus` is the survey median; `naive_ly` = same week last year; "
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
        "mean_d < 0 means the model is more accurate than the comparison.", "",
        _fmt_table(dm), "",
        "## When the model disagrees with consensus, does it call the surprise direction?", "",
        f"sign(model - consensus) vs sign(actual - consensus): {dirn['hits']}/{dirn['n']} = "
        f"{dirn['hit_rate']:.1%}, one-sided binomial p vs 50% = {dirn['p_vs_coin']:.3f}.",
        "",
    ])


def run(settings: Settings) -> None:
    """Stage entry point: reports/backtest_accuracy.{csv,md} and reports/backtest_price_reaction.md."""
    d = settings.processed_dir
    forecasts = pd.read_parquet(d / "forecasts.parquet")
    consensus = pd.read_parquet(d / "consensus_weekly.parquet")
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    forecast_accuracy(forecasts, consensus).to_csv(settings.reports_dir / "backtest_accuracy.csv", index=False)
    (settings.reports_dir / "backtest_accuracy.md").write_text(accuracy_report(forecasts, consensus, settings))
    log.info("wrote reports/backtest_accuracy.csv and reports/backtest_accuracy.md")

    prices = pd.read_parquet(d / "eia_henry_hub_daily.parquet")
    report = price_reaction_report(prices, consensus)
    if settings.ng_1m_path is not None and settings.ng_1m_path.exists():
        bars = pd.read_parquet(settings.ng_1m_path)
        report += "\n" + intraday_report(intraday_reaction(bars, consensus[["week_ending", "release_at"]]), consensus)
    else:
        log.info("no 1-minute bars configured ([databento] ng_1m_path); intraday section skipped")
    from natgas import ticks
    if ticks.tick_path(settings.raw_dir, "c0").exists():
        report += "\n" + ticks.tick_report(ticks.load(settings.raw_dir), consensus)
    else:
        log.info("no tick file (scripts/databento_event_ticks.py); tick section skipped")
    (settings.reports_dir / "backtest_price_reaction.md").write_text(report)
    log.info("wrote reports/backtest_price_reaction.md")

    from natgas import figures
    figures.run(settings)

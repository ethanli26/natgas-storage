"""Stage 2: features. Align everything to the weekly report, point-in-time.

Unit of analysis: one row per EIA storage report, keyed by ``week_ending``
(the Friday that closes the storage week of gas days Fri-Thu) and ``release_at`` (when
the number became public, normally the following Thursday 10:30 ET).

Key timing insight: the report covers a week that is already over. By
release day the week's weather is fully observed, so this is really a
*nowcast* of a known-but-unpublished number, not a forecast of the future.
Using the observed weather of the report week is legitimate; using anything
published after ``release_at`` is not.

Target (decided 2026-09-30): Bloomberg's ``Actual`` from the consensus
export, i.e. the headline change *as printed on release day*. That is what
the market reacted to and what the survey tried to predict. It is not
rebuilt from EIA's revision files.

The feature table is BLIND to consensus: consensus is the benchmark the
model is scored against in the backtest, never an input.

LOOKAHEAD RISKS in this stage (what the stubs must avoid, and tests check):
  1. The current level. "Storage vs 5-year average" must use LAST week's
     reported level. This week's level is the answer.
  2. Revised storage. Build the lagged-storage features from first-reported
     levels (eia_wngsr_revisions), not today's revised series.
  3. Monthly data joined by the month it describes. June production is
     published around the end of August. Always join on ``available_at``
     via ``pit.asof_before``, never on calendar month.
  4. Full-sample statistics. A "normal" degree-day level, a z-score, or a
     scaler fit on all years includes the future. Compute normals from years
     strictly before the report's year.
  5. Backward-looking only. No ``shift(-k)``, no ``rolling(center=True)``, no
     ``bfill()``: each of those copies later values into earlier rows.
  6. Weather beyond the report week. If a feature ever uses *next* week's
     weather, it must be the forecast issued before release_at, never the
     observed values.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from natgas import pit
from natgas.config import Settings
from natgas.release_calendar import ET, STANDARD_RELEASE_OFFSET

DAYS_PER_STORAGE_WEEK = 7
MMBTU_PER_BCF = 1.037e6  # ~1,037 Btu per cubic foot of pipeline gas
WEEK = pd.Timedelta(days=7)
YEAR = pd.Timedelta(days=364)  # same storage week last year (keeps the Friday)
WEATHER_REGIONS = {
    "Lower 48": "l48", "East": "east", "Midwest": "midwest",
    "Mountain": "mountain", "Pacific": "pacific", "South Central": "south_central",
}
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# implemented
# ---------------------------------------------------------------------------
def storage_week_ending(dates: pd.Series) -> pd.Series:
    """Map each gas day to its EIA storage week, labelled by the Friday the week ends on.

    EIA measures working gas "as of 9:00 a.m. Central ... Friday"
    (https://ir.eia.gov/ngs/methodology.html), and a gas day runs 9 a.m. to
    9 a.m. Central. So the week ending Friday F holds gas days Fri F-7 .. Thu F-1:
    Fri -> the *next* Friday, Sat..Thu -> the coming Friday. (Until 2026-10 this
    used Sat..Fri calendar days; Fri-Thu fit storage changes better and matches
    EIA's cutoff.)
    """
    d = pd.to_datetime(dates) + pd.Timedelta(days=1)  # shift so Friday rolls into the next week
    return d + pd.to_timedelta((4 - d.dt.weekday) % 7, unit="D")


def weekly_degree_days(daily_dd: pd.DataFrame) -> pd.DataFrame:
    """Sum daily population-weighted HDD/CDD into storage weeks (gas days Fri-Thu), per region.

    Returns week_ending, region, hdd, cdd, tavg_f (mean), n_days,
    min_weight_coverage, available_at. ``available_at`` is the latest
    ``available_at`` of the days in the week, i.e. when the whole week's
    weather was known. Weeks with fewer than 7 days of data get NaN HDD/CDD
    instead of a misleadingly small partial sum.
    """
    df = daily_dd.assign(week_ending=storage_week_ending(daily_dd["date"]))
    wk = (
        df.groupby(["week_ending", "region"])
        .agg(
            hdd=("hdd", "sum"),
            cdd=("cdd", "sum"),
            tavg_f=("tavg_f", "mean"),
            n_days=("date", "nunique"),
            min_weight_coverage=("weight_coverage", "min"),
            available_at=("available_at", "max"),
        )
        .reset_index()
    )
    partial = wk["n_days"] < DAYS_PER_STORAGE_WEEK
    wk.loc[partial, ["hdd", "cdd", "tavg_f"]] = float("nan")
    return wk


# ---------------------------------------------------------------------------
# target
# ---------------------------------------------------------------------------
def build_target(consensus_weekly: pd.DataFrame) -> pd.DataFrame:
    """The modeling target: the L48 weekly change as printed on release day (Bloomberg ``actual``).

    Returns week_ending, release_at, target_bcf. The ``consensus`` and
    ``surprise`` columns are dropped here on purpose so they cannot reach
    the feature table.
    """
    return (
        consensus_weekly[["week_ending", "release_at", "actual"]]
        .rename(columns={"actual": "target_bcf"})
        .sort_values("release_at")
        .reset_index(drop=True)
    )


def extend_target(target: pd.DataFrame, eia_storage: pd.DataFrame, schedule: pd.DataFrame | None,
                  today: pd.Timestamp) -> pd.DataFrame:
    """Bring the Bloomberg target up to date for live use.

    1. Weeks EIA has published but the Bloomberg export doesn't have yet (the
       export goes stale between re-exports): the L48 change from EIA's own
       weekly table, stamped with its release. Fresh weeks are first prints.
    2. Reported-nowhere weeks that have already ended (``week_ending <= today``)
       from Bloomberg's release schedule: target NaN. These are the weeks the
       model forecasts live.
    Adds ``target_source``: bloomberg | eia | pending.
    """
    out = target.assign(target_source="bloomberg")
    l48 = eia_storage.loc[eia_storage["region"] == "Lower 48"].sort_values("week_ending")
    chg = l48["working_gas_bcf"].diff().where(l48["week_ending"].diff() == WEEK)
    eia = pd.DataFrame({"week_ending": l48["week_ending"], "release_at": l48["release_at"], "target_bcf": chg})
    eia = eia[(eia["week_ending"] > out["week_ending"].max()) & eia["target_bcf"].notna()].assign(target_source="eia")
    out = pd.concat([out, eia], ignore_index=True)
    if schedule is not None:
        nxt = schedule[(schedule["week_ending"] > out["week_ending"].max()) & (schedule["week_ending"] <= today)]
        out = pd.concat([out, nxt[["week_ending", "release_at"]].assign(target_bcf=np.nan, target_source="pending")],
                        ignore_index=True)
    return out.sort_values("release_at").reset_index(drop=True)


def storage_levels_first_reported(revisions: pd.DataFrame, history: pd.DataFrame, region: str = "Lower 48") -> pd.DataFrame:
    """Weekly working-gas level as first reported: week_ending, level_bcf.

    From 2015-06 EIA's revisions file has the original print of every week;
    before that only today's (possibly revised) level exists. Pre-2015
    revisions were a few Bcf on a ~2,000-4,000 Bcf level, so the error is
    small, but it is a known imperfection of the pre-2015 level features.
    """
    first = revisions.loc[revisions["region"] == region, ["week_ending", "original_bcf"]]
    first = first.rename(columns={"original_bcf": "level_bcf"})
    rest = history.loc[(history["region"] == region) & ~history["week_ending"].isin(first["week_ending"]),
                       ["week_ending", "working_gas_bcf"]].rename(columns={"working_gas_bcf": "level_bcf"})
    return pd.concat([rest, first]).sort_values("week_ending").reset_index(drop=True)


# ---------------------------------------------------------------------------
# feature table
# ---------------------------------------------------------------------------
def _release_lookup(target: pd.DataFrame, weeks: pd.Series) -> pd.Series:
    """release_at for each storage week: from the target table, else the standard Thursday 10:30."""
    known = target.set_index("week_ending")["release_at"]
    standard = (pd.to_datetime(weeks) + STANDARD_RELEASE_OFFSET).dt.tz_localize(ET)
    return weeks.map(known).fillna(standard)


def _mask_unavailable(df: pd.DataFrame, cols: list[str], avail_col: str) -> pd.DataFrame:
    """Blank a feature where its source was not published strictly before this release.

    Example: on 2023-11-16 EIA published two weeks at once, so the week ending
    11-10 cannot use the week ending 11-03 as "last week's" number.
    """
    late = df[avail_col].notna() & (df[avail_col] >= df["release_at"])
    if late.any():
        log.info("features: %d row(s) of %s not yet published at release; set to NaN", int(late.sum()), avail_col)
        df.loc[late, [*cols, avail_col]] = np.nan
    return df


CPC_DIVISIONS = {   # EIA storage region -> CPC census divisions that cover most of it
    "Lower 48": ["CONUS"], "East": ["1", "2", "5"], "Midwest": ["3", "4"],
    "South Central": ["6", "7"], "Mountain": ["8"], "Pacific": ["9"],
}
FILL_RATIO_DAYS, FILL_RATIO_FALLBACK_DAYS, FILL_MIN_DD = 28, 365, 5.0


def fill_weather_gaps(daily_dd: pd.DataFrame, cpc: pd.DataFrame) -> pd.DataFrame:
    """Append CPC-based estimates for days AFTER the station data's last day (live lag only).

    Each region's estimate = (mean of its CPC divisions that day) x (station / CPC degree days over
    the trailing 28 days, or 365 when the 28-day CPC sum is under 5, e.g. CDD in winter). That
    ratio absorbs the known level gap between the 50-station average and CPC's. Earlier days are
    never touched, so history and the backtest are unchanged. Added rows carry ``source = "cpc_fill"``.
    """
    dd = daily_dd.assign(source=daily_dd.get("source", "ghcn"))
    last = dd["date"].max()
    rows = []
    for region, divisions in CPC_DIVISIONS.items():
        proxy = cpc[cpc["division"].isin(divisions)].groupby("date")[["hdd", "cdd", "available_at"]].agg(
            {"hdd": "mean", "cdd": "mean", "available_at": "max"})
        new = proxy[proxy.index > last]
        if new.empty:
            continue
        mine = dd[dd["region"] == region].set_index("date")
        est = {"date": new.index, "region": region, "available_at": new["available_at"].to_numpy(),
               "tavg_f": float("nan"), "n_stations": 0, "weight_coverage": 1.0, "source": "cpc_fill"}
        for col in ("hdd", "cdd"):
            ratio = 1.0
            for window in (FILL_RATIO_DAYS, FILL_RATIO_FALLBACK_DAYS):
                days = pd.date_range(last - pd.Timedelta(days=window - 1), last)
                p, m = proxy[col].reindex(days).sum(), mine[col].reindex(days).sum()
                if p >= FILL_MIN_DD:
                    ratio = m / p
                    break
            est[col] = new[col].to_numpy() * ratio
        rows.append(pd.DataFrame(est))
    if not rows:
        return dd
    log.info("weather: filled %d region-day(s) after %s from CPC", sum(len(r) for r in rows), last.date())
    return pd.concat([dd, *rows], ignore_index=True)


def _weather_wide(daily_dd: pd.DataFrame) -> pd.DataFrame:
    """Report-week HDD/CDD per region, one row per week, plus weather_available_at."""
    wk = weekly_degree_days(daily_dd)
    wk = wk[wk["region"].isin(WEATHER_REGIONS)]
    wide = wk.pivot(index="week_ending", columns="region", values=["hdd", "cdd"])
    wide.columns = [f"{v}_{WEATHER_REGIONS[r]}" for v, r in wide.columns]
    wide["weather_available_at"] = wk.groupby("week_ending")["available_at"].max()
    wide = wide.reset_index()
    ly = wide.set_index("week_ending")[["hdd_l48", "cdd_l48"]]
    for c in ("hdd_l48", "cdd_l48"):
        wide[f"{c}_yoy"] = wide[c] - wide["week_ending"].sub(YEAR).map(ly[c]).values
        # last week's weather: already observed and published before this week's release
        wide[f"{c}_prevwk"] = wide["week_ending"].sub(WEEK).map(ly[c]).values
    # the week's most extreme day: demand responds more than linearly to a cold snap or heat wave
    l48 = daily_dd[daily_dd["region"] == "Lower 48"].assign(week_ending=lambda x: storage_week_ending(x["date"]))
    ext = l48.groupby("week_ending").agg(hdd_max_day=("hdd", "max"), cdd_max_day=("cdd", "max"), n=("date", "nunique"))
    ext.loc[ext["n"] < DAYS_PER_STORAGE_WEEK, ["hdd_max_day", "cdd_max_day"]] = np.nan
    return wide.merge(ext[["hdd_max_day", "cdd_max_day"]].reset_index(), on="week_ending", how="left")


def holiday_week(week_ending: pd.Series) -> pd.Series:
    """1 if the storage week's gas days (Fri-Thu) include Christmas, New Year's Day, July 4 or Thanksgiving."""
    def one(w):
        days = pd.date_range(w - WEEK, w - pd.Timedelta(days=1))
        nov1 = pd.Timestamp(w.year, 11, 1)
        thanksgiving = nov1 + pd.Timedelta(days=(3 - nov1.weekday()) % 7 + 21)  # 4th Thursday of November
        return int(any(d.strftime("%m-%d") in {"12-25", "01-01", "07-04"} or d == thanksgiving for d in days))
    return week_ending.map(one)


def _monthly_with_yoy(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """available_at, value, and its change vs the same month a year earlier (both published by available_at)."""
    m = df[["month", col, "available_at"]].sort_values("month")
    prior = m.set_index("month")[col]
    m[f"{col}_yoy"] = m[col] - (m["month"] - pd.DateOffset(years=1)).map(prior).values
    return m.drop(columns="month")


def weekly_pipeline_flows(flows: pd.DataFrame, releases: pd.DataFrame) -> pd.DataFrame:
    """Net storage injection seen in pipeline postings, summed over each storage week, per EIA region.

    ``flows`` is ingest's pipeline_storage_daily table; ``releases`` has
    week_ending, release_at. STRICT point-in-time rule: a week gets a value
    only if all 7 of its gas days were posted strictly before that week's
    release. A week with any late (re-posted) day is NaN rather than built
    from data analysts could not have seen.

    Returns week_ending, flow_<region>_bcf columns, flow_available_at.
    """
    f = flows.assign(week_ending=storage_week_ending(flows["gas_day"])).merge(releases, on="week_ending")
    on_time = f.groupby(["week_ending", "gas_day"])[["available_at", "release_at"]].apply(
        lambda g: bool((g["available_at"] < g["release_at"]).all())).rename("on_time").reset_index()
    good_weeks = on_time.groupby("week_ending")["on_time"].agg(["sum", "count"])
    good_weeks = good_weeks.index[(good_weeks["sum"] == DAYS_PER_STORAGE_WEEK) & (good_weeks["count"] == DAYS_PER_STORAGE_WEEK)]
    f = f[f["week_ending"].isin(good_weeks)]
    slug = {r: s for r, s in WEATHER_REGIONS.items() if r != "Lower 48"}
    wide = f.pivot_table(index="week_ending", columns="eia_region", values="net_injection_bcf", aggfunc="sum")
    wide.columns = [f"flow_{slug[c]}_bcf" for c in wide.columns]
    wide["flow_available_at"] = f.groupby("week_ending")["available_at"].max()
    return wide.reset_index()


def weekly_power_burn(power_daily: pd.DataFrame, region: str = "US48") -> pd.DataFrame:
    """Gas burned for power (EIA-930), summed over each storage week (gas days Fri-Thu).

    A week needs all 7 days, else NaN. Adds the change vs the same week last
    year. Returns week_ending, power_burn_bcf, power_burn_yoy_bcf, power_available_at.
    """
    p = power_daily[power_daily["region"] == region]
    p = p.assign(week_ending=storage_week_ending(p["date"]))
    wk = p.groupby("week_ending").agg(power_burn_bcf=("gas_burn_bcf", "sum"), n=("date", "nunique"),
                                      power_available_at=("available_at", "max"))
    wk.loc[wk["n"] < DAYS_PER_STORAGE_WEEK, "power_burn_bcf"] = np.nan
    wk["power_burn_yoy_bcf"] = wk["power_burn_bcf"] - (wk.index - YEAR).map(wk["power_burn_bcf"]).values
    return wk.drop(columns="n").reset_index()


def weekly_northern_storage(nng_daily: pd.DataFrame, releases: pd.DataFrame) -> pd.DataFrame:
    """Northern Natural Gas net scheduled storage injection (system area, Final A.M.), summed over each storage week.

    Same strict rule as the Transco flows: a week gets a value only if all 7 gas days exist and were posted
    strictly before that week's release; otherwise NaN (never zero; model.run falls back to the baseline).
    Returns week_ending, nng_net_bcf, nng_available_at.
    """
    d = nng_daily.assign(week_ending=storage_week_ending(nng_daily["gas_day"])).merge(releases, on="week_ending")
    d = d[d["available_at"] < d["release_at"]]
    wk = d.groupby("week_ending").agg(net_mmbtu=("net_mmbtu", "sum"), n=("gas_day", "nunique"),
                                      nng_available_at=("available_at", "max"))
    wk = wk[wk["n"] == DAYS_PER_STORAGE_WEEK]
    wk["nng_net_bcf"] = wk["net_mmbtu"] / MMBTU_PER_BCF
    return wk[["nng_net_bcf", "nng_available_at"]].reset_index()


STEO_FEATURES = ["dry_production", "net_imports", "lng_exports", "power", "industrial", "rescomm", "net_withdrawals"]


def steo_features(t: pd.DataFrame, vintages: pd.DataFrame) -> pd.DataFrame:
    """EIA's Short-Term Energy Outlook as known before each release: value for the storage week's month
    from the latest STEO published strictly before ``release_at``, plus the change vs the same month a
    year earlier *in that same release*. Returns t plus steo_<series>, steo_<series>_yoy, steo_available_at.
    """
    v = vintages.copy()
    rc = v[v["series"].isin(["residential", "commercial"])].groupby(
        ["release_month", "month", "available_at"], as_index=False)["value_bcfd"].sum().assign(series="rescomm")
    v = pd.concat([v, rc], ignore_index=True)
    releases = v[["release_month", "available_at"]].drop_duplicates()
    out = pit.asof_before(t, releases, prefix="steo_")
    month = (out["week_ending"] - pd.Timedelta(days=3)).dt.to_period("M").dt.to_timestamp()  # mid-week's month
    val = v.set_index(["release_month", "month", "series"])["value_bcfd"]
    for s in STEO_FEATURES:
        now = pd.MultiIndex.from_arrays([out["steo_release_month"], month, [s] * len(out)])
        ago = pd.MultiIndex.from_arrays([out["steo_release_month"], month - pd.DateOffset(years=1), [s] * len(out)])
        out[f"steo_{s}"] = val.reindex(now).values
        out[f"steo_{s}_yoy"] = out[f"steo_{s}"] - val.reindex(ago).values
    return out.drop(columns=["steo_release_month"])


def assemble_features(
    target: pd.DataFrame,
    daily_dd: pd.DataFrame,
    levels: pd.DataFrame,
    production: pd.DataFrame | None = None,
    lng: pd.DataFrame | None = None,
    sample_start: str | None = None,
    pipeline_flows: pd.DataFrame | None = None,
    power_daily: pd.DataFrame | None = None,
    steo_vintages: pd.DataFrame | None = None,
    northern_daily: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Pure builder: one row per report week with target_bcf and point-in-time features.

    Every feature group carries a ``*_available_at`` column, and the table is
    checked with ``pit.assert_no_lookahead`` before it is returned.

      weather   report-week HDD/CDD per region, L48 change vs same week last year
      storage   last week's printed change; same week last year's printed change;
                last week's first-reported level vs last year and vs 5-year average
      supply    (optional) latest *published* Natural Gas Monthly production / LNG exports, ~3 months old
      flows     (optional) net storage injection in public pipeline postings, per EIA region
      power     (optional) gas burned for power (EIA-930), weekly total and change vs last year
      steo      (optional) EIA's monthly supply/demand estimates (STEO), latest release before the report
      calendar  week of year as sin/cos
      northern  (optional) Northern Natural Gas net scheduled storage, weeks fully posted before release
                (added last: XGBoost samples columns per tree, so column order is part of the model)
    """
    t = target.copy()
    if sample_start is not None:
        full = t
        t = t[t["week_ending"] >= pd.Timestamp(sample_start)].copy()
    else:
        full = t
    rel = full.set_index("week_ending")["release_at"]

    # weather (the report week is over before release, so its observed weather is fair game)
    t = t.merge(_weather_wide(daily_dd), on="week_ending", how="left")

    # storage state from earlier prints
    y = full.set_index("week_ending")["target_bcf"]
    for name, lag in (("prev_change", WEEK), ("ly_change", YEAR)):
        src = t["week_ending"] - lag
        t[f"{name}_bcf"] = src.map(y).values
        t[f"{name}_available_at"] = src.map(rel)
        t = _mask_unavailable(t, [f"{name}_bcf"], f"{name}_available_at")

    lv = levels.set_index("week_ending")["level_bcf"]
    prev = t["week_ending"] - WEEK
    t["level_prev_bcf"] = prev.map(lv).values
    t["level_prev_vs_ly_bcf"] = t["level_prev_bcf"] - (prev - YEAR).map(lv).values
    five = pd.concat([(prev - k * YEAR).map(lv) for k in range(1, 6)], axis=1)
    avg_5y = five.mean(axis=1).where(five.count(axis=1) >= 3)  # at least 3 of the 5 prior years
    t["level_prev_vs_5y_bcf"] = t["level_prev_bcf"] - avg_5y
    t["level_available_at"] = _release_lookup(full, prev)
    t = _mask_unavailable(t, ["level_prev_bcf", "level_prev_vs_ly_bcf", "level_prev_vs_5y_bcf"], "level_available_at")

    # supply from the Natural Gas Monthly: latest month published before release (~2-3 months old).
    # Optional: the pipeline now uses the fresher STEO vintages instead (same or better walk-forward).
    for prefix, df, col in (("prod_", production, "dry_production_bcfd"), ("lng_", lng, "lng_exports_bcfd")):
        if df is not None:
            t = pit.asof_before(t, _monthly_with_yoy(df, col), prefix=prefix)

    # pipeline flows into/out of storage (only weeks fully posted before release)
    if pipeline_flows is not None and len(pipeline_flows):
        t = t.merge(weekly_pipeline_flows(pipeline_flows, full[["week_ending", "release_at"]]), on="week_ending", how="left")

    # gas burned for power (EIA-930, 2019 on)
    if power_daily is not None and len(power_daily):
        t = t.merge(weekly_power_burn(power_daily), on="week_ending", how="left")

    # EIA's own monthly supply/demand view (STEO vintages, 2010 on)
    if steo_vintages is not None and len(steo_vintages):
        t = steo_features(t, steo_vintages)

    # calendar
    t["holiday_week"] = holiday_week(t["week_ending"])
    doy = t["week_ending"].dt.dayofyear
    t["woy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    t["woy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # Northern Natural Gas storage schedules (2016-04 on)
    if northern_daily is not None and len(northern_daily):
        t = t.merge(weekly_northern_storage(northern_daily, full[["week_ending", "release_at"]]), on="week_ending", how="left")

    t = t.sort_values("release_at").reset_index(drop=True)
    pit.assert_no_lookahead(t, [c for c in t.columns if c.endswith("available_at")], "release_at", context="feature table")
    pit.assert_no_target_leak(feature_columns(t))
    return t


def feature_columns(table: pd.DataFrame) -> list[str]:
    """Model inputs: everything except keys, the target, and the audit timestamps."""
    skip = {"week_ending", "release_at", "target_bcf", "target_source"}
    return [c for c in table.columns if c not in skip and not c.endswith("available_at")]


def _daily_weather(d) -> pd.DataFrame:
    """Station degree days, extended past their last day with CPC estimates when CPC is fresher."""
    daily = pd.read_parquet(d / "noaa_degree_days_daily.parquet")
    cpc_path = d / "cpc_degree_days_daily.parquet"
    return fill_weather_gaps(daily, pd.read_parquet(cpc_path)) if cpc_path.exists() else daily


def build_feature_table(settings: Settings) -> pd.DataFrame:
    """Read the processed tables, assemble, and write data/processed/features_weekly.parquet."""
    d = settings.processed_dir
    schedule = pd.read_parquet(d / "release_schedule.parquet") if (d / "release_schedule.parquet").exists() else None
    target = extend_target(build_target(pd.read_parquet(d / "consensus_weekly.parquet")),
                           pd.read_parquet(d / "eia_storage_weekly.parquet"), schedule, pd.Timestamp.today().normalize())
    target.to_parquet(d / "target_weekly.parquet", index=False)  # full printed history + pending weeks (naive baselines read it)
    levels = storage_levels_first_reported(
        pd.read_parquet(d / "eia_wngsr_revisions.parquet"), pd.read_parquet(d / "eia_wngsr_history.parquet")
    )
    table = assemble_features(
        target,
        _daily_weather(d),
        levels,
        None,  # Natural Gas Monthly production / LNG: superseded by STEO vintages (fresher, point-in-time)
        None,
        sample_start=settings.model_sample_start,
        pipeline_flows=pd.read_parquet(flows_path) if (flows_path := d / "pipeline_storage_daily.parquet").exists() else None,
        power_daily=pd.read_parquet(power_path) if (power_path := d / "eia_power_gas_daily.parquet").exists() else None,
        steo_vintages=pd.read_parquet(steo_path) if (steo_path := d / "eia_steo_vintages.parquet").exists() else None,
        northern_daily=pd.read_parquet(nng_path) if (nng_path := d / "nng_storage_daily.parquet").exists() else None,
    )
    table.to_parquet(d / "features_weekly.parquet", index=False)
    log.info("wrote features_weekly.parquet (%d rows, %d features, %s to %s)", len(table),
             len(feature_columns(table)), table["week_ending"].min().date(), table["week_ending"].max().date())
    return table


def run(settings: Settings) -> pd.DataFrame:
    """Stage entry point: build and save the feature table."""
    return build_feature_table(settings)

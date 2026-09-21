"""Stage 2: features. Align everything to the weekly report, point-in-time.

Unit of analysis: one row per EIA storage report, keyed by ``week_ending``
(the Friday that closes the Sat-Fri storage week) and ``release_at`` (when
the number became public, normally the following Thursday 10:30 ET).

Key timing insight: the report covers a week that is already over. By
release day the week's weather is fully observed, so this is really a
*nowcast* of a known-but-unpublished number, not a forecast of the future.
Using the observed weather of the report week is legitimate; using anything
published after ``release_at`` is not.

Implemented now (the exploration notebook uses them):
    storage_week_ending, weekly_degree_days, storage_change_latest_vintage
Stubbed (next build phase):
    build_target, build_feature_table, add_surprise, run

LOOKAHEAD RISKS in this stage (what the stubs must avoid, and tests check):
  1. The current level. "Storage vs 5-year average" must use LAST week's
     reported level. This week's level is the answer.
  2. Revised storage. Build the target and the lagged-storage features from
     first-reported values (eia_wngsr_revisions), not today's revised series.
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

import pandas as pd

from natgas.config import Settings

DAYS_PER_STORAGE_WEEK = 7


# ---------------------------------------------------------------------------
# implemented
# ---------------------------------------------------------------------------
def storage_week_ending(dates: pd.Series) -> pd.Series:
    """Map each calendar date to its EIA storage week, labelled by that week's Friday.

    EIA storage weeks run Saturday through Friday: Sat -> the following Friday,
    Fri -> itself.
    """
    d = pd.to_datetime(dates)
    return d + pd.to_timedelta((4 - d.dt.weekday) % 7, unit="D")


def weekly_degree_days(daily_dd: pd.DataFrame) -> pd.DataFrame:
    """Sum daily population-weighted HDD/CDD into storage weeks (Sat-Fri), per region.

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


def storage_change_latest_vintage(storage_weekly: pd.DataFrame) -> pd.DataFrame:
    """Week-over-week change in working gas per region, from TODAY'S (revised) levels.

    Good for exploration, NOT for the model target or the surprise: about
    15% of weeks since 2020 were revised after release, so these changes
    are not always the number the market saw. Use ``build_target`` for that.
    A change is NaN where the prior week is missing (gap != 7 days).
    """
    df = storage_weekly.sort_values(["region", "week_ending"]).copy()
    g = df.groupby("region")
    df["change_bcf"] = g["working_gas_bcf"].diff()
    gap = g["week_ending"].diff()
    df.loc[gap != pd.Timedelta(days=7), "change_bcf"] = float("nan")
    return df


# ---------------------------------------------------------------------------
# stubs (next phase)
# ---------------------------------------------------------------------------
def build_target(revisions: pd.DataFrame, history: pd.DataFrame, region: str = "Lower 48") -> pd.DataFrame:
    """The modeling target: the weekly storage change *as first reported*.

    Plan:
      level_first(t)  = original_bcf from eia_wngsr_revisions where listed,
                        else the latest value (weeks never revised)
      target(t)       = level_first(t) - level_first(t-1)
    ``level_first(t-1)`` approximates "the prior level as known at release t".
    When EIA announces a revision *in* release t, it also publishes an
    "implied flow" that excludes the revision; that implied flow is what
    consensus is compared against. Those weeks should be flagged
    (``explanation`` is non-null) and checked by hand.

    Returns week_ending, release_at, target_bcf, level_first_bcf, is_revision_week.
    """
    raise NotImplementedError("features.build_target: next phase (see docstring for the plan)")


def build_feature_table(settings: Settings) -> pd.DataFrame:
    """One row per report week: the target plus every feature, all as-of ``release_at``.

    Planned features:
      weather (report week, Sat-Fri):   hdd/cdd for Lower 48 and each EIA region;
                                        deviation vs the same week last year
      supply (monthly, pub-lagged):     latest published dry production and LNG
                                        exports (Bcf/d) and their year-over-year change
      storage state (prior reports):    last week's first-reported change; last
                                        week's level vs its 5-year average
      calendar:                         week-of-year (sin/cos), holiday-week flag

    Must end with:
        pit.assert_no_lookahead(table, [every *_available_at column], "release_at")
    and write data/processed/features_weekly.parquet.
    """
    raise NotImplementedError("features.build_feature_table: next phase")


def add_surprise(targets: pd.DataFrame, consensus: pd.DataFrame, naive: pd.DataFrame) -> pd.DataFrame:
    """surprise = actual - expected, where expected = consensus if available, else the seasonal naive forecast.

    Keeps an ``expectation_source`` column ("consensus" or "naive") so the
    price backtest can be run on consensus-only weeks too. Consensus must be
    the pre-release survey (collected_at < release_at); the loader in
    ``ingest.manual`` enforces that.
    """
    raise NotImplementedError("features.add_surprise: next phase")


def run(settings: Settings) -> pd.DataFrame:
    """Stage entry point: build and save the feature table."""
    return build_feature_table(settings)

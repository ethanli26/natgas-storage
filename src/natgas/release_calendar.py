"""The EIA release calendar: the anchor for every point-in-time decision.

The Weekly Natural Gas Storage Report (WNGSR) for the storage week ending on
Friday F (gas days Fri F-7 through Thu F-1) is normally published the following
Thursday, F + 6 days, at 10:30 a.m. Eastern. That release timestamp answers
two questions for each report:

  1. Features: what could we have known? Only data with
     ``available_at < release_at``.
  2. Price backtest: when did the market learn the number? The reaction
     window has to straddle ``release_at``.

Holidays move the release (e.g. Thanksgiving -> Wednesday 12:00, a Tuesday
holiday -> Friday 10:30). Guessing those shifts from a rule would be wrong
some weeks, so the exceptions are transcribed from EIA's own published
schedule in ``config/release_calendar.csv``.

LOOKAHEAD RISK: a wrong release date matters little for weather features
(the week's weather is final days before either date), but it can shift the
price-reaction window by a full trading day, measuring the wrong day's move.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ET = "America/New_York"
STANDARD_RELEASE_OFFSET = pd.Timedelta(days=6, hours=10, minutes=30)  # Fri 00:00 -> Thu 10:30


def week_ending_for_release(release_date) -> pd.Timestamp:
    """Return the storage week (its Friday) that a given release date reports on.

    Rule: the most recent Friday on or before ``release_date - 5 days``. This
    holds for every exception EIA has published, including Monday
    2025-12-29, which reported the week ending Friday 2025-12-19.
    """
    d = pd.Timestamp(release_date).normalize() - pd.Timedelta(days=5)
    return d - pd.Timedelta(days=(d.weekday() - 4) % 7)  # weekday 4 = Friday


def load_overrides(path: str | Path) -> pd.DataFrame:
    """Read the holiday-exception CSV into one row per affected storage week.

    Returns columns: week_ending, release_at (tz-aware ET), holiday, source.
    """
    raw = pd.read_csv(path, comment="#", dtype=str)
    out = pd.DataFrame(
        {
            "week_ending": raw["release_date"].map(week_ending_for_release),
            "release_at": pd.to_datetime(raw["release_date"] + " " + raw["release_time"]).dt.tz_localize(ET),
            "holiday": raw["holiday"],
            "source": raw["source"],
        }
    )
    dupes = out["week_ending"].duplicated(keep=False)
    if dupes.any():
        raise ValueError(f"Two releases map to the same storage week:\n{out[dupes]}")
    return out


def build_release_calendar(week_endings, overrides: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build the release timestamp for each storage week.

    Parameters
    ----------
    week_endings : iterable of dates
        Storage-week end dates (must all be Fridays, as EIA reports them).
    overrides : DataFrame from ``load_overrides``, optional
        Holiday exceptions. Without it every week gets the Thursday default.

    Returns
    -------
    DataFrame with week_ending, release_at (tz-aware ET), is_holiday_shift, holiday.
    """
    weeks = pd.to_datetime(pd.Series(sorted(set(pd.to_datetime(list(week_endings)))), name="week_ending"))
    not_friday = weeks[weeks.dt.weekday != 4]
    if len(not_friday):
        raise ValueError(f"Storage weeks must end on Fridays; got {list(not_friday.dt.date[:5])}")

    cal = pd.DataFrame({"week_ending": weeks})
    cal["release_at"] = (cal["week_ending"] + STANDARD_RELEASE_OFFSET).dt.tz_localize(ET)
    cal["is_holiday_shift"] = False
    cal["holiday"] = pd.NA

    if overrides is not None and len(overrides):
        o = overrides.set_index("week_ending")
        hit = cal["week_ending"].isin(o.index)
        cal.loc[hit, "release_at"] = cal.loc[hit, "week_ending"].map(o["release_at"]).to_numpy()
        cal.loc[hit, "holiday"] = cal.loc[hit, "week_ending"].map(o["holiday"]).to_numpy()
        cal.loc[hit, "is_holiday_shift"] = True
    return cal

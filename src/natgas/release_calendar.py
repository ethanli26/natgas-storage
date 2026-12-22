"""EIA release calendar: normally Thursday 10:30 ET, six days after the storage week's Friday.
Holiday shifts come from config/release_calendar.csv, not a rule."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ET = "America/New_York"
STANDARD_RELEASE_OFFSET = pd.Timedelta(days=6, hours=10, minutes=30)  # Fri 00:00 -> Thu 10:30


def week_ending_for_release(release_date) -> pd.Timestamp:
    """Storage week (its Friday) a release reports on: the latest Friday on or before release date - 5 days."""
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
    """Release timestamp (tz-aware ET) for each storage-week Friday, with holiday overrides applied."""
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

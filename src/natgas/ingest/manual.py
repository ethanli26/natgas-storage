"""Hand-maintained inputs that have no free API: analyst consensus and futures settles.

Both live in ``data/raw/manual/`` (this folder is committed; the rest of
data/raw/ is not), with templates alongside.

eia_consensus.xlsx  (Bloomberg ECO calendar export, one row per release; the file in use)
    LICENSED DATA: gitignored, never committed. Each user places it locally.
    Date      release date (the timestamp we key on)
    Time      release time ET (10:30 normally; 12:00 / 14:00 on holiday or delayed weeks)
    Period    DO NOT USE: the year is misparsed (2026 on almost every row, 2029 on one)
    Srv Med   survey median (Bcf, injection > 0); "--" when there was no survey
    Actual    reported change;                        "--" for future releases
    (Srv Avg, Srv High, Srv Low, Srv Num, Prior, Revised are dropped)

consensus.csv  (template for hand-kept consensus; not read yet)
    week_ending   YYYY-MM-DD   Friday that closes the storage week
    consensus_bcf float        survey median / average expected change (injection > 0)
    source        str          e.g. "Reuters poll", "WSJ survey", "Bloomberg"
    collected_at  YYYY-MM-DD HH:MM (ET)  when you recorded / the survey was published

futures_settles.csv  (optional: fills the post-2024-04 gap left by EIA)
    date          YYYY-MM-DD
    contract      str          e.g. "NGX26"
    settle        float        $/MMBtu
    is_front      bool         front month on that date

LOOKAHEAD RISK: consensus copied from a *post-release* article can already
be adjusted toward the actual number. ``collected_at`` must be before
``release_at``, and the loader should raise if not.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from natgas.config import Settings
from natgas.release_calendar import ET, week_ending_for_release

CONSENSUS_XLSX = "eia_consensus.xlsx"
SURVEY_COLUMNS = {"Srv Avg": "survey_avg", "Srv High": "survey_high", "Srv Low": "survey_low", "Srv Num": "survey_n"}
CONSENSUS_COLUMNS = ["date", "week_ending", "release_at", "consensus", "actual", "surprise", *SURVEY_COLUMNS.values()]
log = logging.getLogger(__name__)


def manual_dir(settings: Settings) -> Path:
    return settings.raw_dir / "manual"


def _tidy_all(raw: pd.DataFrame) -> pd.DataFrame:
    """Bloomberg export -> one row per report: date, week_ending, release_at, consensus, actual, surprise,
    plus the survey's spread (survey_avg, survey_high, survey_low, survey_n).

    Keeps only rows with both a survey median and an actual (drops the
    pre-2003 no-survey rows, future releases, and two 2006-07 rows with a
    survey but no actual). ``surprise = actual - consensus``.

    ``week_ending`` comes from the release date, not ``Period``. When EIA
    published two weeks on one day (2023-11-16, after a delayed release), the
    earlier row is the earlier week.

    POINT-IN-TIME: ``consensus`` and the ``survey_*`` columns are known before
    ``release_at``; ``actual`` and ``surprise`` become known AT ``release_at``.
    They are the target and the scoring column, never features. The survey
    columns are benchmark data too: the main model stays blind to them.
    """
    num = lambda c: pd.to_numeric(raw[c].replace("--", pd.NA), errors="coerce")  # noqa: E731
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(raw["Date"]).dt.normalize(),
            "time": raw["Time"].astype(str),
            "consensus": num("Srv Med"),
            "actual": num("Actual"),
            **{name: (num(col) if col in raw else float("nan")) for col, name in SURVEY_COLUMNS.items()},
        }
    ).dropna(subset=["date"])

    df["week_ending"] = df["date"].map(week_ending_for_release)
    shared = df["week_ending"].duplicated(keep="last")  # two reports on one day: first row is the week before
    df.loc[shared, "week_ending"] -= pd.Timedelta(days=7)
    if df["week_ending"].duplicated().any():
        raise ValueError(f"consensus: duplicate storage weeks\n{df[df['week_ending'].duplicated(keep=False)]}")

    df["release_at"] = (df["date"] + pd.to_timedelta(df["time"])).dt.tz_localize(ET)
    df["surprise"] = df["actual"] - df["consensus"]
    return df.sort_values("date").reset_index(drop=True)


def tidy_consensus(raw: pd.DataFrame) -> pd.DataFrame:
    """Reported weeks only: rows with both a survey median and an actual (see ``_tidy_all``)."""
    return _tidy_all(raw).dropna(subset=["consensus", "actual"])[CONSENSUS_COLUMNS].reset_index(drop=True)


def release_schedule(raw: pd.DataFrame) -> pd.DataFrame:
    """Every release in the export, past and future: week_ending, release_at, consensus (NaN until the
    survey is out), has_actual. Bloomberg lists upcoming releases with their (holiday-adjusted) times,
    which is what the weekly brief needs to forecast the next report."""
    df = _tidy_all(raw)
    return df.assign(has_actual=df["actual"].notna())[["week_ending", "release_at", "consensus", "has_actual"]]


def load_consensus(settings: Settings) -> pd.DataFrame:
    """Read ``eia_consensus.xlsx`` from data/raw/manual/ and tidy it. Empty frame if the file is absent."""
    path = manual_dir(settings) / CONSENSUS_XLSX
    if not path.exists():
        log.warning("%s not found. The target and the consensus benchmark come from it: export it from "
                    "Bloomberg and place it in data/raw/manual/ (see README, 'Consensus data')", path)
        return pd.DataFrame(columns=CONSENSUS_COLUMNS)
    return tidy_consensus(pd.read_excel(path))


def ingest_consensus(settings: Settings) -> pd.DataFrame:
    """Write data/processed/consensus_weekly.parquet and release_schedule.parquet."""
    df = load_consensus(settings)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(settings.processed_dir / "consensus_weekly.parquet", index=False)
    path = manual_dir(settings) / CONSENSUS_XLSX
    if path.exists():
        release_schedule(pd.read_excel(path)).to_parquet(settings.processed_dir / "release_schedule.parquet", index=False)
    return df


def load_futures_settles(settings: Settings) -> pd.DataFrame:
    """Read futures_settles.csv for price-reaction weeks after EIA's 2024-04-05 cutoff."""
    raise NotImplementedError("ingest.manual.load_futures_settles: next phase (schema in module docstring)")

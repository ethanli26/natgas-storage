"""Load the Bloomberg ECO export (data/raw/manual/eia_consensus.xlsx): survey median and as-printed actual.
Licensed: gitignored, never committed. Key on Date + Time; the Period column's year is misparsed."""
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
    """Bloomberg export -> one row per report with consensus, actual, surprise and survey spread.
    Week comes from the release date (2023-11-16 had two weeks). Actual and surprise are known only at release."""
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
                    "Bloomberg and place it in data/raw/manual/ (see docs/TECHNICAL.md, 'Inputs you supply')", path)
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


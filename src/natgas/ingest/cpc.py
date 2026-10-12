"""NOAA CPC population-weighted daily degree days: a live fallback when GHCN-Daily runs late.

The model's weather comes from 50 GHCN-Daily stations (``ingest/noaa.py``). Live, GHCN can lag
4+ days (2026-10-12: newest day 10-07), which leaves the report week incomplete and the model
refuses to forecast. CPC publishes CONUS and census-division degree days sooner (that same
morning its file ran to 10-09). This module downloads CPC; ``features.fill_weather_gaps`` uses
it ONLY for days after GHCN's last day, so the backtest (GHCN complete) is unchanged.

Source: ``https://ftp.cpc.ncep.noaa.gov/htdocs/degree_days/weighted/daily_data/<year>/
Population.{Heating,Cooling}.txt``: pipe-separated, a header row of yyyymmdd dates, one row per
region (census divisions 1-9, then CONUS). Values are whole degree days.

Not known: whether CPC revises recent days. Each run keeps a dated copy of the current year's
files under ``raw/cpc/vintages/`` so revisions can be measured later.
"""
from __future__ import annotations

import logging
import shutil
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

from natgas.config import Settings
from natgas.release_calendar import ET

URL = "https://ftp.cpc.ncep.noaa.gov/htdocs/degree_days/weighted/daily_data/{year}/Population.{kind}.txt"
KINDS = {"Heating": "hdd", "Cooling": "cdd"}
FIRST_YEAR = 2003
AVAILABILITY_LAG_DAYS = 3        # observed 2026-10-12 ~04:00 ET: file ran to 10-09, not 10-10
log = logging.getLogger(__name__)


def fetch(settings: Settings, refresh: bool = False, end: date | None = None) -> list[Path]:
    """Download every year's two files (past years cached; the current year always re-fetched)."""
    end = end or date.today()
    root = settings.raw_dir / "cpc"
    paths = []
    for year in range(FIRST_YEAR, end.year + 1):
        for kind in KINDS:
            path = root / str(year) / f"Population.{kind}.txt"
            if refresh or year == end.year or not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with urllib.request.urlopen(URL.format(year=year, kind=kind), timeout=60) as r:
                    path.write_bytes(r.read())
            paths.append(path)
    vintage = root / "vintages" / end.isoformat()
    vintage.mkdir(parents=True, exist_ok=True)
    for kind in KINDS:
        shutil.copy(root / str(end.year) / f"Population.{kind}.txt", vintage)
    return paths


def parse(paths: list[Path]) -> pd.DataFrame:
    """Long table: date, division ('1'..'9' or 'CONUS'), hdd, cdd."""
    rows = []
    for path in paths:
        kind = KINDS[path.name.split(".")[1]]
        lines = [line.strip() for line in path.read_text().splitlines() if "|" in line]
        dates = pd.to_datetime(lines[0].split("|")[1:], format="%Y%m%d")
        for line in lines[1:]:
            cells = line.split("|")
            vals = pd.to_numeric(pd.Series(cells[1:len(dates) + 1]), errors="coerce").to_numpy()
            rows.append(pd.DataFrame({"date": dates[:len(vals)], "division": cells[0], "kind": kind, "value": vals}))
    long = pd.concat(rows).dropna(subset=["value"])
    return long.pivot_table(index=["date", "division"], columns="kind", values="value").reset_index()


def ingest_cpc(settings: Settings, refresh: bool = False) -> pd.DataFrame:
    daily = parse(fetch(settings, refresh))
    daily["available_at"] = (daily["date"] + pd.Timedelta(days=AVAILABILITY_LAG_DAYS)).dt.tz_localize(ET)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(settings.processed_dir / "cpc_degree_days_daily.parquet", index=False)
    log.info("wrote cpc_degree_days_daily.parquet (%d rows, %s to %s)", len(daily),
             daily["date"].min().date(), daily["date"].max().date())
    return daily

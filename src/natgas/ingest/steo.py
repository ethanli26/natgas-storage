"""EIA Short-Term Energy Outlook (STEO): monthly vintages of EIA's own supply/demand estimates.

Why: the monthly EIA series (Natural Gas Monthly) arrive ~2-3 months late. Each
STEO release instead carries EIA's estimate of the *previous* month (labelled
"historical") and a forecast of the current one. Every release is archived as
its own workbook, so we can rebuild exactly what EIA said at the time:
point-in-time by construction.

Source: https://www.eia.gov/outlooks/steo/archives/<mon><yy>_base.xls[x]
(.xls through 2013, .xlsx after), sheet ``5atab`` "U.S. Natural Gas Supply,
Consumption, and Inventories", Bcf/d. Row labels are EIA series IDs.

POINT-IN-TIME: a workbook doesn't state its public release date. Newer ones state
the "modeling and analysis completion" date; release follows within a week, so
``available_at = completion + 7 days``. Older ones only state the forecast month,
so ``available_at = the 20th of that month`` (STEO is normally out by the ~12th).
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
import requests

from natgas.config import Settings
from natgas.ingest import raw_store
from natgas.release_calendar import ET

log = logging.getLogger(__name__)

ARCHIVE_URL = "https://www.eia.gov/outlooks/steo/archives/{name}"
TIMEOUT_S = 120
POLITE_DELAY_S = 1.0
FIRST_RELEASE = "2010-01-01"
SHEET = "5atab"

# EIA series id -> our column (all Bcf/d)
SERIES = {
    "NGPRPUS": "dry_production",
    "NGNIPUS": "net_imports",            # negative = net exporter (LNG + Mexico)
    "NGEXPUS_LNG": "lng_exports",        # split out in later vintages only
    "NGEPCON": "power",
    "NGINX": "industrial",
    "NGRCPUS": "residential",
    "NGCCPUS": "commercial",
    "NGNWPUS": "net_withdrawals",        # EIA's own monthly storage balance (positive = withdrawal)
}
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


# ---------------------------------------------------------------------------
# 1. fetch
# ---------------------------------------------------------------------------
def release_months(start: str, end: pd.Timestamp) -> list[pd.Timestamp]:
    return list(pd.date_range(pd.Timestamp(start), end, freq="MS"))


def fetch_release(settings: Settings, month: pd.Timestamp, refresh: bool = False) -> Path | None:
    """Download one archived STEO workbook (or reuse it: archived releases never change). None if absent."""
    tag = month.strftime("%Y-%m")
    cached = raw_store.latest_group(settings.raw_dir, "eia", "steo", tag)
    if cached and not refresh:
        return cached[0]
    stem = f"{MONTHS[month.month - 1]}{month:%y}_base"
    for ext in (("xls", "xlsx") if month.year <= 2013 else ("xlsx", "xls")):
        url = ARCHIVE_URL.format(name=f"{stem}.{ext}")
        resp = requests.get(url, timeout=TIMEOUT_S, headers={"User-Agent": "natgas-storage research (python-requests)"})
        time.sleep(POLITE_DELAY_S)
        if resp.status_code == 200 and len(resp.content) > 100_000:
            path = raw_store.save_raw(settings.raw_dir, "eia", "steo", resp.content, ext=ext, url=url, tag=tag)
            log.info("steo/%s: downloaded %s (%d bytes)", tag, path.name, len(resp.content))
            return path
    log.warning("steo/%s: no archived workbook found", tag)
    return None


# ---------------------------------------------------------------------------
# 2. parse
# ---------------------------------------------------------------------------
def _completion_date(xl: pd.ExcelFile) -> pd.Timestamp | None:
    if "Dates" not in xl.sheet_names:
        return None
    d = pd.read_excel(xl, "Dates", header=None)
    hit = d[d[0].astype(str).str.contains("completion", case=False, na=False)]
    if hit.empty:
        return None
    val = pd.to_datetime(hit.iloc[0, 3], errors="coerce")
    return None if pd.isna(val) else val


def parse_release(path: Path, release_month: pd.Timestamp) -> pd.DataFrame:
    """One workbook -> long rows: release_month, month, series, value_bcfd, historical, available_at."""
    xl = pd.ExcelFile(path)
    t = pd.read_excel(xl, SHEET, header=None)
    years = pd.to_numeric(t.iloc[2], errors="coerce").ffill()  # the year sits above each January only
    months = t.iloc[3].astype(str).str.strip().str[:3].str.lower()
    cols = [c for c in t.columns[2:] if pd.notna(years[c]) and months[c] in MONTHS]
    month_of = {c: pd.Timestamp(int(years[c]), MONTHS.index(months[c]) + 1, 1) for c in cols}

    rows = t[t[0].astype(str).isin(SERIES)]
    long = rows.melt(id_vars=[0], value_vars=cols, var_name="col", value_name="value_bcfd")
    long = long.rename(columns={0: "series_id"})
    long["series"] = long["series_id"].map(SERIES)
    long["month"] = long["col"].map(month_of)
    long["value_bcfd"] = pd.to_numeric(long["value_bcfd"], errors="coerce")
    long = long.dropna(subset=["value_bcfd"])

    done = _completion_date(xl)
    avail = done + pd.Timedelta(days=7) if done is not None else release_month + pd.Timedelta(days=19)
    long["release_month"] = release_month
    long["available_at"] = pd.Timestamp(avail).tz_localize(ET)
    long["historical"] = long["month"] < release_month  # earlier months: EIA's estimate of what happened
    return long[["release_month", "month", "series", "value_bcfd", "historical", "available_at"]]


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------
def ingest_steo(settings: Settings, refresh: bool = False, end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Every monthly release from 2010 -> data/processed/eia_steo_vintages.parquet (long format)."""
    end = end or pd.Timestamp.today().normalize()
    parts = []
    for m in release_months(FIRST_RELEASE, end):
        path = fetch_release(settings, m, refresh)
        if path is not None:
            try:
                parts.append(parse_release(path, m))
            except Exception as e:  # noqa: BLE001  (one odd workbook shouldn't stop the rest)
                log.warning("steo/%s: could not parse %s: %s", m.strftime("%Y-%m"), path.name, e)
    df = pd.concat(parts, ignore_index=True)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(settings.processed_dir / "eia_steo_vintages.parquet", index=False)
    log.info("wrote eia_steo_vintages.parquet (%d rows, %d releases)", len(df), df["release_month"].nunique())
    return df

"""Northern Natural Gas storage schedules -> daily net scheduled storage injection (Midwest / Kansas fields).

Northern posts its Operationally Available Capacity report per gas day and nomination cycle. We keep the
Final A.M. cycle (code 16), posted about 08:45 CT the morning after the gas day: the latest cycle, still days
before the Thursday release. Public CSV, one request per gas day:

    https://www.northernnaturalgas.com/wp-json/api/capacity/oac/report?gasDay=YYYY-MM-DD&cycle=16&download=true&post=true

What we read: location 467 "SYSTEM AREA STORAGE", flow indicator SI (injections) and SW (withdrawals).
467 is the system total: its sub-groups (465 market-area FDD, 466 field area, 594 demarc) sum into it, so
they are never added again. These are SCHEDULED quantities (nominations), not metered inventory.

History: Final A.M. files exist from 2016-04-01 (earlier requests return an empty report). Measured
2026-10-13: weekly net tracks EIA's Midwest change (corr 0.90).

LOOKAHEAD RISKS:
  * Each row keeps the report's own ``Post Date/Time`` as ``available_at``; the weekly feature only uses a
    week whose 7 gas days were all posted before the release (features.weekly_northern_storage).
  * A request can come back for the wrong day or cycle; every file is checked against the requested gas day
    and cycle, and a duplicated 467 row is an error, not something to sum.
  * The archive may have overwritten old postings; the posting timestamps (always the next morning) suggest
    not, but this is unverified.
"""
from __future__ import annotations

import io
import logging
from pathlib import Path

import pandas as pd
import requests

from natgas.config import Settings
from natgas.ingest import raw_store
from natgas.release_calendar import ET

log = logging.getLogger(__name__)

URL = "https://www.northernnaturalgas.com/wp-json/api/capacity/oac/report"
DATASET = "nng_oac_finalam"
FINAL_AM = 16
SYSTEM_STORAGE_LOC = "467"
MMBTU_PER_BCF = 1.037e6
CT = "America/Chicago"
TIMEOUT_S = 90


class NorthernError(RuntimeError):
    """A Northern file that does not match the request (wrong day/cycle, duplicate storage rows)."""


def _has_storage_rows(path: Path) -> bool:
    return f",{SYSTEM_STORAGE_LOC},".encode() in Path(path).read_bytes()


def fetch_day(settings: Settings, day: pd.Timestamp, refresh: bool = False) -> Path:
    """One gas day's Final A.M. report, or the saved copy.

    A saved file with storage rows is final (the cycle is posted once). A saved file without them (posted
    too early, or an outage) is re-pulled while the day is within ``recent_window_days``.
    """
    tag = day.strftime("%Y-%m-%d")
    cached = raw_store.latest_group(settings.raw_dir, "pipelines", DATASET, tag)
    recent = (pd.Timestamp.today().normalize() - day).days <= settings.recent_window_days
    if cached and not refresh and (_has_storage_rows(cached[0]) or not recent):
        return cached[0]
    params = {"gasDay": tag, "cycle": FINAL_AM, "download": "true", "post": "true"}
    resp = requests.get(URL, params=params, headers={"User-Agent": "natgas-storage research"}, timeout=TIMEOUT_S)
    resp.raise_for_status()
    if resp.content[:5].lower() in (b"<!doc", b"<html"):
        raise NorthernError(f"northern/{tag}: got an HTML page instead of CSV")
    return raw_store.save_raw(settings.raw_dir, "pipelines", DATASET, resp.content, ext="csv", url=URL,
                              params=params, tag=tag)


def parse_day(path: Path, day: pd.Timestamp) -> dict | None:
    """Saved report -> {gas_day, inj_mmbtu, wdl_mmbtu, net_mmbtu, posted_at}; None if it has no storage rows."""
    raw = Path(path).read_bytes()
    if f",{SYSTEM_STORAGE_LOC},".encode() not in raw:
        return None
    t = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig", dtype={"Loc": str})
    s = t[(t["Loc"].astype(str).str.strip() == SYSTEM_STORAGE_LOC) & t["Flow Ind"].isin(["SI", "SW"])]
    if s.empty:
        return None
    gas_days = pd.to_datetime(s["Effective Gas Day/Time"]).dt.normalize().unique()
    if len(gas_days) != 1 or gas_days[0] != day:
        raise NorthernError(f"{Path(path).name}: rows are for {list(gas_days)}, requested {day.date()}")
    if not s["Cycle Desc"].eq("Final A.M.").all():
        raise NorthernError(f"{Path(path).name}: cycle {s['Cycle Desc'].unique().tolist()}, expected Final A.M.")
    if s["Flow Ind"].duplicated().any():
        raise NorthernError(f"{Path(path).name}: duplicate {SYSTEM_STORAGE_LOC} rows {s['Flow Ind'].tolist()}")
    q = pd.to_numeric(s["Total Scheduled Quantity"], errors="coerce").fillna(0.0)
    inj, wdl = float(q[s["Flow Ind"].eq("SI")].sum()), float(q[s["Flow Ind"].eq("SW")].sum())
    posted = pd.to_datetime(s["Post Date/Time"]).max().tz_localize(CT).tz_convert(ET)
    return {"gas_day": day, "inj_mmbtu": inj, "wdl_mmbtu": wdl, "net_mmbtu": inj - wdl, "posted_at": posted}


def tidy(records: list[dict]) -> pd.DataFrame:
    """Daily table: gas_day, inj/wdl/net (MMBtu), net_bcf, posted_at, available_at (= posted_at)."""
    df = pd.DataFrame(records, columns=["gas_day", "inj_mmbtu", "wdl_mmbtu", "net_mmbtu", "posted_at"])
    df["net_bcf"] = df["net_mmbtu"] / MMBTU_PER_BCF
    df["available_at"] = df["posted_at"]
    return df.sort_values("gas_day").reset_index(drop=True)


def ingest_northern(settings: Settings, refresh: bool = False, end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Fetch every gas day from ``northern_start_date`` to yesterday; write data/processed/nng_storage_daily.parquet."""
    end = (end or pd.Timestamp.today()).normalize() - pd.Timedelta(days=1)
    days = pd.date_range(settings.northern_start_date, end)
    records, empty = [], []
    for day in days:
        rec = parse_day(fetch_day(settings, day, refresh), day)
        (records.append(rec) if rec else empty.append(day))
    df = tidy(records)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(settings.processed_dir / "nng_storage_daily.parquet", index=False)
    log.info("wrote nng_storage_daily.parquet (%d days, %s to %s); %d day(s) without storage rows%s",
             len(df), df["gas_day"].min().date(), df["gas_day"].max().date(), len(empty),
             f" (latest {empty[-1].date()})" if empty else "")
    return df

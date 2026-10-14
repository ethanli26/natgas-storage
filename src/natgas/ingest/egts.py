"""Eastern Gas Transmission and Storage (BHE GT&S, East region) storage schedules: collection and parsing.

EGTS posts an Operationally Available Capacity CSV for every nomination cycle. Its public site lists postings by
date through an API the page itself uses:

    POST https://infopost.bhegts.com/api/egts/postings/searchHistoricalData
         {"category": "Capacity", "subcategory": "Operationally Available", "beginDate": "YYYY-MM-DD", "endDate": ...}
    each posting -> https://infopost.bhegts.com/docs/egts/postings/<id>/0/egts-<id>.csv

Archive behavior (measured 2026-10-13): a rolling ~39-month window (older postings are deleted); periods older than
~3 months keep one posting per gas day, always "Intraday 3" (the gas day's last cycle, posted ~21:40 ET that
evening). We collect Intraday 3 only.

What we read: Loc 10001 "EGTS NET STORAGE ACTIVITY" (Loc Purp "Storage Area"). Its Total Scheduled Quantity is
SIGNED: positive with Flow Ind SI (injection), negative with SW (withdrawal). Scheduled, not metered.

Status: collection + challenger only. Not an input to the official model.
"""
from __future__ import annotations

import io
import logging
import re
import time
from pathlib import Path

import pandas as pd
import requests

from natgas.config import Settings
from natgas.ingest import raw_store

log = logging.getLogger(__name__)

BASE = "https://infopost.bhegts.com"
LISTING_URL = f"{BASE}/api/egts/postings/searchHistoricalData"
DATASET, LISTING_DATASET = "egts_oac_intraday3", "egts_oac_listing"
STORAGE_LOC = "10001"
CYCLE = "Intraday 3"
HEADERS = {"User-Agent": "natgas-storage research", "Origin": BASE,
           "Referer": f"{BASE}/egts/postings/capacity-operationally-available"}
_SUBJECT = re.compile(r"(\d{2}/\d{2}/\d{4}) Intraday 3$")


class EGTSError(RuntimeError):
    """A response that is not what was asked for (wrong day or cycle, HTML/login page, missing/duplicate storage row)."""


def _retry(fn, tries: int = 5, base_sleep: float = 2.0):
    """Bounded retries with exponential backoff (the listing API returns intermittent 500s)."""
    for k in range(tries):
        try:
            return fn()
        except (requests.RequestException, ValueError, EGTSError) as e:
            if k == tries - 1:
                raise
            log.info("egts: retry %d after %s", k + 1, e)
            time.sleep(base_sleep * 2 ** k)


def list_postings(settings: Settings, begin: pd.Timestamp, end: pd.Timestamp) -> list[dict]:
    """Postings listed for [begin, end]; the raw listing JSON is saved to the raw store."""
    body = {"category": "Capacity", "subcategory": "Operationally Available",
            "beginDate": begin.strftime("%Y-%m-%d"), "endDate": end.strftime("%Y-%m-%d")}

    def call():
        r = requests.post(LISTING_URL, json=body, headers=HEADERS, timeout=60)
        if r.status_code in (429, 500, 502, 503, 504):
            raise requests.RequestException(f"HTTP {r.status_code}")
        r.raise_for_status()
        return r.content, r.json()["postings"]

    content, posts = _retry(call)
    raw_store.save_raw(settings.raw_dir, "pipelines", LISTING_DATASET, content, ext="json", url=LISTING_URL,
                       params=body, tag=f"{body['beginDate']}_{body['endDate']}")
    return posts


def intraday3(posts: list[dict]) -> dict[str, dict]:
    """gas day (YYYY-MM-DD) -> its Intraday 3 posting, from a listing."""
    out = {}
    for p in posts:
        m = _SUBJECT.search(p.get("subject", "").strip())
        if m:
            out[pd.Timestamp(m.group(1)).strftime("%Y-%m-%d")] = p
    return out


def parse_csv(content: bytes, day: pd.Timestamp) -> dict:
    """Validate a posting and return {gas_day, net_mmbtu, flow, posted_at}. Raises EGTSError if it isn't the
    Intraday 3 posting for ``day`` with exactly one storage row."""
    head = content[:200].lstrip()
    if head[:1] == b"<" or b"<html" in head.lower():
        raise EGTSError(f"{day.date()}: got an HTML page (login or error), not a CSV")
    if not head.startswith(b"Posting Date"):
        raise EGTSError(f"{day.date()}: unexpected file start {head[:40]!r}")
    t = pd.read_csv(io.BytesIO(content), dtype=str, encoding="latin1", index_col=False)
    t = t.rename(columns={"Total Scheduled Qty": "Total Scheduled Quantity"})  # header before ~2026-01-22
    r = t[t["Loc"].str.strip().eq(STORAGE_LOC)]
    if len(r) != 1:
        raise EGTSError(f"{day.date()}: {len(r)} rows for loc {STORAGE_LOC}, expected 1")
    r = r.iloc[0]
    if pd.Timestamp(r["Eff Gas Day"]) != day:
        raise EGTSError(f"{day.date()}: file is for gas day {r['Eff Gas Day']}")
    if r["CycleDesc"].strip() != CYCLE:
        raise EGTSError(f"{day.date()}: cycle {r['CycleDesc']!r}, expected {CYCLE}")
    posted = pd.Timestamp(f"{r['Posting Date']} {r['Posting Time']}").tz_localize("America/New_York")
    return {"gas_day": day, "net_mmbtu": float(r["Total Scheduled Quantity"]), "flow": r["Flow Ind"].strip(),
            "posted_at": posted}


def saved_days(settings: Settings) -> set[str]:
    folder = Path(settings.raw_dir) / "pipelines" / DATASET
    return {p.name.split("__")[1] for p in folder.glob(f"{DATASET}__*")} if folder.exists() else set()


def collect(settings: Settings, begin: pd.Timestamp, end: pd.Timestamp) -> dict:
    """Save every Intraday 3 posting for gas days in [begin, end] not already saved. Returns a summary:
    saved / already / missing (listed day without an Intraday 3 posting) / errors."""
    have = saved_days(settings)
    summary = {"saved": [], "already": 0, "missing": [], "errors": []}
    listed: dict[str, dict] = {}
    list_end = end + pd.Timedelta(days=1)  # a gas day's Intraday 3 is posted late evening, filed under the next date
    for b in pd.date_range(begin, list_end, freq="7D"):
        listed.update(intraday3(list_postings(settings, b, min(b + pd.Timedelta(days=6), list_end))))
    for day in pd.date_range(begin, end):
        tag = day.strftime("%Y-%m-%d")
        if tag in have:
            summary["already"] += 1
            continue
        post = listed.get(tag)
        if post is None:
            summary["missing"].append(tag)
            continue
        url = next(c["blobUrl"] for c in post["contents"] if c["type"] == "csv")
        try:
            content = _retry(lambda: _get(url))
            parse_csv(content, day)
        except (requests.RequestException, EGTSError) as e:
            summary["errors"].append(f"{tag}: {e}")
            continue
        raw_store.save_raw(settings.raw_dir, "pipelines", DATASET, content, ext="csv", url=url,
                           params={"noticeId": post["noticeId"], "postedDate": post["postedDate"],
                                   "subject": post["subject"]}, tag=tag)
        summary["saved"].append(tag)
    return summary


def _get(url: str) -> bytes:
    r = requests.get(url, headers={"User-Agent": HEADERS["User-Agent"]}, timeout=60)
    if r.status_code in (429, 500, 502, 503, 504):
        raise requests.RequestException(f"HTTP {r.status_code}")
    r.raise_for_status()
    return r.content


def daily_table(settings: Settings) -> pd.DataFrame:
    """All saved Intraday 3 postings -> gas_day, net_mmbtu, flow, posted_at (latest saved vintage per day)."""
    rows = []
    for tag in sorted(saved_days(settings)):
        path = raw_store.latest_group(settings.raw_dir, "pipelines", DATASET, tag)[0]
        rows.append(parse_csv(path.read_bytes(), pd.Timestamp(tag)))
    return pd.DataFrame(rows)

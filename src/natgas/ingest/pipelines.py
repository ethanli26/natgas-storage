"""Pipeline ingestion: public scheduled flows at storage meter points -> daily net injections.

Why: interstate pipelines must post how much gas is scheduled at each meter
point every gas day (FERC / NAESB "Operationally Available Capacity"). At
points that connect to a storage field, that is gas going into or coming out
of storage, measured directly. Weather only says why gas *should* move.

Gas day: 9:00 a.m. to 9:00 a.m. Central. EIA's survey measures working gas
"as of 9:00 a.m. Central ... Friday" (https://ir.eia.gov/ngs/methodology.html),
so the storage week ending Friday F is exactly gas days Fri F-7 .. Thu F-1.

Which points count is data, not code: ``config/storage_points.csv`` lists each
(pipeline, loc, loc_qti, flow_ind) and its direction (+1 injection, -1
withdrawal). Points not in that file are ignored.

Sources implemented:
  transco   Williams 1Line public OAC CSV. One request per date *range*,
            history back to at least 2015.

Cycles: we keep POST (cycle 5), the after-the-fact quantities posted the day
after the gas day, because the storage week is already over at release. We
avoid RETRO (cycle 7): it is regenerated at query time, i.e. revised data.

LOOKAHEAD RISK: most POST rows were posted the day after the gas day, but
some days were re-posted weeks or months later, so only the revised version
exists. Every row keeps its own ``posted_at``; it becomes ``available_at``,
and the weekly feature must use only days posted before the release.
"""
from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests

from natgas.config import Settings
from natgas.ingest import raw_store
from natgas.release_calendar import ET

log = logging.getLogger(__name__)

TIMEOUT_S = 180
MMBTU_PER_BCF = 1.037e6  # ~1,037 Btu per cubic foot of pipeline gas
CT = "America/Chicago"

TRANSCO_URL = (
    "https://www.1line.williams.com/portal-service/api/portal-service/v1/public/oac/report/download/csv"
)
TRANSCO_BUID = 80
POST_CYCLE = 5


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
def load_storage_points(settings: Settings) -> pd.DataFrame:
    """Storage meter points and their direction (+1 injection, -1 withdrawal)."""
    pts = pd.read_csv(settings.storage_points_file, comment="#", dtype={"loc": str})
    if not pts["direction"].isin([1, -1]).all():
        raise ValueError("storage_points.csv: direction must be +1 or -1")
    key = ["pipeline", "loc", "loc_qti", "flow_ind"]
    if pts.duplicated(key).any():
        raise ValueError(f"storage_points.csv: duplicate points\n{pts[pts.duplicated(key, keep=False)]}")
    return pts


# ---------------------------------------------------------------------------
# 1. fetch (raw bytes to data/raw/ first)
# ---------------------------------------------------------------------------
def year_ranges(start: str, end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """[(first day, last day, tag)] per calendar year from ``start`` through ``end``."""
    out = []
    for y in range(pd.Timestamp(start).year, end.year + 1):
        s = max(pd.Timestamp(start), pd.Timestamp(y, 1, 1))
        e = min(end, pd.Timestamp(y, 12, 31))
        out.append((s, e, str(y)))
    return out


def fetch_transco_year(settings: Settings, locs: list[str], start: pd.Timestamp, end: pd.Timestamp,
                       tag: str, refresh: bool = False) -> Path:
    """One request for a whole year of POST-cycle rows at the configured points, or the cached copy.

    Same caching rule as NOAA: a year saved more than ``recent_window_days``
    after its last day is final and reused forever; the current year is
    re-pulled once it is older than ``cache_max_age_hours``.
    """
    dataset = "transco_oac_post"
    cached = raw_store.latest_group(settings.raw_dir, "pipelines", dataset, tag)
    settled_after = end.tz_localize("UTC") + pd.Timedelta(days=settings.recent_window_days)
    final = bool(cached) and raw_store.fetched_at(cached[0]) > settled_after
    if cached and not refresh and (final or raw_store.is_fresh(cached[0], settings.cache_max_age_hours)):
        log.info("transco/%s: using cached raw download %s", tag, cached[0].name)
        return cached[0]

    params = {
        "buid": TRANSCO_BUID,
        "startDate": start.strftime("%m/%d/%Y"),  # the endpoint rejects ISO dates
        "endDate": end.strftime("%m/%d/%Y"),
        "cycle": POST_CYCLE,
        "zoneId": 0,
        "sortType": "HDR",
        "locationIds": ",".join(sorted(set(locs))),
    }
    resp = requests.get(TRANSCO_URL, params=params, timeout=TIMEOUT_S)
    resp.raise_for_status()
    if not resp.content.startswith(b'"TSP"'):  # errors come back as 200 with a short text body
        raise RuntimeError(f"transco/{tag}: unexpected response {resp.content[:80]!r}")
    path = raw_store.save_raw(settings.raw_dir, "pipelines", dataset, resp.content,
                              ext="csv", url=TRANSCO_URL, params=params, tag=tag)
    log.info("transco/%s: downloaded %d bytes", tag, len(resp.content))
    return path


# ---------------------------------------------------------------------------
# 2. parse
# ---------------------------------------------------------------------------
def parse_transco(paths: list[Path]) -> pd.DataFrame:
    """Transco OAC CSVs -> pipeline, gas_day, loc, loc_qti, flow_ind, loc_name, cycle,
    scheduled_mmbtu, posted_at (tz-aware ET)."""
    raw = pd.concat([pd.read_csv(BytesIO(Path(p).read_bytes()), dtype={"Loc": str}) for p in paths])
    posted_ct = pd.to_datetime(raw["Posting Date"] + " " + raw["Posting Time"].str.replace(" CT", ""),
                               format="%m/%d/%Y %I:%M %p")
    df = pd.DataFrame(
        {
            "pipeline": "transco",
            "gas_day": pd.to_datetime(raw["Effective Gas Day"], format="%m/%d/%Y"),
            "loc": raw["Loc"].str.strip(),
            "loc_qti": raw["Loc QTI"].str.strip(),
            "flow_ind": raw["Flow Ind"].str.strip(),
            "loc_name": raw["Loc Name"].str.strip(),
            "cycle": raw["Cycle Desc"].str.strip(),
            "scheduled_mmbtu": pd.to_numeric(raw["Total Scheduled Quantity"], errors="coerce"),
            "posted_at": posted_ct.dt.tz_localize(CT).dt.tz_convert(ET),
        }
    )
    # overlapping pulls can repeat a row; keep the earliest posting we have
    df = df.sort_values("posted_at").drop_duplicates(["pipeline", "gas_day", "loc", "loc_qti", "flow_ind"])
    return df.sort_values(["gas_day", "loc", "loc_qti", "flow_ind"]).reset_index(drop=True)


def storage_flows(postings: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """Signed net injection per storage point per gas day, in Bcf. Rows not in ``points`` are dropped.

    ``available_at`` is the row's own posting time: a day re-posted months
    later is only usable from then.
    """
    key = ["pipeline", "loc", "loc_qti", "flow_ind"]
    df = postings.merge(points[[*key, "direction", "eia_region"]], on=key, how="inner")
    df["net_injection_bcf"] = df["scheduled_mmbtu"] * df["direction"] / MMBTU_PER_BCF
    df["available_at"] = df["posted_at"]
    cols = ["gas_day", "pipeline", "eia_region", "loc", "loc_qti", "flow_ind", "loc_name", "cycle",
            "scheduled_mmbtu", "direction", "net_injection_bcf", "posted_at", "available_at"]
    return df[cols].sort_values(["gas_day", "pipeline", "loc", "loc_qti"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------
def ingest_pipelines(settings: Settings, refresh: bool = False, end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Fetch every configured pipeline, write data/processed/pipeline_storage_daily.parquet."""
    points = load_storage_points(settings)
    end = (end or pd.Timestamp.today()).normalize() - pd.Timedelta(days=1)  # POST exists from the day after
    transco_locs = points.loc[points["pipeline"] == "transco", "loc"].tolist()
    paths = [fetch_transco_year(settings, transco_locs, s, e, tag, refresh)
             for s, e, tag in year_ranges(settings.pipelines_start_date, end)]
    flows = storage_flows(parse_transco(paths), points)

    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    flows.to_parquet(settings.processed_dir / "pipeline_storage_daily.parquet", index=False)
    late = (flows["posted_at"].dt.tz_convert(ET).dt.normalize().dt.tz_localize(None) - flows["gas_day"]).dt.days > 1
    log.info("wrote pipeline_storage_daily.parquet (%d rows, %s to %s; %.0f%% of rows posted >1 day late)",
             len(flows), flows["gas_day"].min().date(), flows["gas_day"].max().date(), 100 * late.mean())
    return flows

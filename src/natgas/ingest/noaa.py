"""NOAA GHCN-Daily for 50 metro airports -> population-weighted HDD/CDD (65 F base) by EIA region.
Degree days are computed per station, then weighted. ``available_at`` = day + 3 days.
Caveat: history is the final quality-checked version, so the backtest is slightly optimistic."""
from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from natgas.config import Settings
from natgas.ingest import raw_store
from natgas.release_calendar import ET

log = logging.getLogger(__name__)

TIMEOUT_S = 180
EIA_REGIONS = {"East", "Midwest", "Mountain", "Pacific", "South Central"}
NATIONAL = "Lower 48"  # same label the storage tables use for the national total


# ---------------------------------------------------------------------------
# stations
# ---------------------------------------------------------------------------
def load_stations(settings: Settings) -> pd.DataFrame:
    st = pd.read_csv(settings.stations_file)
    if st["station_id"].duplicated().any():
        raise ValueError("duplicate station_id in stations.csv")
    if (st["population_m"] <= 0).any():
        raise ValueError("population weights must be positive")
    bad = set(st["eia_region"]) - EIA_REGIONS
    if bad:
        raise ValueError(f"unknown eia_region values: {bad}")
    return st


# ---------------------------------------------------------------------------
# 1. fetch (one request per calendar year, all stations; raw JSON saved first)
# ---------------------------------------------------------------------------
def year_chunks(start: str, end: date) -> list[tuple[str, str, str]]:
    """[(start, end, tag)] per calendar year from ``start`` through ``end``."""
    out = []
    for y in range(pd.Timestamp(start).year, end.year + 1):
        s = max(pd.Timestamp(start), pd.Timestamp(y, 1, 1)).date()
        e = min(end, date(y, 12, 31))
        out.append((s.isoformat(), e.isoformat(), str(y)))
    return out


def fetch_year(settings: Settings, station_ids: list[str], start: str, end: str, tag: str, refresh: bool = False) -> Path:
    """Download one year for all stations, or reuse the saved copy. A copy saved well after the year ended is final."""
    cached = raw_store.latest_group(settings.raw_dir, "noaa", "ghcnd_daily", tag)
    settled_after = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=settings.recent_window_days)
    final = bool(cached) and raw_store.fetched_at(cached[0]) > settled_after
    if cached and not refresh and (final or raw_store.is_fresh(cached[0], settings.cache_max_age_hours)):
        log.info("noaa/%s: using cached raw download %s", tag, cached[0].name)
        return cached[0]

    params = {
        "dataset": "daily-summaries",
        "stations": ",".join(station_ids),
        "startDate": start,
        "endDate": end,
        "dataTypes": "TMAX,TMIN",
        "units": "standard",  # degrees F
        "includeAttributes": "true",  # QC flags, used to drop failed values
        "format": "json",
    }
    resp = requests.get(settings.noaa_base_url, params=params, timeout=TIMEOUT_S)
    resp.raise_for_status()
    path = raw_store.save_raw(
        settings.raw_dir, "noaa", "ghcnd_daily", resp.content,
        ext="json", url=settings.noaa_base_url, params=params, tag=tag,
    )
    log.info("noaa/%s: downloaded %d bytes", tag, len(resp.content))
    return path


# ---------------------------------------------------------------------------
# 2. parse
# ---------------------------------------------------------------------------
def _quality_flag(attr) -> str:
    """GHCN attribute string is 'measurement,quality,source[,time]'; return the quality flag."""
    if not isinstance(attr, str):
        return ""
    parts = attr.split(",")
    return parts[1].strip() if len(parts) > 1 else ""


def parse_raw(paths: list[Path]) -> pd.DataFrame:
    """Saved NCEI JSON -> one row per station-day. Values that failed a NOAA quality check become NaN."""
    frames = [pd.DataFrame(json.loads(Path(p).read_text())) for p in paths]
    raw = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    out = pd.DataFrame({"date": pd.to_datetime(raw["DATE"]), "station_id": raw["STATION"]})
    for var in ("TMAX", "TMIN"):
        val = pd.to_numeric(raw.get(var), errors="coerce")
        qflag = raw.get(f"{var}_ATTRIBUTES", pd.Series(index=raw.index, dtype=object)).map(_quality_flag)
        out[f"{var.lower()}_f"] = val.where(qflag == "")
    # A year re-pulled across two files could repeat days; keep the last copy.
    return out.drop_duplicates(["station_id", "date"], keep="last").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. transform: station degree days -> population-weighted daily series
# ---------------------------------------------------------------------------
def station_degree_days(temps: pd.DataFrame, base_temp_f: float = 65.0) -> pd.DataFrame:
    """Add tavg_f, hdd, cdd per station-day. Station-days missing tmax or tmin (or tmax < tmin) are dropped."""
    t = temps.dropna(subset=["tmax_f", "tmin_f"])
    t = t[t["tmax_f"] >= t["tmin_f"]].copy()
    t["tavg_f"] = (t["tmax_f"] + t["tmin_f"]) / 2.0
    t["hdd"] = (base_temp_f - t["tavg_f"]).clip(lower=0.0)
    t["cdd"] = (t["tavg_f"] - base_temp_f).clip(lower=0.0)
    return t.reset_index(drop=True)


def population_weighted(station_dd: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    """Population-weighted HDD/CDD/tavg per day for the Lower 48 and each EIA region.
    Weights are renormalized over stations that reported that day; ``weight_coverage`` records the share."""
    df = station_dd.merge(stations[["station_id", "eia_region", "population_m"]], on="station_id", how="inner")
    national = df.assign(eia_region=NATIONAL)
    total_weight = pd.concat(
        [stations.groupby("eia_region")["population_m"].sum(), pd.Series({NATIONAL: stations["population_m"].sum()})]
    )

    rows = []
    for (day, region), g in pd.concat([df, national]).groupby(["date", "eia_region"], sort=True):
        w = g["population_m"]
        rows.append(
            {
                "date": day,
                "region": region,
                "hdd": (g["hdd"] * w).sum() / w.sum(),
                "cdd": (g["cdd"] * w).sum() / w.sum(),
                "tavg_f": (g["tavg_f"] * w).sum() / w.sum(),
                "n_stations": len(g),
                "weight_coverage": w.sum() / total_weight[region],
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------
def ingest_weather(settings: Settings, refresh: bool = False, end: date | None = None) -> dict[str, pd.DataFrame]:
    """Fetch every year, then build and save station-level and weighted daily tables."""
    stations = load_stations(settings)
    end = end or date.today()
    paths = [
        fetch_year(settings, stations["station_id"].tolist(), s, e, tag, refresh)
        for s, e, tag in year_chunks(settings.start_date, end)
    ]
    temps = parse_raw(paths)
    station_dd = station_degree_days(temps, settings.base_temp_f)
    daily = population_weighted(station_dd, stations)

    lag = pd.Timedelta(days=settings.weather_lag_days)
    station_dd["available_at"] = (station_dd["date"] + lag).dt.tz_localize(ET)
    daily["available_at"] = (daily["date"] + lag).dt.tz_localize(ET)

    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    out = {"noaa_station_daily": station_dd, "noaa_degree_days_daily": daily}
    for name, df in out.items():
        df.to_parquet(settings.processed_dir / f"{name}.parquet", index=False)
        log.info("wrote %s.parquet (%d rows)", name, len(df))

    missing = set(stations["station_id"]) - set(station_dd["station_id"])
    if missing:
        log.warning("stations with no usable data at all: %s", sorted(missing))
    return out

"""EIA ingestion: weekly storage, monthly production and LNG exports, daily Henry Hub.

What gets pulled, and the point-in-time stamp (``available_at``) on each row:

| processed file                    | source                                  | available_at                                   |
|-----------------------------------|-----------------------------------------|------------------------------------------------|
| eia_storage_weekly                | API natural-gas/stor/wkly (working gas) | that week's release (Thu 10:30 ET, holiday-adj)|
| eia_wngsr_history                 | ir.eia.gov ngshistory.xls               | release, or download time if later revised     |
| eia_wngsr_revisions               | ir.eia.gov revisions.xls                | that week's release (first-reported values)    |
| eia_dry_production_monthly        | API natural-gas/prod/sum  N9070US2      | 1st of month M + 3                             |
| eia_lng_exports_monthly           | API natural-gas/move/expc N9133US2      | 1st of month M + 3                             |
| eia_henry_hub_daily               | API natural-gas/pri/fut RNGWHHD, RNGC1/2| start of the next day                          |

Where the EIA data can't match the project spec (flagged in the README too):

* LNG feedgas: the EIA API has no feedgas series; the daily feedgas numbers
  in EIA's weekly update come from a licensed vendor. The closest free series
  is monthly LNG exports, published about 2 months late. Feedgas runs roughly
  10% above exports, since the liquefaction plants burn some as fuel.
* Henry Hub futures: EIA stopped publishing NYMEX futures (RNGC1..4) after
  2024-04-05. After that date only the daily spot price (RNGWHHD) exists.

LOOKAHEAD RISKS handled here:
* Revised storage. The API returns today's revised numbers. EIA's
  revisions.xls keeps the value as first reported for every week from
  2015-06 up to its latest revision event; comparing the two shows which
  weeks changed (69 of them as of 2026-09). A revised value was not knowable
  at the original release, so those rows get ``available_at`` = download
  time, and the first-reported values are kept in ``eia_wngsr_revisions``.
* Monthly publication lag. Production for June is published around the end
  of August. Joining it to June storage weeks would leak about 2 months of
  the future, so rows are stamped with the publication lag, not the month
  they describe.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import requests

from natgas.config import Settings
from natgas.ingest import raw_store
from natgas.release_calendar import ET, build_release_calendar, load_overrides

log = logging.getLogger(__name__)

PAGE_SIZE = 5000  # EIA API v2 maximum rows per JSON response
TIMEOUT_S = 60


class EIAError(RuntimeError):
    pass


@dataclass(frozen=True)
class EIADataset:
    name: str
    route: str
    frequency: str
    facets: dict = field(default_factory=dict)


DATASETS = {
    # process SWO = working gas in underground storage; returns Lower 48 + each region
    "storage_weekly": EIADataset("storage_weekly", "natural-gas/stor/wkly", "weekly", {"process": ["SWO"]}),
    "dry_production_monthly": EIADataset(
        "dry_production_monthly", "natural-gas/prod/sum", "monthly", {"series": ["N9070US2"]}
    ),
    "lng_exports_monthly": EIADataset(
        "lng_exports_monthly", "natural-gas/move/expc", "monthly", {"series": ["N9133US2"]}
    ),
    "henry_hub_daily": EIADataset(
        "henry_hub_daily", "natural-gas/pri/fut", "daily", {"series": ["RNGWHHD", "RNGC1", "RNGC2"]}
    ),
    # EIA-930: electricity generated from natural gas, daily, Lower 48 total + the 13 EIA-930 regions.
    # Days are Central-time days (closest to the 9 a.m. CT gas day). API history starts 2019-01-01.
    "power_gas_gen_daily": EIADataset(
        "power_gas_gen_daily", "electricity/rto/daily-fuel-type-data", "daily",
        {"fueltype": ["NG"], "timezone": ["Central"],
         "respondent": ["US48", "CAL", "CAR", "CENT", "FLA", "MIDA", "MIDW", "NE", "NW", "NY", "SE", "SW", "TEN", "TEX"]},
    ),
}

# Gas burned per unit of gas-fired electricity. ~7.5 MMBtu/MWh is a typical fleet average; it only sets
# the units (Bcf) of the power-burn feature: tree models are unaffected by a constant scale factor.
GAS_HEAT_RATE_MMBTU_PER_MWH = 7.5
MMBTU_PER_BCF = 1.037e6
POWER_LAG_DAYS = 2  # EIA-930 daily totals appear the next day; 2 is conservative

PRICE_SERIES = {"RNGWHHD": "hh_spot", "RNGC1": "nymex_c1", "RNGC2": "nymex_c2"}

# Column headers in EIA's WNGSR spreadsheets -> region labels used everywhere else.
WNGSR_REGIONS = {
    "East Region": "East",
    "Midwest Region": "Midwest",
    "Mountain Region": "Mountain",
    "Pacific Region": "Pacific",
    "South Central Region": "South Central",
    "Salt": "South Central Salt",
    "NonSalt": "South Central NonSalt",
    "Total Lower 48": "Lower 48",
}


# ---------------------------------------------------------------------------
# 1. fetch (raw bytes to data/raw/ first)
# ---------------------------------------------------------------------------
def _api_start(settings: Settings, ds: EIADataset) -> str:
    return settings.start_date[:7] if ds.frequency == "monthly" else settings.start_date


def fetch_api(settings: Settings, ds: EIADataset, refresh: bool = False) -> list[Path]:
    """Download every page for ``ds`` (or reuse a fresh cached copy). Returns raw page paths.

    EIA revises history, so the whole series from ``start_date`` is
    re-downloaded whenever the cache is older than ``cache_max_age_hours``.
    The series are small, and each download is kept as its own vintage.
    """
    tag = f"from{_api_start(settings, ds)}"
    cached = raw_store.latest_group(settings.raw_dir, "eia", ds.name, tag)
    if cached and not refresh and raw_store.is_fresh(cached[0], settings.cache_max_age_hours):
        log.info("eia/%s: using cached raw download %s", ds.name, cached[0].name)
        return cached

    url = f"{settings.eia_base_url}/{ds.route}/data/"
    stamp, bodies, offset = raw_store.utc_stamp(), [], 0  # pages stay in memory until ALL have arrived
    while True:
        params = {
            "api_key": settings.eia_api_key,
            "frequency": ds.frequency,
            "data[0]": "value",
            "start": _api_start(settings, ds),
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "offset": offset,
            "length": PAGE_SIZE,
        }
        for facet, values in ds.facets.items():
            params[f"facets[{facet}][]"] = values  # requests repeats the key for each value
        resp = requests.get(url, params=params, timeout=TIMEOUT_S)
        if resp.status_code == 429:
            raise EIAError(
                "EIA rate limit hit (HTTP 429). The shared DEMO_KEY allows only a few calls per hour: "
                "put your own free key in config/config.toml."
            )
        resp.raise_for_status()
        body = resp.json()
        if "error" in body:
            raise EIAError(f"eia/{ds.name}: {body['error']}")

        bodies.append((resp.content, dict(params)))
        n, total = len(body["response"]["data"]), int(body["response"]["total"])
        offset += n
        if n == 0 or offset >= total:
            break
    # Save only a complete download. Saving page by page left a partial group behind when a later
    # page failed, and the next run then reused it as if it were the whole series.
    pages = [
        raw_store.save_raw(settings.raw_dir, "eia", ds.name, content,
                           ext="json", url=url, params=prm, tag=tag, stamp=stamp, part=i)
        for i, (content, prm) in enumerate(bodies)
    ]
    log.info("eia/%s: downloaded %d rows in %d page(s)", ds.name, offset, len(pages))
    return pages


def fetch_file(settings: Settings, url: str, dataset: str, ext: str, refresh: bool = False) -> Path:
    """Download a plain file (the WNGSR .xls workbooks), with the same caching rules."""
    cached = raw_store.latest_group(settings.raw_dir, "eia", dataset, "latest")
    if cached and not refresh and raw_store.is_fresh(cached[0], settings.cache_max_age_hours):
        log.info("eia/%s: using cached raw download %s", dataset, cached[0].name)
        return cached[0]
    resp = requests.get(url, timeout=TIMEOUT_S)  # ir.eia.gov redirects to a signed URL; requests follows it
    resp.raise_for_status()
    log.info("eia/%s: downloaded %d bytes", dataset, len(resp.content))
    return raw_store.save_raw(settings.raw_dir, "eia", dataset, resp.content, ext=ext, url=url, tag="latest")


# ---------------------------------------------------------------------------
# 2. parse (always from the saved raw files)
# ---------------------------------------------------------------------------
def records_from_pages(paths: list[Path]) -> pd.DataFrame:
    """Concatenate the ``response.data`` rows of saved API pages into one DataFrame."""
    rows = []
    for p in paths:
        rows.extend(json.loads(Path(p).read_text())["response"]["data"])
    df = pd.DataFrame(rows)
    if df.empty:
        raise EIAError(f"no rows in {paths[0].name if paths else '(no files)'}: check series ids / start date")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df


def _read_wngsr_sheet(path: Path, sheet: str) -> pd.DataFrame:
    """Read one sheet of an EIA WNGSR workbook, skipping the notes rows at the top."""
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    header_row = raw.index[raw.eq("Total Lower 48").any(axis=1)][0]
    header = [
        "week_ending" if i == 0 else (str(h) if pd.notna(h) else f"col{i}")
        for i, h in enumerate(raw.iloc[header_row])
    ]
    body = raw.iloc[header_row + 1 :].copy()
    body.columns = header
    body["week_ending"] = pd.to_datetime(body["week_ending"], errors="coerce")
    return body.dropna(subset=["week_ending"]).reset_index(drop=True)


def _melt_regions(wide: pd.DataFrame, value_name: str, keep: list[str] | None = None) -> pd.DataFrame:
    long = wide.melt(
        id_vars=["week_ending", *(keep or [])],
        value_vars=list(WNGSR_REGIONS),
        var_name="region",
        value_name=value_name,
    )
    long["region"] = long["region"].map(WNGSR_REGIONS)
    long[value_name] = pd.to_numeric(long[value_name], errors="coerce")
    return long


# ---------------------------------------------------------------------------
# 3. tidy + stamp available_at
# ---------------------------------------------------------------------------
def _attach_release(df: pd.DataFrame, overrides: pd.DataFrame) -> pd.DataFrame:
    cal = build_release_calendar(df["week_ending"].unique(), overrides)
    return df.merge(cal[["week_ending", "release_at"]], on="week_ending", how="left")


def _stamp_revised(df: pd.DataFrame, revised_keys: set, fetched: pd.Timestamp) -> pd.DataFrame:
    """available_at = release, except latest-vintage values of later-revised weeks = download time."""
    revised = pd.Series(list(zip(df["week_ending"], df["region"])), index=df.index).isin(revised_keys)
    df["is_revised_since_release"] = revised
    df["available_at"] = df["release_at"].where(~revised, fetched.tz_convert(ET))
    return df


def read_history_levels(path: Path) -> pd.DataFrame:
    """Latest-vintage levels by region from ngshistory.xls (parse only, no stamps)."""
    return _melt_regions(_read_wngsr_sheet(path, "html_report_history"), "working_gas_bcf", keep=["Source"])


def tidy_wngsr_revisions(path: Path, overrides: pd.DataFrame, latest_levels: pd.DataFrame) -> pd.DataFrame:
    """First-reported levels, compared against today's values.

    revisions.xls lists the level *as first reported* for every week from
    2015-06-19 through EIA's most recent revision event (not only the weeks
    that changed). Weeks after that event were never revised. ``was_revised``
    marks rows where the first-reported and latest values differ.
    """
    wide = _read_wngsr_sheet(path, "original_data")
    long = _melt_regions(wide, "original_bcf", keep=["Explanation"]).rename(columns={"Explanation": "explanation"})
    long = long.dropna(subset=["original_bcf"])
    # If a week appears more than once, the earliest-listed row is the first-reported value.
    long = long.drop_duplicates(["week_ending", "region"], keep="first")
    long = long.merge(
        latest_levels[["week_ending", "region", "working_gas_bcf"]].rename(columns={"working_gas_bcf": "latest_bcf"}),
        on=["week_ending", "region"],
        how="left",
    )
    long["was_revised"] = long["latest_bcf"].notna() & (long["original_bcf"] != long["latest_bcf"])
    long = _attach_release(long, overrides)
    long["available_at"] = long["release_at"]  # the first-reported number was public at its release
    return long.sort_values(["region", "week_ending"]).reset_index(drop=True)


def tidy_wngsr_history(path: Path, overrides: pd.DataFrame, revised_keys: set) -> pd.DataFrame:
    """Latest-vintage levels plus EIA's own weekly net-change column, all regions."""
    levels = read_history_levels(path)
    changes = _melt_regions(_read_wngsr_sheet(path, "weekly_net_changes"), "net_change_bcf")
    df = levels.merge(changes, on=["week_ending", "region"], how="left").rename(columns={"Source": "data_source"})
    df = _attach_release(df, overrides)
    df = _stamp_revised(df, revised_keys, pd.Timestamp(raw_store.fetched_at(path)))
    return df.sort_values(["region", "week_ending"]).reset_index(drop=True)


def _storage_region(description: str) -> str:
    """'Weekly East Region Natural Gas Working Underground Storage (Billion Cubic Feet)' -> 'East'."""
    name = description.removeprefix("Weekly ").split(" Natural Gas Working Underground Storage")[0]
    return name.replace(" States", "").replace(" Region", "").strip()


def tidy_storage(records: pd.DataFrame, overrides: pd.DataFrame, revised_keys: set, fetched: pd.Timestamp) -> pd.DataFrame:
    """Weekly working gas by region from the API (latest vintage)."""
    df = pd.DataFrame(
        {
            "week_ending": pd.to_datetime(records["period"]),
            "region": records["series-description"].map(_storage_region),
            "series_id": records["series"],
            "working_gas_bcf": records["value"],
        }
    )
    df = _attach_release(df, overrides)
    df = _stamp_revised(df, revised_keys, fetched)
    return df.sort_values(["region", "week_ending"]).reset_index(drop=True)


def tidy_monthly(records: pd.DataFrame, lag_months: int, name: str) -> pd.DataFrame:
    """Monthly MMcf series -> Bcf/d, stamped with its publication lag (not the month it describes)."""
    month = pd.to_datetime(records["period"])
    df = pd.DataFrame(
        {
            "month": month,
            "series_id": records["series"],
            "value_mmcf": records["value"],
            f"{name}_bcfd": records["value"] / month.dt.days_in_month / 1000.0,
        }
    )
    df["available_at"] = (df["month"] + pd.DateOffset(months=lag_months)).dt.tz_localize(ET)
    return df.sort_values("month").reset_index(drop=True)


def tidy_prices(records: pd.DataFrame) -> pd.DataFrame:
    """Daily Henry Hub spot and front/second-month NYMEX futures, long format.

    ``available_at`` is the start of the following day: conservative, since a
    settle price isn't final until after the close. Prices are outcomes for
    the reaction backtest and must never be features, but the stamp is here
    in case someone adds price-based features later.
    """
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(records["period"]),
            "series_id": records["series"],
            "series": records["series"].map(PRICE_SERIES),
            "price_usd_mmbtu": records["value"],
        }
    ).dropna(subset=["price_usd_mmbtu"])
    df["available_at"] = (df["date"] + pd.Timedelta(days=1)).dt.tz_localize(ET)
    return df.sort_values(["series", "date"]).reset_index(drop=True)


def tidy_power(records: pd.DataFrame) -> pd.DataFrame:
    """EIA-930 daily gas-fired generation -> date, region, gas_gen_mwh, gas_burn_bcf, available_at.

    LOOKAHEAD NOTE: grid operators revise EIA-930 after the fact and the API
    serves only today's values, so history is the latest vintage (revisions are
    usually small). Every download is kept in data/raw/, so vintages accumulate
    from now on. ``available_at`` = day + POWER_LAG_DAYS.
    """
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(records["period"]),
            "region": records["respondent"],
            "gas_gen_mwh": pd.to_numeric(records["value"], errors="coerce"),
        }
    ).dropna(subset=["gas_gen_mwh"])
    df["gas_burn_bcf"] = df["gas_gen_mwh"] * GAS_HEAT_RATE_MMBTU_PER_MWH / MMBTU_PER_BCF
    df["available_at"] = (df["date"] + pd.Timedelta(days=POWER_LAG_DAYS)).dt.tz_localize(ET)
    return df.sort_values(["region", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------
def _write(df: pd.DataFrame, settings: Settings, name: str) -> None:
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    path = settings.processed_dir / f"{name}.parquet"
    df.to_parquet(path, index=False)
    log.info("wrote %s (%d rows)", path.name, len(df))


def ingest_all(settings: Settings, refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Run every EIA pull. Returns {processed_name: DataFrame}; failures are logged and re-raised at the end."""
    overrides = load_overrides(settings.release_overrides_file)
    out: dict[str, pd.DataFrame] = {}
    errors: list[str] = []

    # WNGSR files first: first-reported vs latest tells us which values weren't knowable at release.
    revised_keys: set = set()
    try:
        hist_path = fetch_file(settings, settings.wngsr_history_url, "wngsr_history", "xls", refresh)
        rev_path = fetch_file(settings, settings.wngsr_revisions_url, "wngsr_revisions", "xls", refresh)
        rev = tidy_wngsr_revisions(rev_path, overrides, read_history_levels(hist_path))
        revised_keys = set(zip(rev.loc[rev["was_revised"], "week_ending"], rev.loc[rev["was_revised"], "region"]))
        out["eia_wngsr_revisions"] = rev
        out["eia_wngsr_history"] = tidy_wngsr_history(hist_path, overrides, revised_keys)
    except Exception as e:  # noqa: BLE001 (keep going; report at the end)
        errors.append(f"wngsr files: {e}")

    steps = {
        "eia_storage_weekly": ("storage_weekly", lambda r, pages: tidy_storage(
            r, overrides, revised_keys, pd.Timestamp(raw_store.fetched_at(pages[0])))),
        "eia_dry_production_monthly": ("dry_production_monthly", lambda r, _: tidy_monthly(
            r, settings.monthly_publication_lag_months, "dry_production")),
        "eia_lng_exports_monthly": ("lng_exports_monthly", lambda r, _: tidy_monthly(
            r, settings.monthly_publication_lag_months, "lng_exports")),
        "eia_henry_hub_daily": ("henry_hub_daily", lambda r, _: tidy_prices(r)),
        "eia_power_gas_daily": ("power_gas_gen_daily", lambda r, _: tidy_power(r)),
    }
    for out_name, (ds_name, tidy) in steps.items():
        try:
            pages = fetch_api(settings, DATASETS[ds_name], refresh)
            out[out_name] = tidy(records_from_pages(pages), pages)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{ds_name}: {e}")

    for name, df in out.items():
        _write(df, settings, name)
    if errors:
        raise EIAError("some EIA pulls failed (the others were saved):\n  " + "\n  ".join(errors))
    return out

"""Offline parsing tests: fixture payloads shaped like the real EIA / NOAA responses."""
import json
from datetime import date

import pandas as pd
import pytest

from natgas.ingest import raw_store
from natgas.ingest.eia import records_from_pages, tidy_prices, tidy_storage
from natgas.ingest.noaa import year_chunks
from natgas.release_calendar import load_overrides


def test_raw_store_redacts_keys_and_never_overwrites(settings):
    p = raw_store.save_raw(
        settings.raw_dir, "eia", "demo", b'{"x": 1}', ext="json",
        url="https://api.eia.gov/v2/x", params={"api_key": "SECRET123", "length": 5}, tag="t", stamp="20260920T000000Z",
    )
    assert p.read_bytes() == b'{"x": 1}'
    manifest = (settings.raw_dir / "manifest.jsonl").read_text()
    assert "SECRET123" not in manifest and '"api_key": "***"' in manifest
    with pytest.raises(FileExistsError):
        raw_store.save_raw(settings.raw_dir, "eia", "demo", b"{}", ext="json", url="u", tag="t", stamp="20260920T000000Z")


def test_latest_group_returns_all_pages_of_newest_download(settings):
    for stamp in ("20260101T000000Z", "20260201T000000Z"):
        for part in (0, 1):
            raw_store.save_raw(settings.raw_dir, "eia", "ds", b"{}", ext="json", url="u", tag="t", stamp=stamp, part=part)
    group = raw_store.latest_group(settings.raw_dir, "eia", "ds", "t")
    assert [p.name for p in group] == ["ds__t__20260201T000000Z__p00.json", "ds__t__20260201T000000Z__p01.json"]


def _page(tmp_path, rows):
    p = tmp_path / "page__t__20260920T000000Z__p00.json"
    p.write_text(json.dumps({"response": {"total": str(len(rows)), "data": rows}}))
    return p


def test_storage_parsing_labels_regions_and_attaches_release(settings, tmp_path):
    rows = [
        {"period": "2025-11-21", "series": "NW2_EPG0_SWO_R48_BCF", "value": "3900",
         "series-description": "Weekly Lower 48 States Natural Gas Working Underground Storage (Billion Cubic Feet)"},
        {"period": "2025-11-21", "series": "NW2_EPG0_SWO_R31_BCF", "value": "900",
         "series-description": "Weekly East Region Natural Gas Working Underground Storage (Billion Cubic Feet)"},
    ]
    rec = records_from_pages([_page(tmp_path, rows)])
    st = tidy_storage(rec, load_overrides(settings.release_overrides_file), set(), pd.Timestamp("2026-09-20", tz="UTC"))
    assert set(st["region"]) == {"Lower 48", "East"}
    assert (st["release_at"] == pd.Timestamp("2025-11-26 12:00", tz="America/New_York")).all()  # Thanksgiving


def test_prices_map_series_names(tmp_path):
    rows = [{"period": "2024-04-05", "series": s, "value": v} for s, v in [("RNGWHHD", "1.60"), ("RNGC1", "1.78"), ("RNGC2", None)]]
    px = tidy_prices(records_from_pages([_page(tmp_path, rows)]))
    assert set(px["series"]) == {"hh_spot", "nymex_c1"}  # the null row is dropped


def test_noaa_year_chunks():
    assert year_chunks("2025-06-01", date(2026, 3, 15)) == [
        ("2025-06-01", "2025-12-31", "2025"),
        ("2026-01-01", "2026-03-15", "2026"),
    ]


def test_consensus_uses_date_not_period_and_drops_blanks():
    from natgas.ingest.manual import tidy_consensus

    raw = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2002-05-09", "2023-11-16", "2023-11-16", "2026-10-01"]),
            "Time": ["10:30:00", "10:30:00", "10:30:00", "10:30:00"],
            "Period": pd.to_datetime(["2026-05-03", "2026-11-03", "2026-11-10", "2026-09-25"]),  # misparsed year
            "Srv Med": ["--", -7, 42, 50],
            "Actual": [39, -6, 60, "--"],
        }
    )
    out = tidy_consensus(raw)
    assert list(out.columns) == ["date", "week_ending", "release_at", "consensus", "actual", "surprise",
                                 "survey_avg", "survey_high", "survey_low", "survey_n"]
    assert len(out) == 2  # no-survey row and future row dropped
    # two reports on one day -> consecutive storage weeks, earlier row first
    assert out["week_ending"].dt.strftime("%Y-%m-%d").tolist() == ["2023-11-03", "2023-11-10"]
    assert out["surprise"].tolist() == [1.0, 18.0]
    assert str(out["release_at"].iloc[0]) == "2023-11-16 10:30:00-05:00"

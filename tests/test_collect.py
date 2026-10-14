"""Collector validation: EGTS postings are checked before saving; gaps and errors land in the logs."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from natgas import collect
from natgas.ingest import egts

HEADER = ("Posting Date,Posting Time,TSP,TSP Name,CycleDesc,Eff Gas Day,Eff Time,Meas Basis Desc,Loc Purp Desc,"
          "Loc/QTI Desc,Interconnect Party Name,OIA,Loc,Loc Name,Operating Capacity,Total Scheduled Quantity,"
          "Operationally Available Capacity,Design Capacity,All Quantities Available Indicator,"
          "Quantity Not Available Reason,Flow Ind,IT,")


def _row(day="01/16/2024", cycle="Intraday 3", loc="10001", qty="-2747261", ind="SW"):
    return (f"{day},21:39,116025180,EGTS,{cycle},{day},22:00,MMBtu,Storage Area,Storage quantity,EGTS,X,{loc},"
            f"EGTS NET STORAGE ACTIVITY,1700377,{qty},*,1700377,Y,,{ind},N,")


def _csv(*rows):
    return ("\n".join([HEADER, *rows]) + "\n").encode()


def test_egts_parse_signed_storage_row():
    rec = egts.parse_csv(_csv(_row(), _row(loc="20721", qty="5")), pd.Timestamp("2024-01-16"))
    assert rec["net_mmbtu"] == -2747261 and rec["flow"] == "SW"
    assert rec["posted_at"] == pd.Timestamp("2024-01-16 21:39", tz="America/New_York")


@pytest.mark.parametrize("content", [
    b"<!DOCTYPE html><html>Sign in</html>",                  # login / error page
    _csv(_row(day="01/15/2024")),                             # wrong gas day
    _csv(_row(cycle="Evening")),                              # wrong cycle
    _csv(_row(), _row()),                                     # duplicate storage rows
    _csv(_row(loc="20721")),                                  # no storage row
])
def test_egts_rejects_bad_postings(content):
    with pytest.raises(egts.EGTSError):
        egts.parse_csv(content, pd.Timestamp("2024-01-16"))


def test_intraday3_picks_by_subject():
    posts = [{"subject": "JANUARY Capacity Available 01/16/2024 Intraday 3"},
             {"subject": "JANUARY Capacity Available 01/17/2024 Evening"}]
    assert list(egts.intraday3(posts)) == ["2024-01-16"]


def test_old_missing_day_is_a_gap_recent_one_is_pending(tmp_path):
    settings = SimpleNamespace(raw_dir=tmp_path)
    summary = {"saved": ["2024-01-16"], "already": 3, "missing": ["2024-01-10", "2024-01-15"], "errors": ["x: boom"]}
    collect._write_logs(settings, "egts", summary, pd.Timestamp("2024-01-17 11:05", tz="America/Chicago"),
                        pd.Timestamp("2024-01-16"))
    line = json.loads((tmp_path / "collector" / "runs.jsonl").read_text())
    assert line["gaps"] == ["2024-01-10"] and line["pending"] == ["2024-01-15"]
    problems = (tmp_path / "collector" / "problems.log").read_text()
    assert "GAP 2024-01-10" in problems and "ERROR x: boom" in problems


def test_egts_old_header_name():
    old = _csv(_row()).replace(b"Total Scheduled Quantity", b"Total Scheduled Qty")
    assert egts.parse_csv(old, pd.Timestamp("2024-01-16"))["net_mmbtu"] == -2747261

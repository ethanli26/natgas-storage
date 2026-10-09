"""Offline tests for pipeline-flow parsing: fixture shaped like Transco's public OAC CSV."""
import pandas as pd
import pytest

from natgas.ingest.pipelines import MMBTU_PER_BCF, load_storage_points, parse_transco, storage_flows

HEADER = ('"TSP","TSP Name","Effective Gas Day","Effective Time","Cycle Desc","Posting Date","Posting Time",'
          '"Meas Basis Desc","Loc","Loc Purp Desc","Flow Ind","Loc QTI","Loc Name","Loc Zn","Design Capacity",'
          '"Operating Capacity","Total Scheduled Quantity","Operationally Available Capacity","IT Indicator",'
          '"All Qty Avail","Qty Reason"')


def row(day, posted, loc, qti, flow, name, qty):
    return (f'"007933021","TRANSCO","{day}","09:00 AM CT","POST","{posted}","10:15 AM CT","MMBtu",{loc},"M2",'
            f'"{flow}","{qti}","{name}","1",1000000,1000000,{qty},0,"N",Y,')


@pytest.fixture
def transco_csv(tmp_path):
    lines = [
        HEADER,
        row("01/05/2026", "01/06/2026", 9004562, "MLQ", "D", "BAY GAS STG Del MP 71.71", 2_074_000),  # injection
        row("01/05/2026", "01/06/2026", 9004562, "MLQ", "R", "BAY GAS STG Rec MP 71.71", 1_037_000),  # withdrawal
        row("01/05/2026", "01/06/2026", 1002687, "SWQ", "SW", "WASHINGTON STORAGE MP 542.06", 518_500),
        row("01/05/2026", "01/06/2026", 9999999, "MLQ", "D", "SOME CITY GATE", 5_000_000),  # not storage
        row("01/06/2026", "03/30/2026", 9004562, "MLQ", "D", "BAY GAS STG Del MP 71.71", 1_037_000),  # re-posted late
    ]
    p = tmp_path / "transco_oac_post__2026__20260401T000000Z.csv"
    p.write_text("\n".join(lines) + "\n")
    return p


def test_signs_units_and_unlisted_points(settings, transco_csv):
    flows = storage_flows(parse_transco([transco_csv]), load_storage_points(settings))
    day = flows[flows["gas_day"] == "2026-01-05"].set_index(["loc", "flow_ind"])["net_injection_bcf"]
    assert day[("9004562", "D")] == pytest.approx(2_074_000 / MMBTU_PER_BCF)   # delivery into storage: +
    assert day[("9004562", "R")] == pytest.approx(-1_037_000 / MMBTU_PER_BCF)  # receipt from storage: -
    assert day[("1002687", "SW")] == pytest.approx(-0.5)                        # direct withdrawal: -
    assert "9999999" not in flows["loc"].values                                 # city gate ignored


def test_posting_time_becomes_available_at_in_eastern(settings, transco_csv):
    flows = storage_flows(parse_transco([transco_csv]), load_storage_points(settings))
    first = flows[flows["gas_day"] == "2026-01-05"]["available_at"].iloc[0]
    assert str(first) == "2026-01-06 11:15:00-05:00"  # 10:15 CT
    late = flows[flows["gas_day"] == "2026-01-06"]["available_at"].iloc[0]
    assert late.date().isoformat() == "2026-03-30"   # a re-posted day is only usable from its re-post


def test_storage_points_config_is_valid(settings):
    pts = load_storage_points(settings)
    assert set(pts["direction"]) <= {1, -1}
    assert pts["eia_region"].isin(["East", "Midwest", "Mountain", "Pacific", "South Central"]).all()

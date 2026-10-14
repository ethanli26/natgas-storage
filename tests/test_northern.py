"""Northern Natural Gas storage schedules: parsing checks, the weekly point-in-time rule, group penalties, fallback."""
import numpy as np
import pandas as pd
import pytest

from natgas import features, model
from natgas.ingest import northern

HEADER = ("TSP,TSP Name,Loc,Loc Zn,Loc Name,Flow Ind,Loc/QTI,Loc Purp Desc,All Qty Avail,Design Capacity,"
          "Operating Capacity,Total Scheduled Quantity,Operationally Available Capacity,Cycle Desc,"
          "Effective Gas Day/Time,Post Date/Time,Meas Basis,IT,Quantity Not Available Reason,Date Requested")


def _row(loc, name, ind, qty, day="2019-01-15", cycle="Final A.M.", posted="2019-01-16T08:46:46"):
    return (f"784158214,Northern Natural Gas Company,{loc},,{name},{ind},SWQ,Storage Area,N,,700000,{qty},0,"
            f"{cycle},{day}T09:00,{posted},BZ,Y,Summary Record,")


def _file(tmp_path, rows):
    p = tmp_path / "nng_oac_finalam__2019-01-15__20261014T000000Z.csv"
    p.write_text("﻿" + "\n".join([HEADER, *rows]) + "\n")
    return p


def test_parse_uses_system_total_only(tmp_path):
    """467 is the system total; its sub-groups (465, 466, 594) must not be added on top."""
    p = _file(tmp_path, [_row(467, "SYSTEM AREA STORAGE WITHDRAWALS", "SW", 679816),
                         _row(467, "SYSTEM AREA STORAGE INJECTIONS", "SI", 150),
                         _row(465, "-->MARKET AREA FDD STORAGE WITHDRAWALS", "SW", 500000),
                         _row(594, "-->DEMARC STORAGE WITHDRAWALS", "SW", 179816)])
    rec = northern.parse_day(p, pd.Timestamp("2019-01-15"))
    assert rec["net_mmbtu"] == 150 - 679816
    assert rec["posted_at"] == pd.Timestamp("2019-01-16 09:46:46", tz="America/New_York")  # CT -> ET


def test_parse_rejects_wrong_day_cycle_or_duplicates(tmp_path):
    day = pd.Timestamp("2019-01-15")
    with pytest.raises(northern.NorthernError):  # the server answered for another day
        northern.parse_day(_file(tmp_path, [_row(467, "SYSTEM", "SW", 1, day="2026-10-07")]), day)
    with pytest.raises(northern.NorthernError):
        northern.parse_day(_file(tmp_path, [_row(467, "SYSTEM", "SW", 1, cycle="Timely")]), day)
    with pytest.raises(northern.NorthernError):
        northern.parse_day(_file(tmp_path, [_row(467, "SYSTEM", "SW", 1), _row(467, "SYSTEM", "SW", 2)]), day)
    assert northern.parse_day(_file(tmp_path, [_row(3774, "FOSTORIA IA #1", "D", 0)]), day) is None


def _daily(days, posted_offset_hours=33):
    d = pd.DataFrame({"gas_day": pd.to_datetime(days), "net_mmbtu": 1.037e6})
    d["available_at"] = (d["gas_day"] + pd.Timedelta(hours=posted_offset_hours)).dt.tz_localize("America/New_York")
    return d


def test_weekly_northern_needs_all_seven_days_posted_before_release():
    rel = pd.DataFrame({"week_ending": pd.to_datetime(["2019-01-18"]),
                        "release_at": [pd.Timestamp("2019-01-24 10:30", tz="America/New_York")]})
    week = pd.date_range("2019-01-11", "2019-01-17")  # gas days Fri..Thu of the week ending Fri 2019-01-18
    full = features.weekly_northern_storage(_daily(week), rel)
    assert full["nng_net_bcf"].tolist() == [pytest.approx(7.0)]
    assert features.weekly_northern_storage(_daily(week[:-1]), rel).empty  # a missing day: blank, not 6/7
    late = _daily(week)
    late.loc[3, "available_at"] = pd.Timestamp("2019-01-24 10:30", tz="America/New_York")  # posted AT release
    assert features.weekly_northern_storage(late, rel).empty


def test_ridge_groups():
    assert model.ridge_group("nng_net_bcf") == "flows" and model.ridge_group("flow_south_central_bcf_na") == "flows"
    assert model.ridge_group("steo_power_yoy") == "balance" and model.ridge_group("level_prev_bcf") == "balance"
    assert model.ridge_group("hdd_l48_x_winter") == "weather" and model.ridge_group("woy_sin") == "weather"


def test_equal_group_penalties_are_plain_ridge():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"hdd_l48": rng.normal(size=200), "steo_power": rng.normal(size=200), "flow_x": rng.normal(size=200)})
    y = X.sum(axis=1) + rng.normal(size=200)
    w = np.zeros(200)
    a = model.Ridge(model.BASELINE_RIDGE_ALPHAS).fit(X, y, w).predict(X, w)
    b = model.Ridge({"weather": 10.0, "balance": 10.0, "flows": 10.0}).fit(X, y, w).predict(X, w)
    c = model.Ridge({"weather": 3.0, "balance": 30.0, "flows": 10.0}).fit(X, y, w).predict(X, w)
    assert np.allclose(a, b) and not np.allclose(a, c)


def test_fallback_to_baseline_only_where_northern_should_exist():
    weeks = pd.to_datetime(["2016-01-08", "2016-04-15", "2016-04-22"])
    feats = pd.DataFrame({"week_ending": weeks, "nng_net_bcf": [np.nan, 1.0, np.nan]})
    out = pd.DataFrame({"week_ending": weeks, "model": [10.0, 20.0, 30.0], "baseline": [11.0, 21.0, 31.0]})
    got = model.apply_northern_fallback(out, feats, "2016-04-01")
    assert got["model"].tolist() == [10.0, 20.0, 31.0]  # before Northern: unchanged; missing after: baseline
    assert got["model_source"].tolist() == ["main", "main", "fallback"]

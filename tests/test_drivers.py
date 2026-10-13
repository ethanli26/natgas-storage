"""The driver registry must match the code: every model feature belongs to exactly one model driver."""
import numpy as np
import pandas as pd

from natgas import drivers
from natgas.features import assemble_features, feature_columns

ET = "America/New_York"


def _all_inputs():
    weeks = pd.date_range("2021-01-01", periods=110, freq="7D")
    rel = (weeks + pd.Timedelta(days=6, hours=10, minutes=30)).tz_localize(ET)
    target = pd.DataFrame({"week_ending": weeks, "release_at": rel, "target_bcf": np.arange(110.0)})
    days = pd.date_range("2020-12-25", weeks[-1], freq="D")
    avail = (days + pd.Timedelta(days=2)).tz_localize(ET)
    daily = pd.concat([pd.DataFrame({"date": days, "region": r, "hdd": 10.0, "cdd": 1.0, "tavg_f": 50.0,
                                     "weight_coverage": 1.0, "available_at": avail + pd.Timedelta(days=1)})
                       for r in ["Lower 48", "East", "Midwest", "Mountain", "Pacific", "South Central"]])
    levels = pd.DataFrame({"week_ending": weeks, "level_bcf": 3000 + np.arange(110.0)})
    flows = pd.DataFrame({"gas_day": days, "eia_region": "South Central", "net_injection_bcf": 1.0, "available_at": avail})
    power = pd.DataFrame({"date": days, "region": "US48", "gas_burn_bcf": 30.0, "available_at": avail})
    months = pd.date_range("2020-01-01", "2023-12-01", freq="MS")
    steo = pd.concat([pd.DataFrame({"release_month": rm, "month": months, "series": s, "value_bcfd": 1.0,
                                    "available_at": pd.Timestamp(rm + pd.Timedelta(days=12), tz=ET)})
                      for rm in pd.date_range("2020-12-01", "2023-02-01", freq="MS")
                      for s in ["dry_production", "net_imports", "lng_exports", "power", "industrial",
                                "residential", "commercial", "net_withdrawals"]])
    return assemble_features(target, daily, levels, pipeline_flows=flows, power_daily=power, steo_vintages=steo)


def test_every_model_feature_has_exactly_one_model_driver():
    cols = feature_columns(_all_inputs())
    for c in cols:
        owners = [d.name for d in drivers.owner(c) if d.status == "model"]
        assert len(owners) == 1, f"{c}: claimed by {owners}"


def test_benchmark_and_dropped_prefixes_never_appear_in_the_model():
    cols = feature_columns(_all_inputs())
    off = [p for d in drivers.DRIVERS if d.status in ("benchmark", "dropped") for p in d.prefixes]
    assert not [c for c in cols if c.startswith(tuple(off))]


def test_ladder_starts_with_the_base_and_covers_every_model_driver():
    steps = drivers.ladder()
    assert steps[0][0].startswith("weather")
    assert {p for _, ps in steps for p in ps} == {p for d in drivers.model_drivers() for p in d.prefixes}
    assert {d.status for d in drivers.DRIVERS} <= {"model", "benchmark", "backtest", "live-only", "dropped"}

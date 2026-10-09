import pandas as pd
import pytest

from natgas.features import storage_week_ending, weekly_degree_days
from natgas.ingest.noaa import parse_raw, population_weighted, station_degree_days

STATIONS = pd.DataFrame(
    {"station_id": ["COLD", "HOT"], "eia_region": ["Midwest", "South Central"], "population_m": [3.0, 1.0]}
)


def temps(rows):
    return pd.DataFrame(rows, columns=["date", "station_id", "tmax_f", "tmin_f"]).assign(
        date=lambda d: pd.to_datetime(d["date"])
    )


def test_station_hdd_cdd():
    dd = station_degree_days(temps([("2026-01-05", "COLD", 40, 20), ("2026-07-05", "HOT", 100, 80)]))
    cold, hot = dd.iloc[0], dd.iloc[1]
    assert (cold.tavg_f, cold.hdd, cold.cdd) == (30, 35, 0)
    assert (hot.tavg_f, hot.hdd, hot.cdd) == (90, 0, 25)


def test_weights_apply_to_degree_days_not_temperatures():
    # Chicago-like cold (HDD 35) and Houston-like heat (CDD 25) on the same day.
    dd = station_degree_days(temps([("2026-03-02", "COLD", 40, 20), ("2026-03-02", "HOT", 100, 80)]))
    nat = population_weighted(dd, STATIONS).query("region == 'Lower 48'").iloc[0]
    assert nat.hdd == pytest.approx(35 * 0.75)  # 26.25: the cold demand survives
    assert nat.cdd == pytest.approx(25 * 0.25)  # 6.25: and so does the heat
    # Weighting temperatures first would give tavg 45 F -> HDD 20, CDD 0: the heat vanishes.
    assert nat.tavg_f == pytest.approx(45.0)


def test_missing_station_renormalizes_and_reports_coverage():
    dd = station_degree_days(temps([("2026-01-05", "COLD", 40, 20), ("2026-01-05", "HOT", None, 60)]))
    nat = population_weighted(dd, STATIONS).query("region == 'Lower 48'").iloc[0]
    assert nat.hdd == pytest.approx(35.0)  # not 35 * 0.75: absent != zero degree days
    assert nat.weight_coverage == pytest.approx(0.75)


def test_failed_quality_flag_is_dropped(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(
        '[{"DATE":"2026-01-05","STATION":"COLD","TMAX":"40","TMAX_ATTRIBUTES":",,W",'
        '"TMIN":"-80","TMIN_ATTRIBUTES":",X,W"}]'  # quality flag X = failed bounds check
    )
    out = parse_raw([p])
    assert out.loc[0, "tmax_f"] == 40 and pd.isna(out.loc[0, "tmin_f"])


def test_storage_week_is_gas_days_friday_through_thursday():
    d = pd.Series(pd.to_datetime(["2026-09-04", "2026-09-10", "2026-09-11", "2026-09-17"]))  # Fri, Thu, Fri, Thu
    assert list(storage_week_ending(d).dt.strftime("%Y-%m-%d")) == ["2026-09-11"] * 2 + ["2026-09-18"] * 2


def _daily(start, n, region="Lower 48"):
    dates = pd.date_range(start, periods=n, freq="D")
    return pd.DataFrame(
        {"date": dates, "region": region, "hdd": 10.0, "cdd": 1.0, "tavg_f": 55.0, "weight_coverage": 1.0,
         "available_at": (dates + pd.Timedelta(days=3)).tz_localize("America/New_York")}
    )


def test_weekly_sum_and_partial_week_is_nan():
    wk = weekly_degree_days(_daily("2026-09-04", 10)).set_index("week_ending")  # Fri 9/4 .. Sun 9/13
    full, partial = wk.loc[pd.Timestamp("2026-09-11")], wk.loc[pd.Timestamp("2026-09-18")]
    assert full.hdd == 70 and full.n_days == 7
    assert pd.isna(partial.hdd) and partial.n_days == 3
    # the week is known once its LAST gas day (Thu 9/10) is available: 9/13
    assert full.available_at == pd.Timestamp("2026-09-13", tz="America/New_York")

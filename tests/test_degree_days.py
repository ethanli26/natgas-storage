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


def test_cpc_parse_reads_divisions_and_conus(tmp_path):
    from natgas.ingest.cpc import parse

    for kind, vals in (("Heating", ("10|12", "20|22")), ("Cooling", ("0|1", "5|6"))):
        (tmp_path / f"Population.{kind}.txt").write_text(
            f"Product: x\nRegion|20260105|20260106\n1|{vals[0]}\nCONUS|{vals[1]}\n")
    out = parse(sorted(tmp_path.glob("*.txt"))).set_index(["date", "division"])
    assert out.loc[(pd.Timestamp("2026-01-06"), "CONUS"), "hdd"] == 22
    assert out.loc[(pd.Timestamp("2026-01-05"), "1"), "cdd"] == 0


def test_cpc_fill_only_extends_past_the_last_station_day_and_rescales():
    from natgas.features import fill_weather_gaps

    days = pd.date_range("2026-01-01", periods=30)
    stations = pd.DataFrame({"date": days[:28], "region": "Lower 48", "hdd": 20.0, "cdd": 0.0, "tavg_f": 45.0,
                             "n_stations": 50, "weight_coverage": 1.0, "available_at": days[:28]})
    cpc = pd.DataFrame({"date": days, "division": "CONUS", "hdd": 40.0, "cdd": 0.0, "available_at": days})
    out = fill_weather_gaps(stations, cpc)
    added = out[out["source"] == "cpc_fill"]
    assert list(added["date"]) == list(days[28:])                    # history untouched, only the gap
    assert added["hdd"].tolist() == [20.0, 20.0]                     # CPC 40 x (stations 20 / CPC 40)
    assert added["cdd"].tolist() == [0.0, 0.0]                       # no CDD history: ratio 1 x 0


def test_holiday_week_flags_thanksgiving_and_christmas_weeks():
    from natgas.features import holiday_week

    w = pd.Series(pd.to_datetime(["2026-11-27", "2026-12-04", "2026-12-25", "2027-01-01", "2026-10-09"]))
    # Thanksgiving 2026 = Thu 11/26 (gas days 11/20-11/26 -> week ending 11/27); Christmas Fri 12/25 -> week ending 1/1
    assert list(holiday_week(w)) == [1, 0, 0, 1, 0]

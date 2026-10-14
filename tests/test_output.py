"""Weekly brief: week selection, drivers, data status, and refusing to forecast on incomplete inputs."""
import numpy as np
import pandas as pd

from natgas.output import data_status, explain_drivers, pick_week, render_brief

ET = "America/New_York"


def _features():
    weeks = pd.to_datetime(["2026-09-25", "2026-10-02", "2026-10-09"])
    return pd.DataFrame({"week_ending": weeks,
                         "release_at": (weeks + pd.Timedelta(days=6, hours=10, minutes=30)).tz_localize(ET),
                         "target_bcf": [64.0, 85.0, np.nan], "target_source": ["eia", "eia", "pending"],
                         "hdd_l48": [5.0, 6.0, np.nan], "cdd_l48": [20.0, 15.0, np.nan],
                         "hdd_l48_yoy": [1.0, -2.0, np.nan], "cdd_l48_yoy": [5.0, -8.0, np.nan],
                         "prev_change_bcf": [53.0, 64.0, 85.0], "ly_change_bcf": [70.0, 75.0, 80.0],
                         "prev_change_available_at": pd.NaT, "level_available_at": pd.NaT})


def test_pick_week_prefers_the_pending_report():
    assert pick_week(_features())["week_ending"] == pd.Timestamp("2026-10-09")
    assert pick_week(_features().iloc[:2])["week_ending"] == pd.Timestamp("2026-10-02")


def test_drivers_explain_cooler_weather_as_bigger_injection():
    bullets = explain_drivers(_features().iloc[1])
    assert any("cooler" in b and "bigger injection" in b for b in bullets)
    assert any("Last week's report: +64" in b for b in bullets)


def test_status_flags_an_incomplete_weather_week():
    days = pd.date_range("2026-10-02", "2026-10-07")  # Fri..Wed: Thursday 10/08 missing
    dd = pd.DataFrame({"date": days, "region": "Lower 48", "available_at": (days + pd.Timedelta(days=3)).tz_localize(ET)})
    st = data_status(_features().iloc[2], dd, pd.Timestamp("2026-10-10", tz=ET)).set_index("input")
    assert st.loc["weather (gas days Fri-Thu)", "detail"] == "6/7 days"
    assert not st.loc["weather (gas days Fri-Thu)", "complete"]


def test_brief_says_not_ready_instead_of_printing_a_number():
    row = _features().iloc[2]
    fc = pd.Series({"model": np.nan, "naive_ly": 80.0, "naive_trend": 67.0, "actual_bcf": np.nan})
    st = pd.DataFrame([{"input": "weather (gas days Fri-Thu)", "detail": "6/7 days", "complete": False,
                        "as_of": "", "before_release": True}])
    rec = {"n": 10, "start": pd.Timestamp("2020-01-03"), "end": pd.Timestamp("2026-09-18"), "rmse_model": 16.0,
           "rmse_consensus": 9.9, "hit_rate": 0.44, "hit_n": 9, "slope_pct_per_bcf": -0.20, "slope_n": 400}
    text = render_brief(row, fc, np.nan, [], st, rec, pd.Timestamp("2026-10-10 12:00", tz=ET))
    assert "not ready" in text and "do not trade the lean" in text and "Incomplete: weather" in text


def test_live_forecast_is_recorded_only_before_release(tmp_path):
    import json
    from types import SimpleNamespace

    from natgas import output

    settings = SimpleNamespace(reports_dir=tmp_path / "reports")
    row = pd.Series({"week_ending": pd.Timestamp("2026-10-09"), "release_at": pd.Timestamp("2026-10-15 10:30", tz="America/New_York"),
                     "target_bcf": float("nan"), "hdd_l48": 12.0, "nng_available_at": pd.Timestamp("2026-10-09 09:41", tz="America/New_York")})
    fc = pd.Series({"actual_bcf": float("nan"), "model": 83.86, "baseline": 85.76, "model_source": "main"})
    now = pd.Timestamp("2026-10-13 23:00", tz="America/New_York")
    path = output.record_live_forecast(settings, row, fc, now)
    saved = json.loads(path.read_text())
    assert saved["model"] == 83.86 and saved["inputs"]["hdd_l48"] == 12.0 and saved["model_source"] == "main"
    assert "target_bcf" not in saved["inputs"]
    log = pd.read_csv(tmp_path / "records" / "live_forecasts.csv")
    assert log["week_ending"].tolist() == ["2026-10-09"]
    assert output.record_live_forecast(settings, row, pd.Series({**fc, "actual_bcf": 80.0}), now) is None  # released: no record

"""Leakage tests: the point-in-time rule, checked mechanically.

Some tests target stages that are still stubs. They skip (with a reason)
until the stage exists, then start guarding it automatically.
"""
import numpy as np
import pandas as pd
import pytest

from natgas import model
from natgas.features import weekly_degree_days
from natgas.ingest.eia import tidy_monthly, tidy_storage
from natgas.pit import LookaheadError, asof_before, assert_no_lookahead
from natgas.release_calendar import build_release_calendar, load_overrides

ET = "America/New_York"


def ts(s):
    return pd.Timestamp(s, tz=ET)


def gated(fn, *args, **kwargs):
    """Call a stage function; skip the test if the stage is still a stub."""
    try:
        return fn(*args, **kwargs)
    except NotImplementedError as e:
        pytest.skip(f"stage not implemented yet: {e}")


# ---- the guard itself ------------------------------------------------------
def test_guard_passes_clean_rows_and_ignores_missing_features():
    df = pd.DataFrame({"release_at": [ts("2026-09-17 10:30")] * 2, "available_at": [ts("2026-09-14"), pd.NaT]})
    assert_no_lookahead(df)


@pytest.mark.parametrize("avail", ["2026-09-17 10:30", "2026-09-18 00:00"])
def test_guard_rejects_data_at_or_after_release(avail):
    df = pd.DataFrame({"release_at": [ts("2026-09-17 10:30")], "available_at": [ts(avail)]})
    with pytest.raises(LookaheadError):
        assert_no_lookahead(df, context="test")


def test_asof_join_takes_latest_strictly_earlier_row():
    releases = pd.DataFrame({"release_at": [ts("2026-09-17 10:30")]})
    data = pd.DataFrame(
        {"available_at": [ts("2026-09-10"), ts("2026-09-17 10:30"), ts("2026-09-18")], "x": [1, 2, 3]}
    )
    out = asof_before(releases, data, prefix="f_")
    assert out.loc[0, "f_x"] == 1  # 2 is published AT release (not before); 3 is after
    assert_no_lookahead(out, "f_available_at")


# ---- stamps set at ingest ----------------------------------------------------
def test_monthly_data_joins_by_publication_not_by_month():
    records = pd.DataFrame(
        {"period": ["2026-05", "2026-06"], "series": "N9070US2", "value": [3_400_000.0, 3_300_000.0]}
    )
    prod = tidy_monthly(records, lag_months=3, name="dry_production")
    assert prod.loc[1, "available_at"] == ts("2026-09-01")  # June data: usable from Sept 1
    # Report released Thu 2026-08-27 (a week in late August): June is NOT known yet, May is.
    out = asof_before(pd.DataFrame({"release_at": [ts("2026-08-27 10:30")]}), prod, prefix="prod_")
    assert out.loc[0, "prod_month"] == pd.Timestamp("2026-05-01")


def test_revised_storage_values_are_not_available_at_their_release(settings):
    records = pd.DataFrame(
        {
            "period": ["2026-03-20", "2026-03-27"],
            "series-description": ["Weekly Lower 48 States Natural Gas Working Underground Storage (Billion Cubic Feet)"] * 2,
            "series": "NW2_EPG0_SWO_R48_BCF",
            "value": [1818.0, 1851.0],
        }
    )
    fetched = pd.Timestamp("2026-09-20 12:00", tz="UTC")
    st = tidy_storage(records, load_overrides(settings.release_overrides_file), {(pd.Timestamp("2026-03-27"), "Lower 48")}, fetched)
    assert (st["region"] == "Lower 48").all()
    clean, revised = st.iloc[0], st.iloc[1]
    assert clean.available_at == clean.release_at
    assert revised.available_at == fetched.tz_convert(ET)
    with pytest.raises(LookaheadError):  # using the revised level as if known at release = leak
        assert_no_lookahead(st)


def test_report_week_weather_is_always_known_before_release(settings):
    """With the configured lag, a week's degree days are final before even the earliest holiday release."""
    lag = pd.Timedelta(days=settings.weather_lag_days)
    days = pd.date_range("2019-01-05", "2026-12-31", freq="D")  # starts on a Saturday
    daily = pd.DataFrame(
        {"date": days, "region": "Lower 48", "hdd": 1.0, "cdd": 0.0, "tavg_f": 60.0, "weight_coverage": 1.0,
         "available_at": (days + lag).tz_localize(ET)}
    )
    wk = weekly_degree_days(daily).dropna(subset=["hdd"])
    cal = build_release_calendar(wk["week_ending"], load_overrides(settings.release_overrides_file))
    assert_no_lookahead(wk.merge(cal, on="week_ending"), context="weekly degree days")


# ---- gated: activate when the model stage is built -------------------------
def test_walk_forward_never_trains_on_the_future():
    release_at = pd.Series(pd.date_range("2020-01-09 10:30", periods=260, freq="7D", tz=ET))
    splits = list(gated(model.walk_forward_splits, release_at, min_train_weeks=156))
    assert splits, "expected at least one split"
    for train_idx, test_idx in splits:
        assert release_at.iloc[train_idx].max() < release_at.iloc[test_idx].min()
        assert len(np.intersect1d(train_idx, test_idx)) == 0


def test_naive_same_week_last_year_uses_only_the_past():
    weeks = pd.date_range("2024-01-05", periods=120, freq="7D")
    target = pd.DataFrame({"week_ending": weeks, "target_bcf": np.arange(120, dtype=float)})
    fc = gated(model.naive_same_week_last_year, target).set_index("week_ending")["forecast_bcf"]
    t = pd.Timestamp(weeks[80])
    assert fc.loc[t] == target.set_index("week_ending").loc[t - pd.Timedelta(days=364), "target_bcf"]

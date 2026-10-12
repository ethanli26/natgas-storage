"""Model-stage safeguards, checked separately:

1. Point-in-time features: nothing published at/after release enters a row,
   and the target / consensus never become inputs.
2. Walk-forward: a forecast never depends on any report released after it.
"""
import numpy as np
import pandas as pd
import pytest

from natgas import model
from natgas.features import assemble_features, feature_columns
from natgas.pit import LookaheadError, assert_no_target_leak

ET = "America/New_York"
FAST = dict(objective="reg:squarederror", max_depth=2, eta=0.3, seed=0, nthread=1)


def _synthetic(n=120, seed=0):
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2020-01-03", periods=n, freq="7D")
    x = rng.normal(size=(n, 3))
    return pd.DataFrame({
        "week_ending": weeks,
        "release_at": (weeks + pd.Timedelta(days=6, hours=10, minutes=30)).tz_localize(ET),
        "target_bcf": 10 * x[:, 0] + rng.normal(size=n),
        "f1": x[:, 0], "f2": x[:, 1], "f3": x[:, 2],
    })


# ---- safeguard 2: walk-forward ------------------------------------------------
def test_forecast_does_not_change_when_the_future_is_rewritten():
    base = _synthetic()
    cols = ["f1", "f2", "f3"]
    a = model.walk_forward_forecast(base, cols, min_train_weeks=52, params=FAST, rounds=20)

    cutoff = base["release_at"].iloc[90]
    poisoned = base.copy()
    later = poisoned["release_at"] >= cutoff
    poisoned.loc[later, "target_bcf"] = 1e6  # absurd future answers
    poisoned.loc[later, cols] = -99.0
    b = model.walk_forward_forecast(poisoned, cols, min_train_weeks=52, params=FAST, rounds=20)

    past = a["release_at"] < cutoff
    pd.testing.assert_series_equal(a.loc[past, "gbm"], b.loc[past, "gbm"])
    assert not np.allclose(a.loc[~past, "gbm"], b.loc[~past, "gbm"])  # the canary is alive


def test_reports_released_together_never_train_each_other():
    r = pd.Series(pd.to_datetime(["2023-11-02 10:30", "2023-11-16 10:30", "2023-11-16 10:30", "2023-11-22 12:00"]).tz_localize(ET))
    splits = list(model.walk_forward_splits(r, min_train_weeks=1))
    assert [list(tr) for tr, _ in splits] == [[0], [0], [0, 1, 2]]


def test_naive_trend_ignores_later_and_simultaneous_reports():
    t = _synthetic(n=130)[["week_ending", "release_at", "target_bcf"]]
    a = model.naive_with_trend(t).set_index("week_ending")["forecast_bcf"]
    t2 = t.copy()
    t2.loc[t2.index >= 110, "target_bcf"] = 1e6
    b = model.naive_with_trend(t2).set_index("week_ending")["forecast_bcf"]
    wk = t["week_ending"]
    pd.testing.assert_series_equal(a.loc[wk.iloc[:111]], b.loc[wk.iloc[:111]])


# ---- safeguard 1: point-in-time features ----------------------------------
@pytest.mark.parametrize("col", ["target_bcf", "consensus", "consensus_lag1", "surprise_ma4", "actual", "survey_avg"])
def test_target_and_consensus_are_never_features(col):
    with pytest.raises(LookaheadError):
        assert_no_target_leak(["hdd_l48", col])
    with pytest.raises(LookaheadError):
        model.walk_forward_forecast(_synthetic().assign(**{col: 0.0}), ["f1", col], min_train_weeks=52)


def _feature_inputs(weather_lag_days=3):
    weeks = pd.date_range("2021-01-01", periods=110, freq="7D")
    rel = (weeks + pd.Timedelta(days=6, hours=10, minutes=30)).tz_localize(ET)
    target = pd.DataFrame({"week_ending": weeks, "release_at": rel, "target_bcf": np.arange(110.0)})
    days = pd.date_range("2020-12-26", weeks[-1], freq="D")
    daily = pd.concat([
        pd.DataFrame({"date": days, "region": r, "hdd": 10.0, "cdd": 1.0, "tavg_f": 50.0, "weight_coverage": 1.0,
                      "available_at": (days + pd.Timedelta(days=weather_lag_days)).tz_localize(ET)})
        for r in ["Lower 48", "East", "Midwest", "Mountain", "Pacific", "South Central"]
    ])
    levels = pd.DataFrame({"week_ending": weeks, "level_bcf": 3000 + np.arange(110.0)})
    months = pd.date_range("2020-01-01", "2023-01-01", freq="MS")
    monthly = lambda col: pd.DataFrame({"month": months, col: 100.0,  # noqa: E731
                                        "available_at": (months + pd.DateOffset(months=3)).tz_localize(ET)})
    return target, daily, levels, monthly("dry_production_bcfd"), monthly("lng_exports_bcfd")


def test_feature_table_is_point_in_time_and_blind_to_consensus():
    t = assemble_features(*_feature_inputs())
    cols = feature_columns(t)
    assert "target_bcf" not in cols and not any("consensus" in c or "surprise" in c for c in cols)
    # last week's print is last week's target, never this week's
    assert (t["prev_change_bcf"].iloc[1:].values == t["target_bcf"].iloc[:-1].values).all()


def test_feature_table_refuses_weather_published_after_release():
    with pytest.raises(LookaheadError):
        assemble_features(*_feature_inputs(weather_lag_days=8))  # the week's last gas day (Thu) lands after the next Thu release


def test_two_weeks_released_at_once_do_not_see_each_other():
    target, *rest = _feature_inputs()
    target.loc[50, "release_at"] = target.loc[51, "release_at"]  # delayed, then both at once (EIA 2023-11-16)
    t = assemble_features(target, *rest).set_index("week_ending")
    wk = target.loc[51, "week_ending"]
    assert np.isnan(t.loc[wk, "prev_change_bcf"]) and np.isnan(t.loc[wk, "level_prev_bcf"])


def test_pipeline_flow_week_with_a_late_posting_is_blank():
    from natgas.features import weekly_pipeline_flows

    rel = pd.DataFrame({"week_ending": pd.to_datetime(["2026-01-09", "2026-01-16"]),
                        "release_at": pd.to_datetime(["2026-01-15 10:30", "2026-01-22 10:30"]).tz_localize(ET)})
    days = pd.date_range("2026-01-02", "2026-01-15", freq="D")  # gas days Fri 1/2 .. Thu 1/15 = two storage weeks
    flows = pd.DataFrame({"gas_day": days, "eia_region": "South Central", "net_injection_bcf": 1.0,
                          "available_at": (days + pd.Timedelta(days=1, hours=11)).tz_localize(ET)})
    flows.loc[flows["gas_day"] == "2026-01-12", "available_at"] = pd.Timestamp("2026-03-01", tz=ET)  # re-posted late
    wk = weekly_pipeline_flows(flows, rel).set_index("week_ending")
    assert wk.loc["2026-01-09", "flow_south_central_bcf"] == 7.0  # Fri 1/2 .. Thu 1/8, all on time
    assert "2026-01-16" not in wk.index                            # contains the late day -> no value


def test_power_burn_week_is_fri_to_thu_and_needs_all_days():
    from natgas.features import weekly_power_burn

    days = pd.date_range("2025-09-26", "2026-10-15", freq="D")  # starts on a Friday
    p = pd.DataFrame({"date": days, "region": "US48", "gas_burn_bcf": 5.0,
                      "available_at": (days + pd.Timedelta(days=2)).tz_localize(ET)})
    p = p[p["date"] != "2026-10-07"]  # one missing day
    wk = weekly_power_burn(p).set_index("week_ending")
    assert wk.loc["2026-10-02", "power_burn_bcf"] == 35.0          # Fri 9/25 .. Thu 10/1
    assert wk.loc["2026-10-02", "power_burn_yoy_bcf"] == 0.0
    assert np.isnan(wk.loc["2026-10-09", "power_burn_bcf"])        # Fri 10/2 .. Thu 10/8 with 10/7 missing


def test_steo_uses_the_latest_release_before_the_report_only():
    from natgas.features import steo_features

    def release(month, avail, prod):
        months = pd.date_range("2025-01-01", "2026-12-01", freq="MS")
        return pd.DataFrame({"release_month": pd.Timestamp(month), "month": months, "series": "dry_production",
                             "value_bcfd": prod, "available_at": pd.Timestamp(avail, tz=ET)})
    vint = pd.concat([release("2026-09-01", "2026-09-10", 100.0), release("2026-10-01", "2026-10-14", 110.0)])
    t = pd.DataFrame({"week_ending": pd.to_datetime(["2026-10-09", "2026-10-16"]),
                      "release_at": pd.to_datetime(["2026-10-15 10:30", "2026-10-22 10:30"]).tz_localize(ET)})
    out = steo_features(t, vint).set_index("week_ending")
    assert out.loc["2026-10-09", "steo_dry_production"] == 110.0  # Oct release (avail 10/14) beats the 10/15 report
    assert out.loc["2026-10-09", "steo_dry_production_yoy"] == 0.0
    late = vint.copy()
    late.loc[late["release_month"] == "2026-10-01", "available_at"] = pd.Timestamp("2026-10-15 10:30", tz=ET)
    out = steo_features(t, late).set_index("week_ending")
    assert out.loc["2026-10-09", "steo_dry_production"] == 100.0  # published AT the release: not usable


def test_ablation_ladder_is_cumulative_and_reports_leftovers(caplog):
    from natgas.ablation import ladder_columns

    cols = ["hdd_l48", "prev_change_bcf", "woy_sin", "flow_south_central_bcf", "power_burn_bcf", "steo_power", "mystery"]
    steps = ladder_columns(cols)
    assert [len(c) for _, c in steps] == [3, 4, 5, 6]          # each step keeps everything before it
    assert steps[-1][1][-1] == "steo_power"
    assert "mystery" in caplog.text                           # an ungrouped feature is called out, not hidden

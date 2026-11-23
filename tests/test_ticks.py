"""Tick-level reaction: baseline, horizon prices, contract choice, surprise join."""
import numpy as np
import pandas as pd

from natgas.ticks import (attach_surprise, choose_contract, last_trade_at, next_aggressor_fill, price_break_start,
                          price_path, reaction_curve, reaction_start)

ET = "America/New_York"


def _trades(event_id, rows):
    """rows: (seconds from release, price, size)."""
    t = pd.DataFrame(rows, columns=["t_rel_s", "price", "size"])
    return t.assign(event_id=event_id, sequence=np.arange(len(t)))


def test_baseline_is_pre_release_vwap_and_horizon_uses_last_trade_at_or_before():
    t = _trades("2024-01-04", [(-200, 2.00, 1), (-10, 3.00, 3), (0.3, 3.30, 1), (1.0, 3.60, 1), (5.0, 3.90, 1)])
    p = price_path(t, horizons=(0.1, 0.5, 1, 2)).iloc[0]
    assert p.baseline == 2.75 and p.last_pre == 3.00            # (2*1 + 3*3) / 4
    assert p["ret_0.1s"] == 0.0                                  # nothing traded yet after the release
    assert np.isclose(p["ret_0.5s"], 100 * np.log(3.30 / 2.75))
    assert np.isclose(p["ret_1s"], 100 * np.log(3.60 / 2.75))   # a trade exactly at +1 s counts
    assert np.isclose(p["ret_2s"], 100 * np.log(3.60 / 2.75))


def test_event_without_pre_release_trades_is_skipped():
    assert price_path(_trades("2024-01-04", [(0.5, 3.0, 1)])).empty


def test_second_month_only_when_it_out_traded_the_front_before_release():
    c0 = pd.concat([_trades("a", [(-5, 3.0, 10), (1, 3.0, 99)]), _trades("b", [(-5, 3.0, 1)])])
    c1 = pd.concat([_trades("a", [(-5, 3.1, 5)]), _trades("b", [(-5, 3.1, 50), (-1, 3.1, 50)])])
    pick = choose_contract({"c0": c0, "c1": c1})
    assert pick["a"] == "c0" and pick["b"] == "c1"   # post-release volume (99) is never used


def test_double_release_has_no_single_surprise():
    rel = pd.to_datetime(["2023-11-16 10:30", "2023-11-16 10:30", "2023-11-22 12:00"]).tz_localize(ET)
    cons = pd.DataFrame({"week_ending": pd.to_datetime(["2023-11-03", "2023-11-10", "2023-11-17"]),
                         "release_at": rel, "surprise": [1.0, 18.0, -3.0]})
    path = pd.DataFrame({"event_id": ["2023-11-16", "2023-11-22"], "ret_1s": [0.1, 0.2]})
    assert attach_surprise(path, cons)["event_id"].tolist() == ["2023-11-22"]


def test_reaction_curve_recovers_known_slope():
    rng = np.random.default_rng(0)
    s = rng.normal(0, 10, 200)
    d = pd.DataFrame({"surprise": s, "ret_1s": -0.05 * s + rng.normal(0, 0.05, 200),
                      "ret_300s": -0.10 * s + rng.normal(0, 0.05, 200)})
    c = reaction_curve(d, horizons=(1, 300))
    assert np.isclose(c["coef"].iloc[0], -0.05, atol=0.005) and np.isclose(c["share_of_5m"].iloc[0], 0.5, atol=0.05)


def test_reaction_start_is_first_trade_of_the_burst_not_the_scheduled_time():
    quiet = [-3.0, -0.9, -0.5, 0.2]
    burst = [0.85 + i * 0.01 for i in range(8)]
    assert np.isclose(reaction_start(np.array(quiet + burst)), 0.85)
    assert np.isnan(reaction_start(np.array(quiet)))             # never bursts


def test_price_break_start_uses_the_price_before_the_window():
    t = np.array([-2.0, -0.5, 0.3, 0.7])
    p = np.array([3.000, 3.002, 3.004, 3.005])
    assert price_break_start(t, p) == 0.7                        # first trade 5 ticks from the -1 s price


def test_fills_are_strictly_after_the_decision_and_match_the_aggressor():
    t = np.array([0.5, 1.0, 1.2, 1.4])
    p = np.array([3.00, 3.01, 3.02, 3.03])
    side = np.array(["B", "B", "A", "B"])
    assert next_aggressor_fill(t, p, side, 1.0, "B") == 3.03     # the trade exactly at the decision time is too late
    assert next_aggressor_fill(t, p, side, 1.0, "A") == 3.02
    assert np.isnan(next_aggressor_fill(t, p, side, 1.4, "A"))
    assert last_trade_at(t, p, 1.1) == 3.01 and last_trade_at(t, p, 0.0) == 3.00

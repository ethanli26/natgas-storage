"""Price-reaction window: which two closes bracket each release."""
import numpy as np
import pandas as pd

from natgas.backtest import front_month_expiries, price_reaction_regression, reaction_window

ET = "America/New_York"


def _prices(start, end, series="nymex_c1"):
    days = pd.bdate_range(start, end)
    return pd.DataFrame({"date": days, "series": series, "price_usd_mmbtu": np.arange(len(days), dtype=float) + 2.0})


def _cal(*releases):
    rel = pd.to_datetime(list(releases)).tz_localize(ET)
    return pd.DataFrame({"week_ending": rel.tz_localize(None).normalize() - pd.Timedelta(days=6), "release_at": rel})


def test_futures_window_is_prior_close_to_release_day_close():
    w = reaction_window(_prices("2023-02-01", "2023-02-28"), _cal("2023-02-16 10:30")).iloc[0]
    assert w.date_before == pd.Timestamp("2023-02-15") and w.date_after == pd.Timestamp("2023-02-16")
    assert w.reaction == 1.0


def test_holiday_wednesday_release_uses_wednesday_close():
    w = reaction_window(_prices("2023-11-01", "2023-11-30"), _cal("2023-11-22 12:00")).iloc[0]  # Thanksgiving week
    assert w.date_before == pd.Timestamp("2023-11-21") and w.date_after == pd.Timestamp("2023-11-22")


def test_spot_window_shifts_one_day_after_release():
    w = reaction_window(_prices("2023-02-01", "2023-02-28", "hh_spot"), _cal("2023-02-16 10:30"), "hh_spot", after_offset=1).iloc[0]
    assert w.date_after == pd.Timestamp("2023-02-17")


def test_window_containing_contract_expiry_is_flagged():
    exp = front_month_expiries("2023-01-01", "2023-12-31")
    assert pd.Timestamp("2023-02-24") in exp  # March 2023 NG contract: 3 business days before 3/1
    w = reaction_window(_prices("2023-02-01", "2023-03-31"), _cal("2023-02-27 10:30", "2023-02-16 10:30"))
    assert w.set_index("date_after").loc["2023-02-27", "straddles_roll"]   # Fri 2/24 expiry -> Mon 2/27
    assert not w.set_index("date_after").loc["2023-02-16", "straddles_roll"]


def test_regression_recovers_a_negative_slope():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 8, 400)
    df = pd.DataFrame({"surprise": x, "reaction_pct": -0.25 * x + rng.normal(0, 1, 400)})
    r = price_reaction_regression(df, "surprise")
    assert abs(r.params["surprise"] + 0.25) < 0.03 and r.pvalues["surprise"] < 0.001


def test_intraday_uses_last_trade_before_release_and_flags_rolls():
    from natgas.backtest import intraday_reaction

    t = pd.date_range("2023-02-16 14:20", "2023-02-16 15:40", freq="1min", tz="UTC")  # 09:20-10:40 ET
    bars = pd.DataFrame({"series": "NG.c.0", "instrument_id": 1, "close": 3.0}, index=t)
    bars.loc[bars.index >= "2023-02-16 15:30", "close"] = 2.9   # the 10:30 ET bar and after: price drops
    cal = _cal("2023-02-16 10:30")
    r = intraday_reaction(bars, cal, horizons=(1, 5)).iloc[0]
    assert r.px_pre == 3.0 and r.px_1m == 2.9 and not r.roll       # pre = 10:29 bar; +1m = 10:30 bar close
    bars.loc[bars.index >= "2023-02-16 15:33", "instrument_id"] = 2  # contract changes 3 minutes in
    assert intraday_reaction(bars, cal, horizons=(1, 5)).iloc[0].roll

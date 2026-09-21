import pandas as pd
import pytest

from natgas.release_calendar import build_release_calendar, load_overrides, week_ending_for_release


def test_every_override_maps_to_a_plausible_storage_week(settings):
    ov = load_overrides(settings.release_overrides_file)
    assert (ov["week_ending"].dt.weekday == 4).all(), "week_ending must be a Friday"
    lag_days = (ov["release_at"].dt.tz_localize(None).dt.normalize() - ov["week_ending"]).dt.days
    # EIA has published between 5 (Wed) and 10 (Mon after Christmas) days after the week closes.
    assert lag_days.between(5, 10).all(), ov.assign(lag=lag_days)
    assert ov["week_ending"].is_unique


@pytest.mark.parametrize(
    "release, week_ending",
    [
        ("2025-11-26", "2025-11-21"),  # Thanksgiving -> Wednesday
        ("2025-12-29", "2025-12-19"),  # Christmas 2025 -> the following Monday
        ("2025-12-31", "2025-12-26"),  # New Year's -> Wednesday, same week as the Monday release
        ("2025-01-03", "2024-12-27"),  # Wednesday holiday -> Friday
        ("2025-09-18", "2025-09-12"),  # an ordinary Thursday
    ],
)
def test_week_ending_for_release(release, week_ending):
    assert week_ending_for_release(release) == pd.Timestamp(week_ending)


def test_default_release_is_thursday_1030_eastern():
    cal = build_release_calendar(["2026-09-11"])
    ts = cal.loc[0, "release_at"]
    assert ts == pd.Timestamp("2026-09-17 10:30", tz="America/New_York")
    assert not cal.loc[0, "is_holiday_shift"]


def test_holiday_override_is_applied(settings):
    cal = build_release_calendar(["2025-11-21", "2025-11-28"], load_overrides(settings.release_overrides_file))
    thanksgiving = cal.set_index("week_ending").loc[pd.Timestamp("2025-11-21")]
    assert thanksgiving["release_at"] == pd.Timestamp("2025-11-26 12:00", tz="America/New_York")
    assert thanksgiving["is_holiday_shift"]


def test_non_friday_week_is_rejected():
    with pytest.raises(ValueError, match="Friday"):
        build_release_calendar(["2026-09-10"])  # a Thursday

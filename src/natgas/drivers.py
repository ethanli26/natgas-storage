"""Driver registry: every data source in one place, how it enters the model, and what it measured.

One entry per source. ``prefixes`` are the feature-column prefixes the source produces;
``tests/test_drivers.py`` fails if a model feature isn't claimed by exactly one driver, so this
table can't drift from the code. The ablation ladder (``natgas.ablation``) is built from the
drivers with ``ablation_step`` set, in that order.

    python -m natgas.pipeline drivers      # prints the registry as a markdown table

``status``:
  model       a feature group in the current model
  benchmark   target or consensus: scoring only, never a feature (pit.assert_no_target_leak)
  backtest    used only to measure price reaction, never a feature
  live-only   fills gaps for the live brief; history unchanged
  dropped     tested walk-forward, no gain, removed (result kept here)
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Driver:
    name: str
    source: str
    access: str            # free API / free file / licensed (local only)
    frequency: str
    history: str
    point_in_time: str     # how available_at is set
    status: str
    prefixes: tuple[str, ...] = ()
    ablation_step: str | None = None
    measured: str = ""     # walk-forward result, see reports/ablation.md and README


DRIVERS: list[Driver] = [
    Driver("Weather (degree days)", "NOAA GHCN-Daily, 50 metro airports, population-weighted, gas days Fri-Thu; "
           "weekly totals, extreme day, last week's weather",
           "free API", "daily", "2009 on", "day + 3 days", "model",
           ("hdd_", "cdd_"), "weather + storage history + calendar",
           "base step: RMSE 14.9 with storage history and calendar; gas-day week alone cut 18.0 → 16.6 (XGBoost era)"),
    Driver("Storage history", "Bloomberg as-printed actual (+ EIA weekly for weeks the export lacks); EIA first-reported levels",
           "licensed (local) + free", "weekly", "2003 on (levels 2010 on)", "previous release time", "model",
           ("prev_change", "ly_change", "level_"), "weather + storage history + calendar"),
    Driver("Calendar", "week of year (sin/cos), holiday-week flag", "derived", "weekly", "all", "known in advance",
           "model", ("woy_", "holiday_"), "weather + storage history + calendar"),
    Driver("Pipeline storage flows", "Williams Transco public OAC CSV, POST cycle, 6 storage connections (South Central)",
           "free API", "daily", "2015 on", "row's own posting time; weeks with late re-posts blank", "model",
           ("flow_",), "+ Transco storage flows", "14.3 (from 14.9), DM p = 0.004"),
    Driver("Power burn", "EIA-930 daily gas-fired generation (EIA API), × 7.5 MMBtu/MWh",
           "free API", "daily", "2019 on", "day + 2 days (latest vintage; grid operators revise)", "model",
           ("power_",), "+ power burn (EIA-930)", "14.2 (from 14.3), DM p = 0.50; since 2019 13.7 → 13.6 (p = 0.62)"),
    Driver("EIA monthly outlook", "EIA STEO archive workbooks: production, net imports, LNG, sector demand, storage balance",
           "free file", "monthly (each release)", "2010 on (202 releases)", "EIA completion date + 7 days", "model",
           ("steo_",), "+ EIA monthly outlook (STEO)", "12.7 (from 14.2), DM p = 0.001"),
    Driver("Northern storage schedules", "Northern Natural Gas public OAC CSV, Final A.M. cycle, system-area storage "
           "(loc 467) net scheduled injection; Iowa/Kansas fields (Midwest, corr 0.90 with EIA Midwest change)",
           "free API", "daily", "2016-04 on", "report's own posting time (next morning); weeks with a missing or late "
           "day blank, forecast falls back to the frozen baseline", "model", ("nng_",), "+ Northern storage schedules",
           "official model with group penalties: 2019-26 11.70 vs baseline 12.24 (DM p = 0.01); Northern alone 11.88"),
    Driver("Live weather fill", "NOAA CPC population-weighted degree days", "free file", "daily", "current year",
           "used only for days after GHCN's last day", "live-only", (),
           measured="lets the brief forecast when GHCN runs 4+ days late"),
    Driver("Consensus and actual", "Bloomberg ECO survey median, high/low/avg/n, as-printed actual",
           "licensed (local)", "weekly", "2003 on", "survey before release; actual at release", "benchmark",
           ("consensus", "surprise", "survey"), measured="consensus is more accurate than the model"),
    Driver("Futures settles (daily)", "EIA NYMEX front/second month", "free API", "daily", "2009 to 2024-04-05",
           "next day", "backtest", (), measured="report-day move follows the surprise, but other news blurs it"),
    Driver("Futures 1-minute bars", "Databento NYMEX NG continuous front/second month, 14:00-18:00 UTC",
           "licensed (local)", "1 minute", "2010-06 on", "bar close", "backtest", (),
           measured="most of the move comes in the first minute; no drift after 5 minutes"),
    Driver("Futures ticks (trades)", "Databento NYMEX NG front/second month, every trade from release −5 to +5 min",
           "licensed (local)", "tick", "2019 on", "pre-release VWAP baseline", "backtest", (),
           measured="most of the first minute's move lands within about a second; no detectable pre-release leak"),
    Driver("Natural Gas Monthly supply", "EIA API dry production, LNG exports", "free API", "monthly", "2009 on",
           "month + 3 months", "dropped", ("prod_", "lng_"),
           measured="superseded by STEO (fresher, point-in-time); no loss"),
    Driver("Futures-price features", "Databento daily NG: front level, 2nd-front spread, 5/20-day returns",
           "licensed (local)", "daily", "2010-06 on", "close before release", "dropped", ("ng_",),
           measured="no gain (RMSE 15.6 → 15.6 with the XGBoost model; 2019+ 14.6 → 14.5)"),
]


def model_drivers() -> list[Driver]:
    return [d for d in DRIVERS if d.status == "model"]


def owner(column: str) -> list[Driver]:
    """Which drivers claim a feature column (by prefix)."""
    return [d for d in DRIVERS if any(column.startswith(p) for p in d.prefixes)]


def ladder() -> list[tuple[str, tuple[str, ...]]]:
    """Ablation steps in order, each with the prefixes it adds (drivers sharing a step are merged)."""
    steps: dict[str, tuple[str, ...]] = {}
    for d in model_drivers():
        if d.ablation_step:
            steps[d.ablation_step] = steps.get(d.ablation_step, ()) + d.prefixes
    return list(steps.items())


def markdown() -> str:
    cols = ["driver", "source", "access", "frequency", "history", "point-in-time rule", "status", "measured"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for d in DRIVERS:
        lines.append(f"| {d.name} | {d.source} | {d.access} | {d.frequency} | {d.history} | {d.point_in_time} | "
                     f"{d.status} | {d.measured} |")
    return "\n".join(lines)


def run(settings=None) -> str:
    text = markdown()
    print(text)
    return text

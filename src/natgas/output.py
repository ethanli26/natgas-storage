"""Stage 5: output. The weekly brief (reports/brief_<week_ending>.md).

One page for the next EIA storage report (or, if none is pending, the latest one):
  * the forecast: model, naive baselines, consensus when the survey is out, and the
    model's lean (model - consensus)
  * an honest track record: how the model and consensus have done walk-forward, and
    how often the model's lean has called the surprise direction
  * what a surprise has historically meant for price (backtest slope)
  * drivers in plain English (rule-based, comparing with the same week last year)
  * a data-status table: is every input complete and published before the release?

The model refuses to forecast a week whose weather is incomplete (model.REQUIRED_INPUTS);
the brief then says what is missing and when to re-run.

Optional LLM step (off by default; ``[llm] enabled`` in config) is not wired:
``build_llm_prompt`` / ``call_local_llm`` stay stubs. Anything an LLM writes must
only rephrase the facts below, never produce numbers.

LOOKAHEAD RISK: EIA's commentary for week t is published *with* the week-t number. A
pre-release brief may only quote commentary from week t-1 or earlier.
"""
from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from natgas import backtest
from natgas.config import Settings
from natgas.features import WEATHER_REGIONS, storage_week_ending
from natgas.model import REQUIRED_INPUTS
from natgas.release_calendar import ET

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# pieces
# ---------------------------------------------------------------------------
def pick_week(features: pd.DataFrame) -> pd.Series:
    """The earliest week not yet reported (target_source == 'pending'), else the latest week."""
    pending = features[features.get("target_source", pd.Series(dtype=str)) == "pending"]
    return (pending if len(pending) else features).sort_values("release_at").iloc[0 if len(pending) else -1]


def explain_drivers(row: pd.Series) -> list[str]:
    """Rule-based bullets: what this week's inputs say, mostly versus the same week last year."""
    out = []
    if pd.notna(row.get("hdd_l48_yoy")):
        h, c = row["hdd_l48_yoy"], row["cdd_l48_yoy"]
        if abs(h) >= abs(c):
            word = "colder" if h > 0 else "milder"
            out.append(f"Weather: {abs(h):.1f} more heating degree days than the same week last year ({word}) "
                       f"-> {'less injection / more withdrawal' if h > 0 else 'more injection / less withdrawal'}.")
        else:
            word = "hotter" if c > 0 else "cooler"
            out.append(f"Weather: {abs(c):.1f} {'more' if c > 0 else 'fewer'} cooling degree days than last year ({word}) "
                       f"-> {'more gas burned for power, smaller injection' if c > 0 else 'less power burn, bigger injection'}.")
        regions = {slug: row.get(f"hdd_{slug}", np.nan) + row.get(f"cdd_{slug}", np.nan)
                   for slug in WEATHER_REGIONS.values() if slug != "l48"}
        regions = {k: v for k, v in regions.items() if pd.notna(v)}
        if regions:
            top = max(regions, key=regions.get)
            out.append(f"Most weather-driven demand this week: {top.replace('_', ' ').title()} "
                       f"({regions[top]:.0f} total degree days).")
    if pd.notna(row.get("prev_change_bcf")):
        out.append(f"Last week's report: {row['prev_change_bcf']:+.0f} Bcf; same week last year: {row['ly_change_bcf']:+.0f} Bcf.")
    if pd.notna(row.get("level_prev_vs_5y_bcf")):
        v = row["level_prev_vs_5y_bcf"]
        out.append(f"Storage going in: {abs(v):.0f} Bcf {'above' if v > 0 else 'below'} the 5-year average "
                   f"({row['level_prev_vs_ly_bcf']:+.0f} Bcf vs last year).")
    if pd.notna(row.get("flow_south_central_bcf")):
        out.append(f"Transco storage points (South Central only) showed {row['flow_south_central_bcf']:+.1f} Bcf net injection "
                   "this week. One pipeline, a small slice of the region.")
    if pd.notna(row.get("nng_net_bcf")):
        out.append(f"Northern Natural Gas storage (Iowa/Kansas, scheduled, not metered) showed {row['nng_net_bcf']:+.1f} Bcf "
                   "net injection this week; it tracks the EIA Midwest change closely (corr 0.90).")
    if pd.notna(row.get("power_burn_bcf")):
        out.append(f"Gas burned for power (EIA-930): {row['power_burn_bcf']:.0f} Bcf this week "
                   f"({row['power_burn_yoy_bcf']:+.0f} vs the same week last year).")
    if pd.notna(row.get("steo_dry_production")):
        lng = f", LNG exports {row['steo_lng_exports']:.1f} Bcf/d" if pd.notna(row.get("steo_lng_exports")) else ""
        out.append(f"EIA's latest monthly outlook (STEO) for this month: dry production {row['steo_dry_production']:.1f} Bcf/d "
                   f"({row['steo_dry_production_yoy']:+.1f} y/y){lng}; EIA expects a net storage "
                   f"{'withdrawal' if row['steo_net_withdrawals'] > 0 else 'injection'} of "
                   f"{abs(row['steo_net_withdrawals']) * 7:.0f} Bcf per week on average.")
    return out


def data_status(row: pd.Series, daily_dd: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """One row per input group: latest timestamp used, complete?, published before the release?"""
    rel = row["release_at"]
    wk = daily_dd[(daily_dd["region"] == "Lower 48") & (storage_week_ending(daily_dd["date"]) == row["week_ending"])]
    n_days = int(wk["date"].nunique())
    rows = [{"input": "weather (gas days Fri-Thu)", "detail": f"{n_days}/7 days",
             "complete": n_days == 7, "as_of": wk["available_at"].max() if n_days else pd.NaT}]
    for name, col, val in [("last week's EIA print", "prev_change_available_at", "prev_change_bcf"),
                           ("storage level vs 5-yr", "level_available_at", "level_prev_vs_5y_bcf"),
                           ("gas burned for power (EIA-930)", "power_available_at", "power_burn_bcf"),
                           ("EIA monthly outlook (STEO)", "steo_available_at", "steo_dry_production"),
                           ("Transco storage flows", "flow_available_at", "flow_south_central_bcf"),
                           ("Northern storage schedules (else baseline)", "nng_available_at", "nng_net_bcf")]:
        rows.append({"input": name, "detail": "", "complete": pd.notna(row.get(val)), "as_of": row.get(col, pd.NaT)})
    st = pd.DataFrame(rows)
    st["before_release"] = st["as_of"].notna() & (st["as_of"] < rel)
    st["as_of"] = st["as_of"].map(lambda t: "" if pd.isna(t) else pd.Timestamp(t).tz_convert(ET).strftime("%Y-%m-%d %H:%M"))
    return st


def track_record(forecasts: pd.DataFrame, consensus: pd.DataFrame, prices: pd.DataFrame) -> dict:
    """Walk-forward RMSE (model, consensus), the model's direction hit rate, and the recent price slope."""
    d = forecasts.merge(consensus[["week_ending", "consensus"]], on="week_ending").dropna(
        subset=["actual_bcf", "model", "consensus"])
    rmse = lambda e: float(np.sqrt((e ** 2).mean()))  # noqa: E731
    dirn = backtest.direction_vs_consensus(d)
    w = backtest.reaction_window(prices, consensus[["week_ending", "release_at"]], "nymex_c1")
    w = w[~w["straddles_roll"]].merge(consensus[["week_ending", "surprise"]], on="week_ending")
    recent = w[w["week_ending"] >= "2015-01-01"]
    slope = float(backtest.price_reaction_regression(recent, "surprise").params["surprise"]) if len(recent) > 30 else np.nan
    return {"n": len(d), "start": d["week_ending"].min(), "end": d["week_ending"].max(),
            "rmse_model": rmse(d["actual_bcf"] - d["model"]), "rmse_consensus": rmse(d["actual_bcf"] - d["consensus"]),
            "hit_rate": dirn["hit_rate"], "hit_n": dirn["n"], "slope_pct_per_bcf": slope,
            "slope_n": len(recent)}


def render_brief(row: pd.Series, fc: pd.Series, consensus_now: float, drivers: list[str],
                 status: pd.DataFrame, record: dict, now: pd.Timestamp) -> str:
    """Markdown for the brief."""
    rel = row["release_at"].tz_convert(ET)
    pending = row.get("target_source") == "pending"
    gas_days = f"{(row['week_ending'] - pd.Timedelta(days=7)).date()} to {(row['week_ending'] - pd.Timedelta(days=1)).date()}"
    lines = [f"# Storage brief: week ending {row['week_ending'].date()}", "",
             f"EIA report {'due' if pending else 'released'} **{rel:%a %Y-%m-%d %H:%M} ET**. "
             f"Storage week = gas days {gas_days} (EIA snapshot Friday 9 a.m. CT). Brief generated {now:%Y-%m-%d %H:%M} ET.", ""]

    lines += ["## Forecast (Bcf, injection > 0)", ""]
    model_txt = f"**{fc['model']:+.0f}**" if pd.notna(fc.get("model")) else "not ready (inputs incomplete, see Data status)"
    cons_txt = f"{consensus_now:+.0f}" if pd.notna(consensus_now) else "not out yet (survey usually lands Wednesday; re-export from Bloomberg)"
    lines += ["| forecast | value |", "|---|---|",
              f"| model (official: Northern storage schedules + group-penalty ridge + XGBoost on residuals "
              f"+ recent-error correction, blind to consensus) | {model_txt} |",
              f"| frozen baseline (pre-Northern model) | "
              f"{f'{fc.baseline:+.0f}' if pd.notna(fc.get('baseline')) else 'n/a'} |",
              f"| consensus (survey median) | {cons_txt} |",
              f"| same week last year | {fc['naive_ly']:+.0f} |",
              f"| same week last year + trend | {fc['naive_trend']:+.0f} |"]
    if not pending and pd.notna(fc.get("actual_bcf")):
        lines.append(f"| **actual** | **{fc['actual_bcf']:+.0f}** |")
    if fc.get("model_source") == "fallback":
        lines += ["", "**Northern storage data missing or late for this week: the model line is the frozen baseline.**"]
    if pd.notna(fc.get("model")) and pd.notna(consensus_now):
        lean = fc["model"] - consensus_now
        lines += ["", f"Model lean vs consensus: **{lean:+.0f} Bcf** (model {'above' if lean > 0 else 'below'} the street)."]
    lines += [""]

    lines += ["## How much to trust this", "",
              f"- Walk-forward, {record['n']} weeks ({record['start'].date()} to {record['end'].date()}): "
              f"model RMSE {record['rmse_model']:.1f} Bcf vs consensus {record['rmse_consensus']:.1f} Bcf. "
              "Consensus is the better forecast.",
              f"- When the model disagrees with consensus it has called the surprise direction "
              f"{record['hit_rate']:.0%} of {record['hit_n']} weeks. **No better than a coin flip: do not trade the lean.**"]
    if pd.notna(record["slope_pct_per_bcf"]):
        lines.append(f"- Price context: each 1 Bcf of surprise has moved NYMEX front-month futures about "
                     f"{record['slope_pct_per_bcf']:+.2f}% on report day ({record['slope_n']} releases 2015 to 2024-03). "
                     f"A 10 Bcf bearish surprise is roughly {10 * record['slope_pct_per_bcf']:+.1f}%.")
    lines += [""]

    lines += ["## Drivers", ""] + [f"- {d}" for d in drivers] + [""]

    lines += ["## Data status", "", "| input | detail | complete | latest timestamp used (ET) | before release |",
              "|---|---|---|---|---|"]
    for _, r in status.iterrows():
        lines.append(f"| {r['input']} | {r['detail']} | {'yes' if r['complete'] else '**no**'} | {r['as_of']} | "
                     f"{'yes' if r['before_release'] else '**no**'} |")
    missing = status[~status["complete"]]
    if len(missing):
        lines += ["", f"Incomplete: {', '.join(missing['input'])}. Re-run `python -m natgas.pipeline all` once the data lands "
                      "(NOAA daily temperatures arrive about 3 days late)."]
    return "\n".join(lines) + "\n"


def build_llm_prompt(
    forecast_row: pd.Series, features_row: pd.Series, prior_commentary: str, prior_commentary_at: pd.Timestamp
) -> str:
    """Assemble the facts-only prompt. Must assert prior_commentary_at < forecast_row.release_at."""
    raise NotImplementedError("output.build_llm_prompt: optional step, not wired")


def call_local_llm(prompt: str, settings: Settings) -> str:
    """POST to Ollama (``settings.ollama_url``, model ``settings.llm_model``); return the text."""
    raise NotImplementedError("output.call_local_llm: optional step, not wired")


# ---------------------------------------------------------------------------
# stage entry point
# ---------------------------------------------------------------------------
def record_live_forecast(settings: Settings, row: pd.Series, fc: pd.Series, now: pd.Timestamp) -> Path | None:
    """Prospective record for a not-yet-released week: append to records/live_forecasts.csv and save the exact
    inputs (every feature value and its available_at) to records/<week_ending>/<stamp>.json. records/ is tracked
    in git, so each forecast is fixed before the number comes out. Returns the JSON path, or None if the week is
    already released or has no model forecast."""
    if pd.notna(fc.get("actual_bcf")) or pd.isna(fc.get("model")):
        return None
    root = settings.reports_dir.parent / "records"
    stamp = now.strftime("%Y%m%dT%H%M%S%z")
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=settings.reports_dir.parent, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = ""
    keep = ["model", "baseline", "model_source", "model_raw", "correction", "baseline_raw", "naive_ly", "naive_trend"]
    entry = {"week_ending": str(row["week_ending"].date()), "release_at": str(row["release_at"]),
             "generated_at": now.isoformat(), "code_commit": commit,
             **{k: (None if pd.isna(fc.get(k)) else (fc.get(k) if isinstance(fc.get(k), str) else float(fc.get(k))))
                for k in keep}}
    inputs = {c: (None if pd.isna(v) else (str(v) if isinstance(v, pd.Timestamp) else float(v)))
              for c, v in row.items() if c not in ("week_ending", "release_at", "target_bcf", "target_source")}
    week_dir = root / entry["week_ending"]
    week_dir.mkdir(parents=True, exist_ok=True)
    path = week_dir / f"{stamp}.json"
    path.write_text(json.dumps({**entry, "inputs": inputs}, indent=1, sort_keys=True))
    log_path = root / "live_forecasts.csv"
    pd.DataFrame([entry]).to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
    log.info("recorded live forecast %s (%+.1f Bcf) -> %s", entry["week_ending"], entry["model"], path)
    return path


def run(settings: Settings, now: pd.Timestamp | None = None) -> str:
    """Write reports/brief_<week_ending>.md and return its text."""
    d = settings.processed_dir
    now = now or pd.Timestamp.now(tz=ET)
    features = pd.read_parquet(d / "features_weekly.parquet")
    forecasts = pd.read_parquet(d / "forecasts.parquet")
    consensus = pd.read_parquet(d / "consensus_weekly.parquet")
    schedule = pd.read_parquet(d / "release_schedule.parquet") if (d / "release_schedule.parquet").exists() else None

    row = pick_week(features)
    fc = forecasts.set_index("week_ending").loc[row["week_ending"]]
    cons = consensus.set_index("week_ending")["consensus"]
    consensus_now = cons.get(row["week_ending"], np.nan)
    if pd.isna(consensus_now) and schedule is not None:
        consensus_now = schedule.set_index("week_ending")["consensus"].get(row["week_ending"], np.nan)

    text = render_brief(
        row, fc, consensus_now, explain_drivers(row),
        data_status(row, pd.read_parquet(d / "noaa_degree_days_daily.parquet"), now),
        track_record(forecasts, consensus, pd.read_parquet(d / "eia_henry_hub_daily.parquet")), now,
    )
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    path = settings.reports_dir / f"brief_{row['week_ending'].date()}.md"
    path.write_text(text)
    log.info("wrote %s", path.relative_to(settings.reports_dir.parent))
    if any(row.get(c) is None or pd.isna(row.get(c)) for c in REQUIRED_INPUTS):
        log.warning("brief written without a model forecast: required inputs missing")
    record_live_forecast(settings, row, fc, now)
    return text

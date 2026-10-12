"""Driver ablation: what each data source adds, measured the same way every time.

    python -m natgas.pipeline ablation        # ~15 min; writes reports/ablation.md and reports/ablation.csv

A ladder of feature sets, each one adding a driver to the previous step. Every step
is the same walk-forward XGBoost (model.walk_forward_forecast: retrained weekly on
reports released before the test week) and every step is scored on the SAME weeks,
so differences come from the features alone. Consensus is scored on those weeks too.

Two windows: all scored weeks, and 2019 on (every driver exists from 2019; earlier
weeks see NaN for the newer drivers, which XGBoost handles as missing).

Not in the ladder (they change definitions, not features, or were one-off tests),
see README: the storage-week definition (Sat-Fri -> gas days Fri-Thu), and the
Databento futures-price features (tested 2026-10-12, no gain, dropped).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from natgas import model
from natgas.backtest import _fmt_table, diebold_mariano
from natgas.config import Settings
from natgas.features import feature_columns

log = logging.getLogger(__name__)

# (step label, predicate on a feature name). Each step adds its group to every earlier one.
LADDER = [
    ("weather + storage history + calendar",
     lambda c: c.startswith(("hdd_", "cdd_", "prev_change", "ly_change", "level_", "woy_"))),
    ("+ Transco storage flows", lambda c: c.startswith("flow_")),
    ("+ power burn (EIA-930)", lambda c: c.startswith("power_")),
    ("+ EIA monthly outlook (STEO)", lambda c: c.startswith("steo_")),
]
WINDOWS = {"all weeks": None, "2019 on": "2019-01-01"}


def ladder_columns(cols: list[str]) -> list[tuple[str, list[str]]]:
    """Cumulative feature lists for each ladder step; any column not in a group is reported, not silently used."""
    steps, used = [], []
    for label, pred in LADDER:
        used = used + [c for c in cols if pred(c) and c not in used]
        steps.append((label, list(used)))
    leftover = sorted(set(cols) - set(used))
    if leftover:
        log.warning("features not in any ablation group (excluded from the ladder): %s", leftover)
    return steps


def score(d: pd.DataFrame, col: str) -> dict:
    """RMSE overall / summer / winter and direction hit rate vs consensus, for forecast column ``col``."""
    e = d["target_bcf"] - d[col]
    winter = d["week_ending"].dt.month.isin([11, 12, 1, 2, 3])
    rmse = lambda m: float(np.sqrt((e[m] ** 2).mean()))  # noqa: E731
    out = {"n": len(d), "rmse": rmse(e.index == e.index), "summer": rmse(~winter), "winter": rmse(winter)}
    if col != "consensus":
        lean, sur = d[col] - d["consensus"], d["target_bcf"] - d["consensus"]
        m = (lean != 0) & (sur != 0)
        out["direction"] = float((np.sign(lean[m]) == np.sign(sur[m])).mean())
    return out


def run(settings: Settings) -> pd.DataFrame:
    d = settings.processed_dir
    f = pd.read_parquet(d / "features_weekly.parquet")
    cons = pd.read_parquet(d / "consensus_weekly.parquet")[["week_ending", "consensus"]]
    steps = ladder_columns(feature_columns(f))

    preds = f[["week_ending", "target_bcf"]].merge(cons, on="week_ending")
    for label, cols in steps:
        log.info("ablation: %s (%d features)", label, len(cols))
        wf = model.walk_forward_forecast(f, cols, settings.min_train_weeks)
        preds = preds.merge(wf[["week_ending", "gbm"]].rename(columns={"gbm": label}), on="week_ending", how="left")
    labels = [s[0] for s in steps]
    preds = preds.dropna(subset=["target_bcf", "consensus", *labels])

    rows = []
    for wname, start in WINDOWS.items():
        w = preds if start is None else preds[preds["week_ending"] >= start]
        prev = None
        for label in [*labels, "consensus"]:
            r = {"window": wname, "step": label, **score(w, label)}
            if prev is not None and label != "consensus":  # is this step's gain real? (DM test vs the step before)
                dm = diebold_mariano(w["target_bcf"] - w[label], w["target_bcf"] - w[prev])
                r["dm_p_vs_prev"] = dm["p"]
            prev = label if label != "consensus" else prev
            rows.append(r)
    table = pd.DataFrame(rows)

    shown = table.copy()
    shown["direction"] = shown["direction"].map(lambda v: "" if pd.isna(v) else f"{v:.1%}")
    shown["dm_p_vs_prev"] = shown["dm_p_vs_prev"].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    md = ["# Driver ablation", "",
          "Walk-forward XGBoost, retrained weekly, each step adds one data source to the step before. All steps "
          "scored on the same weeks. RMSE in Bcf. `direction` = how often the model's lean vs consensus called the "
          "surprise sign. `dm_p_vs_prev` = Diebold-Mariano p-value of this step vs the previous one (squared error, "
          "Newey-West): small means the gain is unlikely to be luck.", ""]
    for wname in WINDOWS:
        sub = shown[shown["window"] == wname].drop(columns="window")
        md += [f"## {wname} ({int(sub['n'].iloc[0])} weeks)", "", _fmt_table(sub.drop(columns="n")), ""]
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    (settings.reports_dir / "ablation.md").write_text("\n".join(md))
    table.to_csv(settings.reports_dir / "ablation.csv", index=False)
    log.info("wrote reports/ablation.md and reports/ablation.csv")
    return table

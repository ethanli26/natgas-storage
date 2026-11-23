"""Tick follow-ups: pre-release leakage, when the market actually reacts, and whether the follow-through is tradable.

Needs the local Databento trades (scripts/databento_event_ticks.py) and the consensus table. Writes
reports/tick_followups.md, which is gitignored because the surprise comes from licensed Bloomberg data.

    python scripts/tick_followups.py

Sign convention: surprise > 0 is bearish, so a negative coefficient means price moved with the surprise.
Trade test: one contract ($10 per tick), fills cross the spread via aggressor-flagged trades, no fees. There are no
quotes in this data, so queue position and size are not modelled.
"""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from natgas import ticks
from natgas.backtest import _fmt_table, price_reaction_regression
from natgas.config import load_settings

PRE_WINDOWS = (300, 60, 10, 1, 0.1)
DELAYS = (0.1, 0.25, 0.5, 1, 2, 5)
GRID_DELAYS, GRID_EXITS, GRID_THRESHOLDS = (0.5, 1, 2, 5), (10, 30, 60, 120), (0, 5, 10)
PERIODS = (("2019", "2021"), ("2022", "2024"), ("2025", "2026"))
BASE_DELAY, BASE_EXIT, BASE_THRESHOLD = 1, 60, 5
USD_PER_DOLLAR_MOVE = 10_000
SEED = 20261122


def worst_price(t, p, h, trade_sign, fallback):
    """Worst trade in the 250 ms after h for a buy (+1) or sell (-1)."""
    w = p[(t > h) & (t <= h + 0.25)]
    return fallback if not len(w) else (w.max() if trade_sign > 0 else w.min())


def trade_usd(t, p, side, start, delay, exit_s, sign):
    entry = ticks.next_aggressor_fill(t, p, side, start + delay, "B" if sign > 0 else "A")
    out = ticks.next_aggressor_fill(t, p, side, start + exit_s, "A" if sign > 0 else "B")
    return entry, out, sign * (out - entry) * USD_PER_DOLLAR_MOVE


def event_table(trades: pd.DataFrame, surprise: pd.Series) -> pd.DataFrame:
    rows = []
    for ev, g in trades[trades["event_id"].isin(surprise.index)].groupby("event_id", sort=False):
        t, p, side = g["t_rel_s"].to_numpy(), g["price"].to_numpy(), g["side"].to_numpy()
        if not (t < 0).any():
            continue
        last_pre = p[t < 0][-1]
        start, brk = ticks.reaction_start(t), ticks.price_break_start(t, p)
        r = {"event_id": ev, "year": ev[:4], "surprise": surprise[ev], "start": start, "start_break": brk}
        for w in PRE_WINDOWS:
            r[f"pre_{w:g}"] = 100 * np.log(last_pre / ticks.last_trade_at(t, p, -w))
        for name, o in (("m", start), ("b", brk)):
            if np.isnan(o):
                continue
            ref = ticks.last_trade_at(t, p, o - 1e-6) if (t < o).any() else last_pre
            end = ticks.last_trade_at(t, p, o + 60)
            for dl in DELAYS:
                at = ticks.last_trade_at(t, p, o + dl)
                r[f"{name}_react_{dl:g}"] = 100 * np.log(at / ref)
                r[f"{name}_onward_{dl:g}"] = 100 * np.log(end / at)
        r["fade_60_300"] = 100 * np.log(ticks.last_trade_at(t, p, 300) / ticks.last_trade_at(t, p, 60))
        if surprise[ev] != 0 and not np.isnan(start):
            sign = -1 if surprise[ev] > 0 else 1
            for dl, ex in product(GRID_DELAYS, GRID_EXITS):
                entry, out, usd = trade_usd(t, p, side, start, dl, ex, sign)
                r[f"usd_{dl:g}_{ex:g}"] = usd
                if (dl, ex) == (BASE_DELAY, BASE_EXIT):
                    r["worst_usd"] = sign * (worst_price(t, p, start + ex, -sign, out)
                                             - worst_price(t, p, start + dl, sign, entry)) * USD_PER_DOLLAR_MOVE
        rows.append(r)
    x = pd.DataFrame(rows)
    x["period"] = np.select([x["year"] <= "2021", x["year"] <= "2024"], ["2019-2021", "2022-2024"], "2025-2026")
    return x


def mean_t(v) -> tuple[int, float, float]:
    v = pd.Series(v).dropna()
    return len(v), v.mean(), v.mean() / (v.std() / np.sqrt(len(v))) if len(v) > 2 else np.nan


def reg(d, y, x="surprise"):
    m = price_reaction_regression(d, x, y)
    return m.params[x], m.tvalues[x], m.pvalues[x], m.rsquared


def leakage_section(x: pd.DataFrame) -> list[str]:
    rows = []
    for w in PRE_WINDOWS:
        c = f"pre_{w:g}"
        coef, tv, pv, r2 = reg(x, c)
        nz = x[(x[c] != 0) & (x["surprise"] != 0)]
        hit = int((np.sign(nz[c]) == -np.sign(nz["surprise"])).sum())
        rows.append({"window before release": f"{w:g} s", "coef %/Bcf": f"{coef:+.4f}", "t": f"{tv:+.2f}", "p": f"{pv:.3f}",
                     "R2": f"{r2:.3f}", "moved with surprise": f"{hit}/{len(nz)} ({hit / max(len(nz), 1):.1%})"})
    return ["## 1. Pre-release leakage", "", _fmt_table(pd.DataFrame(rows)), "",
            f"Bonferroni bar for {len(PRE_WINDOWS)} windows: p < {0.05 / len(PRE_WINDOWS):.3f}.", ""]


def start_section(x: pd.DataFrame) -> list[str]:
    rows = []
    for per, g in [("all", x), *x.groupby("period")]:
        v = g["start"].dropna()
        rows.append({"period": per, "n": str(len(v)), "median s": f"{v.median():.3f}", "p90 s": f"{v.quantile(.9):.2f}",
                     "later than 0.5 s": f"{(v > .5).mean():.1%}", "later than 1 s": f"{(v > 1).mean():.1%}",
                     "before 10:30:00": f"{(v < 0).mean():.1%}"})
    return ["## 2. When the market actually reacts (seconds after the scheduled time)", "",
            "Start = first trade from -1 s with at least 8 trades in the next 100 ms.", "",
            _fmt_table(pd.DataFrame(rows)), "",
            f"Price-break definition (5 ticks from the -1 s price), median by period: "
            + ", ".join(f"{p} {g['start_break'].median():.3f}" for p, g in x.groupby("period")) + ".", ""]


def reaction_section(x: pd.DataFrame) -> list[str]:
    rows = []
    for dl in DELAYS:
        a, _, _, r2 = reg(x, f"m_react_{dl:g}")
        b, tv, pv, _ = reg(x, f"m_onward_{dl:g}")
        rows.append({"after start": f"{dl:g} s", "reaction %/Bcf": f"{a:+.4f}", "R2": f"{r2:.3f}",
                     "share of 60 s move": f"{a / (a + b):.0%}", "still to come by 60 s": f"{b:+.4f}", "t": f"{tv:+.2f}",
                     "p": f"{pv:.3f}"})
    by = [f"{p} {reg(g, 'm_onward_0.5')[0]:+.4f} (t {reg(g, 'm_onward_0.5')[1]:+.2f})" for p, g in x.groupby("period")]
    fade = reg(x, "fade_60_300")
    brk = reg(x, "b_onward_0.5")
    return ["## 3. Reaction measured from the actual start", "", _fmt_table(pd.DataFrame(rows)), "",
            f"- Still to come from +0.5 s to +60 s, by period: {'; '.join(by)}.",
            f"- Same measure with the price-break start: {brk[0]:+.4f} (t {brk[1]:+.2f}).",
            f"- From 60 s to 5 min on the scheduled clock: {fade[0]:+.4f} (t {fade[1]:+.2f}), a partial fade.", ""]


def trade_section(x: pd.DataFrame) -> list[str]:
    col = f"usd_{BASE_DELAY:g}_{BASE_EXIT:g}"
    base = x[x["surprise"].abs() >= BASE_THRESHOLD]
    u = base[col].dropna().sort_values(ascending=False)
    rng = np.random.default_rng(SEED)
    boot = [rng.choice(u.to_numpy(), len(u)).mean() for _ in range(10_000)]
    out = ["## 4. Can the follow-through be traded?", "",
           f"Rule: |surprise| >= {BASE_THRESHOLD} Bcf, enter {BASE_DELAY} s after the start in the surprise's direction, exit at "
           f"+{BASE_EXIT} s. Before fees.", "",
           f"- {len(u)} trades: mean ${u.mean():.0f}, median ${u.median():.0f}, win {(u > 0).mean():.1%}, "
           f"bootstrap 95% CI ${np.percentile(boot, 2.5):.0f} to ${np.percentile(boot, 97.5):.0f}."]
    for k in (5, 10):
        n, m, tv = mean_t(u.iloc[k:])
        out.append(f"- Without the best {k}: mean ${m:.0f} (t {tv:+.2f}); those trades are {u.iloc[:k].sum() / u.sum():.0%} of profit.")
    _, m, tv = mean_t(base["worst_usd"])
    out.append(f"- Worst price in the 250 ms after each decision: mean ${m:.0f} (t {tv:+.2f}).")
    slip = [{"extra round-trip ticks": str(k), "mean $": f"{mean_t(u - 10 * k)[1]:.0f}", "t": f"{mean_t(u - 10 * k)[2]:+.2f}"}
            for k in (0, 2, 5, 8, 10)]
    years = [{"year": y, "n": str(mean_t(g[col])[0]), "mean $": f"{mean_t(g[col])[1]:.0f}", "t": f"{mean_t(g[col])[2]:+.2f}"}
             for y, g in base.groupby("year")]
    train, test = x[x["year"] <= "2022"], x[x["year"] >= "2023"]
    grid = []
    for dl, ex, th in product(GRID_DELAYS, GRID_EXITS, GRID_THRESHOLDS):
        c = f"usd_{dl:g}_{ex:g}"
        a, b = mean_t(train[train["surprise"].abs() >= th][c]), mean_t(test[test["surprise"].abs() >= th][c])
        grid.append({"delay": dl, "exit": ex, "thr": th, "n_tr": a[0], "m_tr": a[1], "t_tr": a[2], "n_te": b[0], "m_te": b[1], "t_te": b[2]})
    g = pd.DataFrame(grid)
    best = g[g["n_tr"] >= 30].sort_values("t_tr", ascending=False).iloc[0]
    out += ["", _fmt_table(pd.DataFrame(slip)), "", _fmt_table(pd.DataFrame(years)), "",
            f"**Rule chosen on 2019-2022, scored on 2023-2026:** delay {best['delay']:g} s, exit {best['exit']:g} s, |surprise| >= "
            f"{best['thr']:g}. Train ${best['m_tr']:.0f} (t {best['t_tr']:+.2f}, n {int(best['n_tr'])}); test ${best['m_te']:.0f} "
            f"(t {best['t_te']:+.2f}, n {int(best['n_te'])}).", ""]
    return out


def main() -> None:
    settings = load_settings()
    trades = ticks.load(settings.raw_dir).sort_values(["event_id", "t_rel_s", "sequence"])
    consensus = pd.read_parquet(settings.processed_dir / "consensus_weekly.parquet")
    d = ticks.attach_surprise(ticks.price_path(trades), consensus)
    x = event_table(trades, d.set_index("event_id")["surprise"])
    lines = ["# Tick follow-ups: leakage, reaction start, follow-through", "",
             f"{len(x)} releases, {x['event_id'].min()} to {x['event_id'].max()}. NYMEX NG trades (Databento), release -5 to +5 min.", "",
             *leakage_section(x), *start_section(x), *reaction_section(x), *trade_section(x)]
    path = settings.reports_dir / "tick_followups.md"
    path.write_text("\n".join(lines))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

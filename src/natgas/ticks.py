"""Tick-level price reaction: how fast NG futures price the storage surprise, from local Databento trades.
Baseline is the pre-release VWAP; the contract is chosen from pre-release volume only."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from natgas.backtest import _fmt_table, price_reaction_regression

log = logging.getLogger(__name__)

HORIZONS_S = (0.1, 0.5, 1, 2, 5, 10, 30, 60, 300)
PRE_S = 300


def tick_path(raw_dir: Path, contract: str) -> Path:
    return raw_dir / "databento" / f"ng_{contract}_trades_eia_windows.parquet"


def _label(h: float) -> str:
    return f"{h:g}s"


def last_trade_at(t: np.ndarray, p: np.ndarray, h: float) -> float:
    """Price of the last trade at or before ``h`` (the first trade if none has happened yet). ``t`` is sorted."""
    return p[max(np.searchsorted(t, h, side="right") - 1, 0)]


def next_aggressor_fill(t: np.ndarray, p: np.ndarray, side: np.ndarray, h: float, want: str) -> float:
    """Price of the first trade after ``h`` initiated by ``want`` ("B" or "A"), else NaN. No size, queue or fees."""
    idx = np.flatnonzero((t > h) & (side == want))
    return p[idx[0]] if len(idx) else np.nan


def reaction_start(t: np.ndarray, min_trades: int = 8, window_s: float = 0.1, earliest: float = -1.0,
                   latest: float = 60.0) -> float:
    """When the market actually reacted: the first trade in [earliest, latest] followed by a burst of at least
    ``min_trades`` trades (itself included) within ``window_s``. Known ``window_s`` after the returned time."""
    idx = np.flatnonzero((t >= earliest) & (t <= latest))
    if not len(idx):
        return np.nan
    ends = np.searchsorted(t, t[idx] + window_s, side="right")
    hit = np.flatnonzero(ends - idx >= min_trades)
    return t[idx[hit[0]]] if len(hit) else np.nan


def price_break_start(t: np.ndarray, p: np.ndarray, move: float = 0.005, earliest: float = -1.0,
                      latest: float = 60.0) -> float:
    """Alternative start: the first trade after ``earliest`` at least ``move`` dollars from the price at ``earliest``."""
    ref = last_trade_at(t, p, earliest)
    idx = np.flatnonzero((t > earliest) & (t <= latest) & (np.abs(p - ref) >= move - 1e-9))
    return t[idx[0]] if len(idx) else np.nan


def choose_contract(trades: dict[str, pd.DataFrame]) -> pd.Series:
    """event_id -> contract with the most pre-release volume (c0 wins ties and is the default)."""
    vol = pd.DataFrame({c: t[t["t_rel_s"] < 0].groupby("event_id")["size"].sum() for c, t in trades.items()}).fillna(0)
    best = vol.idxmax(axis=1)
    if "c0" in vol:
        best[vol["c0"] >= vol.max(axis=1)] = "c0"
    return best


def price_path(trades: pd.DataFrame, horizons=HORIZONS_S) -> pd.DataFrame:
    """One row per event: baseline (pre-release VWAP), last pre-release trade, price and return at each horizon."""
    rows = []
    for ev, g in trades.sort_values(["event_id", "t_rel_s", "sequence"]).groupby("event_id", sort=False):
        pre = g[(g["t_rel_s"] >= -PRE_S) & (g["t_rel_s"] < 0)]
        if pre.empty:
            continue
        base = float(np.average(pre["price"], weights=pre["size"]))
        t, px = g["t_rel_s"].to_numpy(), g["price"].to_numpy()
        row = {"event_id": ev, "baseline": base, "last_pre": float(pre["price"].iloc[-1]),
               "n_pre": len(pre), "n_post": int((g["t_rel_s"] >= 0).sum())}
        for h in horizons:
            i = np.searchsorted(t, h, side="right") - 1          # last trade at or before release + h
            p = px[i] if i >= 0 and t[i] >= 0 else base          # nothing after the release yet -> unchanged
            row[f"ret_{_label(h)}"] = 100 * np.log(p / base)
        rows.append(row)
    return pd.DataFrame(rows)


def attach_surprise(path: pd.DataFrame, consensus: pd.DataFrame) -> pd.DataFrame:
    """Join on release date (ET). Releases that carried two storage weeks (2023-11-16) have no single
    surprise and are dropped."""
    c = consensus.assign(event_id=consensus["release_at"].dt.strftime("%Y-%m-%d"))
    c = c[~c["event_id"].duplicated(keep=False)]
    return path.merge(c[["event_id", "week_ending", "surprise"]], on="event_id").dropna(subset=["surprise"])


def reaction_curve(d: pd.DataFrame, horizons=HORIZONS_S) -> pd.DataFrame:
    """Regression of the move on the surprise at each horizon (HC3 errors, as elsewhere in the backtest)."""
    rows = []
    for h in horizons:
        col = f"ret_{_label(h)}"
        r = price_reaction_regression(d, "surprise", col)
        rows.append({"after": _label(h), "n": int(r.nobs), "coef": float(r.params["surprise"]),
                     "se": float(r.bse["surprise"]), "t": float(r.tvalues["surprise"]), "r2": float(r.rsquared),
                     "median_abs_move": float(d[col].abs().median())})
    out = pd.DataFrame(rows)
    out["share_of_5m"] = out["coef"] / out["coef"].iloc[-1]
    return out


def time_to_price_in(curve: pd.DataFrame, share: float = 0.9) -> str:
    """First horizon whose coefficient reaches ``share`` of the final (5-minute) one."""
    hit = curve[curve["share_of_5m"] >= share]
    return hit["after"].iloc[0] if len(hit) else "not within 5 min"


def load(raw_dir: Path) -> pd.DataFrame:
    """Trades for each event from the chosen contract, with a ``contract`` column."""
    trades = {c: pd.read_parquet(tick_path(raw_dir, c)) for c in ("c0", "c1") if tick_path(raw_dir, c).exists()}
    pick = choose_contract(trades)
    parts = [t[t["event_id"].map(pick) == c].assign(contract=c) for c, t in trades.items()]
    return pd.concat(parts, ignore_index=True)


def tick_report(trades: pd.DataFrame, consensus: pd.DataFrame) -> str:
    """Markdown section for reports/backtest_price_reaction.md."""
    path = price_path(trades)
    d = attach_surprise(path, consensus)
    curve = reaction_curve(d)
    used = trades.groupby("event_id")["contract"].first().reindex(d["event_id"])
    tab = curve.drop(columns="se").assign(coef=curve["coef"].map(lambda v: f"{v:+.3f}"), t=curve["t"].round(1),
                       r2=curve["r2"].map(lambda v: f"{v:.3f}"),
                       median_abs_move=curve["median_abs_move"].map(lambda v: f"{v:.2f}"),
                       share_of_5m=curve["share_of_5m"].map(lambda v: f"{v:.0%}"))
    tab.columns = ["after release", "n", "coef_pct_per_bcf", "t", "r2", "median |move| %", "share of 5-min effect"]

    # check against the 1-minute-bar section: last pre-release trade as the base, move at +60 s
    chk = price_reaction_regression(d.assign(r=d["ret_60s"] + 100 * np.log(d["baseline"] / d["last_pre"])), "surprise", "r")
    periods = []
    for lo, hi in (("2019", "2021"), ("2022", "2024"), ("2025", "2026")):
        sub = d[(d["event_id"] >= lo) & (d["event_id"] < str(int(hi) + 1))]
        if len(sub) > 20:
            periods.append(f"{lo}-{hi}: {time_to_price_in(reaction_curve(sub))} (n {len(sub)})")
    return "\n".join([
        "## Tick level: seconds after the release (NYMEX NG trades, Databento)", "",
        f"{len(d)} releases ({d['event_id'].min()} to {d['event_id'].max()}). Baseline = volume-weighted price of "
        f"trades in the 5 minutes before the release; price at +h = last trade at or before release + h. "
        f"Second month used on {int((used == 'c1').sum())} releases where it out-traded the front month before "
        f"the release (contract expiry). The 2023-11-16 double release is excluded.", "",
        _fmt_table(tab), "",
        f"- Time to price in (coefficient reaches 90% of its 5-minute value): {time_to_price_in(curve)}. "
        f"By period: {'; '.join(periods)}.",
        f"- Check against the 1-minute bars: last pre-release trade -> +60 s gives {chk.params['surprise']:+.3f} %/Bcf "
        f"(t {chk.tvalues['surprise']:.1f}, R2 {chk.rsquared:.3f}) on these releases.", "",
    ])

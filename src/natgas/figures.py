"""Static charts for the README and reports: reports/figures/*.png.

Colors: reference data-viz palette, light mode, validated for colorblind separation
(blue/orange worst adjacent CVD dE 24.7). Actual values are neutral ink, never a series hue.
One axis per chart; thin marks; recessive grid; legend plus direct labels.

LICENSING NOTE: these charts plot the Bloomberg survey median. reports/ is gitignored;
check Bloomberg's terms before publishing them anywhere public.
"""
from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from natgas.config import Settings  # noqa: E402

log = logging.getLogger(__name__)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e6e5e0"
MODEL = "#2a78d6"      # categorical slot 1 (blue)
CONSENSUS = "#eb6834"  # categorical slot 2 (orange)


def _style(ax, title: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=12)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def forecast_vs_actual(forecasts: pd.DataFrame, consensus: pd.DataFrame, path, weeks: int = 104) -> None:
    """Last ~2 years: actual vs consensus vs model, weekly storage change."""
    d = forecasts.merge(consensus[["week_ending", "consensus"]], on="week_ending", how="left")
    d = d.dropna(subset=["actual_bcf"]).tail(weeks)
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    _style(ax, "Weekly storage change: actual vs consensus vs model (walk-forward)", "Bcf (injection > 0)")
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.plot(d["week_ending"], d["actual_bcf"], color=INK, linewidth=2, label="Actual (as printed)")
    ax.plot(d["week_ending"], d["consensus"], color=CONSENSUS, linewidth=2, label="Consensus (survey median)")
    ax.plot(d["week_ending"], d["model"], color=MODEL, linewidth=2, label="Model (blind to consensus)")
    last = d.dropna(subset=["model", "consensus"]).iloc[-1]
    # end-of-line labels, pushed apart so they never overlap (lines end within a few Bcf of each other)
    ends = sorted(((last[c], n) for c, n in (("actual_bcf", "Actual"), ("consensus", "Consensus"), ("model", "Model"))))
    lo, hi = ax.get_ylim()
    gap = 0.045 * (hi - lo)
    ys = [ends[0][0]]
    for v, _ in ends[1:]:
        ys.append(max(v, ys[-1] + gap))
    for (v, name), y in zip(ends, ys):
        ax.annotate(name, (last["week_ending"], v), xytext=(last["week_ending"] + pd.Timedelta(days=10), y),
                    textcoords="data", color=INK_2, fontsize=8, va="center")
    ax.set_xlim(d["week_ending"].min(), last["week_ending"] + pd.Timedelta(days=60))
    ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK_2, ncol=3)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def error_by_year(forecasts: pd.DataFrame, consensus: pd.DataFrame, path) -> None:
    """RMSE per year, model vs consensus, same weeks."""
    d = forecasts.merge(consensus[["week_ending", "consensus"]], on="week_ending").dropna(
        subset=["actual_bcf", "model", "consensus"])
    d = d[d["week_ending"].dt.year.map(d["week_ending"].dt.year.value_counts()) >= 26]  # skip stub years
    yr = d.groupby(d["week_ending"].dt.year).apply(
        lambda g: pd.Series({"Model": np.sqrt(((g.actual_bcf - g.model) ** 2).mean()),
                             "Consensus": np.sqrt(((g.actual_bcf - g.consensus) ** 2).mean())}), include_groups=False)
    x = np.arange(len(yr))
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=150)
    _style(ax, "Forecast error by year (RMSE, Bcf): consensus stays about 2x better", "RMSE (Bcf)")
    w = 0.38
    ax.bar(x - w / 2 - 0.01, yr["Model"], w, color=MODEL, label="Model", edgecolor=SURFACE, linewidth=0)
    ax.bar(x + w / 2 + 0.01, yr["Consensus"], w, color=CONSENSUS, label="Consensus", edgecolor=SURFACE, linewidth=0)
    ax.set_xticks(x, yr.index.astype(str))
    ax.legend(loc="upper right", frameon=False, fontsize=8, labelcolor=INK_2, ncol=2)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def surprise_vs_price(reaction: pd.DataFrame, slope: float, path) -> None:
    """Report-day futures move vs the surprise, with the fitted line."""
    fig, ax = plt.subplots(figsize=(6.5, 4.6), dpi=150)
    _style(ax, f"Report-day NYMEX move vs storage surprise (fit: {slope:+.2f}% per Bcf)", "Front-month futures move (%)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.axvline(0, color=INK_2, linewidth=0.8)
    ax.scatter(reaction["surprise"], reaction["reaction_pct"], s=14, color=MODEL, alpha=0.55,
               edgecolors=SURFACE, linewidths=0.6)
    xs = np.linspace(reaction["surprise"].quantile(0.01), reaction["surprise"].quantile(0.99), 50)
    icpt = reaction["reaction_pct"].mean() - slope * reaction["surprise"].mean()
    ax.plot(xs, icpt + slope * xs, color=INK, linewidth=2)
    ax.set_xlabel("Surprise: actual - consensus (Bcf). More gas than expected ->", color=INK_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def reaction_speed(curve: pd.DataFrame, path) -> None:
    """Price move per Bcf of surprise at each horizon after the release (tick data), with a 95% band."""
    secs = curve["after"].str.rstrip("s").astype(float)
    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=150)
    _style(ax, "How fast NG futures price the storage surprise", "Move per Bcf of surprise (%)")
    ax.set_xscale("log")
    ax.fill_between(secs, curve["coef"] - 1.96 * curve["se"], curve["coef"] + 1.96 * curve["se"], color=MODEL, alpha=0.15, linewidth=0)
    ax.plot(secs, curve["coef"], color=MODEL, linewidth=2, marker="o", markersize=4)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set_xticks(secs, curve["after"])
    ax.minorticks_off()
    ax.set_xlabel("Time after the release (log scale)", color=INK_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def run(settings: Settings) -> None:
    from natgas import backtest

    d = settings.processed_dir
    forecasts = pd.read_parquet(d / "forecasts.parquet")
    consensus = pd.read_parquet(d / "consensus_weekly.parquet")
    prices = pd.read_parquet(d / "eia_henry_hub_daily.parquet")
    out = settings.reports_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    forecast_vs_actual(forecasts, consensus, out / "forecast_vs_actual.png")
    error_by_year(forecasts, consensus, out / "error_by_year.png")
    w = backtest.reaction_window(prices, consensus[["week_ending", "release_at"]], "nymex_c1")
    w = w[~w["straddles_roll"]].merge(consensus[["week_ending", "surprise"]], on="week_ending")
    slope = float(backtest.price_reaction_regression(w, "surprise").params["surprise"])
    surprise_vs_price(w, slope, out / "surprise_vs_price.png")
    log.info("wrote 3 charts to %s", out)

    from natgas import ticks
    if ticks.tick_path(settings.raw_dir, "c0").exists():
        d = ticks.attach_surprise(ticks.price_path(ticks.load(settings.raw_dir)), consensus)
        reaction_speed(ticks.reaction_curve(d), out / "reaction_speed.png")
        log.info("wrote reaction_speed.png")

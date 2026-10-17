"""Draw the README chart (light + dark): how the typical forecast miss came down, 18.0 -> 11.9 Bcf.

The project's history as measured at each step (all weeks, 2012-12 to 2026-10; docs/TECHNICAL.md, "How the error
came down"). Run: .venv/bin/python docs/make_readme_chart.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

STEPS = [("First version (XGBoost)", 18.0),
         ("Weather aligned to EIA's storage week", 16.6),
         ("+ Transco storage flows, power burn", 15.9),
         ("EIA monthly outlook as published", 15.6),
         ("Hybrid model: ridge + XGBoost", 13.0),
         ("Correction for recent misses", 12.4),
         ("+ Northern pipeline storage (final)", 11.9)]
THEMES = {"light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", grid="#e4e3df", bar="#2a78d6"),
          "dark": dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", grid="#3a3a37", bar="#3987e5")}
OUT = Path(__file__).parent / "img"


def draw(theme: str) -> Path:
    c = THEMES[theme]
    fig, ax = plt.subplots(figsize=(8, 4.0), dpi=200)
    fig.patch.set_facecolor(c["surface"])
    ax.set_facecolor(c["surface"])
    n = len(STEPS)
    for i, (label, v) in enumerate(STEPS):
        y = n - 1 - i
        ax.add_patch(FancyBboxPatch((0, y - 0.28), v, 0.56, boxstyle="round,pad=0,rounding_size=0.12",
                                    facecolor=c["bar"], edgecolor="none", mutation_aspect=1 / 6))
        ax.text(v + 0.25, y, f"{v:.1f}", va="center", ha="left", fontsize=10, color=c["ink"],
                fontweight="bold" if i == n - 1 else "normal")
    ax.set_yticks(range(n))
    ax.set_yticklabels([s[0] for s in reversed(STEPS)], fontsize=10, color=c["ink"])
    ax.set_xlim(0, 20.5)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.tick_params(axis="x", colors=c["ink2"], labelsize=9, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=c["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.01, 0.97, "How the forecast got better, step by step", fontsize=13, fontweight="bold",
             color=c["ink"], va="top")
    fig.text(0.01, 0.89, "Typical weekly forecast miss, billion cubic feet (2012-2026). Lower is better.",
             fontsize=9.5, color=c["ink2"], va="top")
    fig.subplots_adjust(left=0.41, right=0.97, top=0.80, bottom=0.08)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"progress-{theme}.png"
    fig.savefig(path, facecolor=c["surface"])
    plt.close(fig)
    return path


if __name__ == "__main__":
    for t in THEMES:
        print(draw(t))

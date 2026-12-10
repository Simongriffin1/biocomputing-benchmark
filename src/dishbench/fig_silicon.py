"""Step 4 figure: performance after the same number of rallies, and energy per decision.

Usage: python -m dishbench.fig_silicon -> figures/04_silicon.png
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIGURES, PROCESSED
from .fig_activity import GRID, TEXT, TEXT2

BIO, SIL, NEUTRAL = "#257de0", "#f47230", "#9a9a9a"


def main() -> int:
    learn = pd.read_csv(PROCESSED / "learning_stats.csv").set_index("group")
    sil = pd.read_csv(PROCESSED / "silicon_summary.csv", index_col=0)
    en = pd.read_csv(PROCESSED / "energy.csv")

    perf = [
        ("No cells (control)", learn.loc["CTL", "early_hits"], learn.loc["CTL", "late_hits"], NEUTRAL),
        ("Mouse cells", learn.loc["MCC", "early_hits"], learn.loc["MCC", "late_hits"], BIO),
        ("Human cells", learn.loc["HCC", "early_hits"], learn.loc["HCC", "late_hits"], BIO),
        ("Random paddle (sim)", sil.loc["random_walk", "early_hits"], sil.loc["random_walk", "late_hits"], NEUTRAL),
        ("64-unit reservoir", sil.loc["reservoir", "early_hits"], sil.loc["reservoir", "late_hits"], SIL),
        ("Q-table, 32 states", sil.loc["qtable", "early_hits"], sil.loc["qtable", "late_hits"], SIL),
    ]
    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    y = np.arange(len(perf))[::-1]
    for yi, (lab, e, l, c) in zip(y, perf):
        a1.plot([e, l], [yi, yi], color=c, lw=1.5, alpha=0.6)
        a1.plot(e, yi, "o", mfc="white", mec=c, ms=7, mew=1.5)
        a1.plot(l, yi, "o", color=c, ms=7)
        a1.text(max(e, l) + 0.12, yi, f"{l:.2f}", va="center", fontsize=8, color=TEXT)
    a1.set_yticks(y, [p[0] for p in perf])
    a1.set_xlim(0, 5.4)
    a1.set_xlabel("hits per rally (open = first 18 rallies, filled = rallies 19-68)")
    a1.set_title("Pong performance on the same rally budget", fontsize=9, loc="left")
    a1.grid(axis="x", color=GRID, lw=0.6)
    a1.spines[["top", "right"]].set_visible(False)
    a1.axhline(2.5, color=GRID, lw=1)
    a1.text(5.3, 2.6, "DishBrain data", ha="right", fontsize=7, color=TEXT2)
    a1.text(5.3, 2.3, "silicon simulation", ha="right", va="top", fontsize=7, color=TEXT2)

    labels = {
        "Culture, neurons' metabolism only": ("Culture: neurons only", BIO),
        "Culture, whole system (CL1 unit incl. life support)": ("Culture: whole system", BIO),
        "Silicon, 64-unit reservoir, arithmetic only": ("Reservoir: arithmetic", SIL),
        "Silicon, Q-table learner, arithmetic only": ("Q-table: arithmetic", SIL),
        "Silicon, Hand-coded tracker, arithmetic only": ("Tracker: arithmetic", SIL),
    }
    order = list(labels)
    y2 = np.arange(len(order))[::-1]
    for yi, key in zip(y2, order):
        r = en.set_index("system").loc[key]
        lab, c = labels[key]
        a2.plot([r.j_per_decision_lo, r.j_per_decision_hi], [yi, yi], color=c, lw=6, solid_capstyle="round")
        a2.text(r.j_per_decision_hi * 2.5, yi, f"{r.j_per_decision_lo:.1e} to {r.j_per_decision_hi:.1e} J",
                va="center", fontsize=7, color=TEXT2)
    a2.set_xscale("log")
    a2.set_xlim(1e-13, 1e3)
    a2.set_yticks(y2, [labels[k][0] for k in order])
    a2.set_xlabel("joules per 10 ms game decision (log scale)")
    a2.set_title("Energy per decision: published inputs, stated ranges", fontsize=9, loc="left")
    a2.grid(axis="x", color=GRID, lw=0.6)
    a2.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, -0.07,
             "Left: culture values measured from Kagan et al. 2022 (chip means). Silicon players run a matched Pong "
             "(10 ms steps, same 8-place x 4-distance input, paddle sized so a random paddle matches the no-cell control); "
             "rallies capped at 20 hits; the hand-coded tracker hits every ball (off scale, not shown).\nRight: ranges from Attwell & Laughlin 2001, Levy & Calvert 2021, Balasubramanian 2021, "
             "IEEE Spectrum 2025 (CL1 rack), Horowitz 2014, NVIDIA H100 spec. Silicon excludes memory, idle and system power. "
             "Every assumption is listed in src/dishbench/energy.py.", fontsize=7, color=TEXT2, ha="left")
    fig.savefig(FIGURES / "04_silicon.png", dpi=200, bbox_inches="tight")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

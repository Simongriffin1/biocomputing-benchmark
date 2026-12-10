"""Step 3 figure: performance over the session, and the early-to-late change vs nulls.

Usage: python -m dishbench.fig_learning -> figures/03_learning.png
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIGURES, PROCESSED
from .fig_activity import GRID, TEXT, TEXT2

COL = {"HCC": "#257de0", "MCC": "#f47230", "RST": "#00b894", "CTL": "#7a7a7a", "IS": "#b5b5b5"}
NAME = {"HCC": "human cells", "MCC": "mouse cells", "RST": "cells, no game input",
        "CTL": "no cells", "IS": "simulated spikes"}
BIN_MIN = 2


def main() -> int:
    r = pd.read_csv(PROCESSED / "rallies.csv", dtype={"chip_id": str})
    r = r[r.elapse_seconds <= 1200]
    r["tbin"] = (r.elapse_seconds // (60 * BIN_MIN)).astype(int)
    cm = r.groupby(["group_name", "chip_id", "tbin"]).hit_count.mean().reset_index()
    st = pd.read_csv(PROCESSED / "learning_stats.csv").set_index("group")
    rng = np.random.default_rng(0)

    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.6, 1]},
                                 constrained_layout=True)
    for grp in ["CTL", "RST", "MCC", "HCC"]:
        d = cm[cm.group_name == grp]
        xs, ms, lo, hi = [], [], [], []
        for t, dd in d.groupby("tbin"):
            v = dd.hit_count.to_numpy()
            if len(v) < 3:
                continue
            b = rng.choice(v, size=(2000, len(v))).mean(axis=1)
            xs.append((t + 0.5) * BIN_MIN); ms.append(v.mean())
            lo.append(np.quantile(b, 0.025)); hi.append(np.quantile(b, 0.975))
        ls = "--" if grp == "CTL" else "-"
        a1.fill_between(xs, lo, hi, color=COL[grp], alpha=0.12, lw=0)
        a1.plot(xs, ms, color=COL[grp], lw=2, ls=ls)
        a1.plot(xs, ms, "o", color=COL[grp], ms=4)
        a1.annotate(NAME[grp], (xs[-1], ms[-1]), xytext=(6, {"MCC": 5, "CTL": -6}.get(grp, 0)), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT)
    a1.axvline(5, color=TEXT2, lw=0.8, ls=":")
    a1.text(5.2, 0.02, "early | late", transform=a1.get_xaxis_transform(), fontsize=7, color=TEXT2)
    a1.set_xlim(0, 24.5)
    a1.set_xlabel("minutes into session")
    a1.set_title("Hits per rally over the session (chip means, 95% bootstrap band)", fontsize=9, loc="left")
    a1.grid(axis="y", color=GRID, lw=0.6)
    a1.spines[["top", "right"]].set_visible(False)

    order = ["HCC", "MCC", "RST", "IS", "CTL"]
    y = np.arange(len(order))[::-1]
    for yi, grp in zip(y, order):
        s = st.loc[grp]
        a2.barh(yi, 4 * s.null_sd, left=s.null_mean - 2 * s.null_sd, height=0.5, color="#e6e6e6")
        a2.plot([s.delta], [yi], "o", color=COL[grp], ms=8)
        p = s.p_order_shuffle
        a2.text(max(s.delta, s.null_mean + 2 * s.null_sd) + 0.02, yi,
                f"p {'< 0.001' if p < 0.001 else ('= %.3f' % p if p < 0.01 else '= %.2f' % p)}, {int(s.chips)} chip{'s' if s.chips > 1 else ''}",
                va="center", fontsize=7, color=TEXT2)
    a2.axvline(0, color=TEXT2, lw=0.8)
    a2.set_yticks(y, [NAME[g] for g in order])
    a2.set_xlim(-0.15, 0.6)
    a2.set_xlabel("late minus early hits per rally")
    a2.set_title("Change vs order-shuffle null (grey = null mean ± 2 SD)", fontsize=9, loc="left")
    a2.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, -0.06, "Data: Kagan et al. 2022 rally table (OSF 5u6qv). Early = minutes 0-5, late = 5-20 (5-10 for rest sessions). "
             "Shuffle permutes rallies within each session, 2,000 times.", fontsize=7, color=TEXT2, ha="left")
    fig.savefig(FIGURES / "03_learning.png", dpi=200, bbox_inches="tight")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

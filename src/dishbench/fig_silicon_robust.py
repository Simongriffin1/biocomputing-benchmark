"""Figure: the silicon comparison under different calibrations and settings.

Usage: python -m dishbench.fig_silicon_robust -> figures/06_silicon_robust.png, data/processed/silicon_robust_stats.csv
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIGURES, PROCESSED
from .fig_activity import GRID, TEXT, TEXT2
from .fig_learning import COL

SIL = {"qtable": ("#f47230", "Q-table"), "reservoir": ("#6a4ce2", "64-unit reservoir"), "random_walk": ("#9a9a9a", "random paddle")}
BINS = [0, 5, 10, 18, 30, 45, 68]


def style(ax, title, letter):
    ax.set_title(title, fontsize=8.5, loc="left", color=TEXT)
    ax.text(-0.14, 1.06, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", color=TEXT)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.6)


def main() -> int:
    curves = pd.read_csv(PROCESSED / "silicon_curves.csv")
    paddle = pd.read_csv(PROCESSED / "silicon_paddle.csv")
    grid = pd.read_csv(PROCESSED / "silicon_grid.csv")
    r = pd.read_csv(PROCESSED / "rallies.csv", dtype={"chip_id": str})
    r = r[r.elapse_seconds <= 1200].copy()
    r["sid"] = r.group_name + r.chip_id + r.date + r.session.astype(str)
    r["rally"] = r.groupby("sid").cumcount() + 1

    plt.rcParams.update({"font.size": 8, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID})
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.3), constrained_layout=True)

    # a: hits by rally index
    a = ax[0]
    mids = [(lo + hi) / 2 for lo, hi in zip(BINS[:-1], BINS[1:])]
    for p, (c, lab) in SIL.items():
        d = curves[curves.player == p]
        m = d.groupby(pd.cut(d.rally, BINS), observed=True).hits.mean()
        a.plot(mids, m.values, marker="o", color=c, lw=1.8, ms=4)
        a.annotate(lab, (mids[-1], m.values[-1]), xytext=(5, -4 if p == "random_walk" else 0), textcoords="offset points", fontsize=7, va="center")
    for g in ["HCC", "MCC", "CTL"]:
        d = r[(r.group_name == g) & (r.rally <= 68)]
        cm = d.groupby(["chip_id", pd.cut(d.rally, BINS)], observed=True).hit_count.mean().groupby(level=1, observed=True).mean()
        a.plot(mids, cm.values, marker="s", color=COL[g], lw=1.4, ms=3.5, ls="--" if g == "CTL" else "-")
        lab = {"HCC": "human cells", "MCC": "mouse cells", "CTL": "no cells"}[g]
        a.annotate(lab, (mids[-1], cm.values[-1]), xytext=(5, {"HCC": 14, "MCC": 5, "CTL": -13}[g]),
                   textcoords="offset points", fontsize=7, va="center")
    a.set_xlim(0, 80)
    a.set_xlabel("rally number within session")
    a.set_ylabel("hits per rally")
    style(a, "Learning curves on the same rally budget", "a")

    # b: calibration sensitivity, performance relative to a random paddle
    b = ax[1]
    pm = paddle.groupby(["target_chance", "player"]).late.mean().unstack()
    for p in ["qtable", "reservoir"]:
        c, lab = SIL[p]
        ratio = pm[p] / pm["random_walk"]
        b.plot(pm.index, ratio, marker="o", color=c, lw=1.8, ms=4)
        b.annotate(lab, (pm.index[-1], ratio.iloc[-1]), xytext=(5, 0), textcoords="offset points", fontsize=7, va="center")
    st = pd.read_csv(PROCESSED / "learning_stats.csv").set_index("group")
    ctl = st.loc["CTL", "late_hits"]
    for g in ["HCC", "MCC"]:
        b.plot([0.76], [st.loc[g, "late_hits"] / ctl], "s", color=COL[g], ms=7)
    b.annotate("cultures (measured)", (0.76, st.loc["HCC", "late_hits"] / ctl), xytext=(6, 8),
               textcoords="offset points", fontsize=7)
    b.axhline(1, color=TEXT2, lw=0.8, ls=":")
    b.set_yscale("log")
    b.set_yticks([1, 2, 4, 8], ["1x", "2x", "4x", "8x"])
    b.minorticks_off()
    b.set_xlim(0.45, 1.15)
    b.set_xlabel("hits per rally of a random paddle (sets paddle size)")
    b.set_ylabel("late hits / random-paddle hits (log)")
    style(b, "Result vs court calibration", "b")

    # c: Q-table hyperparameter grid
    c_ = ax[2]
    gm = grid.groupby(["alpha", "eps", "gamma"])[["early", "late"]].mean().reset_index().sort_values("late")
    y = np.arange(len(gm))
    c_.barh(y, gm.late, color="#f4723066", height=0.75)
    c_.barh(y, gm.early, color="none", edgecolor="#f47230", height=0.75, lw=0.8)
    for g in ["HCC", "MCC"]:
        c_.axvline(st.loc[g, "late_hits"], color=COL[g], lw=1.5)
    c_.axvline(ctl, color="#7a7a7a", lw=1.2, ls="--")
    c_.text(st.loc["HCC", "late_hits"] + 0.05, len(gm) - 1, "cultures", fontsize=7, color=TEXT2, va="top")
    c_.set_yticks(y, [f"a={a:g} e={e:g} g={g:g}" for a, e, g in zip(gm.alpha, gm.eps, gm.gamma)], fontsize=5.5)
    c_.set_xlabel("hits per rally (fill = rallies 19-68, outline = 1-18)")
    style(c_, "Q-table across 24 settings", "c")
    c_.grid(axis="x", color=GRID, lw=0.6)

    fig.text(0.01, -0.05, "Silicon: matched Pong, 10 ms steps, culture-matched input (8 place x 4 distance bins), 68 rallies, rallies capped at 20 hits; "
             "a: 60 runs per player; b: 30 runs per point; c: 20 runs per setting (a = learning rate, e = exploration, g = discount). "
             "Cultures: Kagan et al. 2022 rally table, chip means.", fontsize=6.5, color=TEXT2, ha="left")
    fig.savefig(FIGURES / "06_silicon_robust.png", dpi=220, bbox_inches="tight")

    worst = gm.iloc[0]
    out = pd.DataFrame([
        dict(item="worst_qtable_setting", value=f"alpha={worst.alpha} eps={worst.eps} gamma={worst.gamma}"),
        dict(item="worst_qtable_late", value=round(worst.late, 3)),
        dict(item="worst_qtable_early", value=round(worst.early, 3)),
        dict(item="median_qtable_late_over_grid", value=round(gm.late.median(), 3)),
        *[dict(item=f"ratio_{p}_chance_{t}", value=round(pm.loc[t, p] / pm.loc[t, "random_walk"], 2))
          for t in pm.index for p in ["qtable", "reservoir"]],
        dict(item="culture_ratio_HCC", value=round(st.loc["HCC", "late_hits"] / ctl, 2)),
        dict(item="culture_ratio_MCC", value=round(st.loc["MCC", "late_hits"] / ctl, 2)),
    ])
    out.to_csv(PROCESSED / "silicon_robust_stats.csv", index=False)
    print(out.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

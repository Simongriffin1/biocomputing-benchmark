"""Figure: how robust is the learning effect, and does neural activity predict it?

Usage: python -m dishbench.fig_robustness -> figures/05_robustness.png, data/processed/robust_drift_stats.csv
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .config import FIGURES, PROCESSED
from .fig_activity import GRID, TEXT, TEXT2
from .fig_learning import COL, NAME


def style(ax, title, letter):
    ax.set_title(title, fontsize=8.5, loc="left", color=TEXT)
    ax.text(-0.16, 1.06, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", color=TEXT)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.6)


def main() -> int:
    win = pd.read_csv(PROCESSED / "robust_windows.csv")
    rtm = pd.read_csv(PROCESSED / "robust_rtm.csv").set_index("group")
    hb = pd.read_csv(PROCESSED / "robust_hboot.csv").set_index("group")
    link = pd.read_csv(PROCESSED / "robust_link_table.csv")
    linkst = pd.read_csv(PROCESSED / "robust_link.csv")
    drift = pd.read_csv(PROCESSED / "robust_drift_windows.csv")

    plt.rcParams.update({"font.size": 8, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID})
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.1), constrained_layout=True)

    # a: window sensitivity
    a = ax[0]
    for g in ["HCC", "MCC", "RST", "CTL"]:
        d = win[(win.group == g) & ~((win.group == "RST") & (win.early_window_min >= 10))]
        a.plot(d.early_window_min, d.delta, marker="o", color=COL[g], ms=4, lw=1.6, ls="--" if g == "CTL" else "-")
        sig = d[d.p_shuffle < 0.05]
        a.plot(sig.early_window_min, sig.delta, "o", ms=7, mfc="none", mec=COL[g])
        a.annotate(NAME[g], (d.early_window_min.iloc[-1], d.delta.iloc[-1]), xytext=(4, {"HCC": -5, "CTL": 5}.get(g, 0)),
                   textcoords="offset points", fontsize=7, va="center")
    a.axhline(0, color=TEXT2, lw=0.8)
    a.set_xticks([3, 5, 7, 10])
    a.set_xlim(2, 13.5)
    a.set_xlabel("end of 'early' window (min)")
    a.set_ylabel("late minus early hits per rally")
    style(a, "Gain vs window choice (ring = p < 0.05)", "a")

    # b: regression to the mean
    b = ax[1]
    order = ["HCC", "MCC", "RST"]
    x = np.arange(len(order))
    for i, g in enumerate(order):
        s = rtm.loc[g]
        b.bar(i - 0.18, s.observed_delta, 0.34, color=COL[g])
        b.bar(i + 0.18, s.expected_from_early_score, 0.34, color="#d0d0d0")
        b.errorbar(i - 0.18, s.observed_delta, yerr=[[s.excess_delta - s.ci_lo], [s.ci_hi - s.excess_delta]],
                   color=TEXT, lw=0.8, capsize=2)
    b.set_xticks(x, [NAME[g].replace(", ", ",\n") for g in order], fontsize=7)
    b.set_ylabel("hits per rally")
    b.text(0.98, 0.96, "colour: observed gain\ngrey: gain a no-cell chip\nwith the same early score shows",
           transform=b.transAxes, ha="right", va="top", fontsize=6.5, color=TEXT2)
    style(b, "Gain vs regression to the mean", "b")

    # c: hierarchical bootstrap late minus CTL
    c = ax[2]
    for i, g in enumerate(order):
        s = hb.loc[g]
        c.plot([s.ci_lo, s.ci_hi], [i, i], color=COL[g], lw=5, solid_capstyle="round", alpha=0.5)
        c.plot(s.late_minus_ctl, i, "o", color=COL[g], ms=7)
    c.axvline(0, color=TEXT2, lw=0.8)
    c.set_yticks(range(3), [NAME[g] for g in order])
    c.invert_yaxis()
    c.set_xlabel("late hits per rally minus no-cell control")
    style(c, "Late advantage over no-cell chip, 95% CI", "c")
    c.grid(axis="x", color=GRID, lw=0.6)

    # d: neural-behaviour link
    d = ax[3]
    d.scatter(link.burst_per_min, link.delta, s=12, color="#7a7a7a", alpha=0.7, lw=0)
    st = linkst[(linkst.neural == "burst_per_min") & (linkst.behaviour == "delta")].iloc[0]
    d.axhline(0, color=TEXT2, lw=0.8)
    d.axvline(0, color=TEXT2, lw=0.8)
    d.set_xlabel("gameplay minus rest bursts per minute")
    d.set_ylabel("same day's game gain (hits per rally)")
    d.text(0.02, 0.02, f"Spearman rho = {st.spearman_rho:.2f}\nwithin-chip permutation p = {st.p_within_chip_perm:.2f}\n"
           f"{int(st.chip_days)} chip-days, {int(st.chips)} chips", transform=d.transAxes, ha="left", va="bottom", bbox=dict(fc="white", ec="none", alpha=0.85),
           fontsize=6.5, color=TEXT2)
    style(d, "Neural change does not predict game gain", "d")

    fig.text(0.01, -0.05, "Data: Kagan et al. 2022 (OSF 5u6qv). Shuffle = within-session rally order, 1,000 permutations. "
             "Regression line fitted on no-cell sessions (late-minus-early vs early score). Bootstrap: 5,000 resamples of chips, then sessions. Error bars in b: 95% CI of the gain in excess of the grey bar.",
             fontsize=6.5, color=TEXT2, ha="left")
    fig.savefig(FIGURES / "05_robustness.png", dpi=220, bbox_inches="tight")

    # Drift stats (full 5-min windows only)
    sess = pd.read_csv(PROCESSED / "sessions.csv")
    drift = drift.merge(sess[["session_id", "duration_s"]], on="session_id")
    drift = drift[(drift.window + 1) * 300 <= drift.duration_s + 1]
    piv = drift.pivot_table(index=["condition", "session_id"], columns="window", values="bursts_per_min")
    rows = []
    for cond, last in [("gameplay", 3), ("rest", 1)]:
        p = piv.loc[cond][[0, last]].dropna()
        rows.append(dict(condition=cond, first_window=p[0].median(), last_window=p[last].median(),
                         sessions=len(p), wilcoxon_p=wilcoxon(p[0], p[last]).pvalue))
    pd.DataFrame(rows).to_csv(PROCESSED / "robust_drift_stats.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

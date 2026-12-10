"""Step 1 figure and statistics: gameplay vs rest, paired by chip and day.

Usage: python -m dishbench.fig_activity -> figures/01_activity.png, data/processed/activity_stats.csv
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .config import FIGURES, PROCESSED

COLORS = {"human": "#257de0", "mouse": "#f47230"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
METRICS = [
    ("mean_rate_hz", "Firing rate, active channels (Hz)"),
    ("burst_per_min", "Network bursts per minute"),
    ("sync_excess", "Pairwise correlation above shuffle"),
    ("pr_frac", "Dimensionality (participation ratio / 32)"),
]


def paired_table(a: pd.DataFrame) -> pd.DataFrame:
    a = a.assign(sync_excess=a.sync_obs - a.sync_null, pr_frac=a.pr / a.n_top)
    a = a[a.n_top == 32]
    cols = [m for m, _ in METRICS]
    g = a.groupby(["cell_type", "chip_id", "date", "condition"])[cols].mean().unstack("condition")
    return g.dropna()


def stats(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ct in ["human", "mouse", "all"]:
        sub = p if ct == "all" else p.xs(ct, level="cell_type")
        for m, _ in METRICS:
            g, r = sub[(m, "gameplay")], sub[(m, "rest")]
            w = wilcoxon(g, r)
            rows.append(dict(cell_type=ct, metric=m, n_pairs=len(g), chips=sub.index.get_level_values("chip_id").nunique(),
                             gameplay_median=g.median(), rest_median=r.median(),
                             median_paired_diff=(g - r).median(), wilcoxon_p=w.pvalue))
    return pd.DataFrame(rows)


def main() -> int:
    a = pd.read_csv(PROCESSED / "activity.csv", dtype={"chip_id": str})
    p = paired_table(a)
    st = stats(p)
    st.to_csv(PROCESSED / "activity_stats.csv", index=False)
    print(st.round(4).to_string())

    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID})
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.2), constrained_layout=True)
    rng = np.random.default_rng(0)
    for ax, (m, label) in zip(axes, METRICS):
        for i, ct in enumerate(["human", "mouse"]):
            sub = p.xs(ct, level="cell_type")
            x0, x1 = i * 2.6, i * 2.6 + 1
            for g, r in zip(sub[(m, "gameplay")], sub[(m, "rest")]):
                ax.plot([x0, x1], [r, g], color=COLORS[ct], alpha=0.25, lw=0.8)
            ax.scatter(x0 + rng.normal(0, 0.03, len(sub)), sub[(m, "rest")], s=10, color=COLORS[ct], alpha=0.6, lw=0)
            ax.scatter(x1 + rng.normal(0, 0.03, len(sub)), sub[(m, "gameplay")], s=10, color=COLORS[ct], alpha=0.6, lw=0)
            ax.plot([x0, x1], [sub[(m, "rest")].median(), sub[(m, "gameplay")].median()], color=TEXT, lw=2)
        ax.set_xticks([0, 1, 2.6, 3.6], ["rest", "game", "rest", "game"])
        ax.set_title(label, fontsize=9, color=TEXT, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        if m == "sync_excess":
            ax.axhline(0, color=TEXT2, lw=0.8)
        if m == "pr_frac":
            ax.axhline(1, color=TEXT2, lw=0.8, ls="--")
    for i, ct in enumerate(["human", "mouse"]):
        n = len(p.xs(ct, level="cell_type"))
        for ax in axes:
            ax.text(i * 2.6 + 0.5, -0.17, f"{ct} (n={n})" if ax is axes[0] else ct,
                    transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8,
                    color=COLORS[ct], fontweight="bold")
    fig.suptitle("Gameplay vs rest, same chip and day (lines join pairs, black = median)",
                 fontsize=10, color=TEXT, x=0.01, ha="left")
    fig.text(0.01, -0.1,"Data: Kagan et al. 2022 (OSF 5u6qv, CC BY-NC-ND 4.0). 50 ms bins; top 32 channels per session. "
             "Shuffle = per-channel circular shift. Gameplay includes sensory stimulation, so part of the difference is stimulus-driven.",
             fontsize=7, color=TEXT2, ha="left")
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "01_activity.png", dpi=200, bbox_inches="tight")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

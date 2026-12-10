"""Step 2 figure: entropy and coordination of population words, gameplay vs rest (chip-level means).

Usage: python -m dishbench.fig_information -> figures/02_information.png, data/processed/information_stats.csv
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .config import FIGURES, PROCESSED
from .fig_activity import COLORS, GRID, TEXT, TEXT2

PANELS = [
    ("bits_per_s_top", "Population-word entropy, 10 channels (bits/s)", None),
    ("frac_silent_words", "Fraction of 50 ms bins with no spikes", None),
    ("multi_info", "Shared information across channels (bits/bin)", "multi_info_null"),
]


def main() -> int:
    a = pd.read_csv(PROCESSED / "information.csv", dtype={"chip_id": str}).dropna(subset=["h_word"])
    cols = sorted({p[0] for p in PANELS} | {p[2] for p in PANELS if p[2]})
    day = a.groupby(["cell_type", "chip_id", "date", "condition"])[cols].mean().unstack("condition").dropna()
    chip = day.groupby(level=["cell_type", "chip_id"]).mean()

    rows = []
    for c in cols:
        g, r = chip[(c, "gameplay")], chip[(c, "rest")]
        rows.append(dict(metric=c, chips=len(chip), gameplay_median=g.median(), rest_median=r.median(),
                         chips_higher_in_gameplay=int((g > r).sum()), wilcoxon_p=wilcoxon(g, r).pvalue))
    st = pd.DataFrame(rows)
    st.to_csv(PROCESSED / "information_stats.csv", index=False)
    print(st.round(4).to_string())

    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID})
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), constrained_layout=True)
    rng = np.random.default_rng(0)
    for ax, (m, label, null) in zip(axes, PANELS):
        for i, ct in enumerate(["human", "mouse"]):
            sub = chip.xs(ct, level="cell_type")
            x0, x1 = i * 2.6, i * 2.6 + 1
            for g, r in zip(sub[(m, "gameplay")], sub[(m, "rest")]):
                ax.plot([x0, x1], [r, g], color=COLORS[ct], alpha=0.3, lw=0.8)
            for x, cond in [(x0, "rest"), (x1, "gameplay")]:
                ax.scatter(x + rng.normal(0, 0.03, len(sub)), sub[(m, cond)], s=12, color=COLORS[ct], alpha=0.7, lw=0)
            ax.plot([x0, x1], [sub[(m, "rest")].median(), sub[(m, "gameplay")].median()], color=TEXT, lw=2)
            if null:
                ax.plot([x0, x1], [sub[(null, "rest")].median(), sub[(null, "gameplay")].median()],
                        color=TEXT2, lw=1.5, ls="--")
            ax.text(i * 2.6 + 0.5, -0.17, f"{ct} (n={len(sub)} chips)" if ax is axes[0] else ct,
                    transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8,
                    color=COLORS[ct], fontweight="bold")
        ax.set_xticks([0, 1, 2.6, 3.6], ["rest", "game", "rest", "game"])
        ax.set_title(label, fontsize=9, color=TEXT, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[2].text(0.98, 0.95, "dashed = shuffle median", transform=axes[2].transAxes, ha="right", fontsize=7, color=TEXT2)
    fig.suptitle("Population states, gameplay vs rest (chip means; black = median)", fontsize=10, color=TEXT, x=0.01, ha="left")
    fig.text(0.01, -0.1, "Data: Kagan et al. 2022 (OSF 5u6qv). Words = 10 most active channels, binarized in 50 ms bins. "
             "Entropy Miller-Madow corrected. Shuffle = per-channel circular shift.", fontsize=7, color=TEXT2, ha="left")
    fig.savefig(FIGURES / "02_information.png", dpi=200, bbox_inches="tight")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

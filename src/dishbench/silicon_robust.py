"""Step 7: is the silicon result fragile?

  A. Learning curves: hits per rally at each rally index (1..68), mean over seeds, per player.
  B. Calibration sensitivity: paddle sizes giving a random paddle 0.5 to 1.0 hits per rally
     (the no-cell control is 0.76), re-running the Q-table and reservoir at each.
  C. Hyperparameter grid for the Q-table, including deliberately poor settings, to find the
     worst-performing learner and check whether it still beats the cultures.

Usage: python -m dishbench.silicon_robust -> data/processed/silicon_curves.csv, silicon_paddle.csv, silicon_grid.csv
"""
from __future__ import annotations

import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import silicon as S
from .config import PROCESSED

SEEDS = 60


def _run(args):
    player, paddle_h, seed, kw = args
    rng = np.random.default_rng(10_000 + seed)
    agent = {"qtable": lambda: S.QTable(rng, **kw), "reservoir": lambda: S.Reservoir(rng, **kw),
             "random_walk": lambda: S.RandomWalk(rng)}[player]()
    return player, paddle_h, seed, tuple(sorted(kw.items())), S.play(agent, S.Pong(paddle_h, rng))


def run_many(jobs):
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        return list(ex.map(_run, jobs, chunksize=2))


def paddle_for_chance(target, seeds=200):
    lo, hi = 0.02, 0.8
    for _ in range(12):
        mid = (lo + hi) / 2
        rng = np.random.default_rng(1)
        h = np.concatenate([S.play(S.RandomWalk(rng), S.Pong(mid, rng), 20) for _ in range(seeds // 4)])
        lo, hi = (mid, hi) if h.mean() < target else (lo, mid)
    return mid


def main() -> int:
    base = pd.read_csv(PROCESSED / "silicon_summary.csv", index_col=0).paddle_h.iloc[0]

    # A. curves at the calibrated paddle
    res = run_many([(p, base, s, {}) for p in ["random_walk", "qtable", "reservoir"] for s in range(SEEDS)])
    curves = pd.DataFrame([dict(player=p, seed=s, rally=i + 1, hits=h) for p, _, s, _, hs in res for i, h in enumerate(hs)])
    curves.to_csv(PROCESSED / "silicon_curves.csv", index=False)

    # B. paddle sensitivity
    rows = []
    for chance in [0.5, 0.6, 0.76, 0.9, 1.0]:
        ph = paddle_for_chance(chance)
        res = run_many([(p, ph, s, {}) for p in ["random_walk", "qtable", "reservoir"] for s in range(SEEDS // 2)])
        for p, _, s, _, hs in res:
            rows.append(dict(target_chance=chance, paddle_h=ph, player=p, seed=s,
                             early=hs[:S.EARLY].mean(), late=hs[S.EARLY:].mean()))
        print(f"  paddle for chance {chance}: {ph:.3f}")
    pd.DataFrame(rows).to_csv(PROCESSED / "silicon_paddle.csv", index=False)

    # C. Q-table hyperparameter grid
    grid = [dict(alpha=a, eps=e, gamma=g) for a, e, g in itertools.product([0.01, 0.05, 0.2, 0.5], [0.02, 0.1, 0.3], [0.9, 0.98])]
    res = run_many([("qtable", base, s, kw) for kw in grid for s in range(SEEDS // 3)])
    g = pd.DataFrame([dict(dict(kw), seed=s, early=hs[:S.EARLY].mean(), late=hs[S.EARLY:].mean())
                      for _, _, s, kw, hs in res])
    g.to_csv(PROCESSED / "silicon_grid.csv", index=False)

    print(curves.groupby(["player", pd.cut(curves.rally, [0, 5, 10, 18, 40, 68])], observed=True).hits.mean().unstack().round(2))
    print(pd.DataFrame(rows).groupby(["target_chance", "player"])[["early", "late"]].mean().unstack().round(2))
    print(g.groupby(["alpha", "eps", "gamma"])[["early", "late"]].mean().sort_values("late").round(2).head(8))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

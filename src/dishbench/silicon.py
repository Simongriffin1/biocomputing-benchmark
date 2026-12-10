"""Step 4a: the smallest silicon players for a DishBrain-like Pong, given the same budget.

The DishBrain game code is not public and the paper gives no court, ball or paddle sizes
(Kagan et al. 2022, STAR Methods), so this is a matched-in-spirit game, not a copy:

* 10 ms update step, ball at fixed speed, bounces off three walls, paddle on the fourth.
* Calibration: paddle size is set so that a paddle doing a random walk scores the same
  hits per rally as the paper's no-cell control (0.76, measured in step 3). The ace rate this
  produces is then checked against the control's measured ace rate (0.55) as a sanity test.
* Inputs match what the culture received: ball height relative to the paddle in 8 bins
  (8 place-coded stimulation electrodes) and ball distance in 4 bins (rate code 4-40 Hz).
* Feedback matches in sign: reward on a hit, penalty on a miss.
* Budget matches: 68 rallies per session (the median in the paper's sessions); "early" is
  the first 18 rallies (the median number in the first 5 minutes).

Players:
    random_walk  calibration reference (no learning)
    tracker      hand-written "move toward the ball" rule (no learning, ~3 operations/step)
    qtable       tabular Q-learning on the 32 input states (learns online, ~12 operations/step)
    reservoir    64-unit echo-state network + online linear Q readout (~10k operations/step)

Usage: python -m dishbench.silicon -> data/processed/silicon_runs.csv, silicon_summary.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PROCESSED

N_RALLIES = 68
EARLY = 18
SEEDS = 200
TARGET_HITS = 0.76     # no-cell control, step 3
TARGET_ACE = 0.55      # no-cell control, step 3 (validation only)
BALL_SPEED = 0.012     # court units per 10 ms step (court is 1 x 1)
PADDLE_SPEED = 0.02
ACTIONS = (-1, 0, 1)
MAX_STEPS_PER_RALLY = 20_000
HIT_CAP = 20  # a rally is stopped after 20 hits (the tracker would otherwise never miss)
SEEDS_BY_PLAYER = {"tracker": 20}  # deterministic apart from serves; fewer runs needed


class Pong:
    def __init__(self, paddle_h: float, rng):
        self.h, self.rng = paddle_h, rng
        self.py = 0.5

    def serve(self):
        self.bx, self.by = 0.05, self.rng.uniform(0.1, 0.9)
        ang = self.rng.uniform(-np.pi / 3, np.pi / 3)
        self.vx, self.vy = BALL_SPEED * np.cos(ang), BALL_SPEED * np.sin(ang)

    def obs(self) -> int:
        rel = np.clip((self.by - self.py + 1) / 2, 0, 0.999)  # ball height relative to paddle
        dist = np.clip(self.bx, 0, 0.999)
        return int(rel * 8) * 4 + int(dist * 4)

    def step(self, a: int):
        """Returns (event, done): event = +1 hit, -1 miss, 0 nothing."""
        self.py = float(np.clip(self.py + ACTIONS[a] * PADDLE_SPEED, self.h / 2, 1 - self.h / 2))
        self.bx += self.vx
        self.by += self.vy
        if self.by < 0 or self.by > 1:
            self.vy, self.by = -self.vy, float(np.clip(self.by, 0, 1))
        if self.bx < 0:
            self.vx, self.bx = -self.vx, 0.0
        if self.bx >= 1:
            if abs(self.by - self.py) <= self.h / 2:
                self.vx, self.bx = -abs(self.vx), 1.0
                return 1, False
            return -1, True
        return 0, False


class RandomWalk:
    ops = 1
    def __init__(self, rng): self.rng = rng
    def act(self, env, s): return int(self.rng.integers(3))
    def learn(self, *a): pass


class Tracker:
    ops = 3
    def act(self, env, s): return 2 if env.by > env.py + 0.01 else (0 if env.by < env.py - 0.01 else 1)
    def learn(self, *a): pass


class QTable:
    ops = 12
    def __init__(self, rng, alpha=0.2, gamma=0.98, eps=0.1):
        self.q, self.rng = np.zeros((32, 3)), rng
        self.alpha, self.gamma, self.eps = alpha, gamma, eps
    def act(self, env, s):
        return int(self.rng.integers(3)) if self.rng.random() < self.eps else int(np.argmax(self.q[s] + 1e-9 * self.rng.random(3)))
    def learn(self, s, a, r, s2, done):
        target = r + (0 if done else self.gamma * self.q[s2].max())
        self.q[s, a] += self.alpha * (target - self.q[s, a])


class Reservoir:
    """Echo-state network: fixed random recurrent layer, only the linear readout learns."""
    N = 64
    def __init__(self, rng, alpha=0.05, gamma=0.98, eps=0.1, rho=0.9, leak=0.5):
        self.rng, self.alpha, self.gamma, self.eps, self.leak = rng, alpha, gamma, eps, leak
        W = rng.normal(0, 1, (self.N, self.N))
        self.W = W * rho / np.max(np.abs(np.linalg.eigvals(W)))
        self.Win = rng.normal(0, 1, (self.N, 12))
        self.Wout = np.zeros((3, self.N + 1))
        self.x = np.zeros(self.N)
        self.ops = 2 * (self.N * self.N + self.N * 12 + 3 * (self.N + 1)) * 2  # forward + update, mult+add
    def features(self, s):
        u = np.zeros(12); u[s // 4] = 1; u[8 + s % 4] = 1
        self.x = (1 - self.leak) * self.x + self.leak * np.tanh(self.W @ self.x + self.Win @ u)
        return np.append(self.x, 1.0)
    def act(self, env, s):
        self.f = self.features(s)
        q = self.Wout @ self.f
        return int(self.rng.integers(3)) if self.rng.random() < self.eps else int(np.argmax(q))
    def learn(self, s, a, r, s2, done):
        f = self.f
        q2 = 0 if done else (self.Wout @ np.append(np.tanh(self.W @ self.x), 1.0)).max()
        td = r + self.gamma * q2 - self.Wout[a] @ f
        self.Wout[a] += self.alpha * td * f / (f @ f)


def play(agent, env, n_rallies=N_RALLIES):
    hits = []
    for _ in range(n_rallies):
        env.serve()
        s, h = env.obs(), 0
        for _ in range(MAX_STEPS_PER_RALLY):
            a = agent.act(env, s)
            ev, done = env.step(a)
            s2 = env.obs()
            agent.learn(s, a, float(ev), s2, done)
            s = s2
            if ev == 1:
                h += 1
            if done or h >= HIT_CAP:
                break
        hits.append(h)
    return np.array(hits)


def calibrate(seeds=400) -> tuple[float, float, float]:
    """Bisection on paddle height so a random walk scores TARGET_HITS per rally."""
    lo, hi = 0.02, 0.6
    for _ in range(14):
        mid = (lo + hi) / 2
        rng = np.random.default_rng(1)
        h = np.concatenate([play(RandomWalk(rng), Pong(mid, rng), 20) for _ in range(seeds // 4)])
        lo, hi = (mid, hi) if h.mean() < TARGET_HITS else (lo, mid)
    rng = np.random.default_rng(2)
    h = np.concatenate([play(RandomWalk(rng), Pong(mid, rng), 20) for _ in range(seeds)])
    return mid, h.mean(), (h == 0).mean()


def main() -> int:
    paddle_h, hpr, ace = calibrate()
    print(f"calibrated paddle height {paddle_h:.3f}: random walk {hpr:.3f} hits/rally, ace rate {ace:.3f} "
          f"(no-cell control: {TARGET_HITS} and {TARGET_ACE})")
    makers = {
        "random_walk": lambda rng: RandomWalk(rng),
        "tracker": lambda rng: Tracker(),
        "qtable": lambda rng: QTable(rng),
        "reservoir": lambda rng: Reservoir(rng),
    }
    rows = []
    for name, make in makers.items():
        for seed in range(SEEDS_BY_PLAYER.get(name, SEEDS)):
            rng = np.random.default_rng(1000 + seed)
            agent = make(rng)
            h = play(agent, Pong(paddle_h, rng))
            rows.append(dict(player=name, seed=seed, ops_per_step=agent.ops,
                             early_hits=h[:EARLY].mean(), late_hits=h[EARLY:].mean(),
                             early_ace=(h[:EARLY] == 0).mean(), late_ace=(h[EARLY:] == 0).mean()))
        print(f"  {name} done")
    runs = pd.DataFrame(rows)
    runs.to_csv(PROCESSED / "silicon_runs.csv", index=False)
    summ = runs.groupby("player").agg(
        ops_per_step=("ops_per_step", "first"),
        early_hits=("early_hits", "mean"), late_hits=("late_hits", "mean"),
        late_hits_q25=("late_hits", lambda x: x.quantile(0.25)),
        late_hits_q75=("late_hits", lambda x: x.quantile(0.75)),
        early_ace=("early_ace", "mean"), late_ace=("late_ace", "mean"))
    summ["paddle_h"] = paddle_h
    summ.to_csv(PROCESSED / "silicon_summary.csv")
    print(summ.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Step 6: robustness checks and the neural-behavioural link.

  A. Window sensitivity: the early/late split at 3, 5, 7 and 10 minutes.
  B. Regression to the mean: how much of the cultures' gain would a no-learning system with the
     same early score show? Fitted on no-cell (CTL) sessions, applied to culture sessions.
  C. Hierarchical bootstrap (chips, then sessions within chips) for the late-period advantage
     of cultures over the no-cell control.
  D. Across days: does a chip's early-session performance rise over successive recording days?
  E. Neural drift within a session: network bursts per minute in each 5-minute window,
     gameplay vs rest.
  F. Neural-behavioural link at chip-day level: does the gameplay-minus-rest change in bursts
     or shared information predict that day's within-session game improvement?

Usage: python -m dishbench.robustness -> data/processed/robust_*.csv
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

from .activity import ACTIVE_HZ, SEED, binned_matrix, circular_shift, distinct_channels_per_bin
from .config import PROCESSED

CELLS = ["MCC", "HCC"]
N_BOOT = 5000
N_PERM = 1000


def load_rallies():
    r = pd.read_csv(PROCESSED / "rallies.csv", dtype={"chip_id": str})
    r = r[r.elapse_seconds <= 1200].copy()
    r["sid"] = r.group_name + "_" + r.chip_id + "_" + r.date + "_" + r.session.astype(str)
    return r


def session_table(r, early_s):
    e = r[r.elapse_seconds < early_s].groupby("sid").hit_count.mean()
    l = r[r.elapse_seconds >= early_s].groupby("sid").hit_count.mean()
    meta = r.groupby("sid")[["group_name", "chip_id", "date"]].first()
    t = meta.join(e.rename("early")).join(l.rename("late")).dropna()
    t["delta"] = t.late - t.early
    return t


def chip_mean(t, col):
    return t.groupby(["group_name", "chip_id"])[col].mean()


# ---------- A ----------
def window_sensitivity(r, rng):
    rows = []
    sid_codes, _ = pd.factorize(r.sid)
    srt = np.argsort(sid_codes, kind="stable")
    hits_sorted = r.hit_count.to_numpy()[srt]
    codes_sorted = sid_codes[srt]
    for w in [3, 5, 7, 10]:
        early_s = 60 * w
        t = session_table(r, early_s)
        obs = chip_mean(t, "delta").groupby("group_name").mean()
        null = []
        for _ in range(N_PERM):
            sh = np.empty(len(r))
            sh[srt] = hits_sorted[np.lexsort((rng.random(len(r)), codes_sorted))]
            rr = r.assign(hit_count=sh)
            null.append(chip_mean(session_table(rr, early_s), "delta").groupby("group_name").mean())
        null = pd.DataFrame(null)
        for g in ["MCC", "HCC", "CTL", "RST"]:
            rows.append(dict(early_window_min=w, group=g, delta=obs[g],
                             p_shuffle=(1 + (null[g] >= obs[g]).sum()) / (1 + N_PERM)))
    return pd.DataFrame(rows)


# ---------- B ----------
def regression_to_mean(t, rng):
    ctl = t[t.group_name == "CTL"]
    slope, intercept = np.polyfit(ctl.early, ctl.delta, 1)
    out = t[t.group_name.isin(CELLS + ["RST"])].copy()
    out["expected_delta"] = intercept + slope * out.early
    out["excess_delta"] = out.delta - out.expected_delta
    rows = []
    for g, d in out.groupby("group_name"):
        c = d.groupby("chip_id")[["delta", "expected_delta", "excess_delta"]].mean()
        boots = rng.choice(c.excess_delta.to_numpy(), size=(N_BOOT, len(c))).mean(axis=1)
        rows.append(dict(group=g, chips=len(c), observed_delta=c.delta.mean(),
                         expected_from_early_score=c.expected_delta.mean(),
                         excess_delta=c.excess_delta.mean(),
                         ci_lo=np.quantile(boots, 0.025), ci_hi=np.quantile(boots, 0.975),
                         ctl_slope=slope, ctl_intercept=intercept))
    return pd.DataFrame(rows), out


# ---------- C ----------
def hierarchical_bootstrap(t, rng):
    def resample_mean(d):
        chips = d.chip_id.unique()
        means = []
        groups = {c: d[d.chip_id == c].late.to_numpy() for c in chips}
        for _ in range(N_BOOT):
            pick = rng.choice(chips, len(chips))
            means.append(np.mean([rng.choice(groups[c], len(groups[c])).mean() for c in pick]))
        return np.array(means)
    ctl = resample_mean(t[t.group_name == "CTL"])
    rows = []
    for g in CELLS + ["RST"]:
        b = resample_mean(t[t.group_name == g]) - ctl
        rows.append(dict(group=g, late_minus_ctl=b.mean(), ci_lo=np.quantile(b, 0.025),
                         ci_hi=np.quantile(b, 0.975), p_le_0=(b <= 0).mean()))
    return pd.DataFrame(rows)


# ---------- D ----------
def across_days(t):
    rows = []
    d = t[t.group_name.isin(CELLS)].copy()
    d["date"] = pd.to_datetime(d.date)
    day = d.groupby(["group_name", "chip_id", "date"])[["early", "late"]].mean().reset_index()
    day["day_index"] = day.groupby("chip_id").date.rank(method="dense").astype(int)
    multi = day.groupby("chip_id").filter(lambda x: x.day_index.max() >= 3)
    for col in ["early", "late"]:
        rhos = multi.groupby("chip_id").apply(lambda x: spearmanr(x.day_index, x[col]).statistic, include_groups=False).dropna()
        rows.append(dict(measure=f"{col}_hits_vs_day", chips=len(rhos), median_rho=rhos.median(),
                         chips_positive=int((rhos > 0).sum()),
                         wilcoxon_p=wilcoxon(rhos).pvalue if len(rhos) > 5 else np.nan))
    return pd.DataFrame(rows), day


# ---------- E ----------
def _burst_windows(sid):
    rng = np.random.default_rng(SEED)
    ch, b, counts, dur, n_bins = binned_matrix(PROCESSED / "spikes" / f"{sid}.npz")
    active = np.flatnonzero(counts / dur >= ACTIVE_HZ)
    keep = np.isin(ch, active)
    cha, ba = ch[keep], b[keep]
    if active.size < 3:
        return sid, []
    obs = distinct_channels_per_bin(cha, ba, n_bins)
    null = distinct_channels_per_bin(cha, circular_shift(cha, ba, n_bins, rng), n_bins)
    burst = obs > max(np.quantile(null, 0.999), 2)
    onset = np.flatnonzero(burst[1:] & ~burst[:-1]) + 1
    per_win = np.bincount((onset * 0.05 // 300).astype(int), minlength=int(np.ceil(dur / 300)))
    rate = np.bincount((b * 0.05 // 300).astype(int), minlength=len(per_win))[: len(per_win)]
    return sid, [(w, per_win[w] / 5.0, rate[w] / 300.0 / max(active.size, 1)) for w in range(len(per_win))]


def neural_drift(sessions):
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        res = dict(ex.map(_burst_windows, sessions.session_id, chunksize=4))
    rows = []
    for s in sessions.itertuples():
        for w, br, fr in res[s.session_id]:
            rows.append(dict(session_id=s.session_id, condition=s.condition, cell_type=s.cell_type,
                             chip_id=s.chip_id, window=w, bursts_per_min=br, rate_hz=fr))
    return pd.DataFrame(rows)


# ---------- F ----------
def neural_behaviour(t):
    act = pd.read_csv(PROCESSED / "activity.csv", dtype={"chip_id": str})
    inf = pd.read_csv(PROCESSED / "information.csv", dtype={"chip_id": str})
    a = act.merge(inf[["session_id", "multi_info"]], on="session_id")
    a = a.assign(sync_excess=a.sync_obs - a.sync_null)
    cols = ["burst_per_min", "sync_excess", "multi_info", "mean_rate_hz"]
    day = a.groupby(["chip_id", "date", "condition"])[cols].mean().unstack("condition").dropna()
    diff = pd.DataFrame({c: day[(c, "gameplay")] - day[(c, "rest")] for c in cols})
    beh = t[t.group_name.isin(CELLS)].groupby(["chip_id", "date"])[["delta", "late"]].mean()
    m = diff.join(beh, how="inner").reset_index()
    rows = []
    for c in cols:
        for y in ["delta", "late"]:
            rho = spearmanr(m[c], m[y]).statistic
            # chip-level permutation: shuffle neural values among chip-days of the same chip
            rng = np.random.default_rng(1)
            null = []
            for _ in range(N_PERM):
                perm = m.groupby("chip_id")[c].transform(lambda x: x.sample(frac=1, random_state=rng.integers(1e9)).values)
                null.append(spearmanr(perm, m[y]).statistic)
            null = np.array(null)
            chip_level = m.groupby("chip_id")[[c, y]].mean()
            rows.append(dict(neural=c, behaviour=y, chip_days=len(m), chips=m.chip_id.nunique(),
                             spearman_rho=rho, p_within_chip_perm=(1 + (np.abs(null) >= abs(rho)).sum()) / (1 + N_PERM),
                             chip_level_rho=spearmanr(chip_level[c], chip_level[y]).statistic,
                             chip_level_p=spearmanr(chip_level[c], chip_level[y]).pvalue))
    return pd.DataFrame(rows), m


def main() -> int:
    rng = np.random.default_rng(SEED)
    r = load_rallies()
    t = session_table(r, 300)
    out = {}
    out["windows"] = window_sensitivity(r, rng)
    out["rtm"], rtm_sessions = regression_to_mean(t, rng)
    rtm_sessions.to_csv(PROCESSED / "robust_rtm_sessions.csv")
    out["hboot"] = hierarchical_bootstrap(t, rng)
    out["days"], day = across_days(t)
    day.to_csv(PROCESSED / "robust_days_table.csv", index=False)
    sessions = pd.read_csv(PROCESSED / "sessions.csv", dtype={"chip_id": str})
    drift = neural_drift(sessions)
    drift.to_csv(PROCESSED / "robust_drift_windows.csv", index=False)
    out["link"], link = neural_behaviour(t)
    link.to_csv(PROCESSED / "robust_link_table.csv", index=False)
    for k, v in out.items():
        v.to_csv(PROCESSED / f"robust_{k}.csv", index=False)
        print(f"== {k}\n{v.round(4).to_string()}\n")
    d = drift.groupby(["condition", "window"]).bursts_per_min.median().unstack()
    print("== drift (median bursts/min per 5-min window)\n", d.round(2).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

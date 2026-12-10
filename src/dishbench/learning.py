"""Step 3: does game performance change within a session, and is the change bigger than chance?

Unit of analysis: rallies from the authors' table (main_df). Performance = hits per rally.
    early  = rallies ending in minutes 0-5
    late   = rallies ending in minutes 5-20 (5-10 for 10-minute RST sessions)
    delta  = late mean - early mean, per session

Two nulls, so the claim does not rest on one:
  1. Order shuffle: hits are permuted across rallies within each session (keeps each session's
     overall performance, destroys any time trend). Repeated N_PERM times and aggregated exactly
     like the real data, giving a p-value for each group's mean delta.
  2. Controls from the paper: CTL (no cells, media only), IS (simulated random spikes) and RST
     (cells, paddle driven but no game input). A real learning effect should beat these.
Sessions from the same chip are not independent, so group comparisons use chip means.

Usage: python -m dishbench.learning -> data/processed/learning_sessions.csv, learning_stats.csv, learning_curve.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from .config import PROCESSED

EARLY_S = 300
N_PERM = 2000
SEED = 0
GROUPS = ["MCC", "HCC", "CTL", "IS", "RST"]


def session_deltas(r: pd.DataFrame, hits: np.ndarray) -> pd.Series:
    early = r.elapse_seconds < EARLY_S
    tmp = pd.DataFrame({"sid": r.sid.values, "early": early.values, "h": hits})
    m = tmp.groupby(["sid", "early"]).h.mean().unstack()
    return (m[False] - m[True]).rename("delta")


def main() -> int:
    r = pd.read_csv(PROCESSED / "rallies.csv", dtype={"chip_id": str})
    r = r[r.elapse_seconds <= 1200].copy()
    r["sid"] = r.group_name + "_" + r.chip_id + "_" + r.date + "_" + r.session.astype(str)

    # Per-session summary
    g = r.groupby("sid")
    sess = pd.DataFrame({
        "group_name": g.group_name.first(), "chip_id": g.chip_id.first(),
        "n_rallies": g.size(),
        "early_hits": r[r.elapse_seconds < EARLY_S].groupby("sid").hit_count.mean(),
        "late_hits": r[r.elapse_seconds >= EARLY_S].groupby("sid").hit_count.mean(),
        "early_ace": r[r.elapse_seconds < EARLY_S].groupby("sid").ace.mean(),
        "late_ace": r[r.elapse_seconds >= EARLY_S].groupby("sid").ace.mean(),
        "early_long": r[r.elapse_seconds < EARLY_S].groupby("sid").long_rally.mean(),
        "late_long": r[r.elapse_seconds >= EARLY_S].groupby("sid").long_rally.mean(),
    }).dropna(subset=["early_hits", "late_hits"])
    sess["delta"] = sess.late_hits - sess.early_hits
    sess.to_csv(PROCESSED / "learning_sessions.csv")

    r = r[r.sid.isin(sess.index)]
    sid_group = sess.group_name
    sid_chip = sess.chip_id

    def group_stat(deltas: pd.Series) -> pd.Series:
        # mean over chips of chip-mean delta
        d = pd.DataFrame({"d": deltas, "g": sid_group, "c": sid_chip})
        return d.groupby(["g", "c"]).d.mean().groupby("g").mean()

    obs = group_stat(sess.delta)
    rng = np.random.default_rng(SEED)
    hits = r.hit_count.to_numpy()
    sid_codes, _ = pd.factorize(r.sid)
    # Within-session shuffle: order rallies by (session, random key) and refill session blocks
    srt = np.argsort(sid_codes, kind="stable")
    codes_sorted = sid_codes[srt]
    hits_sorted = hits[srt]
    null = []
    for _ in range(N_PERM):
        keys = rng.random(len(hits))
        within = np.lexsort((keys, codes_sorted))  # permutation that shuffles within session blocks
        shuffled = np.empty_like(hits)
        shuffled[srt] = hits_sorted[within]
        null.append(group_stat(session_deltas(r, shuffled)))
    null = pd.DataFrame(null)

    rows = []
    for grp in GROUPS:
        if grp not in obs:
            continue
        s = sess[sess.group_name == grp]
        chip = s.groupby("chip_id")[["early_hits", "late_hits", "delta", "early_ace", "late_ace", "early_long", "late_long"]].mean()
        row = dict(
            group=grp, sessions=len(s), chips=len(chip),
            early_hits=chip.early_hits.mean(), late_hits=chip.late_hits.mean(),
            delta=obs[grp], null_mean=null[grp].mean(), null_sd=null[grp].std(),
            p_order_shuffle=(1 + (null[grp] >= obs[grp]).sum()) / (1 + N_PERM),
            early_ace=chip.early_ace.mean(), late_ace=chip.late_ace.mean(),
            early_long=chip.early_long.mean(), late_long=chip.late_long.mean(),
        )
        for ctrl in ["CTL", "RST"]:
            if grp in ("MCC", "HCC"):
                c = sess[sess.group_name == ctrl].groupby("chip_id").delta.mean()
                row[f"p_delta_vs_{ctrl}"] = mannwhitneyu(chip.delta, c, alternative="greater").pvalue
                cl = sess[sess.group_name == ctrl].groupby("chip_id").late_hits.mean()
                row[f"p_late_vs_{ctrl}"] = mannwhitneyu(chip.late_hits, cl, alternative="greater").pvalue
        rows.append(row)
    st = pd.DataFrame(rows)
    st.to_csv(PROCESSED / "learning_stats.csv", index=False)
    print(st.round(4).T.to_string())

    # Minute-by-minute curve: chip means, bootstrap CI over chips
    r["minute"] = (r.elapse_seconds // 60).clip(upper=19).astype(int)
    cm = r.groupby(["group_name", "chip_id", "minute"]).hit_count.mean().reset_index()
    out = []
    for (grp, minute), d in cm.groupby(["group_name", "minute"]):
        v = d.hit_count.to_numpy()
        boots = rng.choice(v, size=(2000, len(v)), replace=True).mean(axis=1)
        out.append(dict(group=grp, minute=minute, mean=v.mean(), lo=np.quantile(boots, 0.025),
                        hi=np.quantile(boots, 0.975), chips=len(v)))
    pd.DataFrame(out).to_csv(PROCESSED / "learning_curve.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

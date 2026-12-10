"""Step 1: characterize activity per session.

Metrics (all on 50 ms bins, the bin width used by Habibollahi et al. 2023):
    n_active        channels firing at >= ACTIVE_HZ
    mean_rate_hz    mean firing rate over active channels
    burst_per_min   network bursts per minute. A bin is "burst" when the number of distinct
                    channels firing exceeds the 99.9th percentile of the same count in a
                    surrogate where each channel's spike train is circularly shifted by a
                    random offset (keeps each channel's rate and timing, destroys co-firing).
    sync_obs        mean pairwise correlation of binned counts among the TOP_N most active channels
    sync_null       same, on the circular-shift surrogate
    pr              participation ratio of the TOP_N x TOP_N correlation matrix (effective
                    number of independent dimensions; TOP_N would mean fully independent)
    pr_null         same, on the surrogate

Usage: python -m dishbench.activity   -> data/processed/activity.csv
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .config import FS_HZ, PROCESSED

BIN_S = 0.05
ACTIVE_HZ = 0.1
TOP_N = 32
SEED = 0


def binned_matrix(path, bin_s: float = BIN_S):
    z = np.load(path)
    ch, s, counts = z["channel"], z["sample"], z["counts"]
    dur = (s.max() + 1) / FS_HZ if s.size else 0.0
    n_bins = int(np.ceil(dur / bin_s))
    b = (s / (FS_HZ * bin_s)).astype(np.int64)
    return ch, b, counts, dur, n_bins


def circular_shift(ch, b, n_bins, rng):
    offsets = rng.integers(0, n_bins, size=int(ch.max()) + 1 if ch.size else 1)
    return (b + offsets[ch]) % n_bins


def distinct_channels_per_bin(ch, b, n_bins):
    key = np.unique(b.astype(np.int64) * 2048 + ch)
    return np.bincount(key // 2048, minlength=n_bins)


def count_matrix(ch, b, chans, n_bins):
    idx = {c: i for i, c in enumerate(chans)}
    m = np.isin(ch, chans)
    rows = np.array([idx[c] for c in ch[m]], dtype=np.int64)
    X = np.zeros((len(chans), n_bins), dtype=np.float32)
    np.add.at(X, (rows, b[m]), 1)
    return X


def corr_stats(X):
    X = X[X.std(axis=1) > 0]
    if X.shape[0] < 3:
        return np.nan, np.nan, X.shape[0]
    C = np.corrcoef(X)
    n = C.shape[0]
    sync = (C.sum() - n) / (n * (n - 1))
    ev = np.clip(np.linalg.eigvalsh(C), 0, None)
    pr = ev.sum() ** 2 / (ev ** 2).sum()
    return float(sync), float(pr), n


def session_metrics(path):
    rng = np.random.default_rng(SEED)
    ch, b, counts, dur, n_bins = binned_matrix(path)
    rates = counts / dur
    active = np.flatnonzero(rates >= ACTIVE_HZ)
    out = dict(
        n_active=int(active.size),
        mean_rate_hz=float(rates[active].mean()) if active.size else np.nan,
        total_rate_hz=float(counts.sum() / dur),
    )
    keep = np.isin(ch, active)
    cha, ba = ch[keep], b[keep]
    if active.size < 3:
        return out
    bs = circular_shift(cha, ba, n_bins, rng)
    obs = distinct_channels_per_bin(cha, ba, n_bins)
    null = distinct_channels_per_bin(cha, bs, n_bins)
    thr = max(np.quantile(null, 0.999), 2)
    burst_bins = obs > thr
    onsets = np.flatnonzero(burst_bins[1:] & ~burst_bins[:-1]).size + int(burst_bins[0])
    out.update(
        burst_threshold_channels=float(thr),
        burst_per_min=onsets / (dur / 60),
        frac_time_in_burst=float(burst_bins.mean()),
    )
    top = active[np.argsort(rates[active])[::-1][:TOP_N]]
    so, po, n = corr_stats(count_matrix(cha, ba, top, n_bins))
    sn, pn, _ = corr_stats(count_matrix(cha, bs, top, n_bins))
    out.update(n_top=n, sync_obs=so, sync_null=sn, pr=po, pr_null=pn)
    return out


def _run(row):
    path = PROCESSED / "spikes" / f"{row['session_id']}.npz"
    return {"session_id": row["session_id"], **session_metrics(path)}


def main() -> int:
    sessions = pd.read_csv(PROCESSED / "sessions.csv", dtype={"chip_id": str})
    rows = sessions.to_dict("records")
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        res = list(ex.map(_run, rows, chunksize=4))
    df = sessions.merge(pd.DataFrame(res), on="session_id")
    df.to_csv(PROCESSED / "activity.csv", index=False)
    print(f"activity.csv: {len(df)} sessions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

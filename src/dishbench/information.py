"""Step 2: information measures on population states.

For each session, the WORD_N most active channels are binarized in 50 ms bins
(1 = at least one spike). Each bin is then a WORD_N-bit population "word".

    h_word        entropy of the word distribution, bits per bin (Miller-Madow corrected)
    h_indep       sum of single-channel entropies (what the words would carry if channels were independent)
    multi_info    h_indep - h_word: bits per bin shared across channels (coordination)
    multi_info_null  the same on a per-channel circular-shift surrogate (should be ~0)
    bits_per_s_all   upper bound on the rate of distinguishable states from all active channels,
                  sum of single-channel binary entropies / bin width (assumes independence; with the
                  small multi-information measured above, this is close)

Stimulus-response mutual information is not computed: the public files do not contain the
sensory stimulation times, so there is no stimulus variable to condition on.

Usage: python -m dishbench.information -> data/processed/information.csv
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .activity import ACTIVE_HZ, SEED, binned_matrix, circular_shift, count_matrix
from .config import PROCESSED

WORD_N = 10
BIN_S = 0.05


def entropy_mm(counts: np.ndarray) -> float:
    """Plug-in entropy in bits with Miller-Madow bias correction."""
    counts = counts[counts > 0]
    n = counts.sum()
    p = counts / n
    return float(-(p * np.log2(p)).sum() + (len(counts) - 1) / (2 * n * np.log(2)))


def word_stats(B: np.ndarray):
    words = (B.astype(np.int64) << np.arange(B.shape[0])[:, None]).sum(axis=0)
    h_word = entropy_mm(np.bincount(words))
    h_ind = sum(entropy_mm(np.bincount(row.astype(np.int64), minlength=2)) for row in B)
    return h_word, h_ind


def binary_entropy(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def session_info(path):
    rng = np.random.default_rng(SEED)
    ch, b, counts, dur, n_bins = binned_matrix(path, BIN_S)
    rates = counts / dur
    active = np.flatnonzero(rates >= ACTIVE_HZ)
    if active.size < WORD_N:
        return {}
    keep = np.isin(ch, active)
    cha, ba = ch[keep], b[keep]
    top = active[np.argsort(rates[active])[::-1][:WORD_N]]
    B = count_matrix(cha, ba, top, n_bins) > 0
    Bn = count_matrix(cha, circular_shift(cha, ba, n_bins, rng), top, n_bins) > 0
    hw, hi = word_stats(B)
    hwn, hin = word_stats(Bn)
    A = count_matrix(cha, ba, active, n_bins) > 0
    return dict(
        h_word=hw, h_indep=hi, multi_info=hi - hw, multi_info_null=hin - hwn,
        frac_silent_words=float((~B.any(axis=0)).mean()),
        bits_per_s_top=hw / BIN_S,
        bits_per_s_all=float(binary_entropy(A.mean(axis=1)).sum() / BIN_S),
    )


def _run(row):
    return {"session_id": row["session_id"], **session_info(PROCESSED / "spikes" / f"{row['session_id']}.npz")}


def main() -> int:
    sessions = pd.read_csv(PROCESSED / "sessions.csv", dtype={"chip_id": str})
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        res = list(ex.map(_run, sessions.to_dict("records"), chunksize=4))
    df = sessions.merge(pd.DataFrame(res), on="session_id")
    df.to_csv(PROCESSED / "information.csv", index=False)
    print(f"information.csv: {df.h_word.notna().sum()} sessions with >= {WORD_N} active channels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

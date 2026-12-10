"""Turn the raw DishBrain pickles into plain arrays the analysis reads.

Outputs (all under data/processed, never committed because of the data license):
    sessions.csv            one row per recording session with metadata and spike counts
    rallies.csv             one row per rally (hit count, ace, long rally) from the authors' table
    spikes/<id>.npz         per session: channel (int16) and sample (int64) of every spike, time-sorted

Usage:
    python -m dishbench.process                 # all sessions
    python -m dishbench.process --limit 5       # quick test on 5 sessions per condition
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import safe_pickle
from .config import FS_HZ, GROUP_NAMES, PROCESSED, RAW, cell_type_from_tag

SPIKE_FILES = {
    "gameplay": "spike_trains_all.pkl",
    "rest": "spike_trains_all_rest.pkl",
    "fb_stimulus": "spike_trains_all_regular.pkl",
    "fb_silent": "spike_trains_all_silent.pkl",
    "fb_none": "spike_trains_all_openloop.pkl",
}
N_READOUT_CHANNELS = 1024


def session_id(condition: str, chip_id, date, session) -> str:
    return f"{condition}_{chip_id}_{pd.Timestamp(date):%Y%m%d}_s{int(session)}"


def flatten_spikes(spike_dict: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """{'channel_k': array of sample indices} -> (channel, sample) sorted by time, plus per-channel counts."""
    # Channel labels are MaxOne readout channels 0..1023; some sessions list fewer than 1024.
    labels = {key: int(str(key).split("_")[-1]) for key in spike_dict}
    n_ch = max(N_READOUT_CHANNELS, max(labels.values(), default=-1) + 1)
    chans, samples = [], []
    counts = np.zeros(n_ch, dtype=np.int64)
    for key, times in spike_dict.items():
        ch = labels[key]
        t = np.asarray(times, dtype=np.int64)
        counts[ch] = t.size
        chans.append(np.full(t.size, ch, dtype=np.int16))
        samples.append(t)
    ch = np.concatenate(chans) if chans else np.empty(0, np.int16)
    s = np.concatenate(samples) if samples else np.empty(0, np.int64)
    order = np.argsort(s, kind="stable")
    return ch[order], s[order], counts


def process_spikes(condition: str, limit: int | None) -> list[dict]:
    path = RAW / SPIKE_FILES[condition]
    if not path.exists():
        print(f"  skip {condition}: {path.name} not downloaded")
        return []
    df = safe_pickle.load(path)
    if limit:
        df = df.head(limit)
    out_dir = PROCESSED / "spikes"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for rec in df.itertuples(index=False):
        sid = session_id(condition, rec.chip_id, rec.date, rec.session)
        ch, s, counts = flatten_spikes(rec.spike_times)
        np.savez_compressed(out_dir / f"{sid}.npz", channel=ch, sample=s, counts=counts)
        dur = (s.max() + 1) / FS_HZ if s.size else 0.0
        rows.append(
            dict(
                session_id=sid,
                condition=condition,
                chip_id=str(rec.chip_id),
                date=pd.Timestamp(rec.date).date().isoformat(),
                session=int(rec.session),
                tag=rec.tag,
                cell_type=cell_type_from_tag(rec.tag),
                n_channels_listed=len(rec.spike_times),
                n_spikes=int(s.size),
                duration_s=round(float(dur), 3),
                median_channel_rate_hz=float(np.median(counts) / dur) if dur else np.nan,
            )
        )
    print(f"  {condition}: {len(rows)} sessions")
    return rows


def process_rallies() -> pd.DataFrame:
    m = pd.read_csv(RAW / "in_vitro_cells_sentience_main_df.csv", index_col=0)
    m["group_name"] = m["group"].map(GROUP_NAMES)
    m["cell_type"] = m["tag"].map(cell_type_from_tag)
    keep = [
        "group", "group_name", "cell_type", "tag", "chip_id", "date", "session_num",
        "elapse_seconds", "elapse_minute_rounded", "half", "hit_count", "ace", "long_rally",
    ]
    m = m[keep].rename(columns={"session_num": "session"})
    m["chip_id"] = m["chip_id"].astype(str)
    m["session"] = m["session"].astype(int)
    return m.sort_values(["chip_id", "date", "session", "elapse_seconds"]).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="max sessions per condition (for testing)")
    args = ap.parse_args(argv)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    rallies = process_rallies()
    rallies.to_csv(PROCESSED / "rallies.csv", index=False)
    print(f"rallies.csv: {len(rallies)} rallies from "
          f"{rallies.groupby(['chip_id', 'date', 'session']).ngroups} sessions")

    rows = []
    for cond in SPIKE_FILES:
        rows += process_spikes(cond, args.limit)
    sessions = pd.DataFrame(rows)

    # Link spike sessions to rally records. Chip and date match reliably. Session numbers do
    # not: the authors' tables number sessions differently from the spike files (checked
    # 2026-12-10), so a same-number match is recorded but treated as unverified.
    r_str = rallies[["chip_id", "date", "session"]].astype(str).drop_duplicates()
    day_keys = set(zip(r_str.chip_id, r_str.date))
    sess_keys = set(zip(r_str.chip_id, r_str.date, r_str.session))
    sessions["rallies_same_day"] = [(r.chip_id, r.date) in day_keys for r in sessions.itertuples()]
    sessions["rallies_same_session_number"] = [
        (r.chip_id, r.date, str(r.session)) in sess_keys for r in sessions.itertuples()
    ]
    sessions.to_csv(PROCESSED / "sessions.csv", index=False)
    print(f"sessions.csv: {len(sessions)} sessions; "
          f"{int(sessions.rallies_same_day.sum())} have rally records from the same chip and day")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

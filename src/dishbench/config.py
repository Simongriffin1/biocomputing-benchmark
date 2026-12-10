"""Paths and dataset constants shared by the pipeline and the analysis."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"

# Kagan et al. 2022 (Neuron) code and data, CC BY-NC-ND 4.0.
# https://doi.org/10.17605/osf.io/5u6qv
OSF_NODE = "5u6qv"
OSF_API = f"https://api.osf.io/v2/nodes/{OSF_NODE}/files/osfstorage/"

# Files the core analysis needs. Sizes are in bytes as listed by OSF on 2026-12-10.
CORE_FILES = {
    "license.txt": 17_582,
    "in_vitro_cells_sentience_main_df.csv": 10_735_786,
    "spike_trains_all.pkl": 348_911_449,
    "spike_trains_all_rest.pkl": 182_186_765,
}

# Optional: feedback-condition experiments (stimulus / silent / no feedback).
FEEDBACK_FILES = {
    "spike_trains_all_regular.pkl": 270_391_592,
    "spike_trains_all_silent.pkl": 216_616_888,
    "spike_trains_all_openloop.pkl": 155_182_231,
    "feedback_regular_stim.pkl": 7_770_285,
    "feedback_silent_feedback.pkl": 4_194_865,
    "feedback_open_loop.pkl": 5_672_039,
}

# MaxOne HD-MEA sampling rate used by DishBrain (spike times are sample indices).
FS_HZ = 20_000

# Group codes used in the authors' main analysis notebook.
GROUP_NAMES = {0: "MCC", 1: "CTL", 2: "HCC", 3: "RST", 4: "IS"}
GROUP_LABELS = {
    "MCC": "mouse cortical cells, gameplay",
    "HCC": "human iPSC-derived cortical cells, gameplay",
    "CTL": "media-only control (no cells)",
    "RST": "cells at rest (paddle moves, no game input)",
    "IS": "in-silico control (simulated random spiking)",
}


def cell_type_from_tag(tag: str) -> str:
    """Cell source from session tag, following the authors' Spike_data notebook."""
    t = tag.lower()
    if "ctl" in t:
        return "none"
    if "in-silico" in t:
        return "in-silico"
    if any(k in t for k in ("gfp", "ngn2", "tdt")):
        return "human"
    return "mouse"

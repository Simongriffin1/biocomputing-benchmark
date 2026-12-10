"""Step 4b: energy per game decision, biology vs silicon, as explicit ranges.

Every input is either a published figure (with link) or a labeled assumption.
A "decision" is one 10 ms game update (DishBrain updates the paddle every 10 ms; Kagan et al. 2022).

Usage: python -m dishbench.energy -> data/processed/energy.csv
"""
from __future__ import annotations

import pandas as pd

from .config import PROCESSED

DECISIONS_PER_S = 100  # 10 ms game step (Kagan et al. 2022, STAR Methods)
AVOGADRO = 6.022e23

SOURCES = {
    "kagan": "https://pmc.ncbi.nlm.nih.gov/articles/PMC9747182",
    "attwell": "https://bionumbers.hms.harvard.edu/bionumber.aspx?id=108671",
    "levy": "https://pmc.ncbi.nlm.nih.gov/articles/PMC8106317",
    "bala": "https://pmc.ncbi.nlm.nih.gov/articles/PMC8364152",
    "cl1": "https://spectrum.ieee.org/biological-computer-for-sale",
    "horowitz": "https://www.Gwern.net/doc/cs/hardware/2014-horowitz-2.pdf",
    "h100": "https://www.nvidia.com/en-us/data-center/h100/",
}

# --- Biology inputs ---------------------------------------------------------------
CELLS_PLATED = (8e5, 1e6)             # Kagan 2022: ~800,000 mouse; ~10^6 human cells per MEA
NEURON_FRACTION_SURVIVING = (0.1, 1.0)  # ASSUMPTION: share of plated cells alive and neuronal at test
J_PER_ATP = 36_000 / AVOGADRO          # Levy & Calvert 2021 use 36 kJ/mol ATP
ATP_PER_NEURON_S_4HZ = 2.85e9          # Attwell & Laughlin 2001 (signalling, rodent, 4 Hz mean rate)
W_PER_NEURON_HUMAN = 2e-9              # Balasubramanian 2021: ~2e-9 W per human grey-matter neuron (total)
CL1_RACK_W, CL1_UNITS = (850, 1000), 30  # IEEE Spectrum 2025: 30-unit CL1 rack draws 850-1,000 W

# --- Silicon inputs ---------------------------------------------------------------
PJ_PER_OP = (0.35, 70.0)  # low: H100 peak FP16 with sparsity, 700 W / 1,979 TFLOPS (my arithmetic);
                          # high: 70 pJ per instruction on a simple 45 nm processor (Horowitz 2014)


def rows():
    out = []
    n_lo = CELLS_PLATED[0] * NEURON_FRACTION_SURVIVING[0]
    n_hi = CELLS_PLATED[1] * NEURON_FRACTION_SURVIVING[1]
    w_lo = ATP_PER_NEURON_S_4HZ * J_PER_ATP  # signalling only, at 4 Hz (cultures fire ~0.5 Hz, so generous)
    w_hi = W_PER_NEURON_HUMAN
    out.append(dict(system="Culture, neurons' metabolism only",
                    j_per_decision_lo=n_lo * w_lo / DECISIONS_PER_S,
                    j_per_decision_hi=n_hi * w_hi / DECISIONS_PER_S,
                    basis=f"{n_lo:.0e}-{n_hi:.0e} neurons x {w_lo:.1e}-{w_hi:.0e} W each / 100 decisions/s",
                    sources="kagan, attwell, levy, bala; neuron survival is an assumption"))
    out.append(dict(system="Culture, whole system (CL1 unit incl. life support)",
                    j_per_decision_lo=CL1_RACK_W[0] / CL1_UNITS / DECISIONS_PER_S,
                    j_per_decision_hi=CL1_RACK_W[1] / CL1_UNITS / DECISIONS_PER_S,
                    basis="850-1,000 W per 30-unit rack / 100 decisions/s",
                    sources="cl1; assumes DishBrain-class hardware draws like a CL1"))
    sil = pd.read_csv(PROCESSED / "silicon_summary.csv", index_col=0)
    for player, label in [("qtable", "Q-table learner"), ("reservoir", "64-unit reservoir"), ("tracker", "Hand-coded tracker")]:
        ops = sil.loc[player, "ops_per_step"]
        out.append(dict(system=f"Silicon, {label}, arithmetic only",
                        j_per_decision_lo=ops * PJ_PER_OP[0] * 1e-12,
                        j_per_decision_hi=ops * PJ_PER_OP[1] * 1e-12,
                        basis=f"{ops} ops x 0.35-70 pJ/op",
                        sources="horowitz, h100 (my arithmetic)"))
    return pd.DataFrame(out)


def main() -> int:
    df = rows()
    df.to_csv(PROCESSED / "energy.csv", index=False)
    pd.set_option("display.width", 200)
    print(df[["system", "j_per_decision_lo", "j_per_decision_hi", "basis"]].to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

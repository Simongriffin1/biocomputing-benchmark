# What does a dish of neurons actually compute?

**Read the article: https://simongriffin1.github.io/biocomputing-benchmark/**

A benchmark of living neurons as a computer, built from public recordings.

## The question

Companies and labs now grow human and mouse neurons on electrode chips and connect them to computers. The best-known example is DishBrain, where cultured neurons played a simplified game of Pong and got better over about 20 minutes ([Kagan et al. 2022, Neuron](https://pmc.ncbi.nlm.nih.gov/articles/PMC9747182)). The pitch is that biological tissue could compute with far less energy than chips. This project tries to put numbers on that pitch using the data the DishBrain team made public:

1. How much information does the neural activity carry? (firing, bursts, synchrony, how many independent patterns the network uses, entropy)
2. Does activity and game performance change over a session, and is that change bigger than chance? Every claim is tested against shuffled data and against the paper's own controls (a chip with no cells, and simulated random spiking).
3. What does one game decision cost in energy, compared with the smallest silicon system that plays the same game as well? Energy figures are ranges with every assumption written down, because nobody has measured a culture's energy use while it computes.
4. Where does the biology win, where does it lose, and what is the real bottleneck?

## The data

Spike recordings and game logs from Kagan et al. 2022, shared by Cortical Labs on OSF: [doi.org/10.17605/osf.io/5u6qv](https://doi.org/10.17605/osf.io/5u6qv). What I verified on 10 Dec 2026:

- 355 twenty-minute gameplay sessions and 233 ten-minute rest sessions, 33 chips, mouse and human cultures.
- Spike times on 1,024 recording channels of a MaxOne high-density electrode array, 20,000 samples per second.
- A rally-by-rally table (34,046 rallies, 399 sessions) including the paper's no-cell and in-silico control groups.

**License:** CC BY-NC-ND 4.0. This repository therefore contains no data. The pipeline downloads it straight from OSF, and only my own code, figures and statistics are published here.

**Known limitation:** the spike files and the game tables number sessions differently, so a gameplay recording can be matched to its game log by chip and day, but not reliably to the exact session. The analysis says where this matters.

## Reproduce this

Needs Python 3.11 or newer and about 1 GB of disk.

```bash
git clone <this repo> && cd biocomputing-benchmark
python3 -m pip install -r requirements.txt
make data      # downloads ~540 MB from OSF, checks sizes and checksums
make process   # builds data/processed (~150 MB, ~1-2 minutes)
make analysis  # main figures and statistics (~10 minutes)
make robustness # robustness checks and silicon sensitivity (~30 minutes)
make site      # rebuild the article in docs/ from the results
```

`make test-pipeline` runs a five-session version for a quick check.

## Layout

```
data/raw/          downloaded OSF files (not committed)
data/processed/    sessions.csv, rallies.csv, spikes/<session>.npz (not committed)
src/dishbench/     download, processing and analysis code
notebooks/         one notebook per analysis step
figures/           figures used in the write-up
writeup/           project page, findings log and two-page memo
docs/              GitHub Pages article (built by scripts/build_site.py)
scripts/           site build script
```

## A note on safety

The original files are Python pickles, which can run code when loaded. `src/dishbench/safe_pickle.py` only allows the pandas and numpy classes these files need and refuses anything else.

## Sources

Phase 1 research memo with every dataset and paper checked: linked from the project page once published.

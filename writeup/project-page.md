---
title: "What does a dish of neurons actually compute?"
date: 2026-12-10
summary: "I reanalyzed the public DishBrain recordings to measure how much information cultured neurons carry, whether they learn, and what each game decision costs in energy compared with the smallest silicon system that plays the same game."
---

# What does a dish of neurons actually compute?

## The question

Several companies now grow human neurons on electrode chips and sell or rent them as computers. The best-known result behind this is DishBrain: in 2022, Kagan and colleagues connected cultured mouse and human neurons to a simplified game of Pong and reported that the cultures played better after a few minutes ([Kagan et al. 2022, Neuron](https://pmc.ncbi.nlm.nih.gov/articles/PMC9747182)). The usual pitch is that living neurons will compute with far less energy than chips.

I wanted numbers instead of a pitch. Using only public data, I asked four questions:

1. How much information does the activity of a dish of neurons carry?
2. Does it change while the neurons play, and is the change bigger than chance?
3. What does one game decision cost in energy, compared with the smallest silicon system that plays the same game?
4. Where does the biology win, where does it lose, and what is holding it back?

## The data

The DishBrain team shared their recordings on OSF ([doi.org/10.17605/osf.io/5u6qv](https://doi.org/10.17605/osf.io/5u6qv), CC BY-NC-ND 4.0). I used:

- 355 twenty-minute gameplay recordings and 233 ten-minute rest recordings from 33 chips, with spike times on 1,024 channels sampled 20,000 times per second.
- The authors' rally-by-rally game table: 34,046 rallies from 399 sessions, including two controls the paper ran. One is a chip with no cells, where the paddle is driven by electrode noise. The other is cells that move the paddle but receive no game input ("rest").

I first planned to use a different dataset, the Potter lab's developing cortical cultures, but its archive is offline. The DishBrain data turned out to be a better fit, since it is the only public culture dataset with a real task.

Two limits come from the data itself. The public files do not include the times of the sensory stimulation pulses, so I could not measure stimulus-response information directly. And the spike files and game tables number sessions differently, so I could link a recording to its game log by chip and day but not to the exact session.

## What I found

### 1. The activity is sparse, nearly independent, and changes during play

![Gameplay vs rest](../figures/01_activity.png)

Of 1,024 channels, a median of 77 fire at least once every 10 seconds, at about 0.4 to 0.6 spikes per second each. Activity across channels is barely correlated: the 32 most active channels use 93 to 96 percent of the independent dimensions they could. Playing the game changes this in a consistent direction. Compared with rest on the same chip and day, gameplay has about twice as many network bursts per minute (11 vs 5) and more synchrony, with both higher on 27 of 30 chips. Part of that is simply the response to the sensory stimulation that gameplay adds.

### 2. Lots of raw information, little of it shared

![Information measures](../figures/02_information.png)

Treating 10 channels as a 10-bit pattern every 50 ms, the dish produces about 76 to 89 bits per second of state entropy. Across all active channels the upper bound is a few hundred bits per second. During play the activity becomes quieter and more coordinated: the share of silent 50 ms windows rises from 31 to 46 percent, and the information shared across channels roughly doubles. That shared part is still small, about 2 percent of the total, though it is well above what shuffled data produce.

### 3. The cultures improve, but less than the headline suggests

![Learning](../figures/03_learning.png)

Hits per rally rise from 0.63 to 0.96 for human cultures and from 0.64 to 0.88 for mouse cultures, comparing the first 5 minutes with the remaining 15. Shuffling the order of rallies within each session 2,000 times never produced a change that large, and the no-cell control does not improve. So something real happens. Three things make it smaller than it looks:

- The cultures start below the no-cell control (0.63 vs 0.80 hits per rally). Half to two-thirds of the gain is getting back to the level of a paddle driven by noise.
- Cells with no game input also improve (+0.14, p = 0.003). The human gain beats this rest control; the mouse gain does not.
- Each condition rests on 6 to 9 chips.

The defensible result: after about 5 to 7 minutes, cultured neurons hit 18 to 29 percent more balls per rally than an empty chip.

### 4. The smallest silicon learner plays about 4 to 5 times better, for far less energy

![Silicon comparison and energy](../figures/04_silicon.png)

The DishBrain game code and court dimensions are not public, so I built a matched Pong: 10 ms steps, the same coarse input the cells got (ball height in 8 bins, distance in 4), reward on hits and penalty on misses, and the same 68 rallies per session. I set the paddle size so that a randomly moving paddle scores what the no-cell control scores (0.75 vs 0.76 hits per rally). Its ace rate then matched the control's to within 0.03, which I did not tune.

With default settings and no tuning, a 32-state lookup table that learns from reward reaches about 4.5 hits per rally within the first 18 rallies. A 64-unit reservoir network reaches 2.5. The cultures reach about 0.9. A three-line rule that moves toward the ball never misses.

Energy per 10 ms decision, with every input sourced or labeled:

| System | Joules per decision | Basis |
|---|---|---|
| Culture, neurons' own metabolism | 1e-7 to 2e-5 | 80,000 to 1,000,000 neurons at 1.7e-10 to 2e-9 W each ([Attwell and Laughlin 2001](https://bionumbers.hms.harvard.edu/bionumber.aspx?id=108671), [Levy and Calvert 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8106317), [Balasubramanian 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8364152)); how many plated cells survive as neurons is my assumption |
| Culture, whole system with life support | about 0.3 | 850 to 1,000 W per 30-unit CL1 rack ([IEEE Spectrum 2025](https://spectrum.ieee.org/biological-computer-for-sale)) |
| 64-unit reservoir, arithmetic only | 7e-9 to 1.4e-6 | about 20,000 operations at 0.35 to 70 pJ each ([Horowitz 2014](https://www.Gwern.net/doc/cs/hardware/2014-horowitz-2.pdf), [NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/)) |
| Lookup-table learner, arithmetic only | 4e-12 to 8e-10 | 12 operations at 0.35 to 70 pJ each |

The neurons' metabolism alone costs 160 to 5 million times more per decision than the lookup table's arithmetic, and overlaps with the reservoir. The silicon numbers leave out memory, idle and system power, so they are a floor. The biological range counts the whole culture, most of which is not working on the task.

## What it means

On this task, with this data, the biology loses on performance, on energy and on reliability. It does have one thing silicon does not: nobody wrote a learning algorithm for it, and it still shifted its activity and its play within minutes.

The likely bottleneck is the interface, not the neurons. The activity spans about 30 independent dimensions and a few hundred bits per second, but the paddle reads one fixed, untrained direction in that space: the difference between two electrode regions chosen in advance. Silicon learners learn their readout; the culture has to reshape itself to suit an arbitrary one. The second bottleneck is energy overhead: keeping the cells alive costs roughly ten thousand to two million times more than the neurons themselves use.

## What I would do next

One experiment would settle most of this. Run the same game while:

1. logging every stimulation pulse, so stimulus-response information can be measured directly;
2. training a readout on all 1,024 channels instead of two fixed regions, to test whether the interface, not the tissue, limits performance;
3. measuring the culture's oxygen use during play and rest, to replace the published-estimate energy range with a measurement;
4. repeating across days to see whether the gains last.

If a full-array readout brings the culture close to the lookup table's performance at the low end of the metabolic range, biological computing has a real case. If not, a dish of neurons is an excellent model of plasticity but not a competitive computer.

## Limitations

- Recordings and game logs link only by chip and day, so I did not test whether neural changes predict game improvement within a session.
- No stimulation times are public, so no stimulus-response mutual information.
- My Pong is calibrated to DishBrain's chance level, not copied from its geometry.
- Silicon energy is an arithmetic floor. Biological energy is a range from published estimates plus one assumption about neuron survival.
- The silicon players were not tuned, so their scores are a floor on what small silicon learners can do.

## Reproduce this

The code is at `github.com/Simongriffin1/biocomputing-benchmark`. With Python 3.11 or newer and about 1 GB of disk:

```bash
git clone https://github.com/Simongriffin1/biocomputing-benchmark && cd biocomputing-benchmark
python3 -m pip install -r requirements.txt
make data       # downloads ~540 MB from OSF and checks checksums
make process    # builds the processed arrays (~1 to 2 minutes)
make analysis   # all statistics and figures (~10 minutes)
```

The data license does not allow redistribution, so the repository holds only code, figures and statistics. Everything else is downloaded from the authors' OSF page.

## Sources

- Kagan et al. 2022, In vitro neurons learn and exhibit sentience when embodied in a simulated game-world, Neuron. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9747182). Data: [OSF 5u6qv](https://doi.org/10.17605/osf.io/5u6qv).
- Habibollahi et al. 2023, Critical dynamics arise during structured information presentation within embodied in vitro neuronal networks, Nature Communications. [Link](https://www.nature.com/articles/s41467-023-41020-3).
- Khajehnejad et al. 2025, Dynamic network plasticity and sample efficiency in biological neural cultures, Cyborg and Bionic Systems. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12320521/).
- Smirnova et al. 2023, Organoid intelligence, Frontiers in Science. [PDF](https://www.frontiersin.org/articles/10.3389/fsci.2023.1017235/pdf).
- Attwell and Laughlin 2001, An energy budget for signaling in the grey matter of the brain. [PubMed](https://pubmed.ncbi.nlm.nih.gov/11598490/).
- Levy and Calvert 2021, Communication consumes 35 times more energy than computation in the human cortex, PNAS. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC8106317).
- Balasubramanian 2021, Brain power, PNAS. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC8364152).
- Horowitz 2014, Computing's energy problem (and what we can do about it), ISSCC. [PDF](https://www.Gwern.net/doc/cs/hardware/2014-horowitz-2.pdf).
- NVIDIA H100 specifications. [Link](https://www.nvidia.com/en-us/data-center/h100/).
- Cuthrell 2025, IEEE Spectrum, on the Cortical Labs CL1. [Link](https://spectrum.ieee.org/biological-computer-for-sale).

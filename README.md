# Classical vs. Deep Learning Motif Discovery

Final project for SCIE6062001 Computational Biology, COMP6696001 Research Methodology,
Artificial Intelligence and COMP6705001 Distributed Systems, BINUS University.

Brian Yuktipada (2802523004) · Jerico Tjan (2802521112)

This README is the full report of the project. The IEEE paper condenses it.

## Summary

We asked when a small convolutional neural network (CNN) finds a transcription-factor motif
as well as two classical methods, expectation maximisation (EM) and Gibbs sampling, and
what it costs. All three methods received the same input and the same tuning budget. We
planted JASPAR motifs into synthetic DNA (720 datasets, two generators, 4,320 jobs) and ran
the methods on real ChIP-seq peaks from ENCODE (150 datasets, 900 jobs).

The classical methods won. On synthetic data the CNN's motif scored 0.24 lower than EM's
(similarity, 95% CI 0.22 to 0.26) and lost on 87% of datasets. It needed 500 to 2,000
sequences where EM and Gibbs sampling needed 50 to 100. On ENCODE peaks the similarity gap
shrank to 0.085 (CI 0.063 to 0.109), and the CNN lost on 83% of datasets. EM and Gibbs sampling
finished close to each other. The CNN's advantage is speed: at N = 2,000 a CNN job took 36 s
and an EM job 540 s.

We ran all 5,220 jobs on a runner we wrote: a coordinator and workers that talk over TCP. You
can kill a worker or the coordinator mid-run, restart it, and get identical results on any
number of machines. Four workers ran the 48-job benchmark 3.04 times faster than one worker on
Brian's laptop, and two laptops over campus Wi-Fi finished it in 153 s.

## Contents

1. [Question](#1-question)
2. [Data](#2-data)
3. [Methods](#3-methods)
4. [Experiments and statistics](#4-experiments-and-statistics)
5. [Results](#5-results)
6. [Distributed job runner](#6-distributed-job-runner)
7. [Response to the methodology review](#7-response-to-the-methodology-review)
8. [Limitations](#8-limitations)
9. [Who did what](#9-who-did-what)
10. [Reproducing the results](#10-reproducing-the-results)
11. [Repository layout](#11-repository-layout)

## 1. Question

A motif is a short DNA pattern that a protein binds, written as a position weight matrix
(PWM): one column per position, four base probabilities per column. A motif finder takes a
set of sequences that share the pattern somewhere and returns the PWM.

EM (MEME's approach) and Gibbs sampling model the sequences themselves. A CNN learns filters
that separate the sequences from shuffled copies, and we read a PWM off the best filter. Deep
models lead on large genomic datasets, so we asked three things:

- **RQ1.** How does motif quality change with the number of sequences (N), the share that carry
  the motif and the motif's information content?
- **RQ2.** How many sequences does each method need before it recovers the motif?
- **RQ3.** Does the ranking hold on real binding sites, where nobody planted the answer?

## 2. Data

### 2.1 Synthetic data

Each dataset has N sequences of 200 bp. A share f of them carry the motif. We vary
N ∈ {50, 100, 500, 2000}, f ∈ {0.5, 0.2, 0.1} and motif strength:

| Strength | Motifs (JASPAR 2024, width 10) | Information |
| --- | --- | --- |
| high | CEBPB MA0466.4, NFE2 MA0841.2, ATF3 MA0605.3 | 16.1 to 17.1 bits |
| low | HNF1A MA1991.2, EGR1 MA0162.5, GABPA MA0062.4 | 11.3 to 11.7 bits |
| vlow | the low motifs, flattened to 8 bits | 8 bits |

Two generators produce every condition:

- **zoops** matches EM's model: uniform background, at most one site per sequence, forward strand.
- **realistic** breaks it: an order-1 Markov background with human base composition
  (A/T 0.295, C/G 0.205) and CpG depleted (C→G at a quarter of its rate), 1 + Binomial(2, 0.25)
  sites per carrier, either strand, no overlaps.

That gives 2 × 4 × 3 × 3 = 72 conditions with 10 replicate datasets each (720 datasets).
Each dataset's seed is a SHA-256 hash of its name, so any machine rebuilds the same data.

### 2.2 Real data (ENCODE)

Jerico's `scripts/fetch_encode.py` downloads, for five proteins, the optimal IDR-thresholded
peaks of one K562 ChIP-seq experiment from the ENCODE REST API. It sorts peaks by signal, drops
peaks closer than 100 bp to a stronger one (so no DNA appears in both training and test), and
fetches 100 bp around each summit (hg38) from the UCSC API. Each protein gets 1,000 training
and 200 test sequences.

| Protein | Experiment | Peak file | Usable peaks | JASPAR motif |
| --- | --- | --- | --- | --- |
| CTCF | ENCSR000AKO | ENCFF519CXF | 49,749 | MA0139.2 (width 15) |
| CEBPB | ENCSR000BRQ | ENCFF813LOW | 25,426 | MA0466.4 |
| EGR1 | ENCSR000BNE | ENCFF561OGS | 37,954 | MA0162.5 |
| GABPA | ENCSR000BLO | ENCFF124HAC | 15,812 | MA0062.4 |
| ATF3 | ENCSR000BNU | ENCFF467WOR | 7,873 | MA0605.3 |

A real dataset is a random subset of N ∈ {50, 100, 500} training peaks, 10 subsets per
protein and N (150 datasets). We checked that every sequence is unique and that training and
test sets share none.

## 3. Methods

All three methods get the motif width, search both strands and see the same information. The
CNN learns from dinucleotide-shuffled negatives, which keep each sequence's dinucleotide
frequencies. EM and Gibbs sampling get the same information from an order-1 background that
they estimate from their input.

**EM** (`motifbench/em.py`) fits the ZOOPS model (zero or one occurrence per sequence). It
screens 50 candidate starts, runs EM from the best, and then tries shifting the motif by a few
positions, because EM can converge on a motif shifted off its true start. For each location it
adds the posteriors of both strands, so a palindromic site such as CEBPB's counts once, whole.

**Gibbs sampling** (`motifbench/gibbs.py`) samples one site per sequence at a time from the
current PWM for 300 sweeps (75 burn-in) and tries a phase shift every 3 sweeps. It keeps the
counts up to date as sites move, which made it 4.7 times faster than our first version.

**CNN** (`motifbench/cnn.py`, PyTorch) has one convolution layer with 16 filters, a global
max-pool and one output. It scans both strands with the same filters. We train it with Adam
(learning rate 0.01), batches of 64 and early stopping on 20% held-out data (patience 15,
up to 100 epochs). We read the PWM from the filter whose activations best separate the
classes: we stack the windows where that filter fires, trim the result to the motif width by
information content, and call a site where the activation beats the 95th percentile of the
negatives. A second readout merges similar strong filters.

**Tuning.** Each method got 8 configurations, scored on 32 tuning datasets with their own
seeds (768 jobs). We kept the configuration with the highest mean similarity.

| Method | Configurations tried | Chosen | Tuning similarity |
| --- | --- | --- | --- |
| EM | starts screened 5, 20, 50, 100 × pseudocount 0.1, 0.25 | 50 starts, 0.25 | 0.92 |
| Gibbs | sweeps 100, 300 × pseudocount 0.1, 0.25 × shift every 3, 5 | 300 sweeps, 0.1, 3 | 0.98 |
| CNN | filter width 10, 20 × learning rate 0.001, 0.01 × early stopping or 60 fixed epochs | width 10, 0.01, early stopping | 0.61 |

The CNN's original settings won. Tuning did not close its gap.

## 4. Experiments and statistics

**Grids.** The main grid ran every method twice (two seeds) on each synthetic dataset: 720 × 3 × 2
= 4,320 jobs. The ENCODE grid ran 150 × 3 × 2 = 900 jobs. The CNN's filter width counts as a
minimum, so CTCF's 15-wide motif gets 15-wide filters.

**Outcomes.**

- *Similarity*: the column-correlation score between the found and the true PWM, best over
  offsets and both strands, divided by the wider width (1 = identical).
- *Recovered*: similarity ≥ 0.8.
- *Site F1 (aligned)*: precision and recall of predicted site starts within 2 bp, after shifting
  the predictions by the offset the similarity score found.
- *AUROC* (ENCODE only): we score each of the 200 test peaks and a dinucleotide shuffle of each by
  the motif's best window. AUROC is the chance that a real peak outscores a shuffle.
- *Cost*: data needed (smallest N that reaches 50% and 80% recovery), CPU time per job and the
  tuning budget (equal by design).

**Statistics** (`scripts/analyze.py`). The dataset is the unit; we average a method's two seeds.
We report means with bootstrap 95% CIs and recovery rates with Wilson CIs. We compare methods with
paired Wilcoxon tests and Holm correction, per condition and pooled over all datasets and per
factor level, plus a Friedman test with Kendall's W.

## 5. Results

### 5.1 Synthetic data: the classical methods win in every condition group

![Main grid](docs/figures/fig_main_grid.png)

*Figure 1. Mean similarity (top, bootstrap 95% CI) and recovery rate (bottom, Wilson 95% CI)
against N, on the matched (zoops) and realistic generators. Each point averages 90 datasets
(3 strengths × 3 shares × 10 replicates).*

| Recovery rate | N = 50 | 100 | 500 | 2,000 |
| --- | --- | --- | --- | --- |
| Realistic: EM | 0.37 | 0.53 | 0.83 | 0.97 |
| Realistic: Gibbs | 0.49 | 0.63 | 0.83 | 0.94 |
| Realistic: CNN | 0.04 | 0.14 | 0.36 | 0.68 |
| Zoops: EM | 0.21 | 0.31 | 0.66 | 0.86 |
| Zoops: Gibbs | 0.29 | 0.34 | 0.69 | 0.87 |
| Zoops: CNN | 0.02 | 0.02 | 0.29 | 0.54 |

Over all 720 datasets the mean similarity was EM 0.759, Gibbs 0.781 and CNN 0.521, and the
recovery rate 0.59, 0.64 and 0.26. Aligned site F1 followed: 0.49, 0.53 and 0.28.

| Pooled paired difference (720 datasets) | Mean | 95% CI | First method better on | Holm p |
| --- | --- | --- | --- | --- |
| CNN − EM | −0.238 | −0.255 to −0.222 | 12.8% | 2.7e−92 |
| CNN − Gibbs | −0.260 | −0.279 to −0.242 | 12.1% | 8.5e−95 |
| EM − Gibbs | −0.022 | −0.034 to −0.009 | 54.0% | 1.0 |

The Friedman test agrees (χ² = 611.7, p = 1.5e−133, W = 0.43; mean ranks EM 1.59, Gibbs 1.66,
CNN 2.75). The CNN's gap holds in every level of every factor (generator, strength, share and
N; Holm p < 0.001 in each). Ten datasets per condition give too little power for a test inside
one condition (smallest Holm p 0.42), but the CNN's CI against EM sits below zero in 61 of 72
conditions and above it in none.

EM and Gibbs sampling finish close. Gibbs scores 0.022 higher on average, while EM wins on
more datasets (54%), so the Wilcoxon test finds no difference. Two factor levels split them:
Gibbs sampling does better on high-information motifs (−0.044, Holm p = 0.002), and EM wins
71% of datasets at N = 2,000 by a small margin (+0.005, Holm p = 0.0002).

Breaking EM's model did not hurt the classical methods. They scored higher on the realistic
generator than on the matched one (EM at N = 2,000: 0.97 vs 0.94), because carriers hold up to
three sites and so give more signal. The CNN gained too and stayed 0.22 to 0.26 behind EM.

![Synthetic logos](docs/figures/logos_synthetic_CEBPB.png)

*Figure 2. One synthetic dataset (CEBPB, N = 500, half the sequences carry it, zoops generator).
EM and Gibbs sampling return the planted motif; the CNN's filter catches part of it, shifted.
Figure by Jerico (`scripts/make_figures.py`).*

### 5.2 Data needed

Smallest N at which a method recovered the motif in at least half of the 10 datasets
("never" = not by N = 2,000):

| Generator, strength, share | EM | Gibbs | CNN |
| --- | --- | --- | --- |
| realistic, high, 0.5 | 50 | 50 | 100 |
| realistic, high, 0.2 | 50 | 50 | 2,000 |
| realistic, high, 0.1 | 500 | 100 | 2,000 |
| realistic, low, 0.5 | 50 | 50 | 500 |
| realistic, low, 0.2 | 100 | 100 | 2,000 |
| realistic, low, 0.1 | 500 | 2,000 | 2,000 |
| realistic, vlow, 0.5 | 50 | 50 | 500 |
| realistic, vlow, 0.2 | 500 | 500 | 2,000 |
| realistic, vlow, 0.1 | 2,000 | 2,000 | never |
| zoops, high, 0.5 | 50 | 50 | 500 |
| zoops, high, 0.2 | 100 | 50 | 500 |
| zoops, high, 0.1 | 500 | 500 | never |
| zoops, low, 0.5 | 50 | 50 | 500 |
| zoops, low, 0.2 | 500 | 500 | 2,000 |
| zoops, low, 0.1 | never | 2,000 | never |
| zoops, vlow, 0.5 | 500 | 500 | 2,000 |
| zoops, vlow, 0.2 | 2,000 | 500 | never |
| zoops, vlow, 0.1 | never | never | never |

The CNN needs 2 to 40 times the data of the better classical method, and never gets there in 5 of
18 condition groups. `analysis/main/data_needed.csv` also lists the N for 80% recovery.

### 5.3 Real ENCODE peaks: a smaller gap, same order

![ENCODE](docs/figures/fig_encode.png)

*Figure 3. ENCODE peaks. Left: similarity of the found motif to the protein's JASPAR motif.
Right: AUROC of held-out peaks against shuffled peaks; the dashed line is the JASPAR motifs'
own mean AUROC (0.901). Points average 50 datasets (5 proteins × 10 subsets), bootstrap 95% CIs.*

| | Similarity, N = 50 / 100 / 500 | AUROC, N = 50 / 100 / 500 |
| --- | --- | --- |
| EM | 0.801 / 0.819 / 0.846 | 0.907 / 0.926 / 0.933 |
| Gibbs | 0.792 / 0.804 / 0.848 | 0.898 / 0.915 / 0.935 |
| CNN | 0.643 / 0.756 / 0.810 | 0.791 / 0.883 / 0.926 |

From N = 100 on, the motifs EM and Gibbs sampling find separate peaks from shuffles better than
the JASPAR motifs do (0.901). The JASPAR motifs come from other experiments, and our motifs fit
these peaks.

| Pooled paired difference in similarity (150 datasets) | Mean | 95% CI | First method better on | Holm p |
| --- | --- | --- | --- | --- |
| CNN − EM | −0.085 | −0.109 to −0.063 | 17.3% | 2.7e−12 |
| CNN − Gibbs | −0.078 | −0.102 to −0.056 | 18.0% | 1.8e−11 |
| EM − Gibbs | +0.007 | −0.009 to +0.024 | 62.7% | 0.009 |

Friedman: χ² = 99.2, p = 2.9e−22, W = 0.33; mean ranks EM 1.55, Gibbs 1.81, CNN 2.65.

| Similarity by protein | EM | Gibbs | CNN |
| --- | --- | --- | --- |
| CTCF | 0.977 | 0.968 | 0.872 |
| EGR1 | 0.860 | 0.915 | 0.760 |
| GABPA | 0.838 | 0.837 | 0.753 |
| CEBPB | 0.806 | 0.792 | 0.775 |
| ATF3 | 0.629 | 0.564 | 0.523 |

The CNN lost on CTCF, EGR1 and GABPA on 90 to 100% of datasets. On CEBPB we found no
difference (Holm p = 1). ATF3 was hard for all three: its experiment had the fewest peaks
(7,873), and its JASPAR motif reached an AUROC of 0.711 on these peaks. EM beat Gibbs
sampling on ATF3 (93% of datasets, Holm p = 5e−5).

![ENCODE logos](docs/figures/logos_encode_CTCF.png)

*Figure 4. CTCF, 500 peaks. All three methods find the motif (similarity 0.99); EM and Gibbs
sampling report it on the other strand. Figure by Jerico.*

### 5.4 Why the CNN falls behind: three checks

- **The readout did not cause the gap.** Merging similar filters changed similarity by +0.0004 on
  average (range −0.022 to +0.015 over 72 conditions; CI covers zero in 64). On ENCODE: 0.739
  merged vs 0.737 single.
- **Wider filters did not help on average.** Filters twice the motif width rescued single
  datasets in tuning but lost over all 32 tuning datasets.
- **Early stopping fires in nearly all runs**: 98.6%, 99.7%, 100% and 100% of CNN runs at
  N = 50, 100, 500 and 2,000. The tuned CNN stops after the validation loss stalls, and with few
  carriers the validation set holds a handful of them. Fixed-epoch training lost in tuning.

We read the result this way: the CNN learns to classify, and the motif is a by-product. With few
carriers, a fragment of the motif separates the classes, training stops there, and the readout
returns that fragment (Figure 2).

### 5.5 Cost

Mean CPU time per job, in seconds, on the laptops with 12 jobs running at once:

| Synthetic, N | 50 | 100 | 500 | 2,000 |
| --- | --- | --- | --- | --- |
| EM | 4.2 | 15.6 | 128.6 | 540.2 |
| Gibbs | 3.7 | 8.4 | 62.5 | 370.7 |
| CNN | 1.2 | 2.2 | 9.4 | 36.4 |

On ENCODE (100 bp sequences, N = 500) a job took EM 9.9 s, Gibbs 14.2 s and CNN 1.8 s. The
CNN runs 10 to 15 times faster at the largest N. It pays for that speed with data: where it
reaches the classical methods' quality at all, it needs 2 to 40 times more sequences (5.2).

## 6. Distributed job runner

The main grid holds 4,320 jobs, and EM jobs at N = 2,000 took 280 to 1,450 s each. We wrote
`runner/` to spread them over both laptops.

### 6.1 Design

- **Coordinator and workers** talk over TCP in JSON lines. A worker asks for a job, runs it and
  sends the result. `python -m runner workers -n 8` starts eight worker processes.
- **Leases and heartbeats.** A worker sends a heartbeat every 2 s while it runs a job. After 3
  missed heartbeats the coordinator puts the job back at the front of the queue. After 3 failed
  attempts it writes the job to `failed/` and goes on.
- **Exactly once.** The first result for a job wins; the coordinator discards a late duplicate.
  It writes each result to a temp file and renames it, so a crash leaves no half-written file.
- **Write-ahead log.** The coordinator logs each assignment and result before acting on it. A
  restarted coordinator replays the log, puts jobs that were running first in the queue, and
  workers reconnect by themselves.
- **LPT scheduling.** We fitted a run-time model on the pilot run (`data/runtime_model.json`).
  The coordinator uses it to predict each job's time and hands out the longest jobs first.
- **Determinism.** We derive each seed from a hash of the job ID, so a job gives the same result on
  any worker. `python -m runner compare` checks two result folders.

### 6.2 Experiments

`scripts/ds_experiments.py` ran on each laptop with the 48-job `bench` grid.

![Distributed](docs/figures/fig_distributed.png)

*Figure 5. (a) Speedup over one worker, with Amdahl fits. (b) Wall time for the same 48 jobs with
4 workers, in FIFO and LPT order, and with 2 workers on each laptop over campus Wi-Fi. One run per
bar.*

| | Brian's laptop (20 logical CPUs) | Jerico's laptop (24 logical CPUs) |
| --- | --- | --- |
| Wall time, 1 / 2 / 4 workers | 604 / 321 / 199 s | 379 / 240 / 171 s |
| Speedup at 2 / 4 workers | 1.88 / 3.04 | 1.58 / 2.22 |
| Amdahl parallel fraction | 0.90 | 0.73 |
| 4 workers, FIFO → LPT (measured) | 196 → 187 s | 169 → 144 s |
| 4 workers, FIFO / LPT (simulated from job times) | 177 / 163 s | 116 / 96 s |
| Lower bound (total work / 4 or longest job) | 150 s | 94 s |
| Crash test | identical results | identical results |

- **Speedup.** Jerico's laptop starts faster but scales worse. Its jobs slowed under load
  (measured time 1.46 times the simulated time, against 1.1 on Brian's), which matches a CPU
  that boosts one core and lowers its clock when all cores work.
- **Scheduling.** LPT saved 5% on Brian's laptop and 15% on Jerico's. Graham's bound for LPT is
  4/3 − 1/(3p) = 1.25 times the optimum at p = 4; both simulated LPT times sit within 1.09 of
  the lower bound.
- **Crash test.** We killed the coordinator after 20 of 48 jobs. The restarted coordinator
  printed "recovered from write-ahead log: 20 done, 0 failed, 2 were running and go first",
  finished the grid, and the results matched the one-worker run on both laptops.
- **Baselines.** Python's `multiprocessing` and Dask with 4 processes took 195 and 193 s on
  Brian's laptop (runner, same session: 203 s FIFO, 189 s LPT) and 174 and 182 s on Jerico's.
  All gave identical results. Our runner costs no speed against them and adds fault tolerance
  across machines.
- **Two laptops.** With two workers on each laptop over campus Wi-Fi, the runner finished the
  48 jobs in 152.9 s, 3.95 times faster than one worker on Brian's laptop. Wi-Fi cost little:
  each message is small and each job takes seconds to minutes.

The main grid ran on Brian's laptop with 12 workers in 9.9 hours of wall time (118 CPU-hours), with no requeued or failed jobs.

## 7. Response to the methodology review

`docs/review_response.md` maps each review point to the change it caused. In short:

| Review point | What we did |
| --- | --- |
| The generator is EM's own model | Added the realistic generator (Markov background, both strands, 1 to 3 sites) and made ENCODE the primary evidence |
| The CNN is untuned | Equal tuning budget, 8 configurations per method |
| The single-filter readout may be the bottleneck | Added the merged readout and wider filters; neither helped (5.4) |
| Early stopping is unstable at small N | Fixed-epoch training in the tuning space; early stopping recorded per run |
| Ceiling effect; Friedman will fail | Harder levels (N = 50, 10% carriers, 8-bit motifs), recovery rate and data needed as outcomes, paired tests per condition and pooled |
| The CNN sees shuffles, EM and Gibbs do not | EM and Gibbs estimate an order-1 background, which carries the same dinucleotide information |
| Parallelism tested on a 2-core VM | Speedup, scheduling, crash and baseline experiments on both laptops, plus the two-laptop run |

## 8. Limitations

- We gave each method the true motif width. Choosing the width is a separate problem.
- We tested one CNN design: one layer, single motif. Deeper networks and attribution methods
  (DeepLIFT, TF-MoDISco) may extract motifs better. Our claim covers this class of small CNN
  under an equal tuning budget.
- We tuned the CNN on N = 100 and 500; its N = 2,000 results extrapolate the tuning.
- Ten datasets per condition give too little power for tests inside one condition, so we report pooled tests.
- Our ENCODE data cover five proteins in one cell line, with 100 bp windows. We score against
  JASPAR motifs, which come from other experiments.
- We measured run times on laptops running 12 jobs at once. Use them to compare methods; they don't give absolute speeds.
- We ran each DS experiment once, and the two-laptop run combines machines of different speed.
- The runner has no authentication. Run it on a trusted network and do not forward its port.

## 9. Who did what

| Part | Brian | Jerico |
| --- | --- | --- |
| Synthetic data and metrics | Generators, similarity and site metrics | |
| Methods | EM, Gibbs sampling, CNN, tuning | |
| Real data | ENCODE job hook in the runner | `fetch_encode.py` (ENCODE and UCSC download), `realdata.py` (AUROC scoring), `test_realdata.py` |
| Runs | Main grid (coordinator), DS experiments on his laptop, two-laptop run | Workers for the main grid, ENCODE grid, DS experiments on his laptop |
| Runner | Coordinator, workers, leases, write-ahead log, LPT | |
| Analysis | `analyze.py`, pooled tests, report figures 1, 3 and 5 | `collect_results.py`, `make_figures.py`, `plots.py`, logo figures 2 and 4 |

The git history shows each person's commits.

## 10. Reproducing the results

```bash
python -m pip install -r requirements.txt      # numpy, scipy, torch, pytest; dask for the baselines
python -m pytest -q                            # 52 tests, about 2 minutes
python scripts/demo.py                         # live demo: one dataset, three methods
```

The JASPAR matrices sit in `data/profiles.json` and the ENCODE sequences in `data/encode/`, so
the grids need no internet. `python scripts/fetch_encode.py` downloads the ENCODE data again.

**Run a grid on two laptops** (same network):

```bash
# Laptop A
python -m runner coordinator --grid main --results results/main --port 5555 --schedule lpt
python -m runner workers -n 4 --host 127.0.0.1 --port 5555
# Laptop B (laptop A's IP address from ipconfig)
python -m runner workers -n 4 --host <laptop A IP> --port 5555
```

Grids: `main` (4,320 jobs), `encode` (900), `tune` (768), `pilot2` (216), `bench` (48), `tiny`
(8, for tests). `python -m runner local --grid tiny --workers 2 --results results/tiny` runs one
on a single machine. A stopped grid resumes with the same command.

**Analyse and plot:**

```bash
python scripts/analyze.py results/main --out analysis/main
python scripts/analyze.py results/encode_v2 --out analysis/encode
python scripts/collect_results.py results/main results/main.csv
python scripts/make_figures.py results/main.csv
python scripts/ds_experiments.py --out results/ds_<name>
```

Our raw results sit in `results/*.zip` and the analysis tables in `analysis/`.

## 11. Repository layout

```
motifbench/   alphabet, profiles, generator, background, shuffle, metrics, em, gibbs, cnn,
              realdata, plots, api
runner/       protocol, grid, tasks, coordinator, wal, scheduling, worker, local, compare, CLI
scripts/      demo, fetch_encode, choose_tuned, fit_runtime_model, analyze, ds_experiments,
              collect_results, make_figures, check_determinism, build_profiles
data/         profiles.json (JASPAR 2024), encode/ (peak sequences), tuned_settings.json,
              runtime_model.json
analysis/     main/ and encode/: summary, paired and pooled tests, data needed, readout
results/      main.zip, encode.zip, tune.zip, pilot2.zip, ds_brian/, ds_jerico/, ds_two_laptops.txt
docs/         review_response.md, figures/
tests/        pytest suite
```

# Motif Discovery: EM, Gibbs Sampling and a CNN on Planted Motifs

Group project for SCIE6062001 Computational Biology, COMP6696001 Research Methodology,
Artificial Intelligence and COMP6705001 Distributed Systems.
Brian Yuktipada (2802523004) · Jerico Tjan (2802521112)

This repository holds the benchmark (`motifbench/`) and the distributed job runner
(`runner/`) described in the three proposals. Everything is Python.

## Status: session 10

Session 10 answered the methodology review (see `docs/review_response.md`) and finished the runner.

| Timeline item | Status |
| --- | --- |
| Generator and metrics | Done. **New in S10:** a second, "realistic" generator that breaks EM's model (Markov background, both strands, 1-3 sites per carrier); a very-low-information level (8 bits); site metrics for several sites per sequence |
| EM and Gibbs | Done. **New in S10:** both strands; an order-1 background estimated from the input (the information the CNN's shuffles carry); strand posteriors added per location so palindromic sites are not split |
| CNN | **New in S10:** both strands; filters wider than the motif, trimmed back at readout; a merged-filter readout next to the single-filter one; fixed-epoch training as an alternative to early stopping; site calls calibrated on the shuffled negatives |
| Tuning | **New in S10:** equal budget, 8 configurations per method, on 32 tuning datasets with their own seeds; chosen settings in `data/tuned_settings.json` |
| Runner | Done. **New in S10:** write-ahead log (a restarted coordinator resumes where it stopped), LPT scheduling from the pilot run times, workers that reconnect |
| Real data (ENCODE) | Scripts ready: `scripts/fetch_encode.py` (download, run on a laptop) and the `encode` grid (900 jobs) |
| Statistics and DS experiments | Scripts ready: `scripts/analyze.py`, `scripts/ds_experiments.py` |

## Setup

```bash
python -m pip install -r requirements.txt     # numpy, scipy, torch (CNN only), pytest
python -m pytest -q                           # about 1 minute
```

The JASPAR 2024 matrices are already in `data/profiles.json`, so nothing is downloaded at run time.
`scripts/build_profiles.py` rebuilds that file with pyjaspar if needed.

## Live demo

```bash
python scripts/demo.py                         # NFE2 in 150 of 300 sequences
python scripts/demo.py --n 100 --frac 0.5      # small data: watch the CNN struggle
python scripts/demo.py --profile MA0162.5      # a weak motif (EGR1, 11.5 bits)
python scripts/demo.py --no-cnn                # without PyTorch
```

It prints the planted motif and what each method found: consensus, information content
per column, similarity to the planted matrix, site F1 and run time.

## Using the methods

```python
from motifbench import find_motif, generate_dataset, get_pwm, pwm_similarity, site_metrics

planted = get_pwm("MA0841.2")                                   # NFE2
ds = generate_dataset(planted, n_seqs=500, frac_with_site=0.5, seed=1)
res = find_motif(ds.sequences, width=10, method="em", seed=0)   # "em", "gibbs" or "cnn"
pwm_similarity(res["pwm"], planted)      # {"score": ..., "offset": ..., "strand": ...}
site_metrics(res["sites"], ds.sites)     # precision, recall, F1
```

## Running the grid on two laptops

```bash
# Laptop A (coordinator; its own workers can join too)
python -m runner coordinator --grid pilot --results results/pilot --port 5555
python -m runner worker --host 127.0.0.1 --port 5555

# Laptop B (same network; use laptop A's IP address)
python -m runner worker --host 192.168.1.10 --port 5555

# One machine, N worker processes
python -m runner local --grid tiny --workers 2 --results results/tiny

# Are two runs identical? (compares result hashes, ignoring run time)
python -m runner compare results/run_a results/run_b
```

**Fault tolerance.** While a job runs, its worker sends a heartbeat every `--heartbeat` seconds (default 2). If the coordinator hears nothing for `--missed` heartbeats in a row (default 3, so 6 s), the job goes back to the front of the queue. After `--max-attempts` assignments (default 3) it is written to `<results>/failed/` and the grid finishes without it; a failed job is tried again the next time the grid is started. A late result from a worker that was wrongly declared dead is still accepted if it is the first result for that job, and discarded otherwise, so every job is counted exactly once.

Grids (`runner/grid.py`): `tiny` (8 quick jobs, for tests), `pilot` (18 conditions x 1 replicate
x 3 methods, for timing), `full` (18 conditions x 10 replicates x 3 methods x 3 restarts = 1,620 jobs).
Every seed comes from a SHA-256 hash of the dataset or job ID, so a job gives the same result on any worker.

## Figures

```bash
python -m runner local --grid pilot --workers 2 --results results/pilot
python scripts/collect_results.py results/pilot results/pilot.csv   # one row per job
python scripts/make_figures.py results/pilot.csv                    # writes figures/
python scripts/demo.py --logos                                      # live demo with logos
```

`collect_results.py` splits `dataset_id` into `n_seqs`, `frac_with_site`, `strength` and `replicate`.
`make_figures.py` saves `figures/similarity_vs_n.png` (one panel per share of sequences with a site;
lines are the mean over runs, bands the min-max range) and `figures/logos_<condition>.png`
(planted vs. EM, Gibbs and CNN; choose the condition with `--condition`). The plotting
functions `plot_logo` and `plot_similarity_vs_n` are in `motifbench/plots.py`.
With one replicate per condition (pilot), a band is only the spread over the two strength groups.

## Layout

```
motifbench/   alphabet, profiles, generator, background, shuffle, metrics, em, gibbs, cnn, realdata, api
runner/       protocol, grid, tasks (run one job), coordinator, wal, scheduling, worker, local, compare, CLI
scripts/      demo, fetch_encode, choose_tuned, fit_runtime_model, analyze, ds_experiments, check_determinism,
              collect_results, make_figures, build_profiles
data/         profiles.json (JASPAR 2024), tuned_settings.json, runtime_model.json; encode/ after fetch_encode.py
docs/         review_response.md (what changed for each review point)
results/      tune.zip and pilot2.zip (session 10 runs)
tests/        pytest suite; reference_gibbs.py is the pre-S9 Gibbs sampler, kept to check the faster one
```

## Findings so far, worth discussing in the reports

From sessions 7 to 9:

- **EM converges out of phase.** Without phase shifts, EM on 2,000 sequences found NFE2 three or four columns off (similarity 0.6 to 0.7, raw site F1 0). A phase-shift search after convergence fixed it.
- **ZOOPS overestimates the share of sequences with a site** when few carry one; weak look-alike sites lower precision.

From session 10 (tuning: `results/tune.zip`, 768 jobs; revised pilot: `results/pilot2.zip`, 216 jobs, one replicate, so descriptive only):

- **Tuning, equal budget (8 configurations each, 32 tuning datasets).** Mean similarity of the chosen configuration: EM 0.92 (50 screened starts), Gibbs sampling 0.98 (300 sweeps, phase shifts every 3), CNN 0.61 (the original settings won; recovered on 47% of tuning datasets). Tuning did not close the gap, so the gap is not an artefact of an untuned CNN, within this search space.
- **The readout is not the bottleneck.** The merged-filter readout scored the same as the single-filter one in all 8 CNN configurations (differences under 0.01) and in the revised pilot (+0.001 on average).
- **Wider filters helped on some datasets but not on average.** A filter twice the motif width recovered motifs that width-10 filters missed on single examples (N = 500, 20% carriers: 0.18 to 0.98), but over the 32 tuning datasets width 10 was better. Report both.
- **The ceiling effect is gone.** In the revised pilot, EM and Gibbs sampling range from about 0.5 (N = 50, 10% carriers, 8-bit motifs) to 1.0, so the main grid can separate the methods.
- **Breaking EM's model did not hurt the classical methods here.** With a Markov background estimated from the data and both strands, EM and Gibbs sampling scored as well or better on the realistic generator as on the matched one (pilot: at N = 2,000, EM 1.00 vs 0.92, Gibbs 0.99 vs 0.93). Several sites per carrier give them more signal. This is the answer to the reviewer's main point, to be confirmed with ten replicates.
- **Early stopping fired in every CNN run** (after 16 to 26 epochs) with the tuned settings, and the CNN was tuned on N = 100 and 500 only, so its N = 2,000 results are an extrapolation; its results also vary widely between datasets (0.19 to 1.00 at N = 2,000). Report as limitations.
- **Run time with the tuned settings** (2-core cloud machine): EM 117 s, Gibbs 73 s, CNN 6 s per job at N = 2,000; the main grid is about 25 CPU-hours there, so roughly 2 to 3 hours on two 4-core laptops.
- **Runner.** A coordinator killed mid-grid and restarted from its write-ahead log finished the remaining jobs in under a second with results identical to a one-worker run; multiprocessing and Dask baselines give identical results too (`scripts/ds_experiments.py`, checked on the tiny grid).

## Who did what

| Session | Brian | Jerico |
| --- | --- | --- |
| 7 to 8 | Generator, metrics, EM, Gibbs, CNN, basic runner | |
| 9 | Heartbeats, leases, retries; Gibbs speed-up | Results table and figures (`collect_results.py`, `plots.py`, demo logos) |
| 10 | Write-ahead log, LPT, reconnecting workers; methodology revision after the review; tuning; revised pilot; ENCODE, analysis and DS scripts | |

## Sessions 11 and 12: what to run

Everything below is deterministic: a job gives the same result on any machine and any
number of workers, and a grid that is stopped can be restarted with the same command.

**1. Main grid (both laptops; about 25 CPU-hours on the cloud machine, so roughly 2 to 3 hours on two 4-core laptops).**
Use LPT so the long N = 2,000 jobs start first.

```bash
# Laptop A: coordinator plus workers
python -m runner coordinator --grid main --results results/main --port 5555 --schedule lpt
python -m runner workers -n 4 --host 127.0.0.1 --port 5555      # second terminal; -n = cores
# Laptop B (same Wi-Fi; laptop A's IP from ipconfig)
python -m runner workers -n 4 --host <laptop A IP> --port 5555
```

On Windows, allow Python through the firewall when it asks (private networks), or laptop B
cannot connect. If laptop A crashes or is closed, start the same coordinator command again: it replays
`results/main/coordinator.wal`, and the workers reconnect within a minute.

**2. Real data (Jerico).** On a laptop with internet:

```bash
python scripts/fetch_encode.py              # about 15 minutes; writes data/encode/*.json
git add data/encode && git commit -m "Add ENCODE peak sequences" && git push
python -m runner local --grid encode --workers 4 --results results/encode --schedule lpt
```

**3. Distributed-systems experiments (each laptop, about 20 minutes).**

```bash
python -m pip install "dask[distributed]"
python scripts/ds_experiments.py --out results/ds_<name>
```

Then one two-machine run of the `bench` grid (coordinator on A, two workers on each laptop) and
note its wall time next to the one-laptop numbers.

**4. Statistics.**

```bash
python scripts/analyze.py results/main --out analysis/main
python scripts/analyze.py results/encode --out analysis/encode
```

Commit the result folders as zip files rather than thousands of small files. `results/` is in `.gitignore`, so add them with `git add -f results/main.zip`.

## Who does what next

| Session | Brian | Jerico |
| --- | --- | --- |
| 11 | Start the main grid (coordinator on his laptop); check the first results | `fetch_encode.py`; join the main grid as workers; update `collect_results.py` and `make_figures.py` for the new dataset names (see below) |
| 12 | `analyze.py` on both grids; DS experiments on his laptop | ENCODE grid; DS experiments on his laptop; figures for the report |

Jerico's update to `collect_results.py`: dataset IDs now start with the generator
(`zoops_N500_f050_high_r00`, `realistic_...`), the strength can be `vlow`, and results carry
`generator`, `strength`, `similarity_merged` (CNN) and `epochs`/`early_stopped` (CNN). Make the regex accept
the optional generator prefix, keep those columns, and give `make_figures.py` one row of panels per generator.

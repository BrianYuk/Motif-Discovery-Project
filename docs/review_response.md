# Response to the methodology review (session 10)

One row per point in the review, with what changed in the code and where. "Report"
marks points that only need a change in the paper.

## Priority points

| # | Review point | What we changed | Where |
| --- | --- | --- | --- |
| 1 | The generator is EM's own model (uniform background, at most one site, forward strand), so EM is tested under perfect specification | Added a second generator that breaks the ZOOPS assumptions: an order-1 Markov background with human-like composition and CpG depleted, 1-3 non-overlapping sites per carrier, sites on either strand. Every condition is run on both generators ("zoops" and "realistic"), so the effect of misspecification is measured, not assumed. Report: state the model match explicitly | `motifbench/generator.py` (`generate_realistic`), grid `main` |
| 1b | Promote the ENCODE check to primary evidence | Real-data grid of 900 jobs: 5 factors (CTCF, CEBPB, EGR1, GABPA, ATF3) x N = 50, 100, 500 x 10 random subsets x 3 methods x 2 seeds; scored by similarity to the JASPAR profile and by AUROC of held-out peaks against shuffled peaks | grid `encode` (runner side); download and scoring by Jerico, spec in `docs/jerico_tasks.md` |
| 2 | The CNN is untuned, so "the CNN needed 2,000 sequences" is a statement about one configuration | Equal tuning budget for all three methods: 8 configurations each, scored on the same 32 tuning datasets (separate seeds), chosen by mean similarity. Report: qualify the abstract until tuned results exist | `runner/grid.py` (`TUNING_SPACE`), `scripts/choose_tuned.py`, `data/tuned_settings.json` |
| 3 | The single-filter readout may be the bottleneck, not the CNN | Diagnosis first: at N = 500 with 20% carriers the chosen filter scored 0.18 while the best of the 16 filters scored 0.58, and no filter learned the whole motif. Filters as wide as the motif learned fragments. Changes: filters can be wider than the motif and are trimmed back to the motif width at readout (filter width is a tuned setting), and every CNN job reports a merged readout over similar strong filters next to the single-filter one, from the same trained model | `motifbench/cnn.py` (`filter_width`, `merge_filters`), result field `similarity_merged` |
| 3b | Early stopping is unstable at small N (about 4 held-out carriers at N = 100, f = 0.2) | Fixed-epoch training on all the data is an alternative in the tuning space; every CNN result records the epochs run and whether early stopping fired, reported per N | `motifbench/cnn.py` (`val_frac=0`), `analyze.py` (`cnn_early_stopping.csv`) |
| 4 | Ceiling effect: EM and Gibbs at 1.00 in two-thirds of the grid; ANOVA and Friedman will fail | Harder levels: N = 50, 10% carriers, and a "vlow" strength (the low profiles flattened to 8 bits). Primary outcomes changed to recovery rate (similarity >= 0.8, Wilson CI) and mean similarity (bootstrap CI), with paired Wilcoxon and exact McNemar tests per condition, Holm-corrected; the smallest N that reaches 50% and 80% recovery; Friedman kept as secondary with the share of all-tie datasets reported | grid `main`, `scripts/analyze.py` |
| 5 | AI-disclosure TODO; three references incomplete | Report | paper |

## Smaller points

| Review point | What we changed |
| --- | --- |
| "Worth its cost" is never defined | Report: define cost as (a) data needed (smallest N for 50% / 80% recovery), (b) CPU time per job, (c) tuning budget (equal by design) |
| The CNN sees shuffled negatives, EM and Gibbs do not | EM and Gibbs now use an order-1 background estimated from their own input. That background holds the input's dinucleotide frequencies, which is exactly what the CNN's dinucleotide shuffles preserve, so all three methods receive the same information |
| All methods receive the true width | Kept for the controlled comparison. Report: one sentence on why, and name model selection as out of scope |
| Forward-strand planting; the CNN cannot exploit strand symmetry | Realistic data plants on both strands; all three methods search both strands (the CNN scans the reverse complement with the same filters). EM adds the two strands' posteriors per location so palindromic sites (CEBPB) are not split |
| At most one site per sequence | Realistic data has 1-3 sites per carrier; site metrics count a prediction as a hit if it matches any planted site (`site_metrics_multi`) |
| Runner takes too much space | Report: half-column section in the paper, details and DS experiments in an appendix |
| Parallelism tested on 2 workers of a 2-core VM | `scripts/ds_experiments.py` on each laptop (1, 2, 4 workers, Amdahl fit), plus one two-laptop run; multiprocessing and Dask baselines |
| Pilot anomalies not treated consistently | Report: one sentence that single-replicate anomalies are not interpreted, applied to both (low-IC f = 1.0 and high-IC f = 0.5 at N = 2,000) |
| Run-time non-monotonicity of the CNN tied to early stopping | `analyze.py` reports run time and early stopping by N together |
| Figure 1 message list placement; define ZOOPS on first use; shorter abstract | Report |

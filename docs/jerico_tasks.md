# Jerico's tasks, sessions 11 and 12

The review asked us to make the ENCODE ChIP-seq check the main evidence, so this part
matters for the final report. The runner side is ready: once the two files below exist,
`python -m runner local --grid encode ...` runs 900 jobs (5 factors x N = 50, 100, 500 x
10 random subsets x 3 methods x 2 seeds). Write the files yourself, commit them in small
steps, and run `python -m pytest -q` before each push.

## 1. `scripts/fetch_encode.py`: download the peak sequences

Run once on a laptop with internet. For each factor below, write `data/encode/<FACTOR>.json`.

| Factor | JASPAR profile (already in `data/profiles.json`) |
| --- | --- |
| CTCF | MA0139.2 |
| CEBPB | MA0466.4 |
| EGR1 | MA0162.5 |
| GABPA | MA0062.4 |
| ATF3 | MA0605.3 |

**What the JSON file must contain** (the runner reads exactly these two keys):

- `"train"`: a list of 1,000 sequences, each 100 bases long, upper case, only A, C, G and T
- `"test"`: a list of 200 more sequences of the same kind, never used for motif finding

Also store, for the report: the ENCODE experiment accession, the peak file accession, the
cell line, the genome (hg38) and the download date.

**How to get them** (both are free web APIs with JSON answers; use `urllib` or `requests`):

1. ENCODE search API (documentation: https://www.encodeproject.org/help/rest-api).
   Search `type=Experiment` with `assay_title=TF ChIP-seq`, `target.label=<FACTOR>`,
   `biosample_ontology.term_name=K562` (try HepG2 if K562 has none), `status=released`,
   `format=json`. Then search `type=File` with `dataset=<the experiment's @id>`,
   `output_type=optimal IDR thresholded peaks`, `assembly=GRCh38`, `file_format=bed`.
   Download the file through its `href` (it is a gzipped `bed narrowPeak`).
2. In narrowPeak, column 1 is the chromosome, column 2 the start, column 7 the signal
   value and column 10 the summit offset from the start. Keep the strongest peaks by
   signal value, skip `chrM` and chromosomes with `_` in their name, and take 50 bases
   on each side of the summit.
3. Get the sequence from the UCSC API:
   `https://api.genome.ucsc.edu/getData/sequence?genome=hg38;chrom=chr1;start=1000;end=1100`
   returns JSON with the sequence in `"dna"`. Drop sequences that contain N.
4. Shuffle with a fixed seed before splitting into train and test, so the split is
   reproducible. Pause between requests (ENCODE asks for at most 10 per second).

## 2. `motifbench/realdata.py`: score a found motif on real data

There is no planted motif in real data, so a found motif is scored by how well it
separates real peaks from shuffled ones. The runner (`run_encode_job` in
`runner/tasks.py`) calls exactly these two functions:

```python
def sample_peaks(factor: str, n_seqs: int, seed: int) -> list[str]:
    """n_seqs sequences drawn without replacement from data/encode/<factor>.json "train",
    with numpy.random.default_rng(seed), so the same seed gives the same subset."""

def discrimination(factor: str, pwm) -> float:
    """AUROC of the 200 "test" peaks against one dinucleotide shuffle of each
    (motifbench.shuffle.dinucleotide_shuffle, fixed seed). Each sequence's score is its
    best log-odds window score for the PWM, log(pwm / 0.25) summed over the window,
    on either strand. 0.5 = chance, 1.0 = perfect."""
```

Useful pieces that already exist: `motifbench.alphabet.encode_all` (strings to numbers),
`motifbench.background.prepare(X, width, both_strands=True).win` (every window on both
strands), `motifbench.shuffle.dinucleotide_shuffle`. Write AUROC yourself (the
rank-sum formula, ties counted as half) and clip the PWM away from zero before taking
the log.

Add `tests/test_realdata.py` with at least: your AUROC equals the brute-force definition
(share of positive-negative pairs where the positive scores higher, ties half) on random
numbers, and `sample_peaks` gives the same subset for the same seed (use a small fake
JSON file in `tmp_path`, and let the functions take an optional folder argument).

## 3. Results table and figures for the new grid

Dataset IDs now start with the generator (`zoops_N500_f050_high_r00`,
`realistic_N500_f050_high_r00`), the strength can be `vlow`, and results carry
`generator`, `strength`, `similarity_merged` (CNN) and `epochs` / `early_stopped` (CNN).
ENCODE results have IDs like `encode_CTCF_N100_r03` and carry `factor`, `similarity`,
`auroc` and `auroc_jaspar` (the JASPAR profile's own AUROC, the best you can expect).

- `scripts/collect_results.py`: accept the generator prefix and the ENCODE IDs, keep the new columns.
- `scripts/make_figures.py`: one row of panels per generator; a figure of AUROC against N per
  factor for ENCODE, with the JASPAR AUROC as a dashed line.

## 4. Runs

- Session 11: join Brian's main grid with `python -m runner workers -n <cores> --host <Brian's IP>`.
- Session 12: run the ENCODE grid and `python scripts/analyze.py results/encode --out analysis/encode`;
  run `python scripts/ds_experiments.py --out results/ds_jerico` on your laptop; make the report figures.

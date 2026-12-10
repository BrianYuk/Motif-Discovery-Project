"""Statistics for the main grid and the ENCODE check (session 12).

  python scripts/analyze.py results/main --out analysis/main
  python scripts/analyze.py results/encode --out analysis/encode

The unit of analysis is the dataset: each method's seeds on a dataset are averaged
first, so every comparison is paired (all methods see the same datasets).

Outputs (CSV unless noted):
  summary.csv      per condition and method: datasets, mean similarity with a
                   bootstrap 95% CI, recovery rate (similarity >= 0.8) with a
                   Wilson 95% CI, mean aligned F1 (synthetic) or AUROC (ENCODE)
  paired.csv       per condition, each pair of methods: mean difference in
                   similarity with a paired bootstrap 95% CI, Wilcoxon signed-rank
                   p-value, McNemar exact p-value on recovery, Holm-adjusted p-values
  data_needed.csv  synthetic only: smallest N at which each method recovers the
                   motif in at least half (and 80%) of datasets
  readout.csv      CNN only: single-filter vs merged-filter readout, paired
  pooled.csv       each pair of methods compared over all datasets, and over all
                   datasets at each level of each factor (generator, N, site
                   fraction, strength; for ENCODE: factor and N): mean difference
                   with a paired bootstrap 95% CI, share of datasets where the
                   first method is better, Wilcoxon signed-rank p-value, Holm-
                   adjusted over this table. Per-condition tests (paired.csv) have
                   only 10 datasets each and cannot pass a correction over
                   hundreds of comparisons, so these pooled tests are the primary
                   inference and paired.csv is read through its confidence intervals.
  overall.txt      Friedman test over all datasets (secondary; ties are common)
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RECOVERED = 0.8
N_BOOT = 2000
BOOT_SEED = 12


def load(results_dir):
    rows = [json.loads(f.read_text()) for f in Path(results_dir).glob("*.json")]
    df = pd.DataFrame([r for r in rows if "dataset_id" in r])
    if df.empty:
        raise SystemExit(f"no results in {results_dir}")
    if (df["generator"] == "encode").all():
        parts = df["dataset_id"].str.extract(r"encode_(?P<factor_>\w+?)_N(?P<n>\d+)_r")
        df["n_seqs"] = parts["n"].astype(int)
        df["condition"] = df["factor"] + "_N" + parts["n"]
        keys = ["factor", "n_seqs"]
    else:
        parts = df["dataset_id"].str.extract(r"(?P<gen>\w+?)_N(?P<n>\d+)_f(?P<f>\d+)_(?P<s>\w+?)_r")
        df["n_seqs"] = parts["n"].astype(int)
        df["frac"] = parts["f"].astype(int) / 100
        df["condition"] = df["dataset_id"].str.replace(r"_r\d+$", "", regex=True)
        keys = ["generator", "strength", "frac", "n_seqs"]
    return df, keys


def per_dataset(df, keys):
    """Average each method's seeds on each dataset."""
    value_cols = [c for c in ("similarity", "similarity_merged", "f1_aligned", "auroc",
                              "auroc_merged", "runtime_s") if c in df]
    out = df.groupby(["condition", *keys, "dataset_id", "method"], as_index=False)[value_cols].mean()
    out["recovered"] = out["similarity"] >= RECOVERED
    return out


def boot_ci(x, rng, n=N_BOOT):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def holm(p):
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    adj = np.full_like(p, np.nan)
    order = np.argsort(p[ok])
    m = ok.sum()
    vals = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[ok][order]))
    tmp = np.empty(m)
    tmp[order] = vals
    adj[ok] = tmp
    return adj


def summary(d, keys, rng):
    rows = []
    for (cond, *kv, method), g in d.groupby(["condition", *keys, "method"]):
        k, n = int(g["recovered"].sum()), len(g)
        lo, hi = boot_ci(g["similarity"], rng)
        wl, wh = wilson(k, n)
        row = {"condition": cond, **dict(zip(keys, kv)), "method": method, "datasets": n,
               "similarity": g["similarity"].mean(), "sim_ci_low": lo, "sim_ci_high": hi,
               "recovered": k / n, "rec_ci_low": wl, "rec_ci_high": wh,
               "runtime_s": g["runtime_s"].mean()}
        for extra in ("f1_aligned", "auroc"):
            if extra in g:
                row[extra] = g[extra].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def mcnemar_exact(a, b):
    """a, b: boolean arrays, paired. Exact binomial test on the discordant pairs."""
    n01 = int((~a & b).sum())
    n10 = int((a & ~b).sum())
    if n01 + n10 == 0:
        return 1.0
    return float(stats.binomtest(n10, n01 + n10, 0.5).pvalue)


def paired(d, keys, rng):
    rows = []
    for (cond, *kv), g in d.groupby(["condition", *keys]):
        wide = g.pivot(index="dataset_id", columns="method", values="similarity")
        rec = g.pivot(index="dataset_id", columns="method", values="recovered")
        for a, b in itertools.combinations(sorted(wide.columns), 2):
            diff = (wide[a] - wide[b]).dropna()
            lo, hi = boot_ci(diff, rng)
            nz = diff[np.abs(diff) > 1e-9]
            p_w = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 6 else np.nan
            p_m = mcnemar_exact(rec[a].astype(bool).values, rec[b].astype(bool).values)
            rows.append({"condition": cond, **dict(zip(keys, kv)), "a": a, "b": b,
                         "datasets": len(diff), "mean_diff": diff.mean(), "ci_low": lo, "ci_high": hi,
                         "nonzero_pairs": len(nz), "p_wilcoxon": p_w, "p_mcnemar": p_m})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_wilcoxon_holm"] = holm(out["p_wilcoxon"])
        out["p_mcnemar_holm"] = holm(out["p_mcnemar"])
    return out


def data_needed(s):
    rows = []
    for (gen, strength, frac, method), g in s.groupby(["generator", "strength", "frac", "method"]):
        g = g.sort_values("n_seqs")
        def first(level):
            hit = g[g["recovered"] >= level]["n_seqs"]
            return int(hit.iloc[0]) if len(hit) else None
        rows.append({"generator": gen, "strength": strength, "frac": frac, "method": method,
                     "n_for_50pct": first(0.5), "n_for_80pct": first(0.8)})
    return pd.DataFrame(rows)


def readout(d, keys, rng):
    cnn = d[(d["method"] == "cnn") & d["similarity_merged"].notna()] if "similarity_merged" in d else d.iloc[:0]
    rows = []
    for (cond, *kv), g in cnn.groupby(["condition", *keys]):
        diff = g["similarity_merged"] - g["similarity"]
        lo, hi = boot_ci(diff, rng)
        rows.append({"condition": cond, **dict(zip(keys, kv)), "datasets": len(g),
                     "single": g["similarity"].mean(), "merged": g["similarity_merged"].mean(),
                     "diff": diff.mean(), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def pooled(d, keys, rng):
    """Each pair of methods over all datasets, then within each level of each factor."""
    wide = d.pivot_table(index=["dataset_id", *keys], columns="method", values="similarity").reset_index()
    methods = sorted(c for c in wide.columns if c in set(d["method"]))
    groups = [("all", "all", wide)]
    for k in keys:
        for level, g in wide.groupby(k):
            groups.append((k, level, g))
    rows = []
    for factor, level, g in groups:
        for a, b in itertools.combinations(methods, 2):
            diff = (g[a] - g[b]).dropna()
            lo, hi = boot_ci(diff, rng)
            nz = diff[np.abs(diff) > 1e-9]
            p_w = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 6 else np.nan
            rows.append({"factor": factor, "level": level, "a": a, "b": b, "datasets": len(diff),
                         "mean_diff": diff.mean(), "ci_low": lo, "ci_high": hi,
                         "a_better_share": float((diff > 1e-9).mean()),
                         "b_better_share": float((diff < -1e-9).mean()), "p_wilcoxon": p_w})
    out = pd.DataFrame(rows)
    out["p_wilcoxon_holm"] = holm(out["p_wilcoxon"])
    return out


def overall(d):
    wide = d.pivot(index="dataset_id", columns="method", values="similarity").dropna()
    if wide.shape[1] < 3:
        return "fewer than three methods; Friedman test skipped\n"
    stat, p = stats.friedmanchisquare(*[wide[c] for c in wide.columns])
    n, k = wide.shape
    w = stat / (n * (k - 1))
    ranks = wide.rank(axis=1, ascending=False).mean()
    lines = [f"Friedman chi2 = {stat:.2f}, df = {k - 1}, p = {p:.3g}, Kendall's W = {w:.3f}, datasets = {n}",
             "mean rank (1 = best): " + ", ".join(f"{m} {r:.2f}" for m, r in ranks.items()),
             f"share of datasets where all methods tie: {(wide.nunique(axis=1) == 1).mean():.2f}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--out", default="analysis")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(BOOT_SEED)
    df, keys = load(args.results)
    d = per_dataset(df, keys)
    s = summary(d, keys, rng)
    s.to_csv(out / "summary.csv", index=False, float_format="%.4f")
    paired(d, keys, rng).to_csv(out / "paired.csv", index=False, float_format="%.4g")
    if "generator" in keys:
        data_needed(s).to_csv(out / "data_needed.csv", index=False)
    readout(d, keys, rng).to_csv(out / "readout.csv", index=False, float_format="%.4f")
    pooled(d, keys, rng).to_csv(out / "pooled.csv", index=False, float_format="%.4g")
    (out / "overall.txt").write_text(overall(d))
    if "early_stopped" in df:      # ENCODE results have epochs but not this column
        es = df[df["method"] == "cnn"].groupby("n_seqs")["early_stopped"].mean()
        (out / "cnn_early_stopping.csv").write_text(es.to_csv())
    print(f"{len(df)} jobs, {d['dataset_id'].nunique()} datasets -> {out}/")
    print((out / "overall.txt").read_text())


if __name__ == "__main__":
    main()

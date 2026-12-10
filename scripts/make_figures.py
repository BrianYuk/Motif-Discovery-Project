"""Make the report figures from a results CSV."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from motifbench import flatten_to_ic, get_pwm  # noqa: E402
from motifbench.plots import (METHOD_COLORS, METHOD_LABELS, METHOD_STYLE, plot_logo,  # noqa: E402
                              plot_similarity_vs_n)
from runner.tasks import VLOW_BITS  # noqa: E402


def similarity_figure(df, out):
    """One row of panels per generator, one column per share of sequences with a site."""
    gens = sorted(df["generator"].unique(), reverse=True)           # zoops first
    fracs = sorted(df["frac_with_site"].unique(), reverse=True)
    fig, axes = plt.subplots(len(gens), len(fracs), figsize=(4.2 * len(fracs), 3.6 * len(gens)),
                             sharey=True, squeeze=False)
    for i, gen in enumerate(gens):
        for j, frac in enumerate(fracs):
            ax = axes[i, j]
            plot_similarity_vs_n(df[(df["generator"] == gen) & (df["frac_with_site"] == frac)], ax)
            ax.set_title(f"{gen}: {int(round(frac * 100))}% with a site")
            if j:
                ax.set_ylabel("")
    axes[0, 0].legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def auroc_figure(df, out):
    """AUROC against N for each protein; the dashed line is the JASPAR motif."""
    factors = sorted(df["factor"].unique())
    fig, axes = plt.subplots(1, len(factors), figsize=(3.4 * len(factors), 3.6),
                             sharey=True, squeeze=False)
    xs = sorted(df["n_seqs"].unique())
    for ax, factor in zip(axes[0], factors):
        sub = df[df["factor"] == factor]
        for method in ("em", "gibbs", "cnn"):
            g = sub[sub["method"] == method].groupby("n_seqs")["auroc"].agg(["mean", "min", "max"])
            if g.empty:
                continue
            color = METHOD_COLORS[method]
            ax.plot(g.index, g["mean"], marker=METHOD_STYLE[method][0], color=color,
                    label=METHOD_LABELS[method])
            ax.fill_between(g.index, g["min"], g["max"], color=color, alpha=0.2, linewidth=0)
        ax.axhline(sub["auroc_jaspar"].mean(), color="black", ls="--", lw=1.2, label="JASPAR")
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([str(x) for x in xs])
        ax.minorticks_off()
        ax.set_title(factor)
        ax.set_xlabel("number of sequences")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("AUROC on held-out peaks")
    axes[0, 0].legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def logo_figure(df, condition, out):
    sub = df[df["dataset_id"] == condition]
    if sub.empty:
        raise SystemExit(f"condition {condition!r} not in the CSV")
    planted = get_pwm(sub["profile"].iloc[0])
    reference = "JASPAR" if sub["generator"].iloc[0] == "encode" else "Planted"
    if sub["strength"].iloc[0] == "vlow":
        planted = flatten_to_ic(planted, VLOW_BITS)
    panels = [(reference, planted)]
    for method in ("em", "gibbs", "cnn"):
        row = sub[sub["method"] == method]
        if row.empty:
            continue
        r = row.iloc[0]
        panels.append((f"{METHOD_LABELS[method]} (similarity {r['similarity']:.2f})",
                       np.array(json.loads(r["pwm"]))))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 2.6))
    for ax, (title, pwm) in zip(np.atleast_1d(axes), panels):
        plot_logo(pwm, ax, title)
    fig.suptitle(condition, fontsize=9, y=0.02, va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--condition", help="dataset_id for the logo panel")
    args = ap.parse_args()
    df = pd.read_csv(args.csv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    real = df["generator"] == "encode"
    if real.any():
        auroc_figure(df[real], out / "auroc_vs_n.png")
    if (~real).any():
        similarity_figure(df[~real], out / "similarity_vs_n.png")
    ids = sorted(df["dataset_id"].unique())
    preferred = ("zoops_N500_f050_high_r00", "encode_CTCF_N500_r00")
    condition = args.condition or next((c for c in preferred if c in ids), ids[0])
    logo_figure(df, condition, out / f"logos_{condition}.png")
    print(f"saved figures to {out}/")


if __name__ == "__main__":
    main()
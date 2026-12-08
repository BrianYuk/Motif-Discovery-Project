"""Fit the run-time table that LPT scheduling uses, from a finished results folder.

  python scripts/fit_runtime_model.py results/pilot            # writes data/runtime_model.json
  python scripts/fit_runtime_model.py results/pilot --out other.json

The table holds the mean run time per method and number of sequences. Run
times depend on the machine, but LPT only needs their order, which is stable
across machines.
"""
import argparse
import re
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def fit(results_dir):
    times = defaultdict(list)
    for f in Path(results_dir).glob("*.json"):
        r = json.loads(f.read_text())
        if "dataset_id" not in r:
            continue
        n = int(re.search(r"(?:^|_)N(\d+)_", r["dataset_id"]).group(1))   # N500_... or zoops_N500_...
        times[(r["method"], n)].append(r["runtime_s"])
    table = defaultdict(dict)
    for (method, n), ts in sorted(times.items()):
        table[method][str(n)] = round(statistics.mean(ts), 3)
    return {"source": str(results_dir), "jobs": sum(len(t) for t in times.values()),
            "mean_runtime_s": dict(table)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--out", default=str(ROOT / "data" / "runtime_model.json"))
    args = ap.parse_args()
    model = fit(args.results)
    Path(args.out).write_text(json.dumps(model, indent=1) + "\n")
    print(f"fitted on {model['jobs']} jobs -> {args.out}")
    for method, table in model["mean_runtime_s"].items():
        print(f"  {method:6} " + "  ".join(f"N={n}: {t:.1f}s" for n, t in table.items()))


if __name__ == "__main__":
    main()

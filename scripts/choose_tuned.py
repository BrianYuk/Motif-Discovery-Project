"""Pick each method's settings from a finished tuning grid (the "tune" preset).

  python scripts/choose_tuned.py results/tune        # writes data/tuned_settings.json

Every method had the same budget: 8 configurations, each run once on the same
32 tuning datasets (their own seeds, never used for testing). The chosen
configuration has the highest mean motif similarity over those datasets; ties
within 0.005 go to the faster configuration. The full table is saved with the
choice so the report can show it.
"""
import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from runner.grid import TUNING_SPACE, V2_FIXED  # noqa: E402


def summarise(results_dir):
    rows = defaultdict(lambda: {"sim": [], "f1": [], "time": []})
    for f in Path(results_dir).glob("*.json"):
        r = json.loads(f.read_text())
        if "dataset_id" not in r:
            continue
        c = int(r["job_id"].rsplit("_c", 1)[1].split("_")[0])
        key = (r["method"], c)
        rows[key]["sim"].append(r["similarity"])
        rows[key]["f1"].append(r["f1_aligned"])
        rows[key]["time"].append(r["runtime_s"])
    return rows


def choose(rows):
    table, chosen = {}, {}
    for method, space in TUNING_SPACE.items():
        entries = []
        for c, config in enumerate(space):
            v = rows.get((method, c))
            if not v or not v["sim"]:
                continue
            entries.append({"config": c, "settings": config, "n": len(v["sim"]),
                            "mean_similarity": round(statistics.mean(v["sim"]), 4),
                            "recovered": round(sum(s >= 0.8 for s in v["sim"]) / len(v["sim"]), 4),
                            "mean_f1_aligned": round(statistics.mean(v["f1"]), 4),
                            "mean_runtime_s": round(statistics.mean(v["time"]), 2)})
        if not entries:
            continue
        top = max(e["mean_similarity"] for e in entries)
        best = min((e for e in entries if e["mean_similarity"] >= top - 0.005),
                   key=lambda e: e["mean_runtime_s"])
        table[method] = entries
        chosen[method] = best["settings"]
    return table, chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--out", default=str(ROOT / "data" / "tuned_settings.json"))
    args = ap.parse_args()
    table, chosen = choose(summarise(args.results))
    out = {"source": args.results, "rule": "highest mean similarity; ties within 0.005 -> faster",
           "fixed": V2_FIXED, "chosen": chosen, "table": table}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    for method, entries in table.items():
        print(method)
        for e in entries:
            mark = "*" if e["settings"] == chosen[method] else " "
            print(f" {mark} c{e['config']} sim {e['mean_similarity']:.3f}  recovered {e['recovered']:.2f}"
                  f"  F1a {e['mean_f1_aligned']:.3f}  {e['mean_runtime_s']:6.2f}s  {e['settings']}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()

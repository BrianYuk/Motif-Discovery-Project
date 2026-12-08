import hashlib
import itertools
import json
from pathlib import Path

from motifbench.profiles import STRENGTH_GROUPS


def seed_from_id(name: str) -> int:
    # Stable 32-bit seed from a string (SHA-256, so it is the same on every machine).
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "big")


# Settings per method for one job (one random start each; restarts are separate jobs).
METHOD_SETTINGS = {
    "em": {"n_starts": 1, "max_iter": 500, "n_candidates": 20},
    "gibbs": {"n_starts": 1, "n_sweeps": 200, "burn_in": 50},
    "cnn": {"n_filters": 16, "epochs": 100, "patience": 15},
}

PRESETS = {
    # Full study grid from the proposal: 3 x 3 x 2 = 18 conditions.
    "full": dict(n_values=(100, 500, 2000), fracs=(1.0, 0.5, 0.2), groups=("high", "low"),
                 replicates=10, methods=("em", "gibbs", "cnn"), restarts=3),
    # Pilot: one replicate per condition, for timing every method and size.
    "pilot": dict(n_values=(100, 500, 2000), fracs=(1.0, 0.5, 0.2), groups=("high", "low"),
                  replicates=1, methods=("em", "gibbs", "cnn"), restarts=1),
    # Tiny: seconds to run; used by the tests and the runner demo.
    "tiny": dict(n_values=(40,), fracs=(1.0, 0.5), groups=("high",), replicates=2,
                 methods=("em", "gibbs"), restarts=1,
                 overrides={"gibbs": {"n_sweeps": 20, "burn_in": 5}, "em": {"max_iter": 100}}),
}


def make_jobs(n_values, fracs, groups, replicates, methods, restarts,
              seq_len=200, overrides=None):
    overrides = overrides or {}
    jobs = []
    for n, frac, group in itertools.product(n_values, fracs, groups):
        cond = f"N{n}_f{int(frac * 100):03d}_{group}"
        for r in range(replicates):
            profile = STRENGTH_GROUPS[group][r % len(STRENGTH_GROUPS[group])]
            dataset_id = f"{cond}_r{r:02d}"
            for method, k in itertools.product(methods, range(restarts)):
                job_id = f"{dataset_id}_{method}_s{k}"
                settings = {**METHOD_SETTINGS[method], **overrides.get(method, {})}
                jobs.append({
                    "job_id": job_id,
                    "dataset": {"id": dataset_id, "profile": profile, "n_seqs": n,
                                "frac_with_site": frac, "seq_len": seq_len,
                                "seed": seed_from_id(dataset_id)},
                    "method": method,
                    "restart": k,
                    "seed": seed_from_id(job_id),
                    "settings": settings,
                })
    return jobs


# ---------------------------------------------------------------------------
# Revised design (session 10, after the methodology review)
#
# Two generators: "zoops" (the model EM and Gibbs assume) and "realistic"
# (Markov background, both strands, 1-3 sites per carrier). Harder levels so the
# classical methods are not pinned at similarity 1.00: N=50, 10% carriers, and a
# "vlow" strength (the low-IC profiles flattened to 8 bits). Every method searches
# both strands; EM and Gibbs use an order-1 background estimated from their input,
# the same information the CNN's dinucleotide shuffles carry.
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
TUNED_FILE = ROOT / "data" / "tuned_settings.json"
V2_STRENGTHS = {"high": STRENGTH_GROUPS["high"], "low": STRENGTH_GROUPS["low"],
                "vlow": STRENGTH_GROUPS["low"]}       # vlow = low profiles flattened to 8 bits

# Settings shared by every configuration of a method (not tuned).
V2_FIXED = {
    "em": {"n_starts": 1, "max_iter": 500, "both_strands": True, "background": "order1"},
    "gibbs": {"n_starts": 1, "both_strands": True, "background": "order1"},
    "cnn": {"n_filters": 16, "both_strands": True},
}

# Equal tuning budget: 8 configurations per method, all scored on the same
# tuning datasets (separate seeds from every test dataset).
TUNING_SPACE = {
    "em": [{"n_candidates": c, "pseudocount": p} for c in (5, 20, 50, 100) for p in (0.1, 0.25)],
    "gibbs": [{"n_sweeps": n, "burn_in": n // 4, "pseudocount": p, "shift_every": e}
              for n in (100, 300) for p in (0.1, 0.25) for e in (3, 5)],
    "cnn": [{"filter_width": fw, "lr": lr, **train}
            for fw in (10, 20) for lr in (1e-3, 1e-2)
            for train in ({"epochs": 100, "patience": 15, "val_frac": 0.2},
                          {"epochs": 60, "val_frac": 0.0})],
}

# Defaults used when no tuning result exists yet (the pre-review settings).
V2_DEFAULTS = {"em": {"n_candidates": 20}, "gibbs": {"n_sweeps": 200, "burn_in": 50},
               "cnn": {"epochs": 100, "patience": 15}}


def tuned_settings():
    if TUNED_FILE.exists():
        return json.loads(TUNED_FILE.read_text())["chosen"]
    return V2_DEFAULTS


def make_jobs_v2(generators, n_values, fracs, strengths, replicates, methods, restarts,
                 seq_len=200, prefix="", settings=None):
    settings = settings if settings is not None else tuned_settings()
    jobs = []
    for gen, n, frac, strength in itertools.product(generators, n_values, fracs, strengths):
        cond = f"{prefix}{gen}_N{n}_f{int(frac * 100):03d}_{strength}"
        profiles = V2_STRENGTHS[strength]
        for r in range(replicates):
            dataset_id = f"{cond}_r{r:02d}"
            dataset = {"id": dataset_id, "profile": profiles[r % len(profiles)], "n_seqs": n,
                       "frac_with_site": frac, "seq_len": seq_len, "generator": gen,
                       "strength": strength, "seed": seed_from_id(dataset_id)}
            for method in methods:
                configs = settings[method] if isinstance(settings[method], list) else [settings[method]]
                for c, config in enumerate(configs):
                    for k in range(restarts):
                        tag = f"_c{c}" if len(configs) > 1 else ""
                        job_id = f"{dataset_id}_{method}{tag}_s{k}"
                        jobs.append({"job_id": job_id, "dataset": dataset, "method": method,
                                     "config": c, "restart": k, "seed": seed_from_id(job_id),
                                     "settings": {**V2_FIXED[method], **config}})
    return jobs


V2_PRESETS = {
    # Main experiment: 2 x 4 x 3 x 3 = 72 conditions x 10 replicates x 3 methods x 2 seeds = 4,320 jobs.
    "main": dict(generators=("zoops", "realistic"), n_values=(50, 100, 500, 2000),
                 fracs=(0.5, 0.2, 0.1), strengths=("high", "low", "vlow"),
                 replicates=10, methods=("em", "gibbs", "cnn"), restarts=2),
    # One replicate and one seed of every main condition (216 jobs): timing and a first look.
    "pilot2": dict(generators=("zoops", "realistic"), n_values=(50, 100, 500, 2000),
                   fracs=(0.5, 0.2, 0.1), strengths=("high", "low", "vlow"),
                   replicates=1, methods=("em", "gibbs", "cnn"), restarts=1),
    # Benchmark workload for the distributed-systems experiments (48 jobs, a few
    # minutes on one core): a fixed slice of the pilot conditions.
    "bench": dict(generators=("zoops", "realistic"), n_values=(100, 500), fracs=(0.5, 0.2),
                  strengths=("high", "low"), replicates=1, methods=("em", "gibbs", "cnn"),
                  restarts=1, prefix="bench_"),
    # Tuning: 32 datasets with their own seeds ("tune_" ids) x 8 configurations per method.
    "tune": dict(generators=("zoops", "realistic"), n_values=(100, 500), fracs=(0.5, 0.2),
                 strengths=("high", "low"), replicates=2, methods=("em", "gibbs", "cnn"),
                 restarts=1, prefix="tune_", settings=TUNING_SPACE),
}


ENCODE_FACTORS = {"CTCF": "MA0139.2", "CEBPB": "MA0466.4", "EGR1": "MA0162.5",
                  "GABPA": "MA0062.4", "ATF3": "MA0605.3"}


def make_encode_jobs(factors=tuple(ENCODE_FACTORS), n_values=(50, 100, 500), replicates=10,
                     methods=("em", "gibbs", "cnn"), restarts=2, settings=None):
    """Real-data check: random subsets of N ENCODE peak sequences per factor
    (5 x 3 x 10 x 3 x 2 = 900 jobs). Needs data/encode/ and motifbench/realdata.py (docs/jerico_tasks.md)."""
    settings = settings if settings is not None else tuned_settings()
    jobs = []
    for factor, n in itertools.product(factors, n_values):
        for r in range(replicates):
            dataset_id = f"encode_{factor}_N{n}_r{r:02d}"
            dataset = {"id": dataset_id, "generator": "encode", "factor": factor,
                       "profile": ENCODE_FACTORS[factor], "n_seqs": n, "seq_len": 100,
                       "seed": seed_from_id(dataset_id)}
            for method, k in itertools.product(methods, range(restarts)):
                job_id = f"{dataset_id}_{method}_s{k}"
                jobs.append({"job_id": job_id, "dataset": dataset, "method": method, "restart": k,
                             "seed": seed_from_id(job_id),
                             "settings": {**V2_FIXED[method], **settings[method]}})
    return jobs


def preset_jobs(name: str):
    if name == "encode":
        return make_encode_jobs()
    if name in V2_PRESETS:
        return make_jobs_v2(**V2_PRESETS[name])
    return make_jobs(**PRESETS[name])


ALL_PRESETS = sorted(set(PRESETS) | set(V2_PRESETS) | {"encode"})

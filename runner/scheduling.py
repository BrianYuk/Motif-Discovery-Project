"""Job ordering: FIFO (grid order) or LPT (longest expected run time first).

LPT needs an estimate of each job's run time. The estimate comes from a small
table of mean run times per method and number of sequences, fitted from the
pilot by scripts/fit_runtime_model.py and stored in data/runtime_model.json.
For a size missing from the table we scale the nearest known size linearly in N.
Graham (1969): with p identical workers, LPT's makespan is at most
(4/3 - 1/(3p)) times the optimum.
"""
import json
from pathlib import Path

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "data" / "runtime_model.json"


def load_model(path=DEFAULT_MODEL_PATH):
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text())


def estimate(job, model):
    """Expected run time of a job in seconds (1.0 if nothing is known)."""
    if model is None or "dataset" not in job:
        return float(job.get("settings", {}).get("seconds", 1.0))
    table = model.get("mean_runtime_s", {}).get(job["method"])
    if not table:
        return 1.0
    n = job["dataset"]["n_seqs"]
    sizes = sorted(int(k) for k in table)
    if n in sizes:
        return float(table[str(n)])
    nearest = min(sizes, key=lambda s: abs(s - n))
    return float(table[str(nearest)]) * n / nearest


def order_jobs(job_ids, jobs, schedule="fifo", model=None):
    """Return job ids in dispatch order."""
    if schedule == "fifo":
        return list(job_ids)
    if schedule == "lpt":
        # sorted() is stable, so equal estimates keep grid order and the order is reproducible
        return sorted(job_ids, key=lambda j: -estimate(jobs[j], model))
    raise ValueError(f"unknown schedule {schedule!r} (use 'fifo' or 'lpt')")


def simulate_makespan(durations, n_workers):
    """Makespan of greedy list scheduling: each job, in the given order, goes to
    the worker that becomes free first. Used to compare FIFO and LPT orders on
    measured run times."""
    import heapq
    free = [0.0] * n_workers
    heapq.heapify(free)
    for d in durations:
        t = heapq.heappop(free)
        heapq.heappush(free, t + d)
    return max(free)

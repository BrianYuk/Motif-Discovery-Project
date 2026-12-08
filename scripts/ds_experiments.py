"""Distributed-systems experiments on the job runner (session 12).

  python scripts/ds_experiments.py --out results/ds            # everything, this machine
  python scripts/ds_experiments.py --out results/ds --only speedup lpt

Workload: the "bench" preset (48 real jobs, both generators, N = 100 and 500).
Every run's results are compared, job by job, with a one-worker reference run:
the runner is only useful if parallelism, scheduling and crashes never change
a result.

  speedup   wall time with 1, 2 and 4 workers (no more than the machine's cores),
            speedup S(p) = T1 / Tp and a least-squares fit of Amdahl's law
            S(p) = 1 / ((1 - f) + f / p) for the parallel fraction f
  lpt       FIFO vs LPT dispatch with 2 and 4 workers, measured and simulated from
            the reference run's job times (Graham 1969: LPT <= 4/3 - 1/(3p) x optimum)
  crash     coordinator killed when about 40% of the jobs are done, then restarted
            from its write-ahead log; workers reconnect by themselves
  baselines the same jobs with multiprocessing.Pool and, if installed, Dask
            (pip install "dask[distributed]")

Writes ds_results.json and prints a summary. For the two-laptop run, see README.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from runner.compare import compare, load_hashes  # noqa: E402
from runner.grid import preset_jobs  # noqa: E402
from runner.local import run_local, start_workers  # noqa: E402
from runner.scheduling import order_jobs, simulate_makespan  # noqa: E402
from runner.scheduling import load_model  # noqa: E402

QUIET = lambda *a, **k: None  # noqa: E731
GRID = "bench"


def fresh(path):
    shutil.rmtree(path, ignore_errors=True)
    return Path(path)


def runtimes(results_dir):
    return {p.stem: json.loads(p.read_text())["runtime_s"] for p in Path(results_dir).glob("*.json")}


def fit_amdahl(ps, speedups):
    fs = [i / 1000 for i in range(1001)]
    err = lambda f: sum((s - 1 / ((1 - f) + f / p)) ** 2 for p, s in zip(ps, speedups))  # noqa: E731
    return min(fs, key=err)


def run(out, n, schedule="fifo"):
    res = run_local(GRID, out, n, log=QUIET, schedule=schedule)
    return res["elapsed_s"]


def speedup(base, ref, cores):
    ps = [p for p in (1, 2, 4) if p <= cores]
    times = {1: None}
    times[1] = json.loads((base / "reference_time.json").read_text())["elapsed_s"]
    for p in ps[1:]:
        d = fresh(base / f"speedup_p{p}")
        times[p] = run(d, p)
        assert compare(ref, d)["identical"], f"results differ with {p} workers"
    sp = {p: times[1] / t for p, t in times.items()}
    f = fit_amdahl(list(sp), list(sp.values()))
    return {"workers": ps, "wall_s": times, "speedup": sp, "amdahl_parallel_fraction": f,
            "amdahl_limit": (1 / (1 - f)) if f < 1 else None, "identical_results": True}


def lpt(base, ref, cores):
    jobs = {j["job_id"]: j for j in preset_jobs(GRID)}
    t = runtimes(ref)
    model = load_model()
    out = {}
    for p in [p for p in (2, 4) if p <= cores]:
        row = {}
        for schedule in ("fifo", "lpt"):
            d = fresh(base / f"{schedule}_p{p}")
            row[f"{schedule}_wall_s"] = run(d, p, schedule)
            assert compare(ref, d)["identical"], f"results differ under {schedule}"
            order = order_jobs(list(jobs), jobs, schedule, model)
            row[f"{schedule}_simulated_s"] = simulate_makespan([t[j] for j in order], p)
        row["lower_bound_s"] = max(sum(t.values()) / p, max(t.values()))
        row["graham_bound"] = 4 / 3 - 1 / (3 * p)
        out[p] = row
    return out


def crash(base, ref, cores):
    d = fresh(base / "crash")
    port = 5600 + os.getpid() % 300
    cmd = [sys.executable, "-m", "runner", "coordinator", "--grid", GRID, "--results", str(d),
           "--port", str(port)]
    n_jobs = len(preset_jobs(GRID))
    coord = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.5)
    workers = start_workers("127.0.0.1", port, min(2, cores), reconnect_s=60.0)
    while len(list(d.glob("*.json"))) < 0.4 * n_jobs:
        time.sleep(0.2)
    done_at_kill = len(list(d.glob("*.json")))
    coord.kill()                                   # no shutdown, no final log record
    coord.wait()
    time.sleep(2.0)                                # workers notice and start reconnecting
    t0 = time.perf_counter()
    coord = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log = coord.communicate()[0]
    finish_s = time.perf_counter() - t0          # grid complete when the coordinator exits
    for p in workers.values():                   # a worker that missed DONE is still retrying
        p.join(timeout=5)
        if p.is_alive():
            p.terminate()
    report = compare(ref, d)
    wal = [json.loads(line) for line in (d / "coordinator.wal").read_text().splitlines()]
    return {"jobs": n_jobs, "done_when_killed": done_at_kill,
            "coordinator_starts": sum(r["t"] == "start" for r in wal),
            "recovery_line": next((l for l in log.splitlines() if l.startswith("recovered")), ""),
            "finish_after_restart_s": finish_s,
            "identical_results": report["identical"], "mismatched": report["mismatched"],
            "missing": report["only_a"]}


def baselines(base, ref, cores):
    from runner.tasks import run_job
    jobs = preset_jobs(GRID)
    out = {}
    import multiprocessing as mp
    for p in [p for p in (2, 4) if p <= cores]:
        t0 = time.perf_counter()
        with mp.get_context("spawn").Pool(p) as pool:
            results = pool.map(run_job, jobs, chunksize=1)
        out[f"multiprocessing_p{p}_wall_s"] = time.perf_counter() - t0
        out[f"multiprocessing_p{p}_identical"] = _same(ref, results)
    try:
        from dask.distributed import Client, LocalCluster
    except ImportError:
        out["dask"] = "not installed (pip install \"dask[distributed]\")"
        return out
    for p in [p for p in (2, 4) if p <= cores]:
        with LocalCluster(n_workers=p, threads_per_worker=1, processes=True,
                          dashboard_address=None) as cluster, Client(cluster) as client:
            t0 = time.perf_counter()
            results = client.gather(client.map(run_job, jobs, pure=False))
            out[f"dask_p{p}_wall_s"] = time.perf_counter() - t0
        out[f"dask_p{p}_identical"] = _same(ref, results)
    return out


def _same(ref, results):
    want = load_hashes(ref)
    return all(want.get(r["job_id"]) == r["result_hash"] for r in results) and len(results) == len(want)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/ds")
    ap.add_argument("--only", nargs="+", choices=("speedup", "lpt", "crash", "baselines"))
    ap.add_argument("--cores", type=int, default=os.cpu_count())
    ap.add_argument("--grid", default="bench", help="job grid (default bench; tiny for a quick check)")
    args = ap.parse_args()
    global GRID
    GRID = args.grid
    base = Path(args.out)
    base.mkdir(parents=True, exist_ok=True)
    ref = base / "reference_p1"
    if not (base / "reference_time.json").exists():
        fresh(ref)
        print("reference run, 1 worker ...", flush=True)
        t = run(ref, 1)
        (base / "reference_time.json").write_text(json.dumps({"elapsed_s": t}))
    out_file = base / "ds_results.json"
    report = json.loads(out_file.read_text()) if out_file.exists() else {}
    report["machine"] = {"cores": args.cores, "platform": sys.platform}
    for name, fn in (("speedup", speedup), ("lpt", lpt), ("crash", crash), ("baselines", baselines)):
        if args.only and name not in args.only:
            continue
        print(f"{name} ...", flush=True)
        report[name] = fn(base, ref, args.cores)
        out_file.write_text(json.dumps(report, indent=1, default=str))
        print(json.dumps(report[name], indent=1, default=str))
    print("wrote", out_file)


if __name__ == "__main__":
    main()

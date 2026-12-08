"""Session 10: write-ahead log, coordinator recovery and LPT scheduling."""
import json
import threading
import time

from runner import wal as W
from runner.compare import compare
from runner.coordinator import Coordinator
from runner.grid import preset_jobs
from runner.local import run_local
from runner.scheduling import estimate, order_jobs, simulate_makespan
from runner.tasks import make_test_job
from runner.worker import run_worker

QUIET = lambda *a, **k: None  # noqa: E731


def _thread_worker(address, name, reconnect_s=0.0):
    t = threading.Thread(target=run_worker, args=address,
                         kwargs=dict(name=name, log=QUIET, reconnect_s=reconnect_s), daemon=True)
    t.start()
    return t


# write-ahead log, unit level
def test_replay_rebuilds_attempts_failures_and_in_flight(tmp_path):
    log = W.WriteAheadLog(tmp_path / "c.wal", fsync=False)
    log.append(W.START, jobs=3)
    log.append(W.ASSIGN, job_id="a", worker="w1", attempt=1)
    log.append(W.ASSIGN, job_id="b", worker="w2", attempt=1)
    log.append(W.REQUEUE, job_id="b", worker="w2")
    log.append(W.ASSIGN, job_id="b", worker="w1", attempt=2)
    log.append(W.FAIL, job_id="b", worker="w1")
    log.append(W.ASSIGN, job_id="c", worker="w2", attempt=1)
    log.append(W.DONE, job_id="c")
    log.close()
    with open(tmp_path / "c.wal", "a") as f:
        f.write('{"t":"assign","job_id":"x"')          # torn last line from a crash
    s = W.replay(tmp_path / "c.wal")
    assert s["attempts"] == {"a": 1, "b": 2, "c": 1}
    assert s["failed"] == {"b"} and s["done"] == {"c"}
    assert s["in_flight"] == {"a": "w1"} and s["starts"] == 1 and s["records"] == 8


def test_restarted_coordinator_restores_state_from_the_log(tmp_path):
    jobs = [make_test_job(j) for j in "abcd"]
    c1 = Coordinator(jobs, tmp_path, log=QUIET, heartbeat_s=1.0, max_attempts=2)
    c1._next_for("w1")                                     # a: attempt 1
    c1._next_for("w2")                                     # b: attempt 1
    c1._store("b", {"job_id": "b"})                        # b done
    c1.check_leases(now=time.monotonic() + 10)             # a requeued
    c1._next_for("w1")                                     # a: attempt 2 (in flight at the crash)
    c1.crash()
    c2 = Coordinator(jobs, tmp_path, log=QUIET, heartbeat_s=1.0, max_attempts=2)
    assert c2.recovered == {"log_records": 6, "earlier_starts": 1, "done": 1, "failed": 0, "in_flight": 1}
    assert c2.attempts["a"] == 2 and "b" in c2.done
    assert list(c2.pending) == ["a", "c", "d"]           # the job that was running goes first
    c2.crash()


def test_failed_jobs_stay_failed_after_a_restart(tmp_path):
    jobs = [make_test_job("a"), make_test_job("b")]
    c1 = Coordinator(jobs, tmp_path, log=QUIET, heartbeat_s=1.0, max_attempts=1)
    c1._next_for("w1")
    c1.check_leases(now=time.monotonic() + 10)             # a: one attempt, so it fails
    assert c1.failed == {"a"}
    c1.crash()
    c2 = Coordinator(jobs, tmp_path, log=QUIET, max_attempts=1)
    assert c2.failed == {"a"} and list(c2.pending) == ["b"]
    c2.crash()


# coordinator crash in a real run
def test_coordinator_crash_mid_grid_resumes_with_identical_results(tmp_path):
    jobs = preset_jobs("tiny")
    reference = run_local("tiny", tmp_path / "ref", 1, log=QUIET)
    assert reference["done"] == len(jobs)

    out = tmp_path / "crash"
    c1 = Coordinator(jobs, out, log=QUIET, heartbeat_s=0.5).start()
    address = c1.address
    workers = [_thread_worker(address, f"w{i}", reconnect_s=30) for i in (1, 2)]
    while len(c1.done) < 3:                                # let a few jobs finish
        time.sleep(0.05)
    c1.crash()                                             # coordinator dies mid-grid
    done_at_crash = len(list(out.glob("*.json")))
    time.sleep(1.0)                                        # workers notice and start retrying

    c2 = Coordinator(jobs, out, host=address[0], port=address[1], log=QUIET, heartbeat_s=0.5).start()
    assert c2.recovered["done"] == done_at_crash and c2.recovered["log_records"] > 0
    assert c2.wait(timeout=120)
    for t in workers:
        t.join(timeout=30)
    c2.stop()
    assert compare(tmp_path / "ref", out)["identical"]
    starts = [json.loads(line) for line in open(out / "coordinator.wal") if '"t":"start"' in line]
    assert len(starts) == 2


# LPT scheduling
def test_lpt_orders_longest_first_and_fifo_keeps_grid_order():
    jobs = {j: make_test_job(j, seconds=s) for j, s in [("a", 1), ("b", 5), ("c", 3), ("d", 5)]}
    assert order_jobs(list(jobs), jobs, "fifo") == ["a", "b", "c", "d"]
    assert order_jobs(list(jobs), jobs, "lpt") == ["b", "d", "c", "a"]     # ties keep grid order


def test_runtime_model_lookup_and_scaling():
    model = {"mean_runtime_s": {"em": {"100": 2.0, "500": 8.0}}}
    job = {"method": "em", "dataset": {"n_seqs": 500}}
    assert estimate(job, model) == 8.0
    assert estimate({"method": "em", "dataset": {"n_seqs": 1000}}, model) == 16.0


def test_lpt_beats_fifo_when_long_jobs_come_last():
    durations = [1.0] * 8 + [8.0]                       # FIFO meets the long job last
    fifo = simulate_makespan(durations, 2)
    lpt = simulate_makespan(sorted(durations, reverse=True), 2)
    assert fifo == 12.0 and lpt == 8.0
    assert lpt <= (4 / 3 - 1 / 6) * 8.0 + 1e-9          # Graham's bound with optimum 8 s


def test_lpt_run_gives_the_same_results_as_fifo(tmp_path):
    run_local("tiny", tmp_path / "fifo", 2, log=QUIET, schedule="fifo")
    run_local("tiny", tmp_path / "lpt", 2, log=QUIET, schedule="lpt")
    assert compare(tmp_path / "fifo", tmp_path / "lpt")["identical"]

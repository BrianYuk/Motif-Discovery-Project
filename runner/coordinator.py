import json
import os
import socket
import socketserver
import threading
import time
from collections import deque
from pathlib import Path

from . import protocol as P
from . import wal as W
from .scheduling import load_model, order_jobs

DEFAULT_HEARTBEAT_S = 2.0
DEFAULT_MISSED_LIMIT = 3
DEFAULT_MAX_ATTEMPTS = 3


class Coordinator:
    def __init__(self, jobs, results_dir, host="127.0.0.1", port=0, log=print,
                 heartbeat_s=DEFAULT_HEARTBEAT_S, missed_limit=DEFAULT_MISSED_LIMIT,
                 max_attempts=DEFAULT_MAX_ATTEMPTS, schedule="fifo", runtime_model=None,
                 use_wal=True, fsync=True):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.failed_dir = self.results_dir / "failed"
        self.jobs = {j["job_id"]: j for j in jobs}
        done = {p.stem for p in self.results_dir.glob("*.json")} & set(self.jobs)

        # Recovery: replay the write-ahead log left by an earlier coordinator, if any.
        wal_path = self.results_dir / "coordinator.wal"
        state = W.replay(wal_path) if use_wal else W.replay(wal_path.with_suffix(".none"))
        self.attempts = {j: n for j, n in state["attempts"].items() if j in self.jobs}
        self.failed = {j for j in state["failed"] if j in self.jobs} - done
        in_flight = [j for j in state["in_flight"] if j in self.jobs and j not in done]
        self.recovered = {"log_records": state["records"], "earlier_starts": state["starts"],
                          "done": len(done), "failed": len(self.failed), "in_flight": len(in_flight)}

        self.schedule = schedule
        model = runtime_model if runtime_model is not None else (load_model() if schedule == "lpt" else None)
        waiting = [j for j in self.jobs if j not in done and j not in self.failed and j not in in_flight]
        # Jobs that were running when the last coordinator stopped go first: their
        # workers may be gone, and they were next in line anyway.
        self.pending = deque(in_flight + order_jobs(waiting, self.jobs, schedule, model))
        self.assigned = {}        # job_id -> {"worker": name, "last": monotonic time of last heartbeat}
        self.done = set(done)
        self._crashed = False
        self.first_assign_at = None
        self.finished_at = None
        self.workers_seen = set()
        self.wal = W.WriteAheadLog(wal_path, fsync=fsync) if use_wal else None
        self._wal(W.START, jobs=len(self.jobs), pending=len(self.pending), **self.recovered)
        self.duplicates = 0
        self.requeues = 0
        self.heartbeat_s = heartbeat_s
        self.lease_s = heartbeat_s * missed_limit
        self.max_attempts = max_attempts
        self.lock = threading.Lock()
        self.finished = threading.Event()
        self._stopping = threading.Event()
        self.log = log
        self._check_finished()

        coord = self

        self._connections = set()

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                with coord.lock:
                    coord._connections.add(self.connection)
                try:
                    coord._serve(self.rfile, self.wfile)
                finally:
                    with coord.lock:
                        coord._connections.discard(self.connection)

        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        self.server = Server((host, port), Handler)
        self.address = self.server.server_address

    # Message handling
    def _serve(self, rfile, wfile):
        while True:
            try:
                msg = P.recv(rfile)
            except (OSError, ValueError):
                return
            if msg is None:
                return
            kind = msg.get("type")
            if kind == P.REQUEST:
                P.send(wfile, self._next_for(msg.get("worker", "?")))
            elif kind == P.HEARTBEAT:
                self._heartbeat(msg.get("job_id"), msg.get("worker"))
            elif kind == P.RESULT:
                stored = self._store(msg["job_id"], msg["result"])
                P.send(wfile, {"type": P.ACK, "job_id": msg["job_id"], "stored": stored})

    def _next_for(self, worker):
        with self.lock:
            if self.pending:
                job_id = self.pending.popleft()
                attempt = self.attempts.get(job_id, 0) + 1
                self._wal(W.ASSIGN, job_id=job_id, worker=worker, attempt=attempt)   # log first, then act
                self.assigned[job_id] = {"worker": worker, "last": time.monotonic()}
                self.workers_seen.add(worker)
                if self.first_assign_at is None:
                    self.first_assign_at = time.monotonic()   # start of the wall-time measurement
                self.attempts[job_id] = attempt
                return {"type": P.ASSIGN, "job": self.jobs[job_id], "heartbeat_s": self.heartbeat_s}
            if self.assigned:
                return {"type": P.WAIT, "seconds": min(0.5, self.heartbeat_s)}
            return {"type": P.DONE}

    def _heartbeat(self, job_id, worker):
        with self.lock:
            lease = self.assigned.get(job_id)
            if lease is not None and lease["worker"] == worker:
                lease["last"] = time.monotonic()

    def _store(self, job_id, result):
        if job_id not in self.jobs:
            return False
        with self.lock:
            if self._crashed:                  # a dead coordinator stores nothing (see crash())
                return False
            self.assigned.pop(job_id, None)
            if job_id in self.done:
                self.duplicates += 1           # first result wins
                return False
            # A late result can arrive while the job waits in the queue for a retry, or after it was given up; either way it is a valid first result.
            try:
                self.pending.remove(job_id)
            except ValueError:
                pass
            if job_id in self.failed:
                self.failed.discard(job_id)
                (self.failed_dir / f"{job_id}.json").unlink(missing_ok=True)
            path = self.results_dir / f"{job_id}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=1))
            os.replace(tmp, path)              # atomic: never a half-written result file
            self._wal(W.DONE, job_id=job_id)
            self.done.add(job_id)
            self._check_finished()
            n_done, n_all = len(self.done), len(self.jobs)
        self.log(f"[coordinator] {job_id} stored ({n_done}/{n_all})")
        return True

    def _wal(self, kind, **fields):
        if self.wal is not None and not self._crashed:
            try:
                self.wal.append(kind, **fields)
            except ValueError:                 # log closed by crash() between the check and the write
                if not self._crashed:
                    raise

    def _check_finished(self):
        if not self.pending and not self.assigned:
            if self.finished_at is None:
                self.finished_at = time.monotonic()
            self.finished.set()

    @property
    def wall_time_s(self):
        """Seconds from the first job handed out to the last result stored (None until both happen)."""
        if self.first_assign_at is None or self.finished_at is None:
            return None
        return self.finished_at - self.first_assign_at

    # Leases
    def check_leases(self, now=None):
        """Requeue or give up on every job whose lease has expired. Returns the
        list of (job_id, action) taken; called by the monitor thread."""
        now = time.monotonic() if now is None else now
        actions = []
        with self.lock:
            expired = [j for j, lease in self.assigned.items() if now - lease["last"] > self.lease_s]
            for job_id in expired:
                worker = self.assigned.pop(job_id)["worker"]
                if self.attempts.get(job_id, 0) >= self.max_attempts:
                    self._wal(W.FAIL, job_id=job_id, worker=worker)
                    self.failed.add(job_id)
                    self.failed_dir.mkdir(exist_ok=True)
                    record = {"job_id": job_id, "attempts": self.attempts[job_id],
                              "last_worker": worker, "reason": "lease expired on every attempt"}
                    (self.failed_dir / f"{job_id}.json").write_text(json.dumps(record, indent=1))
                    actions.append((job_id, "failed"))
                else:
                    self._wal(W.REQUEUE, job_id=job_id, worker=worker)
                    self.pending.appendleft(job_id)
                    self.requeues += 1
                    actions.append((job_id, "requeued"))
            self._check_finished()
        for job_id, action in actions:
            self.log(f"[coordinator] {job_id} {action} (lease expired after {self.lease_s:.1f}s)")
        return actions

    def _monitor(self):
        period = min(1.0, self.heartbeat_s / 2)
        while not self._stopping.wait(period):
            self.check_leases()

    # Lifecycle
    def start(self):
        self._started = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        threading.Thread(target=self._monitor, daemon=True).start()
        return self

    def wait(self, timeout=None):
        ok = self.finished.wait(timeout)
        time.sleep(0.2)          # let workers receive DONE before the server closes
        return ok

    def stop(self):
        self._stopping.set()
        if getattr(self, "_started", False):
            self.server.shutdown()        # blocks forever if serve_forever never ran
        self.server.server_close()
        if self.wal is not None:
            self.wal.close()

    def crash(self):
        """Stop abruptly, as if the process died: close the socket and drop all
        in-memory state without logging anything. Used by the recovery tests.

        A real crash stops every thread at once. Here the connection threads keep
        running for a moment, so the flag is set under the lock: a result being
        stored right now finishes completely (file and log record), and every
        later one is dropped, as it would be by a dead process."""
        with self.lock:
            self._crashed = True
        self._stopping.set()
        if getattr(self, "_started", False):
            self.server.shutdown()        # blocks forever if serve_forever never ran
        self.server.server_close()
        for conn in list(self._connections):
            try:
                conn.shutdown(socket.SHUT_RDWR)
                conn.close()
            except OSError:
                pass
        if self.wal is not None:
            self.wal.close()

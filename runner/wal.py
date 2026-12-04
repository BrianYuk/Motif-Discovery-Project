"""Write-ahead log for the coordinator.

The coordinator appends one JSON line per state change and flushes it to disk
before it acts on the change (before it sends an ASSIGN, before it requeues or
gives up on a job). After a crash, a new coordinator replays the log to rebuild
how many times each job was tried, which jobs failed, and which jobs were
running when it stopped.

Result files stay the authority on which jobs are done: a result is written
atomically, so a job with a result file is done whatever the log says.
"""
import json
import os
from pathlib import Path

ASSIGN, REQUEUE, FAIL, DONE, START = "assign", "requeue", "fail", "done", "start"


class WriteAheadLog:
    def __init__(self, path, fsync=True):
        self.path = Path(path)
        self.fsync = fsync
        self._f = open(self.path, "a", encoding="utf-8")

    def append(self, kind, **fields):
        self._f.write(json.dumps({"t": kind, **fields}, separators=(",", ":")) + "\n")
        self._f.flush()
        if self.fsync:
            os.fsync(self._f.fileno())

    def close(self):
        self._f.close()


def replay(path):
    """Rebuild coordinator state from a log. Returns a dict with
    attempts {job_id: n}, failed {job_id}, in_flight {job_id: worker},
    done {job_id}, starts (number of coordinator starts logged) and
    records (number of lines read). A torn last line (crash mid-write) is ignored."""
    state = {"attempts": {}, "failed": set(), "in_flight": {}, "done": set(),
             "starts": 0, "records": 0}
    path = Path(path)
    if not path.exists():
        return state
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                break                       # torn write at the end of the file
            state["records"] += 1
            kind, job_id = rec.get("t"), rec.get("job_id")
            if kind == START:
                state["starts"] += 1
            elif kind == ASSIGN:
                state["attempts"][job_id] = rec.get("attempt", state["attempts"].get(job_id, 0) + 1)
                state["in_flight"][job_id] = rec.get("worker")
            elif kind == REQUEUE:
                state["in_flight"].pop(job_id, None)
            elif kind == FAIL:
                state["in_flight"].pop(job_id, None)
                state["failed"].add(job_id)
            elif kind == DONE:
                state["in_flight"].pop(job_id, None)
                state["failed"].discard(job_id)
                state["done"].add(job_id)
    return state

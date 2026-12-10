import os

# One thread per job, set before NumPy loads, so floating-point results do not
# depend on how many cores the machine has.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import socket  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

from . import protocol as P  # noqa: E402
from .tasks import run_job  # noqa: E402


class _Heartbeat:
    def __init__(self, send, worker, job_id, interval):
        self._send, self._msg, self._interval = send, {"type": P.HEARTBEAT, "worker": worker, "job_id": job_id}, interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.wait(self._interval):
            try:
                self._send(self._msg)
            except OSError:
                return                      # connection gone; the main thread will notice

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def _connect(host, port, timeout):
    deadline = time.time() + timeout
    while True:
        try:
            return socket.create_connection((host, port))
        except OSError:
            if time.time() > deadline:
                raise
            time.sleep(0.2)


def run_worker(host: str, port: int, name: str = None, log=print, connect_timeout=30.0,
               heartbeats: bool = True, reconnect_s: float = 0.0):
    """Run jobs until the coordinator says DONE.

    With reconnect_s > 0 the worker survives a coordinator crash: when the
    connection drops it keeps trying to reconnect for up to reconnect_s seconds,
    first re-sends any result it could not deliver, then asks for more work.
    With reconnect_s == 0 a closed connection ends the worker (the old behaviour).
    """
    name = name or f"{socket.gethostname()}-{os.getpid()}"
    n_jobs = 0
    undelivered = None            # a finished result the coordinator has not acknowledged
    timeout = connect_timeout
    while True:
        try:
            sock = _connect(host, port, timeout)
        except OSError:
            if undelivered is not None:
                log(f"[{name}] gave up delivering {undelivered['job_id']}: coordinator unreachable")
            if timeout is connect_timeout:
                raise
            return n_jobs
        stream = sock.makefile("rwb")
        write_lock = threading.Lock()

        def send(msg):
            with write_lock:
                P.send(stream, msg)

        finished = False
        try:
            if undelivered is not None:
                send(undelivered)
                P.recv(stream)  # ACK (stored or a duplicate)
                log(f"[{name}] re-delivered {undelivered['job_id']} after reconnecting")
                undelivered = None
            while True:
                send({"type": P.REQUEST, "worker": name})
                msg = P.recv(stream)
                if msg is None:
                    break                       # connection closed without DONE
                if msg["type"] == P.DONE:
                    finished = True
                    break
                if msg["type"] == P.WAIT:
                    time.sleep(msg.get("seconds", 0.5))
                    continue
                job = msg["job"]
                try:
                    if heartbeats:
                        with _Heartbeat(send, name, job["job_id"], msg.get("heartbeat_s", 2.0)):
                            result = run_job(job)
                    else:
                        result = run_job(job)
                except Exception as err:
                    # An error inside a job is not a lost connection: stop this worker
                    # loudly (the coordinator retries the job elsewhere and gives up
                    # after max_attempts), instead of exiting as if the grid were done.
                    raise JobError(f"[{name}] job {job['job_id']} failed: {type(err).__name__}: {err}") from err
                result["worker"] = name
                undelivered = {"type": P.RESULT, "worker": name, "job_id": job["job_id"], "result": result}
                send(undelivered)
                if P.recv(stream) is None:
                    break                       # no ACK: keep the result and resend it
                undelivered = None
                n_jobs += 1
                log(f"[{name}] finished {job['job_id']} in {result['runtime_s']:.2f}s")
        except (OSError, ValueError):
            pass                                # connection lost mid-message
        finally:
            try:
                stream.close()
                sock.close()
            except OSError:
                pass
        if finished or reconnect_s <= 0:
            return n_jobs
        log(f"[{name}] lost the coordinator; reconnecting for up to {reconnect_s:.0f}s")
        timeout = reconnect_s


class JobError(RuntimeError):
    """A job raised an exception (as opposed to the connection failing)."""


def worker_process(host: str, port: int, name: str, reconnect_s: float = 0.0):
    run_worker(host, port, name=name, reconnect_s=reconnect_s)

"""Command line for the job runner.

  python -m runner coordinator --grid full --results results/full --port 5555 --schedule lpt
  (restart the same command after a crash: it replays results/full/coordinator.wal)
  python -m runner worker --host 192.168.1.10 --port 5555
  python -m runner local --grid tiny --workers 2 --results results/b
  python -m runner compare results/a results/b
"""
import argparse
import os
import json
import sys

from .grid import ALL_PRESETS, preset_jobs


def _lease_args(parser):
    from .coordinator import DEFAULT_HEARTBEAT_S, DEFAULT_MAX_ATTEMPTS, DEFAULT_MISSED_LIMIT
    parser.add_argument("--heartbeat", type=float, default=DEFAULT_HEARTBEAT_S,
                        help="seconds between worker heartbeats (default %(default)s)")
    parser.add_argument("--missed", type=int, default=DEFAULT_MISSED_LIMIT,
                        help="missed heartbeats before a job is requeued (default %(default)s)")
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS,
                        help="assignments before a job is recorded as failed (default %(default)s)")
    parser.add_argument("--schedule", choices=("fifo", "lpt"), default="fifo",
                        help="dispatch order: grid order (fifo) or longest expected job first (lpt)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("coordinator", help="hand out a grid of jobs and collect results")
    c.add_argument("--grid", choices=ALL_PRESETS, default="tiny")
    c.add_argument("--results", required=True)
    c.add_argument("--host", default="0.0.0.0")
    c.add_argument("--port", type=int, default=5555)
    _lease_args(c)

    w = sub.add_parser("worker", help="run jobs for a coordinator")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=5555)
    w.add_argument("--name")
    w.add_argument("--reconnect", type=float, default=60.0,
                   help="seconds to keep retrying if the coordinator goes away (0 = exit; default %(default)s)")

    ws = sub.add_parser("workers", help="start N worker processes for a coordinator (one per core)")
    ws.add_argument("-n", type=int, default=os.cpu_count(), help="number of workers (default: cores)")
    ws.add_argument("--host", default="127.0.0.1")
    ws.add_argument("--port", type=int, default=5555)
    ws.add_argument("--reconnect", type=float, default=60.0)

    l = sub.add_parser("local", help="coordinator plus N worker processes on this machine")
    l.add_argument("--grid", choices=ALL_PRESETS, default="tiny")
    l.add_argument("--results", required=True)
    l.add_argument("--workers", type=int, default=2)
    _lease_args(l)

    k = sub.add_parser("compare", help="check two result folders are identical")
    k.add_argument("dir_a")
    k.add_argument("dir_b")

    args = ap.parse_args(argv)

    if args.cmd == "coordinator":
        from .coordinator import Coordinator
        coord = Coordinator(preset_jobs(args.grid), args.results, args.host, args.port,
                            heartbeat_s=args.heartbeat, missed_limit=args.missed,
                            max_attempts=args.max_attempts, schedule=args.schedule).start()
        rec = coord.recovered
        if rec["log_records"]:
            print(f"recovered from write-ahead log: {rec['done']} done, {rec['failed']} failed, "
                  f"{rec['in_flight']} were running and go first")
        print(f"coordinator listening on {coord.address[0]}:{coord.address[1]}, "
              f"{len(coord.pending)} jobs to run, {args.schedule.upper()} order")
        coord.wait()
        coord.stop()
        print(f"all {len(coord.done)} jobs done; requeued: {coord.requeues}; "
              f"failed: {len(coord.failed)}; duplicates discarded: {coord.duplicates}")
        if coord.wall_time_s is not None:
            hosts = sorted({w.rsplit("-w", 1)[0] for w in coord.workers_seen})
            print(f"wall time {coord.wall_time_s:.1f} s from the first job handed out to the last "
                  f"result stored; {len(coord.workers_seen)} workers on {len(hosts)} machine(s): "
                  f"{', '.join(hosts)}")
    elif args.cmd == "worker":
        from .worker import run_worker
        n = run_worker(args.host, args.port, name=args.name, reconnect_s=args.reconnect)
        print(f"worker finished {n} jobs")
    elif args.cmd == "workers":
        import socket
        from .local import start_workers
        procs = start_workers(args.host, args.port, args.n, prefix=f"{socket.gethostname()}-w",
                              reconnect_s=args.reconnect)
        print(f"started {len(procs)} workers for {args.host}:{args.port}")
        for p in procs.values():
            p.join()
    elif args.cmd == "local":
        from .local import run_local
        run_local(args.grid, args.results, args.workers, heartbeat_s=args.heartbeat,
                  missed_limit=args.missed, max_attempts=args.max_attempts, schedule=args.schedule)
    elif args.cmd == "compare":
        from .compare import compare
        report = compare(args.dir_a, args.dir_b)
        print(json.dumps(report, indent=1))
        return 0 if report["identical"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Run the benchmark matrix of SETUP_CARD.md: a queue of run.py jobs with a fixed number of workers.

    python examples/methods_at_scale/matrix.py --structures truss beam ribbon --workers 2     # CPU (JAX_PLATFORMS=cpu)
    python examples/methods_at_scale/matrix.py --structures cylinder --workers 1             # the GPU
    python examples/methods_at_scale/matrix.py --list --structures beam                      # print the jobs

Jobs are ordered by start (0 / +soft first, then 1 / -soft, then 2 / rand1), then structure, method and setting;
a job whose result file exists is skipped.
"""
from __future__ import annotations

import argparse
import os
import queue as _queue_stdlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable

MATRIX = [  # (method, settings, starts by rank)
    ("bitss", ("0.5", "0.2"), ("0", "1", "2")),
    ("neb", ("13", "7"), ("0", "1", "2")),
    ("string", ("13", "7"), ("0", "1", "2")),
    ("euler", ("13",), ("0", "1", "2")),
    ("climb", ("0.01", "0.001"), ("+soft", "-soft", "rand1")),
    ("climbx", ("0.01",), ("+soft", "-soft", "rand1")),
    ("gad", ("0.1", "0.3"), ("+soft", "-soft", "rand1")),
]


def jobs(structures):
    out = []
    for rank in range(3):
        for s in structures:
            for m, settings, starts in MATRIX:
                for setting in settings:
                    out.append((s, m, setting, starts[rank]))
    return out


CORES = None


def run(job, log):
    s, m, setting, start = job
    tag = f"{s}__{m}__{setting}__{start}"
    if (HERE / "results" / "runs" / f"{tag}.json").exists():
        return
    lock = HERE / "results" / "runs" / f"{tag}.lock"
    try:                                        # one queue per job, also with two queues on one list
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        return
    core = CORES.get() if CORES is not None else None
    cmd = [PY, str(HERE / "run.py"), s, m, setting, "--", start]     # "--": a start such as -soft is not an option
    if core is not None:
        cmd = ["taskset", "-c", str(core)] + cmd      # one core per job (XLA's CPU thread pool ignores the
                                                      # BLAS/OpenMP thread variables)
    t = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True)
    finally:
        if core is not None:
            CORES.put(core)
    lines = [ln for ln in (p.stdout + p.stderr).splitlines() if tag in ln or "Traceback" in ln or "Error" in ln]
    with open(log, "a") as f:
        f.write(f"{time.strftime('%H:%M:%S', time.gmtime())} UTC  {tag}  ({time.time() - t:.0f} s, exit {p.returncode})"
                f"  {' | '.join(lines)[-600:]}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--log", default=None)
    ap.add_argument("--reverse", action="store_true", help="run the list from its end (a second queue on the same list)")
    ap.add_argument("--cores", nargs="*", type=int, default=None, help="pin each job to one of these cores (one worker each)")
    a = ap.parse_args()
    js = jobs(a.structures)
    if a.reverse:
        js = js[::-1]
    if a.list:
        for j in js:
            print(*j)
        print(len(js), "jobs")
        return
    global CORES
    if a.cores:
        CORES = _queue_stdlib.Queue()
        for c in a.cores:
            CORES.put(c)
        a.workers = len(a.cores)
    log = a.log or str(HERE / "runs" / f"matrix_{'_'.join(a.structures)}.log")
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda j: run(j, log), js))


if __name__ == "__main__":
    main()

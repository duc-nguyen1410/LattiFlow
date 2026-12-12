"""Shared helpers of the docs/gpu checks (docs/gpu-guide.md).

Timings are repeated (default 3 times) and reported as median, min and max.
The machine the numbers in the guide come from is shared with other jobs, so
every timing is indicative only. When run through the shared lock
runs/tools/heavy.sh (4 slots of 2 cores, OMP_NUM_THREADS=2), every CSV row
records the OpenMP thread count, our slot, and the most other slots that were
busy during the script (other jobs that may share the GPU or memory bus).
"""
import csv
import fcntl
import os
import statistics
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

# Bytes moved per cell update by the fused stream-collide kernel on the plain
# path (periodic, no force): Q populations read + Q written (docs/gpu-guide.md §3.1).
Q = {"D2Q9": 9, "D3Q19": 19, "D3Q27": 27}
REAL = {"double": 8, "single": 4}


# CPU threads: the slot's OMP_NUM_THREADS (2 under heavy.sh), else 4.
THREADS = int(os.environ.get("OMP_NUM_THREADS") or 4)
SLOT = os.environ.get("LATTIFLOW_HEAVY_SLOT", "")
_others = [0]


def other_jobs():
    """Number of other heavy.sh slots that are taken right now."""
    n = 0
    for k in range(4):
        if str(k) == SLOT or not os.path.exists(f"/tmp/lattiflow_heavy.slot{k}"):
            continue
        with open(f"/tmp/lattiflow_heavy.slot{k}", "a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(f, fcntl.LOCK_UN)
            except OSError:
                n += 1
    _others[0] = max(_others[0], n)
    return n


def bytes_per_cell(lattice, precision):
    return 2 * Q[lattice] * REAL[precision]


def repeat(fn, n=3):
    """Run fn() n times; return (median, min, max) of the values it returns."""
    v = []
    for _ in range(n):
        other_jobs()
        v.append(fn())
    other_jobs()
    return statistics.median(v), min(v), max(v)


def run_time(sim, steps):
    """Seconds of sim.run(steps) by Python's monotonic clock. run() fences
    before and after, so this is the step time plus one call's overhead. We do
    not use sim.run_seconds: Kokkos::Timer reads std::chrono::high_resolution_clock,
    which is the wall clock in libstdc++ and went backwards under WSL here
    (docs/gpu-guide.md section 12)."""
    t0 = time.perf_counter()
    sim.run(steps)
    return time.perf_counter() - t0


def timed(fn, sync=None, n=5):
    """Wall time of fn() in seconds, (median, min, max) over n calls.
    sync(): called after fn() inside the timing (e.g. a GPU stream sync)."""
    def once():
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        return time.perf_counter() - t0
    fn()  # warm-up (allocations, first launch)
    if sync:
        sync()
    return repeat(once, n)


def write_csv(name, rows):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    rows = [dict(r, threads=THREADS, slot=SLOT, other_jobs=_others[0]) for r in rows]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {os.path.relpath(path)} ({THREADS} CPU threads, slot {SLOT or '-'}, "
          f"up to {_others[0]} other heavy jobs running)")


def read_csv(name):
    with open(os.path.join(RESULTS, name)) as f:
        return list(csv.DictReader(f))

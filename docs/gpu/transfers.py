"""Check (c): the cost of getting results out, and of many small run() calls
(docs/gpu-guide.md §4, §5 and §7.3).

    python docs/gpu/transfers.py --device gpu    # about 1 min -> results/transfers_gpu.csv, loop_gpu.csv
    python docs/gpu/transfers.py --device cpu    # OMP_NUM_THREADS (or 4) OpenMP threads -> results/transfers_cpu.csv, loop_cpu.csv

1. On D2Q9 2048^2 and D3Q19 128^3 (single precision, periodic): the time of
   one step, against the time of each way to read the state: velocity(),
   density(), populations() (host copies), device_array("velocity") and
   device_array("populations") (no copy; with CuPy on a GPU), a
   CuPy .get() of the device velocity, probe() of one cell, and
   write_vtk() of density + velocity. Each: median, min, max of 5 calls.
2. run(1) called n times against one run(n), n = 1000 (small grids) or 200,
   on grids from 64^2 to 2048^2 (D2Q9, single): time per step of each, so the
   cost of a call (launch, two fences, Python) shows on small grids.
"""
import argparse
import os
import tempfile
import time

import numpy as np

import lattiflow

from common import THREADS, timed, repeat, run_time, write_csv

p = argparse.ArgumentParser()
p.add_argument("--device", default="gpu", choices=("gpu", "cpu"))
args = p.parse_args()
lattiflow.initialize(num_threads=THREADS)
gpu = args.device == "gpu"
if gpu:
    import cupy as cp
    sync = cp.cuda.runtime.deviceSynchronize
    xp = cp
else:
    sync = None
    xp = np

rows = []
for lattice, shape in (("D2Q9", (2048, 2048)), ("D3Q19", (128, 128, 128))):
    sim = lattiflow.Solver(shape, lattice=lattice, device=args.device, precision="single")
    sim.set_uniform(1.0, u=(0.05, 0.02, 0.01)[: len(shape)])
    sim.run(20)
    steps = 200 if gpu else 20

    def step():
        return run_time(sim, steps) / steps
    t_step = repeat(step)
    out = tempfile.mkdtemp()
    ops = {
        "one step (from run(n))": None,
        "velocity()": lambda: sim.velocity(),
        "density()": lambda: sim.density(),
        "populations()": lambda: sim.populations(),
        "probe(1 cell)": lambda: sim.probe([(1,) * len(shape)]),
        "device_array('velocity')": lambda: xp.from_dlpack(sim.device_array("velocity")),
        "device_array('populations')": lambda: xp.from_dlpack(sim.device_array("populations")),
        "write_vtk(density, velocity)": lambda: sim.write_vtk(os.path.join(out, "f.vti"), fields=("density", "velocity")),
    }
    if gpu:
        ops["device_array('velocity') + .get()"] = lambda: cp.from_dlpack(sim.device_array("velocity")).get()
    for name, fn in ops.items():
        med, lo, hi = t_step if fn is None else timed(fn, sync)
        row = dict(device=args.device, lattice=lattice, shape="x".join(map(str, shape)), op=name,
                   ms=f"{1e3 * med:.3f}", ms_min=f"{1e3 * lo:.3f}", ms_max=f"{1e3 * hi:.3f}",
                   steps_equiv=f"{med / t_step[0]:.2f}")
        rows.append(row)
        print(f"{lattice:6s} {name:36s} {1e3 * med:9.3f} ms ({1e3 * lo:.3f}-{1e3 * hi:.3f})"
              f"  = {med / t_step[0]:7.2f} steps", flush=True)
    del sim
write_csv(f"transfers_{args.device}.csv", rows)

# run(1) x n against run(n)
loop = []
for n_side in (64, 256, 1024, 2048):
    sim = lattiflow.Solver((n_side, n_side), device=args.device, precision="single")
    sim.set_uniform(1.0, u=(0.05, 0.02))
    n = 1000 if n_side <= 256 else (200 if gpu else 20)
    sim.run(n)  # warm-up

    def one_call():
        t0 = time.perf_counter()
        sim.run(n)
        return (time.perf_counter() - t0) / n

    def many_calls():
        t0 = time.perf_counter()
        for _ in range(n):
            sim.run(1)
        return (time.perf_counter() - t0) / n
    a, b = repeat(one_call), repeat(many_calls)
    loop.append(dict(device=args.device, shape=f"{n_side}x{n_side}", n=n,
                     us_per_step_run_n=f"{1e6 * a[0]:.2f}", us_run_n_min=f"{1e6 * a[1]:.2f}",
                     us_run_n_max=f"{1e6 * a[2]:.2f}",
                     us_per_step_run_1=f"{1e6 * b[0]:.2f}", us_run_1_min=f"{1e6 * b[1]:.2f}",
                     us_run_1_max=f"{1e6 * b[2]:.2f}", ratio=f"{b[0] / a[0]:.2f}"))
    print(loop[-1], flush=True)
    del sim
write_csv(f"loop_{args.device}.csv", loop)

"""Check (b): the CPU and the GPU give the same flow, to round-off
(docs/gpu-guide.md §7.2).

    python docs/gpu/agreement.py        # about 1 min -> results/agreement.csv, agreement_growth.csv

Case: 2D channel, D2Q9, 256 x 96, no-slip walls at y = 0 and 95, a body
force along x, a cylinder of radius 10 (interpolated bounce-back) and a
small perturbation, so the wake is unsteady; tau = 0.56. The same case runs
on the CPU (OMP_NUM_THREADS, default 4, OpenMP threads) and on the GPU in one
process.

1. Double precision, after N = 100, 1000, 10000 steps: the largest
   difference of the velocity and of the populations between CPU and GPU,
   and whether they are bit-identical (they need not be: a compiler may fuse
   a*b + c into one FMA on one device and not the other; with this build
   they were identical, docs/gpu-guide.md section 7.2).
2. Single precision: the CPU-GPU difference, and the error of each against
   the double-precision GPU run, after the same N.
"""
import numpy as np

import lattiflow

from common import THREADS, write_csv

lattiflow.initialize(num_threads=THREADS)
NX, NY = 256, 96


def make(device, precision):
    s = lattiflow.Solver((NX, NY), lattice="D2Q9", tau=0.56, device=device, precision=precision)
    wall = s.add_boundary("wall")
    ids = np.zeros((NX, NY), dtype=np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    s.geometry = ids
    s.add_geometry(lattiflow.circle((60.0, 50.0), 10.0))  # off-centre: the wake starts at once
    s.body_force = (2e-6, 0.0)
    x, y = np.indices((NX, NY)) + 0.5
    u = np.zeros((2, NX, NY))
    u[0] = 0.04 * 4 * y / NY * (1 - y / NY)
    u[1] = 1e-3 * np.sin(2 * np.pi * x / NX)
    s.set_fields(np.ones((NX, NY)), u)
    return s


sims = {(d, p): make(d, p) for d in ("cpu", "gpu") for p in ("double", "single")}
print("backends:", {k: s.backend for k, s in sims.items()}, flush=True)
rows, done = [], 0
for n in (100, 1000, 10000):
    for s in sims.values():
        s.run(n - done)
    done = n
    u = {k: s.velocity() for k, s in sims.items()}
    f = {k: s.populations() for k, s in sims.items()}
    umax = np.abs(u["gpu", "double"]).max()
    for p in ("double", "single"):
        du = np.abs(u["cpu", p] - u["gpu", p]).max()
        df = np.abs(f["cpu", p] - f["gpu", p]).max()
        same = bool(np.array_equal(f["cpu", p], f["gpu", p]))
        row = dict(steps=n, precision=p, cpu=sims["cpu", p].backend, gpu=sims["gpu", p].backend,
                   max_u=f"{umax:.4e}", cpu_gpu_du=f"{du:.3e}",
                   cpu_gpu_df=f"{df:.3e}", bit_identical=same,
                   cells_differing=int(np.count_nonzero(f["cpu", p] != f["gpu", p])),
                   err_vs_gpu_double_cpu=f"{np.abs(u['cpu', p] - u['gpu', 'double']).max():.3e}",
                   err_vs_gpu_double_gpu=f"{np.abs(u['gpu', p] - u['gpu', 'double']).max():.3e}")
        rows.append(row)
        print(row, flush=True)
write_csv("agreement.csv", rows)

# Growth of the single-precision error with time (GPU, against GPU double).
g = {p: make("gpu", p) for p in ("double", "single")}
growth, done = [], 0
for n in (10, 30, 100, 300, 1000, 3000, 10000, 30000):
    for s in g.values():
        s.run(n - done)
    done = n
    ud, us = g["double"].velocity(), g["single"].velocity()
    e = np.abs(us - ud).max()
    growth.append(dict(steps=n, max_abs_du=f"{e:.3e}", rel=f"{e / np.abs(ud).max():.3e}"))
    print(growth[-1], flush=True)
write_csv("agreement_growth.csv", growth)

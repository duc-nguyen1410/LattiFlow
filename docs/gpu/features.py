"""Check (d): what each feature costs, as a multiple of the plain step
(docs/gpu-guide.md §5.3 and §7.4).

    python docs/gpu/features.py --device gpu            # about 3 min -> results/features_gpu.csv
    python docs/gpu/features.py --device cpu            # OMP_NUM_THREADS (or 4) OpenMP threads -> results/features_cpu.csv
    python docs/gpu/features.py --case ibm_moving --count 10   # build one case, run 10 steps, exit
                                                               # (used by run_checks.sh with kp_count)

Grids: D2Q9 1024^2 and D3Q19 128^3 (GPU; the CPU uses 512^2 and 64^3),
single precision, tau = 0.6, uniform flow. Each case adds one feature to the
plain periodic box; the time per (level-0) step is the median of 3 run(n)
calls of about 1 s (GPU) or 0.5 s (CPU), divided by that of "plain".
"""
import argparse

import numpy as np

import lattiflow

from common import THREADS, repeat, run_time, write_csv

p = argparse.ArgumentParser()
p.add_argument("--device", default="gpu", choices=("gpu", "cpu"))
p.add_argument("--dim", type=int, default=0, help="2 or 3 (default both)")
p.add_argument("--case", default=None)
p.add_argument("--count", type=int, default=0, help="only run this many steps (kernel counting)")
args = p.parse_args()
lattiflow.initialize(num_threads=THREADS)
gpu = args.device == "gpu"


def plain(shape, **kw):
    s = lattiflow.Solver(shape, device=args.device, precision="single", tau=0.6, **kw)
    s.set_uniform(1.0, u=(0.02, 0.0, 0.0)[: len(shape)])
    return s


def body(shape):
    c = [n / 2 for n in shape]
    r = shape[1] / 16
    return lattiflow.circle(c, r) if len(shape) == 2 else lattiflow.sphere(c, r)


def force(shape):
    s = plain(shape)
    s.body_force = (1e-7,) + (0.0,) * (len(shape) - 1)
    return s


def walls(shape):
    s = plain(shape)
    w = s.add_boundary("wall")
    ids = np.zeros(shape, dtype=np.uint8)
    ids[:, 0] = ids[:, -1] = w
    s.geometry = ids
    s.body_force = (1e-7,) + (0.0,) * (len(shape) - 1)
    return s


def scalars(shape, n, buoyant=False):
    s = plain(shape)
    for _ in range(n):
        s.add_scalar(0.01, expansion=1e-3 if buoyant else 0.0)
    if buoyant:
        s.gravity = (0.0, -1e-3) + (0.0,) * (len(shape) - 2)
    return s


def with_body(shape, **kw):
    s = plain(shape)
    s.add_geometry(body(shape), **kw)
    return s


def refined(shape, box):
    s = lattiflow.RefinedSolver(shape, device=args.device, precision="single", tau=0.6)
    lo = [n * 3 // 8 for n in shape]
    hi = [n * 5 // 8 for n in shape]
    s.build(refine=[(lo, hi, 1)] if box else [])
    s.set_uniform(1.0, u=(0.02, 0.0, 0.0)[: len(shape)])
    return s


def phase(shape):
    s = lattiflow.Solver(shape, device=args.device, precision="single", tau=0.6)
    s.add_phase_field(1.0, 10.0, 0.1, 0.1, sigma=1e-3)
    g = np.indices(shape) + 0.5
    r = np.sqrt(sum((g[k] - shape[k] / 2) ** 2 for k in range(len(shape))))
    s.set_phase(0.5 - 0.5 * np.tanh(2 * (r - shape[1] / 4) / 4))
    return s


CASES = {
    "plain": plain,
    "body force": force,
    "walls+force": walls,
    "1 scalar": lambda sh: scalars(sh, 1),
    "2 scalars": lambda sh: scalars(sh, 2),
    "1 buoyant scalar": lambda sh: scalars(sh, 1, True),
    "LES (BGK)": lambda sh: plain(sh, smagorinsky=0.15),
    "TRT": lambda sh: plain(sh, collision="trt"),
    "MRT": lambda sh: plain(sh, collision="mrt"),
    "body, interpolated": lambda sh: with_body(sh, method="interpolated"),
    "body, IBM static": lambda sh: with_body(sh, method="ibm"),
    "body, IBM moving": lambda sh: with_body(sh, method="ibm", velocity=(0.01,) + (0.0,) * (len(sh) - 1)),
    "refined, 1 level": lambda sh: refined(sh, False),
    "refined, +level-1 box": lambda sh: refined(sh, True),
    "phase field": phase,
}
KEYS = {k.replace(" ", "_").replace(",", "").replace("(", "").replace(")", "").replace("+", "_").lower(): k
        for k in CASES}

if args.count:
    shape = (1024, 1024) if args.dim != 3 else (128, 128, 128)
    s = CASES[KEYS.get(args.case, args.case)](shape)
    s.run(args.count)
    raise SystemExit(0)

target = 1.0 if gpu else 0.5
rows = []
for dim in ((2, 3) if args.dim == 0 else (args.dim,)):
    shape = ((1024, 1024) if gpu else (512, 512)) if dim == 2 else ((128,) * 3 if gpu else (64,) * 3)
    base = None
    for name, make in CASES.items():
        s = make(shape)
        steps = max(5, int(target / (run_time(s, 3) / 3)))

        def once():
            return run_time(s, steps) / steps
        med, lo, hi = repeat(once)
        base = base or med
        rows.append(dict(device=args.device, lattice=s.lattice, shape="x".join(map(str, shape)),
                         case=name, key=[k for k, v in KEYS.items() if v == name][0],
                         ms_per_step=f"{1e3 * med:.4f}", ms_min=f"{1e3 * lo:.4f}",
                         ms_max=f"{1e3 * hi:.4f}", relative=f"{med / base:.2f}",
                         mlups=f"{s.num_cells / med / 1e6:.0f}", cells=s.num_cells))
        print(f"{s.lattice:6s} {name:24s} {1e3 * med:9.4f} ms/step ({1e3 * lo:.4f}-{1e3 * hi:.4f})"
              f"  x{med / base:5.2f}  {s.num_cells / med / 1e6:7.0f} MLUPS", flush=True)
        del s
write_csv(f"features_{args.device}.csv", rows)

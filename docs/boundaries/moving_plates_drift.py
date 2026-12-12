"""Travelling convection rolls between moving plates: drift speed vs plate speed.

    python docs/boundaries/moving_plates_drift.py [--device gpu|cpu]

The set-up of python/tests/test_ecs.py::test_newton_finds_travelling_wave: a
2D convection box (Ra 3000, Pr 1, height 16) whose plates and fluid move at
U = 0.01 along x. In the plates' frame the rolls are steady, so they must
drift at exactly U. Newton finds the travelling wave (period T = 101 steps,
shift s); the excess drift is s / (U T) - 1. Gravity makes the density next to
the plates differ from 1 (about 0.985 at both plates), so a moving-wall term with a
fixed plate density 1 pushes the fluid too hard; with the local density it
does not. --old reproduces the old term (plates as velocity boundaries, which
keep the fixed density). Prints the excess and appends it to
moving_plates_drift.csv.
"""
import argparse
import csv
import pathlib

import numpy as np

import lattiflow
from lattiflow import ecs

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--old", action="store_true",
               help="plates as 'velocity' boundaries: the old moving-wall term, density fixed at 1")
args = p.parse_args()
kind = "velocity" if args.old else "wall"

U, T, H = 0.01, 101, 16
s = lattiflow.Solver((2 * H, H + 2), tau=0.8, device=args.device, precision="double")
hot = s.add_boundary(kind, velocity=(U, 0.0), scalar=1.0)
cold = s.add_boundary(kind, velocity=(U, 0.0), scalar=0.0)
ids = np.zeros((2 * H, H + 2), np.uint8)
ids[:, 0], ids[:, -1] = hot, cold
s.geometry = ids
s.set_uniform(1.0, (U, 0.0))
s.add_scalar(s.viscosity, expansion=1.0, reference=0.5)
s.gravity = (0.0, -3000 * s.viscosity ** 2 / H ** 3)
x, y = np.meshgrid(np.arange(2 * H), np.arange(H + 2), indexing="ij")
s.set_scalar(1 - y / (H + 1) + 0.1 * np.cos(2 * np.pi * x / (2 * H)) * np.sin(np.pi * y / (H + 1)))
s.run(5000)
fmap = ecs.FlowMap(s)
x0 = fmap.state()
r = ecs.newton(fmap, x0, T, tol=1e-10 * np.linalg.norm(x0), max_iter=10, krylov_dim=40,
               search_shift=0)
rho = s.density()
excess = r.shift / (U * T) - 1
print(f"converged {r.success}; density next to the plates {rho[:, 1].mean():.4f} / "
      f"{rho[:, -2].mean():.4f}; drift / U - 1 = {100 * excess:+.3f} %")
path = pathlib.Path(__file__).with_suffix(".csv")
new = not path.exists()
with open(path, "a", newline="") as fh:
    w = csv.writer(fh)
    if new:
        w.writerow(["moving_wall_term", "converged", "drift_excess_pct"])
    w.writerow(["fixed density 1 (old)" if args.old else "local density (new)", r.success,
                f"{100 * excess:.4f}"])

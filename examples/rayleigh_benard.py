"""Rayleigh-Benard convection: a layer of fluid heated from below.

    python examples/rayleigh_benard.py [--device gpu|cpu] [--precision single|double]

One scalar (temperature) with buoyancy, Ra = 1e5, Pr = 0.71, between a hot bottom wall
and a cold top wall, periodic in x. Prints a progress line with the speed while it runs.

Saves rayleigh_benard.png (temperature).
"""
import argparse
import time

import numpy as np

import lattiflow
from progress import run

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="single")
p.add_argument("--steps", type=int, default=150_000)
p.add_argument("--height", type=int, default=128, help="layer height in cells (width 4x)")
args = p.parse_args()


def layer(H, nu, scalars):
    """Layer between two walls, periodic in x, gravity (0, -1).
    scalars: (diffusivity, expansion, value at the bottom, value at the top)."""
    sim = lattiflow.Solver((4 * H, H + 2), tau=3 * nu + 0.5, device=args.device,
                           precision=args.precision)
    bottom = sim.add_boundary("wall", scalar=[s[2] for s in scalars])
    top = sim.add_boundary("wall", scalar=[s[3] for s in scalars])
    ids = np.zeros(sim.shape, np.uint8)
    ids[:, 0], ids[:, -1] = bottom, top
    sim.geometry = ids
    z = np.clip((np.indices(sim.shape)[1] - 0.5) / H, 0, 1)  # 0 at the bottom wall, 1 at the top
    noise = np.random.default_rng(1).standard_normal(sim.shape) * np.sin(np.pi * z)
    for i, (kappa, beta, cb, ct) in enumerate(scalars):
        sim.add_scalar(kappa, expansion=beta, reference=0.5 * (cb + ct))
        sim.set_scalar(cb + (ct - cb) * z + 1e-3 * noise, i)  # conduction profile + noise
    sim.gravity = (0.0, -1.0)
    t0 = time.time()
    run(sim, args.steps, "  ")
    print(f"  {sim.shape[0]}x{H}: {args.steps} steps in {time.time() - t0:.1f} s "
          f"({sim.mlups:.0f} MLUPS)")
    return sim


H = args.height
# Rayleigh number Ra = g beta dT H^3 / (nu kappa), dT = 1, g = 1.
print("Rayleigh-Benard, Ra = 1e5, Pr = 0.71")
nu, Pr, Ra = 0.02, 0.71, 1e5
kappa = nu / Pr
rb = layer(H, nu, [(kappa, Ra * nu * kappa / H**3, 1.0, 0.0)])

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(figsize=(10, 2.9))
ax.imshow(rb.scalar()[:, 1:-1].T, origin="lower", cmap="RdBu_r", vmin=0, vmax=1)
ax.set_title("Rayleigh-Bénard convection, Ra = 1e5: temperature (heated from below)")
ax.set_xticks([])
ax.set_yticks([])
fig.tight_layout()
fig.savefig("rayleigh_benard.png", dpi=110)
print("saved rayleigh_benard.png")

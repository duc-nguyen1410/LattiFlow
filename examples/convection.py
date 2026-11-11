"""Buoyancy-driven flows: Rayleigh-Benard convection and salt fingers.

    python examples/convection.py [--device gpu|cpu] [--precision single|double]

1. Rayleigh-Benard: a layer heated from below (one scalar, temperature).
2. Salt fingers: warm salty water over cold fresh water (two scalars). The
   layer is stably stratified overall (density ratio 2), yet it convects in
   thin fingers because heat diffuses 4x faster than salt.

Saves convection.png (temperature of 1, salinity of 2).
"""
import argparse
import time

import numpy as np

import lattiflow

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
    sim.run(args.steps)
    print(f"  {sim.shape[0]}x{H}: {args.steps} steps in {time.time() - t0:.1f} s "
          f"({sim.mlups:.0f} MLUPS)")
    return sim


H = args.height
# Rayleigh number Ra = g beta dT H^3 / (nu kappa), dT = 1, g = 1.
print("Rayleigh-Benard, Ra = 1e5, Pr = 0.71")
nu, Pr, Ra = 0.02, 0.71, 1e5
kappa = nu / Pr
rb = layer(H, nu, [(kappa, Ra * nu * kappa / H**3, 1.0, 0.0)])

# Salinity makes water heavier: negative expansion coefficient.
print("Salt fingers, Ra_S = 2e5, Lewis number 4, density ratio 2")
nu, Le, R, RaS = 0.05, 4.0, 2.0, 2e5
kT, kS = nu, nu / Le
gbS = RaS * nu * kS / H**3                     # g beta_S dS
sf = layer(H, nu, [(kT, R * gbS, 0.0, 1.0),    # temperature: warm on top (stable)
                   (kS, -gbS, 0.0, 1.0)])      # salinity: salty on top (unstable)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(2, 1, figsize=(10, 5.4))
ax[0].imshow(rb.scalar()[:, 1:-1].T, origin="lower", cmap="RdBu_r", vmin=0, vmax=1)
ax[0].set_title("Rayleigh-Bénard convection, Ra = 1e5: temperature (heated from below)")
ax[1].imshow(sf.scalar(1)[:, 1:-1].T, origin="lower", cmap="viridis", vmin=0, vmax=1)
ax[1].set_title("Salt fingers: salinity (warm salty water over cold fresh water, "
                "stable density ratio 2)")
for a in ax:
    a.set_xticks([])
    a.set_yticks([])
fig.tight_layout()
fig.savefig("convection.png", dpi=110)
print("saved convection.png")

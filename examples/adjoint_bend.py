"""Adjoint sensitivities and a small topology optimization: a 90-degree bend.

    python examples/adjoint_bend.py [--n 48] [--iterations 80]

1. Sensitivity: in a square box with an inlet on the left wall and an outlet
   on the bottom wall, the gradient dJ/dalpha of the dissipation with respect
   to a Brinkman field, from one steady adjoint solve, checked against a
   finite difference at one cell.
2. Optimization: the fluid layout of fluid fraction 0.25 that minimizes the
   dissipation (the bend of Borrvall & Petersson 2003, here at Re ~ 1), with
   lattiflow.optimize (density filter, Borrvall-Petersson interpolation, MMA).

Saves adjoint_bend.png (gradient field and optimized layout).
"""
import argparse

import numpy as np

import lattiflow
from lattiflow import adjoint as adj
from lattiflow import optimize as opt

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--n", type=int, default=48, help="cells per side")
p.add_argument("--iterations", type=int, default=80)
p.add_argument("--device", default="auto")
args = p.parse_args()

N, U, TAU = args.n, 0.002, 1.0
NU = (TAU - 0.5) / 3


def bend():
    sim = lattiflow.Solver((N + 2, N + 2), tau=TAU, collision="trt", device=args.device)
    wall = sim.add_boundary("wall")
    g = np.zeros(sim.shape, np.uint8)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = wall
    # inlet at y = 0.7..0.9 on the left, outlet at x = 0.7..0.9 at the bottom (the
    # layout of Borrvall & Petersson's bend, from memory); parabolic profiles
    w, o = N // 5, int(round(0.7 * N))
    for k in range(w):
        s = (k + 0.5) / w
        u = U * 4 * s * (1 - s)
        g[0, o + 1 + k] = sim.add_boundary("velocity", velocity=(u, 0))
        g[o + 1 + k, 0] = sim.add_boundary("velocity", velocity=(0, -u))
    sim.geometry = g
    sim.set_uniform(1.0, (0, 0))
    return sim, g == 0


sim, design = bend()
J = adj.dissipation(1.0 / (2 * NU * U * U))  # phi = 1/2 int (2 mu S:S + alpha u^2), BP units
amax = 2.5e4 * NU / N**2                       # alpha_max = 2.5 mu / 0.01^2 (BP)

# ---- 1. sensitivity of the dissipation to a Brinkman field ---------------------
alpha = np.where(design, 0.05 * amax, 0.0)
sim.set_brinkman(alpha)
opt.steady(sim, tol=1e-12)
r = sim.adjoint(J, tolerance=1e-10)
print(f"phi = {r['objective']:.5f}; adjoint converged in {r['steps']} steps "
      f"(mass mode projected: {r['mass_mode']})")
c = (N // 2, N // 2)
h = 1e-6 * amax
vals = []
for sgn in (1, -1):
    a = alpha.copy()
    a[c] += sgn * h
    sim.set_brinkman(a)
    opt.steady(sim, tol=1e-12)
    vals.append(sim.objective(J))
fd = (vals[0] - vals[1]) / (2 * h)
print(f"dphi/dalpha at {c}: adjoint {r['gradient'][c]:.8e}, finite difference {fd:.8e}")
grad = r["gradient"]

# ---- 2. topology optimization -----------------------------------------------------
sim, design = bend()
res = opt.topology_optimize(sim, J, design, 0.25, amax, 2.5e-4 * NU / N**2,
                            q=lambda it: 0.01 if it < 30 else 0.1, filter_radius=1.5,
                            iterations=args.iterations, verbose=False,
                            callback=lambda it, xb, j: print(f"  it {it:3d}  phi {j:.4f}")
                            if it % 10 == 0 else None)
print(f"optimized: phi = {res.objective:.4f}, fluid fraction {res.x_bar[design].mean():.3f}, "
      f"{len(res.history)} iterations")

try:
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit
fig, ax = plt.subplots(1, 2, figsize=(7, 3.3))
m = np.abs(grad[1:-1, 1:-1]).max()
ax[0].imshow(grad[1:-1, 1:-1].T, origin="lower", cmap="RdBu_r", vmin=-m, vmax=m)
ax[0].set_title("dphi/dalpha (uniform alpha)")
ax[1].imshow(res.x_bar[1:-1, 1:-1].T, origin="lower", cmap="gray", vmin=0, vmax=1)
ax[1].set_title(f"optimized layout, phi = {res.objective:.3f}")
for a in ax:
    a.set_xticks([])
    a.set_yticks([])
fig.tight_layout()
fig.savefig("adjoint_bend.png", dpi=120)
print("saved adjoint_bend.png")

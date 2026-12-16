"""Adjoint sensitivities and a small topology optimization: a 90-degree bend.

    python examples/adjoint_bend.py [--device gpu|cpu] [--cells 32] [--iterations 40]
                                   [--gif PATH]

A square box with an inlet on the left wall and an outlet on the bottom wall,
both one fifth of the side wide, with parabolic velocity profiles. Part of
the box may be filled with solid. The solid is described by a field alpha(x)
that brakes the flow (Brinkman term): the steady Navier-Stokes equations get
the force -alpha u, with alpha = 0 in open fluid and alpha large in solid.
The quantity to make small is the dissipated power

    phi = 1/2 integral (2 mu S:S + alpha u.u) dV      (S: the strain rate)

1. Sensitivity. One steady adjoint solve gives d phi / d alpha in every cell
   at once (Solver.adjoint). The script checks one cell against a finite
   difference of two more flow solutions.
2. Optimization. The layout with 25 % fluid that dissipates least, found by
   lattiflow.optimize.topology_optimize (density filter, the interpolation of
   Borrvall & Petersson, method of moving asymptotes). The case is the pipe
   bend of Borrvall & Petersson (2003) at a Reynolds number of about 0.4
   (largest inlet speed, side of the box); the
   result is a pipe that runs almost straight from the inlet to the outlet.
   The parameter q of the interpolation goes from 0.01 to 0.1 at iteration
   30. The same layout is then rated with the new q, so the dissipation
   jumps at that iteration (marked in the animation) and falls again after.

This example uses lattiflow.Solver in lattice units (lengths in cells, times
in steps): the adjoint is not wrapped by lattiflow.Simulation yet. Topology
optimization is an experimental feature (docs/feature-status.md), so the
script prints that notice once.

Prints the adjoint and the finite-difference value of the sensitivity, and
the dissipation and the fluid fraction of the optimized layout. Saves
adjoint_bend.png (sensitivity field and optimized layout); with --gif PATH
also an animation of the optimization: the layout after each iteration next
to the dissipation against the iteration (needs Pillow). The default
(32 x 32 cells, 40 iterations) takes about 20 s on 8 CPU threads. The
finer and longer case is

    python examples/adjoint_bend.py --cells 48 --iterations 80 --device gpu
"""
import argparse

import numpy as np

import lattiflow as lf
from lattiflow import adjoint as adj
from lattiflow import optimize as opt

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", "--n", dest="n", type=int, default=32, help="cells per side")
p.add_argument("--iterations", type=int, default=40, help="steps of the optimization")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the optimization")
args = p.parse_args()

N, U, TAU = args.n, 0.002, 1.0
NU = (TAU - 0.5) / 3


def bend():
    sim = lf.Solver((N + 2, N + 2), tau=TAU, collision="trt", device=args.device)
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
frames = []                                    # (iteration, layout, phi) for --gif


def step(it, layout, phi):
    """Called by the optimizer after every iteration."""
    if it % 10 == 0:
        print(f"  it {it:3d}  phi {phi:.4f}")
    if args.gif and it % max(1, args.iterations // 40) == 0:    # at most about 40 frames
        frames.append((it, layout[1:-1, 1:-1].T.copy(), phi))


res = opt.topology_optimize(sim, J, design, 0.25, amax, 2.5e-4 * NU / N**2,
                            q=lambda it: 0.01 if it < 30 else 0.1, filter_radius=1.5,
                            iterations=args.iterations, verbose=False, callback=step)
print(f"optimized: phi = {res.objective:.4f}, fluid fraction {res.x_bar[design].mean():.3f}, "
      f"{len(res.history)} iterations")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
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

    if args.gif:                                # the same colours and axes in every frame
        from matplotlib import animation
        its, phis = [f[0] for f in frames], [f[2] for f in frames]
        fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 3.0), dpi=100)
        im = a.imshow(frames[0][1], origin="lower", cmap="gray", vmin=0, vmax=1)
        a.set_xticks([]), a.set_yticks([])
        b.semilogy(its, phis, color="0.6")
        dot, = b.semilogy(its[:1], phis[:1], "o", color="C3")
        b.set_xlabel("iteration"), b.set_ylabel("dissipation phi")
        if its[-1] >= 30:                           # the planned change of q (see the top)
            b.axvline(30, color="0.3", lw=0.6)
            b.annotate("q: 0.01 to 0.1", (30, 1), (-3, -4), xycoords=("data", "axes fraction"),
                       textcoords="offset points", rotation=90, ha="right", va="top", fontsize=7)
        # fixed margins, with room above the layout for the title of each frame
        fig.subplots_adjust(left=0.03, right=0.98, bottom=0.17, top=0.88, wspace=0.3)

        def draw(k):
            im.set_data(frames[k][1])
            dot.set_data([its[k]], [phis[k]])
            a.set_title(f"iteration {its[k]}: phi = {phis[k]:.3f}", fontsize=10)

        movie = animation.FuncAnimation(fig, draw, frames=len(frames))
        movie.save(args.gif, writer=animation.PillowWriter(fps=6))
        print(f"saved {args.gif} ({len(frames)} frames)")

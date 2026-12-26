"""Unbounded salt fingers at the diffusivity ratio of heat and salt in water, tau = 0.01.

    python examples/salt_fingers_unbounded.py [--device gpu|cpu] [--cells 128] [--time 0.15]
                                              [--scheme weno5|fv|lattice] [--forcing first_order|guo]
                                              [--start PATH] [--gif PATH]

Temperature and salinity both rise linearly with height, and only the
perturbations T' and S' about these gradients are computed, in a box of
0.8 H x H that is periodic in both directions. The inputs are

    Ra  = g beta_T Gamma_T H^4 / (nu kappa_T) = 1e5     Rayleigh number of the temperature gradient
    Pr  = nu / kappa_T = 7                              Prandtl number
    tau = kappa_S / kappa_T = 0.01                      diffusivity ratio
    R   = beta_T Gamma_T / (beta_S Gamma_S) = 40        density ratio (fingers for 1 < R < 1 / tau)

With lengths in H, velocities in kappa_T / H, times in H^2 / kappa_T, T' in
Gamma_T H and S' in Gamma_S H the equations are

    du/dt + u.grad u = -grad p + Pr lap u + Pr Ra (T' - S' / R) e_y
    dT'/dt + u.grad T' = lap T' - v
    dS'/dt + u.grad S' = tau lap S' - v

The salt diffuses 700 times more slowly than momentum, so it is carried by
the finite-volume scheme weno5. The force term first_order suits a flow that
changes slowly over many large time steps, as here.

The run starts from a solution of DECS (a Newton-Krylov solver on Dedalus,
https://github.com/duc-nguyen1410/decs, examples/Lx0.8_RPO2), stored in
docs/examples/reference/salt_fingers_rpo2.npz: a relative periodic orbit.
After the period 0.07380 the flow is the same again, moved by half the box
width. DECS finds no growing disturbance of it, so a simulation stays close.
Longer runs drift slowly to the orbit of the grid (the example page has numbers).

Prints the period (the time after which S', moved by half the box, comes
closest to the start) and the averages over the last period of

    Nu = 1 - <v T'>     Sh = 1 - <v S'> / tau

next to those of DECS. Saves salt_fingers_unbounded.png; with --gif PATH also
an animation of S' over the last period and a half (needs Pillow).
"""
import argparse
from pathlib import Path

import numpy as np

import lattiflow as lf
from lattiflow import runner

START = Path(__file__).resolve().parents[1] / "docs/examples/reference/salt_fingers_rpo2.npz"
p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=128, help="cells across the box, a multiple of 8")
p.add_argument("--time", type=float, default=0.15, help="length of the run in H^2 / kappa_T")
p.add_argument("--scheme", choices=("weno5", "fv", "lattice"), default="weno5", help="how the salt is carried")
p.add_argument("--forcing", choices=("first_order", "guo"), default="first_order", help="force term of the flow")
p.add_argument("--start", default=START, help="file with u, v, T, S on a periodic grid")
p.add_argument("--csv", metavar="PATH", help="also save t, Nu, Sh")
p.add_argument("--gif", metavar="PATH", help="also save an animation of S'")
args = p.parse_args()

Ra, Pr, tau, R = 1e5, 7.0, 0.01, 40.0
width, cells = 0.8, args.cells / 0.8        # cells per length H
nx, ny = args.cells, round(cells)

# The viscosity limits the time step, not the speed (about 16 kappa_T / H): the time step
# below gives a viscosity of 1/2 in lattice units, and lattice_velocity is chosen to give it.
speed = 16.0
dt = 0.5 / (Pr * cells**2)
sim = lf.Simulation((width, 1.0), ref_length=1.0, cells=ny, ref_velocity=speed,
                    lattice_velocity=speed * dt * cells, viscosity=Pr, density=1.0,
                    periodic=(True, True), collision="trt", forcing=args.forcing, device=args.device)
sim.add_scalar(1.0, buoyancy=(0.0, Pr * Ra), background_gradient=(0.0, 1.0), name="T")
sim.add_scalar(tau, buoyancy=(0.0, -Pr * Ra / R), background_gradient=(0.0, 1.0), name="S",
               scheme=args.scheme)
print(sim)


def at_cells(a):
    """Values at the cell centres of a field on a periodic grid (Fourier interpolation)."""
    modes = np.fft.fft2(a) / a.size
    waves = [np.exp(2j * np.pi * np.outer((np.arange(n) + 0.5) / n, np.fft.fftfreq(m, 1 / m)))
             for n, m in zip((nx, ny), a.shape)]
    return (waves[0] @ modes @ waves[1].T).real


start = np.load(args.start)
sim.set_velocity(np.array([at_cells(start["u"]), at_cells(start["v"])]))
sim.set_scalar(at_cells(start["T"]), "T")
sim.set_scalar(at_cells(start["S"]), "S")
S0 = sim["S"]

rows, frames = [], []


def record(run):
    v, S = sim["u"][1], sim["S"]
    distance = np.linalg.norm(np.roll(S, nx // 2, axis=0) - S0) / np.linalg.norm(S0)
    rows.append((sim.time, 1 - (v * sim["T"]).mean(), 1 - (v * S).mean() / tau, distance))
    if args.gif:
        frames.append(S.astype(np.float32))


every = 0.001
run = runner.Runner(sim, stop_time=args.time)
run.add_callback(record, runner.EveryTime(every))
run.run()
steps = sim.solver.time_step
print(f"{steps} steps: {sim.solver.num_fluid_cells * steps / run.solver_seconds / 1e6:.0f} MLUPS "
      f"in the solver, {run.wall_seconds:.1f} s total")

t, Nu, Sh, distance = np.array(rows).T
if args.csv:
    np.savetxt(args.csv, np.array(rows)[:, :3], delimiter=",", header="t,Nu,Sh", comments="")
near = np.flatnonzero((t > 0.05) & (t < 0.1))
if len(near) > 2 and t[-1] > 0.08:
    i = near[distance[near].argmin()]
    c = np.polyfit(t[i - 1:i + 2] - t[i], distance[i - 1:i + 2] ** 2, 2)     # parabola through the minimum
    period = t[i] - c[1] / (2 * c[0])
    last = t > t[-1] - period
    print(f"period {period:.5f} (DECS {start['period']:.5f}), distance to the start {distance[i]:.3f}; "
          f"mean Nu = {Nu[last].mean():.4f} (DECS {start['Nu']:.4f}), "
          f"mean Sh = {Sh[last].mean():.0f} (DECS {start['Sh']:.0f})")
else:
    print("no full period (run longer?)")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4))
    for ax, field, name in ((axes[0], sim["S"], "S' (salinity)"), (axes[1], sim["T"], "T' (temperature)")):
        im = ax.imshow(field.T, origin="lower", extent=(0, width, 0, 1), cmap="RdBu_r")
        ax.set_title(name), ax.set_xlabel("x / H")
        fig.colorbar(im, ax=ax, shrink=0.8)
    axes[0].set_ylabel("y / H")
    axes[2].plot(t, Sh, label="LattiFlow")
    axes[2].axhline(start["Sh"], color="k", ls="--", lw=1, label="mean of DECS")
    axes[2].set_xlabel("time (H² / κ_T)"), axes[2].set_title("Sherwood number"), axes[2].legend()
    fig.tight_layout()
    fig.savefig("salt_fingers_unbounded.png", dpi=110)
    print("saved salt_fingers_unbounded.png")

    if args.gif:
        from matplotlib import animation
        frames = frames[-round(1.5 * float(start["period"]) / every)::2]
        limit = np.abs(frames[0]).max()
        fig = plt.figure(figsize=(3.84, 4.8), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        im = ax.imshow(frames[0].T, origin="lower", cmap=plt.get_cmap("RdBu_r", 32), vmin=-limit, vmax=limit)
        movie = animation.FuncAnimation(fig, lambda k: im.set_data(frames[k].T), frames=len(frames))
        movie.save(args.gif, writer=animation.PillowWriter(fps=12))
        print(f"saved {args.gif} ({len(frames)} frames)")

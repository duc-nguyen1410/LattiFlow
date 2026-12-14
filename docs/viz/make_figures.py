"""Figures of docs/viz-guide.md, from two short runs on the CPU (about a minute).

Run from the repository root:  python docs/viz/make_figures.py
Writes streamlines.png, convergence.png and vorticity.png next to this file.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import lattiflow  # noqa: E402
from lattiflow import geometry, viz  # noqa: E402

here = Path(__file__).parent

# ---- 1. slow flow through a bed of grains: speed, streamlines, convergence ----
sim = lattiflow.Solver((240, 80), tau=0.8, device="cpu")
wall = sim.add_boundary("wall")
inlet = sim.add_boundary("velocity", velocity=(0.002, 0.0))
outlet = sim.add_boundary("pressure", density=1.0)
ids = geometry.channel(sim.shape, wall, inlet, outlet)
grains = geometry.porous_media(sim.shape, porosity=0.75, radius=5, overlap=False, seed=1)
ids[grains & geometry.rectangle(sim.shape, (60, 1), (180, 79))] = wall
sim.geometry = ids

steps, residuals = [], []
u = sim.velocity()
for _ in range(40):
    sim.run(250)
    new = sim.velocity()
    steps.append(sim.time_step)
    residuals.append(np.abs(new - u).max())     # largest change in 250 steps
    u = new

fig, ax = plt.subplots(figsize=(8, 3.2))
u = np.ma.masked_where(np.broadcast_to(ids != 0, u.shape), u)    # leave the solid blank
viz.plot_speed(u, ax=ax)
viz.plot_streamlines(u, ax=ax, density=1.2, color="white")
fig.savefig(here / "streamlines.png", dpi=110, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(5, 3.2))
viz.plot_convergence(residuals, steps, ax=ax)
fig.savefig(here / "convergence.png", dpi=110, bbox_inches="tight")
print(f"bed: porosity {geometry.porosity(ids[60:180, 1:-1]):.3f}, last residual {residuals[-1]:.1e}")

# ---- 2. the wake of a cylinder at Reynolds number 100: vorticity -------------
speed, diameter = 0.05, 24
sim = lattiflow.Solver((400, 120), tau=0.5 + 3 * speed * diameter / 100, device="cpu")
wall = sim.add_boundary("wall")
inlet = sim.add_boundary("velocity", velocity=(speed, 0.0))
outlet = sim.add_boundary("outflow", density=1.0)
ids = geometry.channel(sim.shape, wall, inlet, outlet)
ids[geometry.circle(sim.shape, (80, 58), diameter / 2)] = wall    # a little off the middle
sim.geometry = ids
sim.set_uniform(1.0, (speed, 0.0))
sim.run(30_000)

fig, ax = plt.subplots(figsize=(8, 3.2))
viz.plot_vorticity(sim.device_array("velocity"), ax=ax, limit=0.01)
fig.savefig(here / "vorticity.png", dpi=110, bbox_inches="tight")
print(f"cylinder: {sim.time_step} steps, largest speed {np.hypot(*sim.velocity()).max():.3f}")

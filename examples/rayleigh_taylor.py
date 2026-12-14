"""Rayleigh-Taylor instability: heavy fluid on top of light fluid (phase field).

    python examples/rayleigh_taylor.py [--device gpu|cpu] [--width 128] [--re 256]

Atwood number 0.5 (density ratio 3), single-mode perturbation of wavelength L
(the domain width), Re = sqrt(g L) L / nu, as in He, Chen & Zhang (1999).
Time in units of sqrt(L / g). Saves rayleigh_taylor.png (phase at t = 1, 2,
3, 4) and prints the bubble and spike positions.
"""
import argparse
import time

import numpy as np

import lattiflow
from progress import run

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--width", type=int, default=128, help="domain width L in cells (height 4L)")
p.add_argument("--re", type=float, default=256.0)
args = p.parse_args()

L, At = args.width, 0.5
U = 0.04                       # sqrt(g L) in lattice units
g = U * U / L
nu = U * L / args.re
rho_l, rho_h = 1.0, (1 + At) / (1 - At)
sim = lattiflow.Solver((L, 4 * L + 2), device=args.device, precision="double")
wall = sim.add_boundary("wall")
ids = np.zeros(sim.shape, np.uint8)
ids[:, 0] = ids[:, -1] = wall                       # walls at the bottom and the top
sim.geometry = ids
sim.add_phase_field(rho_l, rho_h, nu, nu, sigma=5e-5 * L / 256, width=4.0,
                    mobility=U * L / 1000)          # Peclet number 1000
x, j = np.indices(sim.shape)
y = j - 0.5 - 2 * L            # height above mid-depth (walls at y = -2L, 2L)
y0 = 0.1 * L * np.cos(2 * np.pi * x / L)          # interface, heavy fluid above
phi = 0.5 + 0.5 * np.tanh(2 * (y - y0) / 4.0)
rho = rho_l + phi * (rho_h - rho_l)
sim.set_phase(phi, pressure=-g * np.cumsum(rho, axis=1))  # start from hydrostatic pressure
sim.gravity = (0.0, -g)

T = np.sqrt(L / g)             # time unit in steps
frames, t0 = [], time.time()


def tip(c):
    """Height of the first phi = 0.5 crossing from the bottom in column c."""
    f = sim.phase()[c]
    k = np.argmax(f >= 0.5)
    return (y[c, k - 1] + (0.5 - f[k - 1]) / (f[k] - f[k - 1])) / L


for k in range(1, 5):
    run(sim, int(round(T)), f"t* = {k - 1} to {k}: ")
    # bubble (light fluid rising) at x = 0, spike (heavy fluid falling) at x = L/2
    print(f"t* = {k}: bubble {tip(0):+.3f} L, spike {tip(L // 2):+.3f} L")
    phi = sim.phase()
    frames.append(phi.T.copy())
print(f"{4 * int(round(T))} steps in {time.time() - t0:.1f} s ({sim.mlups:.0f} MLUPS)")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(8, 8), sharey=True)
    for k, f in enumerate(frames):
        ax[k].imshow(f, origin="lower", cmap="RdBu_r", vmin=0, vmax=1)
        ax[k].set_title(f"t* = {k + 1}")
        ax[k].set_xticks([])
    fig.savefig("rayleigh_taylor.png", dpi=100, bbox_inches="tight")
    print("saved rayleigh_taylor.png")
except ImportError:
    pass

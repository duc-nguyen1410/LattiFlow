"""Warm salty water flows over ice: how fast the ice melts along the current, against a separate solution of the same equations.

    python docs/ice/ice_current.py                                     # 64 cells across the water
    python docs/ice/ice_current.py --device gpu --cells 64 128 256     # the numbers and the picture of the page

The water flows with the speed u = y over flat ice at y = 0, in at x = 0 and out at x = 2. Lengths are in units of the height H of
the box, speeds in units of the speed U at its top. There is no gravity. The reference comes from ice_current_reference.py.
Prints the melting rate for each grid and saves ice_current.png beside this file.
"""
import argparse
import math
import pathlib
import time

import numpy as np

import lattiflow as lf

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, nargs="+", default=[64], help="cells across the height, one run for each number")
p.add_argument("--time", type=float, default=60.0, help="length of a run in H / U")
args = p.parse_args()

water, salt = 2.0, 35.0          # the water that comes in: deg C, g/kg
kappa, lewis = 2e-3, 10.0        # diffusivity of heat in U H, and how many times faster heat spreads than salt
latent, slope = 80.0, 0.057      # latent heat over heat capacity (K); the melting point is -0.057 S


def run(cells):
    sim = lf.Simulation((2.0, 1.0), ref_length=1.0, cells=cells, ref_velocity=1.0,
                        viscosity=0.02, lattice_velocity=0.1,
                        periodic=(False, False), device=args.device)
    sim.add_scalar(kappa, name="T", reference=water)
    sim.add_scalar(kappa / lewis, name="S", reference=salt, scheme="weno5")

    given = dict(scalar={"T": water, "S": salt},
                 scalar_bc={"T": "value", "S": "value"})
    sim.set_boundary("x-", "velocity", velocity=lambda x, y: (y, 0 * y),
                     **given)                                 # water comes in
    sim.set_boundary("x+", "pressure_extrapolated")           # and goes out
    sim.set_boundary("y+", "wall", velocity=(1.0, 0.0), **given)   # the lid
    sim.set_velocity(lambda x, y: (y, 0 * y))
    sim.set_scalar(water, "T")
    sim.set_scalar(salt, "S")

    sim.add_ice("y-", temperature="T", salt="S", latent_heat=latent,
                melting_point=lambda S: -slope * S)           # below: ice
    sim.run(time=args.time)
    return sim


def off(x, rate):
    """Difference from the reference, away from both ends."""
    part = (x > 0.25) & (x < 1.75)
    return rate[part] / np.interp(x[part], x_ref, rate_ref) - 1


x_ref, rate_ref, _ = np.loadtxt(pathlib.Path(__file__).with_name("ice_current_reference.csv"), delimiter=",", skiprows=1).T
runs = []
for cells in args.cells:
    clock = time.time()
    sim = run(cells)
    x, rate = sim.coordinates()[0].ravel(), sim.melting_rate("y-")
    x2, rate2 = (v.reshape(-1, 2).mean(axis=1) for v in (x, rate))          # means of two neighbouring cells
    pairs, single = off(x2, rate2), off(x, rate)
    print(f"{cells} cells: melting rate {np.interp(1.0, x2, rate2):.3e} at x = 1, {time.time() - clock:.0f} s\n"
          f"  off the reference: {pairs.mean():+.2%} on average, {pairs.min():+.2%} to {pairs.max():+.2%}\n"
          f"  single cells: {single.min():+.1%} to {single.max():+.1%}", flush=True)
    runs.append((cells, x2, rate2, sim))

# thin layers (Leveque 1928): the salinity on the ice from the balance of heat and salt, then the melting rate
a = lewis**(2 / 3) / latent
S_ice = (math.sqrt((1 + a * water)**2 + 4 * a * slope * salt) - 1 - a * water) / (2 * a * slope)
thin = kappa * (water + slope * S_ice) / latent / math.gamma(4 / 3) * (1 / (9 * kappa * x_ref))**(1 / 3)
print(f"formula for thin layers: {-slope * S_ice:.2f} degrees and {S_ice:.2f} g/kg on the ice")
for q in (0.25, 0.5, 1.0, 1.5):
    print(f"  at x = {q:.2f} it gives {np.interp(q, x_ref, thin / rate_ref):.3f} of the reference")

import matplotlib                                               # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                 # noqa: E402

INK, GREY, BLUE, RED = "#1f2933", "#5f6b76", "#3b6ea5", "#c2410c"
plt.rcParams.update({"font.size": 14, "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK, "axes.titlesize": 14.5,
                     "xtick.color": GREY, "ytick.color": GREY})
fig = plt.figure(figsize=(11, 4.9), layout="constrained")
left, right = fig.subfigures(1, 2, width_ratios=(1.25, 1))
sim = runs[-1][-1]
x, y = (v.ravel() for v in sim.coordinates())
for ax, name, colours, title in zip(left.subplots(2, 1, sharex=True), "TS", ("RdYlBu_r", "viridis"),
                                    ("(a) temperature (°C)", "(b) salinity (g/kg)")):
    picture = ax.pcolormesh(x, y, sim[name].T, cmap=colours, rasterized=True)
    left.colorbar(picture, ax=ax, pad=0.01)
    ax.axhspan(-0.12, 0, color="#dbe7f3")
    ax.text(1.0, -0.066, "ice", ha="center", va="center", fontsize=12)
    ax.set(ylim=(-0.12, 0.6), yticks=[0, 0.3, 0.6], ylabel="$y / H$")
    ax.set_title(title, loc="left")
    for h in (0.12, 0.24, 0.36, 0.48):
        ax.annotate("", (0.1 + 0.8 * h, h), (0.1, h), arrowprops=dict(arrowstyle="-|>", color="white", lw=1.6))
ax.set_xlabel("$x / H$, distance along the ice")
ax = right.subplots()
ax.plot(x_ref, 1e6 * rate_ref, color=INK, lw=2, label="separate solution")
ax.plot(x_ref, 1e6 * thin, color=GREY, lw=1.4, ls="--", label="formula for thin layers")
for (cells, x, rate, _), first, colour, mark in zip(runs[:2], (1.5, 1), (RED, BLUE), "so"):
    some = slice(int(first * cells / 16), None, cells // 16)
    ax.plot(x[some], 1e6 * rate[some], mark, color=colour, ms=6, mec="white", mew=0.7, label=f"LattiFlow, {cells} cells")
ax.set(xlim=(0, 2), ylim=(300, 1000), xlabel="$x / H$", ylabel=r"melting rate ($10^{-6}\,U$)")
ax.set_title("(c) how fast the ice melts", loc="left")
ax.legend(frameon=False, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
name = pathlib.Path(__file__).with_name("ice_current.png")
fig.savefig(name, dpi=150, facecolor="white", metadata={"Software": None})
print(f"saved {name.name}")

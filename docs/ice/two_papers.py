"""Ice over water that convects, against two papers: how high the water stands in the end.

    python docs/ice/two_papers.py --device gpu            # three runs; prints the numbers and saves ice_two_papers.png beside this file
    python docs/ice/two_papers.py --device gpu --finer 2  # cells half as large: about eight times as long

Water below, ice above, a warm plate at the bottom and a cold one at the top, periodic in x. Rayleigh number 1e6, Prandtl number 1,
latent heat over heat capacity and temperature difference 1. Lengths, times and Nusselt numbers are those of the papers.

A  S. Toppaladoddi, J. Fluid Mech. 919, A28 (2021), doi:10.1017/jfm.2021.396, section on convection without a current: plates at 1 and -1,
   melting point 0, water and ice of height 1 at the start, length 8. In the end the Nusselt number is 16.27 and the Rayleigh number
   of the water about 6.5e6.
B  J. Purseed and others, Phys. Rev. Fluids 5, 023501 (2020), doi:10.1103/PhysRevFluids.5.023501, figure 4a: plates at 1 and 0,
   melting point 0.5, box of height 1 and length 9. The ice melts from a height of the water of 0.1, and the water freezes from 0.9.
   Both end at the same height; formula (17) of the paper with Nu = 0.27 Ra^(1/4) gives 0.866.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="single")
p.add_argument("--finer", type=int, default=1, help="1: 160 cells across box A, 80 across box B; 2: twice as many")
p.add_argument("--time", type=float, default=0.8, help="in length^2 / diffusivity")
args = p.parse_args()

Ra = 1e6
kappa = Ra**-0.5                                                # viscosity and diffusivity: Prandtl number 1


def run(length, height, cells, cold, melt, start):
    """The mean height of the water and the Nusselt number at the warm plate over time, and the simulation at the end."""
    sim = lf.Simulation((length, height), ref_length=height, cells=cells * args.finer, ref_velocity=1.0, viscosity=kappa,
                        lattice_velocity=0.1, periodic=(True, False), device=args.device, precision=args.precision)
    sim.add_scalar(kappa, buoyancy=(0.0, 1.0), reference=melt, name="T")
    plate = sim.set_boundary("y-", "wall", scalar={"T": 1.0})
    sim.set_boundary("y+", "wall", scalar={"T": cold})
    rng = np.random.default_rng(0)
    waves = [(k, rng.uniform(0, 2 * np.pi), rng.uniform(-1, 1)) for k in range(1, 25)]

    def first(x, y):
        """Straight lines in the water and in the ice, and small waves in the water that start the flow."""
        bump = sum(s * np.cos(2 * np.pi * k * x / length + f) for k, f, s in waves) * np.sin(np.pi * np.clip(y / start, 0, 1))
        water = 1 + (melt - 1) * y / start + 0.02 * (1 - melt) * bump
        return np.where(y > start, melt + (cold - melt) * (y - start) / (height - start), np.maximum(melt, water))

    sim.set_scalar(first, "T")
    sim.add_ice(lambda x, y: y > start, temperature="T", latent_heat=1.0, melting_point=melt)
    rows = []
    for k in range(161):
        if k:
            sim.run(time=args.time / kappa / 160)
        water = sim.liquid_fraction().mean() * height
        slope = sim.scalar_flux(plate, "T") / (kappa * length)      # of the temperature at the warm plate
        rows.append((sim.time * kappa, water, slope * water / (1 - melt)))
    rows = np.array(rows)
    end = rows[rows[:, 0] > 0.8 * args.time].mean(axis=0)           # the last fifth
    print(f"{length:g} x {height:g}, water {start:g} high at the start: {end[1]:.4f} at the end, Nusselt number {end[2]:.3f}, "
          f"Rayleigh number of the water {Ra * (1 - melt) * end[1]**3:.3g}", flush=True)
    return rows, sim


runs = [run(8.0, 2.0, 160, -1.0, 0.0, 1.0), run(9.0, 1.0, 80, 0.0, 0.5, 0.1), run(9.0, 1.0, 80, 0.0, 0.5, 0.9)]

import matplotlib                                               # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                 # noqa: E402

INK, GREY, BLUE, RED = "#1f2933", "#5f6b76", "#3b6ea5", "#c2410c"
plt.rcParams.update({"font.size": 14, "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK, "axes.titlesize": 14.5,
                     "xtick.color": GREY, "ytick.color": GREY})
fig = plt.figure(figsize=(11, 5.8), layout="constrained")
left, right = fig.subfigures(1, 2, width_ratios=(1.75, 1))
titles = ("(a) case of Toppaladoddi (2021)", "(b) case of Purseed et al. (2020), after melting", "(c) the same box, after freezing")
for ax, (rows, sim), title in zip(left.subplots(3, 1, height_ratios=(2.1, 1, 1)), runs, titles):
    x, y = sim.coordinates()
    ax.pcolormesh(x, y, sim["T"].T, cmap="RdYlBu_r", rasterized=True)
    ax.contour(x, y, sim.liquid_fraction().T, [0.5], colors=INK, linewidths=1.6)
    ax.set(aspect="equal", xticks=[], yticks=[])
    ax.set_title(title, loc="left")
    if title.startswith("(a)"):
        ax.annotate("ice", (4.35, 1.84), ha="center", va="center")
        ax.annotate("water", (3.7, 1.0), ha="center", va="center")
above, below = right.subplots(2, 1)
above.plot(*runs[0][0][:, :2].T, color=BLUE, lw=2.2)
above.axhline(6.5**(1 / 3), color=INK, ls="--", lw=1.2, label="paper")
above.set(ylim=(1, 2), ylabel="height of the water")
above.set_title("(d) melting in (a)", loc="left")
below.plot(*runs[1][0][:, :2].T, color=RED, lw=2.2, label="melts")
below.plot(*runs[2][0][:, :2].T, color=BLUE, lw=2.2, label="freezes")
below.axhline(0.866, color=INK, ls="--", lw=1.2, label="paper")
below.set(ylim=(0, 1), xlabel="time", ylabel="height of the water")
below.set_title("(e) both runs of (b), (c)", loc="left")
for ax in (above, below):
    ax.set_xlim(0, args.time)
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
name = pathlib.Path(__file__).with_name("ice_two_papers.png")
fig.savefig(name, dpi=150, facecolor="white", metadata={"Software": None})
print(f"saved {name.name}")

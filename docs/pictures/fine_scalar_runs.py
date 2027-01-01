"""Ice above salt water that a warm plate stirs: the last table of docs/algorithms/fine_scalar.md, and its picture.

    python docs/pictures/fine_scalar_runs.py              # the three runs of the picture; about 2 minutes on a GPU
    python docs/pictures/fine_scalar_runs.py 64:4 128:1   # other rows: cells across the height : how much finer the salt is
"""
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import lattiflow as lf

HERE = pathlib.Path(__file__).parent
INK, GREY = "#1f2933", "#5f6b76"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GREY, "text.color": INK, "axes.titlesize": 12, "ytick.color": GREY})
DRAWN = {(64, 1): "64 cells for everything", (64, 2): "64 cells, the salt 2 times finer", (256, 1): "256 cells for everything"}


def ice(x, y):
    return y > 0.75


def warm(x, y):
    """The ice at its melting point -0.1; below it the plate at 1, water that gets colder upwards, and a small wave."""
    water = 1 - 0.5 * np.clip(y / 0.75, 0, 1) + 0.05 * np.cos(2 * np.pi * x) * np.sin(np.pi * y / 0.75)
    return np.where(ice(x, y), -0.1, water)


def run(cells, finer):
    Ra, Pr, Le = 1e6, 7.0, 100.0                             # Rayleigh, Prandtl and Lewis number
    kappa = (Ra * Pr)**-0.5
    sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=cells, ref_velocity=0.4,
                        viscosity=(Pr / Ra)**0.5, density=1.0, periodic=(True, False))
    sim.add_scalar(kappa, name="T", buoyancy=(0.0, 1.0))
    sim.add_scalar(kappa / Le, name="S", buoyancy=(0.0, -0.3), scheme="weno5", finer=finer)
    sim.set_boundary("y-", "wall", scalar={"T": 1.0})
    sim.set_boundary("y+", "wall")
    sim.set_scalar(1.0, "S")
    sim.set_scalar(warm, "T")
    sim.add_ice(ice, temperature="T", salt="S", latent_heat=1.0, melting_point=lambda S: -0.1 * S)
    water, start, speed, spread = sim.liquid_fraction().mean(), time.time(), [], []
    for k in range(1, 31):
        sim.run(time=k - sim.time)
        wet = sim.liquid_fraction() > 0.56
        if k > 15:
            speed.append(np.square(sim.velocity()).sum(0)[wet].mean()**0.5)
            spread.append(sim["S"][wet].std())
    print(f"{cells} cells, the salt {finer} times finer: water gained {sim.liquid_fraction().mean() - water:.4f}, "
          f"speed {np.mean(speed):.4f}, spread of the salinity {np.mean(spread):.3f}, {time.time() - start:.0f} s", flush=True)
    return sim


rows = [tuple(int(n) for n in row.split(":")) for row in sys.argv[1:]] or list(DRAWN)
runs = {row: run(*row) for row in rows}
if rows == list(DRAWN):
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.5), layout="constrained")
    for a, (row, sim) in zip(ax, runs.items()):
        cells, finer = row
        S = sim.scalar("S", finer=True) if finer > 1 else sim["S"]
        water = sim.liquid_fraction().repeat(finer, 0).repeat(finer, 1)
        m = a.pcolormesh(*sim.coordinates(finer=finer), np.where(water > 0.5, S, np.nan).T, cmap="viridis", vmin=0, vmax=1, rasterized=True)
        a.set(aspect="equal", xticks=[], yticks=[], title=DRAWN[row], facecolor="#d9dde2")
        a.text(0.5, 0.92, "ice", ha="center", va="center")
    fig.colorbar(m, ax=ax, label="salinity", ticks=(0, 0.5, 1), shrink=0.85)
    fig.savefig(HERE / "fine_scalar_melting.png", dpi=160, facecolor="white", metadata={"Software": None})

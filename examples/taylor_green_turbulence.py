"""Taylor-Green vortex that turns turbulent on a coarse grid: four collision models.

    python examples/taylor_green_turbulence.py [--device gpu|cpu] [--reynolds 19200]
                                               [--models bgk mrt les hrr] [--cells 48]
                                               [--time 20] [--gif PATH]

A periodic box is filled with large vortices that break up into smaller and
smaller ones until viscosity destroys them. The input is

    Re = U L / nu        Reynolds number (19200), L the side of the box

With velocities in U, lengths in L / (2 pi) and times in L / (2 pi U) the
equations are those of Navier and Stokes with the viscosity 2 pi / Re, and
the start is

    u = sin x cos y cos z,   v = -cos x sin y cos z,   w = 0.

The grid is far too coarse for the smallest vortices at this Reynolds number,
and the energy that reaches the cells has nowhere to go. What happens then
depends on the collision model, the part of the method that holds the
viscosity:

    bgk    the plain model
    mrt    one relaxation time per moment; accurate at walls, not meant as a cure here
    les    bgk with an eddy viscosity that stands for the missing small vortices
           (Smagorinsky, constant 0.17)
    hrr    hybrid recursive regularized: filters the part of the motion that
           the grid cannot hold, without an eddy viscosity

Nothing drives the flow, so its kinetic energy can only fall. A run whose
energy rises above the start is wrong; the script stops it and says so. bgk
ends like that. mrt, les and hrr run to the end, but that makes
them stable, not exact: how fast the energy falls depends on the model and the grid, and a
true solution at this Reynolds number needs a much finer grid.

Saves build/taylor_green_turbulence.png (energy in time, vorticity in a plane
at the end) and prints how each run ended. With --gif PATH it also saves an
animation of the vorticity of all models side by side. With 64 cells,

    python examples/taylor_green_turbulence.py --cells 64 --device gpu

the energies at the end are 0.254 (mrt), 0.178 (les) and 0.193 (hrr) of the start;
docs/collision/taylor_green_les.csv has 0.180 (les) and 0.177 (hrr) for the same case. The
start there lies half a cell further: on so coarse a grid that is enough to
change the last part of the run. The small waves of the energy at the start
are sound, because the run starts with a uniform pressure.
"""
import argparse
import math
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import runner

MODELS = {"bgk": dict(collision="bgk"), "mrt": dict(collision="mrt"),
          "les": dict(collision="bgk", smagorinsky=0.17), "hrr": dict(collision="hrr")}

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--reynolds", type=float, default=19200.0, help="U L / nu")
p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
p.add_argument("--cells", type=int, default=48, help="cells along each side of the box")
p.add_argument("--time", type=float, default=20.0, help="length of each run in L / (2 pi U)")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the vorticity")
args = p.parse_args()

L = 2 * math.pi
nu = L / args.reynolds                                    # viscosity


def start(x, y, z):
    return np.sin(x) * np.cos(y) * np.cos(z), -np.cos(x) * np.sin(y) * np.cos(z), 0 * z


def vorticity(sim):
    """Size of the vorticity in the plane of cells next to x = pi / 4."""
    i, h = args.cells // 8, sim.units.dx
    u, v, w = sim.velocity()[:, i - 1:i + 2].astype("f8")

    def slope(f, axis):                                   # central difference, periodic in y and z
        return (np.roll(f, -1, axis) - np.roll(f, 1, axis))[1] / (2 * h)

    return np.sqrt((slope(w, 1) - slope(v, 2))**2 + (slope(u, 2) - slope(w, 0))**2
                   + (slope(v, 0) - slope(u, 1))**2).astype("f4")


def simulate(model):
    """Run one model; return times, energies over the first one, vorticity pictures, stopped early?"""
    sim = lf.Simulation((L, L, L), ref_length=L, cells=args.cells, ref_velocity=1.0, viscosity=nu,
                        density=1.0, lattice_velocity=0.1, device=args.device, **MODELS[model])
    sim.set_velocity(start)
    history, frames = [(0.0, 0.5 * np.mean(np.sum(sim.velocity()**2, axis=0)))], [vorticity(sim)]
    run = runner.Runner(sim, stop_time=args.time)         # prints the progress lines

    def energy(run):
        e = 0.5 * np.mean(np.sum(sim.velocity()**2, axis=0))
        history.append((sim.time, e))
        if not e < 1.01 * history[0][1]:                  # also true for nan
            run.stop("the energy rose above the start")

    run.add_callback(energy, runner.EveryTime(0.1))
    if args.gif:
        run.add_callback(lambda run: frames.append(vorticity(sim)), runner.EveryTime(args.time / 30))
    run.run()
    frames.append(vorticity(sim))
    t, e = np.array(history).T
    return t, e / e[0], frames, sim.time < args.time


print(f"Re = {args.reynolds:g}, {args.cells}^3 cells")
results = {}
for model in args.models:
    print(f"model {model}")
    results[model] = simulate(model)
for model, (t, e, _, stopped) in results.items():
    print(f"{model}: " + (f"stopped at t = {t[-1]:.1f}, the energy rose above the start" if stopped else
                          f"ran to t = {t[-1]:.1f}, energy {e[-1]:.4f} of the start"))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    pathlib.Path("build").mkdir(exist_ok=True)
    colours = dict(bgk="#000000", mrt="#D55E00", les="#0072B2", hrr="#009E73")
    n = len(results)

    def draw_fields(axes, k):
        """The vorticity picture k of every model (the last one if it stopped earlier)."""
        images = []
        for ax, (model, (t, _, frames, stopped)) in zip(axes, results.items()):
            images.append(ax.imshow(frames[k].T, origin="lower", cmap=plt.get_cmap("magma", 16), vmin=0, vmax=8))
            ax.set_title(model)
            ax.set_xticks([]), ax.set_yticks([])
        return images

    fig = plt.figure(figsize=(8, 5.8), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=(1.4, 1))
    ax = top.subplots()
    for model, (t, e, _, stopped) in results.items():
        ax.plot(t, e, color=colours[model], label=model)
        if stopped:
            ax.plot(t[-1], e[-1], "x", color=colours[model], ms=9, mew=2)
    ax.set(xlabel=r"$2\pi U t / L$", ylabel="kinetic energy / start", xlim=(0, args.time), ylim=(0, 1.1),
           title=f"Taylor-Green vortex, Re = {args.reynolds:g}, {args.cells}³ cells (x: stopped)")
    ax.legend(frameon=False)
    axes = bottom.subplots(1, n, squeeze=False)[0]
    images = draw_fields(axes, -1)
    bottom.colorbar(images[-1], ax=axes, label="vorticity", shrink=0.9)
    fig.savefig("build/taylor_green_turbulence.png", dpi=110)
    print("saved build/taylor_green_turbulence.png")

    if args.gif:                                          # the same colours in every frame
        from matplotlib.animation import FuncAnimation, PillowWriter
        fig, axes = plt.subplots(1, n, figsize=(1.28 * n, 1.75), dpi=100, squeeze=False,
                                 layout="constrained")
        images = draw_fields(axes[0], 0)
        heading = fig.suptitle("")

        def draw(k):
            time = k * args.time / 30
            heading.set_text(f"vorticity, t = {time:.1f}")
            for image, ax, (model, (t, _, frames, stopped)) in zip(images, axes[0], results.items()):
                image.set_data(frames[min(k, len(frames) - 1)].T)
                if stopped and time >= t[-1]:
                    ax.set_title(f"{model}: stopped", color="#D55E00")

        FuncAnimation(fig, draw, 31).save(args.gif, writer=PillowWriter(fps=6))
        print(f"saved {args.gif}")

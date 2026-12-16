"""A long run in two jobs: checkpoint, restart and HDF5 output with the run manager.

    python examples/long_run.py [--device gpu|cpu] [--reynolds 100] [--cells 16]
                                [--time 80] [--gif PATH]

A run that is longer than a batch job may last is cut into several jobs. Each
job saves the state of the flow at its end (a checkpoint) and the next one
goes on from there. This script plays it through with the wake of a cylinder:

    job 1    runs to half of the time and writes a checkpoint;
    job 2    builds the same simulation again, loads the checkpoint, runs to the end;
    check    one run without a break, to compare with.

In practice job 1 and job 2 are the same script, started twice: run.run(pickup=True)
goes on from the newest checkpoint, or starts anew if there is none. A
job with a time limit also gets wall_time_limit=<seconds> (Runner).

The input is the Reynolds number Re = U D / nu (100). With lengths in the
diameter D, velocities in the stream U and times in D / U the viscosity is
1 / Re. A sponge layer in front of the outlet absorbs the vortices and sound.

Both jobs write to one HDF5 file, build/long_run/wake.h5, with the velocity
and the force on the cylinder every 0.25 D / U; wake.xdmf next to it opens in
ParaView. The figures are made from this file alone. This needs the h5py
package: pip install "lattiflow[io]".

Saves build/long_run.png (lift in time and the vorticity at the end) and
prints the largest difference between the restarted run and the run without a
break, which is 0: the restart loses nothing, not even the last digit. The
folder build/long_run is emptied at the start.
"""
import argparse
import pathlib
import shutil

import numpy as np

import lattiflow
from lattiflow import runner, viz

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--reynolds", type=float, default=100.0, help="U D / nu")
p.add_argument("--cells", type=int, default=16, help="cells across the diameter D")
p.add_argument("--time", type=float, default=80.0, help="length of the whole run in D / U")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the vorticity")
args = p.parse_args()

folder = pathlib.Path("build/long_run")
shutil.rmtree(folder, ignore_errors=True)                # an old checkpoint would be picked up


def setup():
    """The simulation. A checkpoint holds the state of the flow only, so every job needs this."""
    sim = lattiflow.Simulation(x=(-4, 12), y=(-3, 3), length=1.0, cells=args.cells, velocity=1.0,
                               viscosity=1.0 / args.reynolds, density=1.0, periodic=(False, True),
                               device=args.device)
    sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0))              # inlet
    sim.set_boundary("x+", "pressure", pressure=0.0)                     # outlet
    sim.set_sponge(sim.sponge_ramp({"x+": 3.0}, rate=20.0), velocity=(1.0, 0.0))   # absorbs sound
    cylinder = sim.add_geometry(lattiflow.circle((0.0, 0.0), 0.5))
    sim.set_velocity((1.0, 0.05))                        # the small cross-flow starts the shedding
    return sim, cylinder


def job(stop_time):
    """One job: go on from the newest checkpoint, if there is one, and run to stop_time."""
    sim, cylinder = setup()
    run = runner.Runner(sim, stop_time=stop_time)        # prints the progress lines
    run.add_output(runner.H5Series(folder / "wake", {"velocity": "velocity",
                                                     "force": lambda sim: sim.force(cylinder)}),
                   runner.EveryTime(0.25))
    run.add_checkpointer(folder / "state", runner.EveryTime(10.0))       # and at the end of the job
    run.run(pickup=True)
    return sim


print("job 1")
first = job(args.time / 2)
print(f"job 1 ended at t = {first.time:.2f}; checkpoints: "
      + ", ".join(sorted(f.name for f in folder.glob("*.chk"))))
del first                                                # nothing of job 1 is left but its files

print("job 2")
second = job(args.time)

print("the same without a break")
whole, _ = setup()
runner.Runner(whole, stop_time=args.time).run()

difference = np.abs(second.velocity() - whole.velocity()).max()
data = runner.load_h5(folder / "wake")
t = data["time"]
print(f"HDF5 file: {len(t)} snapshots from t = {t[0]:.2f} to {t[-1]:.2f}, "
      f"{np.sum(t <= args.time / 2 + 0.01)} of them from job 1")
print(f"restarted run against the run without a break at t = {second.time:.2f}: "
      f"largest difference of the velocity {difference:.1e} U")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    x, y = data["x"], data["y"]
    h = x[1] - x[0]

    def draw_flow(ax, k):
        """Vorticity of snapshot k of the file."""
        image = ax.imshow(viz.vorticity(data["velocity"][k], h).T, origin="lower",
                          extent=(-4, 12, -3, 3), cmap=plt.get_cmap("RdBu_r", 33), vmin=-3, vmax=3)
        ax.add_patch(plt.Circle((0, 0), 0.5 + 1.5 * h, color="0.35"))     # hides the wall cells
        return image

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 5.2), height_ratios=(1, 1.7),
                                      layout="constrained")
    for part, colour, label in ((t <= args.time / 2 + 0.01, "#0072B2", "job 1"),
                                (t >= args.time / 2 - 0.01, "#D55E00", "job 2, from the checkpoint")):
        top.plot(t[part], 2 * data["force"][part, 1], color=colour, label=label)
    top.axvline(args.time / 2, color="0.6", lw=1, ls=":")
    top.set(xlabel="t U / D", ylabel="lift coefficient", xlim=(0, args.time), ylim=(-0.5, 0.7))
    top.legend(frameon=False, loc="upper left", ncols=2)
    fig.colorbar(draw_flow(bottom, -1), ax=bottom, shrink=0.8)
    bottom.set(xlabel="x / D", ylabel="y / D", title=f"vorticity D / U at t = {t[-1]:.0f}")
    fig.savefig("build/long_run.png", dpi=110)
    print("saved build/long_run.png")

    if args.gif:                                         # 48 snapshots around the restart
        from matplotlib.animation import FuncAnimation, PillowWriter
        fig = plt.figure(figsize=(4.8, 1.8), dpi=100)    # 480 x 180 pixels
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        image = draw_flow(ax, 0)
        label = ax.text(-3.8, 2.5, "", fontsize=8)

        def draw(k):
            image.set_data(viz.vorticity(data["velocity"][k], h).T)
            label.set_text(f"t = {t[k]:.1f}, job {1 if t[k] <= args.time / 2 + 0.01 else 2}")

        middle = np.searchsorted(t, args.time / 2)
        frames = range(max(0, middle - 24), min(len(t), middle + 24))
        FuncAnimation(fig, draw, frames).save(args.gif, writer=PillowWriter(fps=12))
        print(f"saved {args.gif} ({len(frames)} frames)")

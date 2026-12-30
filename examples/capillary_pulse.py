"""A pulse of a drug in a capillary: Taylor dispersion (pharmacy, analysis in the laboratory).

    python examples/capillary_pulse.py [--device gpu|cpu] [--cells 24] [--peclet 20] [--time 1]

A drug is injected into the flow between two plates 0.1 mm apart. The flow is fastest in the middle and
stretches the pulse, diffusion across the gap evens this out, and together the pulse spreads along the
channel as if its diffusivity were larger (G. I. Taylor 1953, R. Aris 1956; for two plates):

    D_eff = D (1 + Pe^2 / 210),   Pe = mean speed x gap / D

This is how the diffusivity of a drug is measured, and why pulses get wide in analysis devices. D is
5e-10 m^2/s, a small molecule in water. A steady channel flow does not depend on the viscosity, so the script
takes one equal to D in place of that of water, which would need a very small time step. --cells is the number of
cells over the gap, --time the length of the run in gap^2 / D (20 s). Prints D_eff from the growth
of the width of the pulse and saves build/capillary_pulse.png.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=24, help="cells over the gap")
p.add_argument("--peclet", type=float, default=20.0)
p.add_argument("--time", type=float, default=1.0)
args = p.parse_args()

gap, D, Pe = 1e-4, 5e-10, args.peclet
U = Pe * D / gap                                                 # mean speed (m/s)
exact = 1 + Pe**2 / 210
width = 2 * gap                                                  # of the pulse at the start
length = np.ceil(10 * (width**2 + 2 * exact * args.time * gap**2) ** 0.5 / gap) * gap   # ten widths at the end
sim = lf.Simulation((length, gap), ref_length=gap, cells=args.cells, ref_velocity=1.5 * U, viscosity=D,
                    periodic=(True, False), device=args.device)
sim.add_scalar(D, name="drug")
sim.set_body_force((12 * D * U / gap**2, 0.0))
sim.set_velocity(lambda x, y: (6 * U * y / gap * (1 - y / gap), 0 * y))
sim.set_scalar(lambda x, y: np.exp(-((x - length / 2) / width) ** 2 / 2) + 0 * y, "drug")
x, y = sim.coordinates()
times, spread, pictures = [], [], [sim.scalar("drug")]


def measure(run):
    """Variance along the periodic channel, counted from the middle of the pulse."""
    c = sim.scalar("drug").mean(axis=1)
    middle = np.angle((c * np.exp(2j * np.pi * x / length)).sum()) * length / (2 * np.pi)
    d = (x - middle + length / 2) % length - length / 2
    d -= (c * d).sum() / c.sum()
    times.append(sim.time)
    spread.append((c * d**2).sum() / c.sum())


end = args.time * gap**2 / D
run = runner.Runner(sim, stop_time=end)
run.add_callback(measure, runner.EveryTime(end / 40))
run.run()
times, spread = np.array(times), np.array(spread)
late = times > 0.4 * end                                         # the start, about 0.1 gap^2 / D, does not count
got = np.polyfit(times[late], spread[late], 1)[0] / 2 / D
print(f"Pe = {Pe:g}: D_eff / D = {got:.4f} (exact {exact:.4f})")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 3.8), layout="constrained")
    c = sim.scalar("drug")
    shift = np.argmax(c.mean(axis=1)) - len(x) // 2
    axes[0].pcolormesh(1e3 * x, 1e6 * y, np.roll(c, -shift, axis=0).T, cmap="PuBu", vmin=0, shading="nearest")
    axes[0].set(ylabel="across (um)", xlabel="along, moving with the pulse (mm)")
    axes[1].plot(times, 1e6 * spread**0.5 * 1e-3, "o", mfc="none", color="#0072B2", label="simulation")
    axes[1].plot(times, 1e3 * (spread[-1] + 2 * exact * D * (times - times[-1])) ** 0.5, color="#D55E00", label="Taylor and Aris")
    axes[1].set(xlabel="time (s)", ylabel="width of the pulse (mm)")
    axes[1].legend(frameon=False)
    pathlib.Path("build").mkdir(exist_ok=True)
    fig.savefig("build/capillary_pulse.png", dpi=110)
    print("saved build/capillary_pulse.png")

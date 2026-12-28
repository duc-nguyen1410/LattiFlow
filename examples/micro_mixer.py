"""Two streams that mix by diffusion in a small channel (lattiflow.microfluidics).

    python examples/micro_mixer.py [--device gpu|cpu] [--cells 48] [--peclet 50] [--time 4]

Two streams of water flow side by side through a channel of the height 100 micrometres. The flow is
laminar, so they mix only by diffusion. Two runs: walls without friction, where the exact solution is known
(microfluidics.two_streams), and real walls with the parabolic profile. The streams meet a quarter of the
height behind the inlet; before this point a fast reaction holds the scalar at 1 below and 0 above.
--peclet is U H / D and --time the length of a run in the time that the flow needs for the channel. Prints
the largest error of the first run and how well each channel mixes, and saves build/micro_mixer.png.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import microfluidics, runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=48, help="cells across the channel")
p.add_argument("--peclet", type=float, default=50.0, help="U H / D")
p.add_argument("--time", type=float, default=4.0)
args = p.parse_args()

H, U, n = 100e-6, 0.01, args.cells
nu, D, L, meet = 1e-6, U * H / args.peclet, 6 * H, 0.25 * H
hold = 40 * U / H                                      # how fast the scalar is held before the streams meet
fields, mixed = {}, {}
for name in ("no friction", "real walls"):
    wall = name == "real walls"
    sim = lf.Simulation((L, H), ref_length=H, cells=n, ref_velocity=1.5 * U, viscosity=nu,
                        periodic=(False, False), device=args.device)
    sim.add_scalar(D, name="c", initial=0.5)
    flow = (lambda x, y: (6 * U * y * (H - y) / H**2, 0 * y)) if wall else (lambda x, y: (U + 0 * y, 0 * y))
    sim.set_boundary("y-", "wall" if wall else "free_slip")
    sim.set_boundary("y+", "wall" if wall else "free_slip")
    sim.set_boundary("x-", "velocity", velocity=flow, scalar=0.5)
    sim.set_boundary("x+", "pressure_extrapolated")
    sim.set_reaction("c", lambda c, x, y: np.where(x < meet, hold * (np.where(y < H / 2, 1.0, 0.0) - c), 0.0))
    sim.set_velocity(flow)
    runner.Runner(sim, stop_time=args.time * L / U).run()
    fields[name] = sim.scalar("c")
x, y = (np.arange(6 * n) + 0.5) * H / n, (np.arange(n) + 0.5) * H / n
for name, c in fields.items():
    mixed[name] = microfluidics.mixing_index(c)
start = int(1.0 * n)                                   # compare from three quarters of the height behind the meeting
exact = np.array([microfluidics.two_streams(y, xi - meet, H, U, D) for xi in x[start:-n]])
print(f"no friction: largest error {np.abs(fields['no friction'][start:-n] - exact).max():.4f}")
print(f"mixing index at the end: {mixed['no friction'][-n]:.3f} without friction, {mixed['real walls'][-n]:.3f} "
      "with real walls")
print(f"pressure drop of 1 cm of a square channel at this speed: "
      f"{microfluidics.pressure_drop(U * H * H, H, H, 0.01, 1e-3):.1f} Pa")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.4), sharex=True, layout="constrained")
    axes[0].imshow(fields["real walls"].T, origin="lower", extent=(0, 6, 0, 1), cmap="RdYlBu", vmin=0, vmax=1)
    axes[0].set(ylabel="y / H", title="real walls")
    for name, m in mixed.items():
        axes[1].plot(x[n // 3:] / H, m[n // 3:], label=name)
    axes[1].set(xlabel="x / H", ylabel="mixing index", ylim=(0, 1))
    axes[1].legend(frameon=False)
    pathlib.Path("build").mkdir(exist_ok=True)
    fig.savefig("build/micro_mixer.png", dpi=110)
    print("saved build/micro_mixer.png")

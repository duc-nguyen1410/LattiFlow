"""Air heated in a channel with hot walls: the Nusselt number along the channel (lattiflow.energy).

    python examples/heated_channel.py [--device gpu|cpu] [--cells 24] [--reynolds 50] [--time 4]

Air at 293 K enters a channel of the height 1 cm between two plates at 303 K. Far from the inlet the
Nusselt number, with twice the height as length, is 7.541 for walls at one temperature (Shah and London).
The properties of air come from lattiflow.materials; the scalar is T - 293 K, and it does not act back on the flow. --time
is the length of the run in the time that the mean flow needs for the channel. Prints the Nusselt number
near the outlet and the heat that the air takes up between one height behind the inlet and one before the
outlet, from its temperature and from the walls, and saves
build/heated_channel.png.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import energy, materials, runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=24, help="cells across the channel")
p.add_argument("--reynolds", type=float, default=50.0, help="mean speed times twice the height over nu")
p.add_argument("--time", type=float, default=4.0)
args = p.parse_args()

H, T_in, T_wall, n = 0.01, 293.0, 303.0, args.cells
air = materials.air(0.5 * (T_in + T_wall))
nu, U = air.viscosity, args.reynolds * air.viscosity / (2 * H)
L = 10 * H
sim = lf.Simulation((L, H), ref_length=H, cells=n, ref_velocity=1.5 * U, viscosity=nu, density=air.density,
                    periodic=(False, False), device=args.device)
sim.add_scalar(air.diffusivity, name="T")
profile = lambda x, y: (6 * U * y * (H - y) / H**2, 0 * y)
sim.set_boundary("x-", "velocity", velocity=profile, scalar=0.0)
sim.set_boundary("x+", "pressure_extrapolated")
sim.set_boundary("y-", "wall", scalar=T_wall - T_in)
sim.set_boundary("y+", "wall", scalar=T_wall - T_in)
sim.set_velocity(profile)
runner.Runner(sim, stop_time=args.time * L / U).run()

u, T = sim.velocity(), sim.scalar("T")
Nu = energy.channel_nusselt(u, T, T_wall - T_in, H)
x = (np.arange(len(Nu)) + 0.5) * H / n
near = len(Nu) - n                                     # one height before the outlet
capacity = air.density * air.heat_capacity
carried = capacity * H * (u[0] * T).mean(axis=1)          # heat that flows through each cross section, W per m
taken = carried[near] - carried[n]
bulk = (u[0] * T).sum(1) / u[0].sum(1)
given = np.sum((Nu * air.conductivity * (T_wall - T_in - bulk) / (2 * H))[n:near]) * 2 * H / n
print(f"mean speed {U:.4f} m/s, Pr = {air.prandtl:.3f}")
print(f"Nu = {Nu[near]:.4f} near the outlet (exact {energy.NUSSELT_CHANNEL['temperature']})")
print(f"heat taken up by the air {taken:.3f} W per m, heat from the walls {given:.3f} W per m")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.4), sharex=True, layout="constrained")
    fig.colorbar(axes[0].imshow(T.T + T_in, origin="lower", extent=(0, 100 * L, 0, 100 * H), cmap="RdYlBu_r"), ax=axes[0],
                 label="T (K)")
    axes[0].set_ylabel("y (cm)")
    axes[1].plot(100 * x, Nu, color="#0072B2")
    axes[1].axhline(energy.NUSSELT_CHANNEL["temperature"], color="0.5", ls="--", lw=1)
    axes[1].set(xlabel="x (cm)", ylabel="Nusselt number", ylim=(0, 25))
    pathlib.Path("build").mkdir(exist_ok=True)
    fig.savefig("build/heated_channel.png", dpi=110)
    print("saved build/heated_channel.png")

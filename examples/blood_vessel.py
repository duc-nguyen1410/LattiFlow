"""Pulsating blood flow through a narrowed vessel, with the viscosity of blood (lattiflow.bio).

    python examples/blood_vessel.py [--device gpu|cpu] [--cells 24] [--beats 1] [--narrowing 0.4]

Blood is thinner where it is sheared. Two runs in SI units, in 2D and with rigid walls:

1. A straight vessel with a steady flow. The velocity profile for the Carreau law, the Casson law and a
   constant viscosity is compared with the solution of the steady equation for each law.
2. A vessel of the diameter 2 mm that is narrowed on both sides, with a flow that beats at the inlet:
   mean (1 + sin(2 pi t / period)), mean 0.1 m/s, period 0.9 s. The blood that enters carries a drug
   (concentration 1) that breaks down at the rate 2 per second. Its diffusivity is a tenth of the
   viscosity, far more than that of a real drug, which needs a much finer grid.

--cells is the number of cells across the vessel, --beats the length of the second run in periods and
--narrowing the part of the diameter that is closed. Prints the largest error of the profiles, the
largest speed of the second run and the drug that is left at the outlet, and saves build/blood_vessel.png.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import bio, chemistry, rheology, runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=24, help="cells across the vessel")
p.add_argument("--beats", type=float, default=1.0, help="length of the pulsating run in periods")
p.add_argument("--narrowing", type=float, default=0.4, help="closed part of the diameter")
args = p.parse_args()

D, mean, period, n = 2e-3, 0.1, 0.9, args.cells    # diameter (m), mean speed (m/s), one beat (s)
nu = 0.00345 / 1060                                # viscosity of blood at a high shear rate (m^2/s)
laws = {"Carreau": bio.carreau(), "Casson": bio.casson(smallest_shear=1.0),
        "constant": lambda shear_rate: nu + 0.0 * shear_rate}

# 1. straight vessel, driven by a pressure gradient
push = 12 * nu * mean / D**2                       # pressure gradient over density for the mean speed
profiles = {}
for name, law in laws.items():
    sim = lf.Simulation((4 * D / n, D), ref_length=D, cells=n, ref_velocity=2 * mean, viscosity=nu,
                        periodic=(True, False), device=args.device)
    sim.set_boundary("y-", "wall")
    sim.set_boundary("y+", "wall")
    sim.set_viscosity(law)
    sim.set_body_force(acceleration=(push, 0.0))
    sim.run(time=1.0 * D**2 / nu)
    y, u = rheology.channel_flow(law, D, push, points=2 * n + 1)
    got = sim.velocity()[0].mean(axis=0)
    profiles[name] = (y, u, got)
    print(f"{name}: largest error {np.abs(got - u[1::2]).max() / u.max():.1e} of u_max")

# 2. narrowed vessel with a beating flow
length, bump = 8 * D, 0.5 * args.narrowing * D
sim = lf.Simulation((length, D), ref_length=D, cells=n, ref_velocity=3 * mean / (1 - args.narrowing),
                    viscosity=nu, periodic=(False, False), device=args.device)
sim.add_scalar(0.1 * nu, name="drug")
sim.set_reaction("drug", chemistry.decay(2.0))
beat = bio.pulse(mean, period)
sim.set_boundary("x-", "velocity", velocity=lambda x, y, t: (6 * beat(t) * y * (D - y) / D**2, 0 * y),
                 scalar=1.0)
sim.set_boundary("x+", "pressure_extrapolated")
sim.set_boundary("y-", "wall")
sim.set_boundary("y+", "wall")
s = np.linspace(-1, 1, 41)
hill = np.column_stack([3 * D + s * D, bump * 0.5 * (1 + np.cos(np.pi * s))])     # a smooth hill on the wall
hill = np.vstack([hill, [(4 * D, -0.2 * D), (2 * D, -0.2 * D)]])
sim.add_geometry(hill)
sim.add_geometry(np.column_stack([hill[:, 0], D - hill[:, 1]])[::-1])
sim.set_viscosity(laws["Carreau"])
largest = []
run = runner.Runner(sim, stop_time=args.beats * period)
run.add_callback(lambda run: largest.append((sim.time, float(np.hypot(*sim.velocity()).max()))),
                 runner.EveryTime(period / 40))
run.run()
print(f"Womersley number {bio.womersley(D / 2, period, nu):.2f}, largest speed {max(v for _, v in largest):.3f} m/s "
      f"in the narrowed vessel (inlet: {3 * mean:.3f} m/s)")
print(f"drug near the outlet: {sim['drug'][-n:-1].mean():.3f} of the inlet value")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), layout="constrained", width_ratios=(1, 1, 2.6))
    for (name, (y, u, got)), colour in zip(profiles.items(), ("#0072B2", "#D55E00", "#009E73")):
        axes[0].plot(u * 100, y * 1e3, color=colour)
        axes[0].plot(got * 100, (np.arange(n) + 0.5) * D / n * 1e3, "o", mfc="none", ms=4, color=colour, label=name)
    axes[0].set(xlabel="u (cm/s)", ylabel="y (mm)", title="steady flow (lines: exact)")
    axes[0].legend(frameon=False)
    axes[1].plot(*np.array(largest).T, color="#0072B2")
    axes[1].set(xlabel="t (s)", ylabel="largest speed (m/s)", title="beating flow")
    image = axes[2].imshow(sim.viscosity_field().T * 1060e3, origin="lower", extent=(0, 8 * D * 1e3, 0, D * 1e3),
                           cmap="viridis", vmax=12)
    axes[2].set(xlabel="x (mm)", ylabel="y (mm)", title="viscosity at the end")
    fig.colorbar(image, ax=axes[2], label="mPa s", shrink=0.6)
    pathlib.Path("build").mkdir(exist_ok=True)
    fig.savefig("build/blood_vessel.png", dpi=110)
    print("saved build/blood_vessel.png")

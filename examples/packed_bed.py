"""A reactor filled with grains: pressure drop and conversion (lattiflow.porous).

    python examples/packed_bed.py [--device gpu|cpu] [--cells 100] [--grain 0.02] [--porosity 0.4]
                                  [--speed 0.02] [--rate 0.1] [--time 4]

Water with a dissolved substance flows through a bed of spheres that is 20 cm long. The grains are not
resolved: permeability and quadratic drag come from their diameter by the equation of Ergun. In the bed the
substance reacts with the rate k c. The flow is the same over the whole height, so two results are known:

    slope of the pressure in the bed    mu / K u + F rho / sqrt(K) u^2        (Ergun)
    c behind the bed     4 a e^(P/2) / ((1 + a)^2 e^(a P/2) - (1 - a)^2 e^(-a P/2)),
                         P = u L / D,  a = sqrt(1 + 4 k D / u^2)

with the spreading D = 1e-4 m^2/s of the substance between the grains. In the bed sim.pressure() returns
porosity x pressure, so the script divides it by the porosity. The step of the pressure at both ends of the
bed in the picture is not physical: the total drop between inlet and outlet comes out too small by the factor
of the porosity (known issue 48). The pressure drop is some hundred times rho u^2, so the script takes a small
time step (lattice_velocity) to keep the density constant. --cells is the number of cells along the box (0.5 m), --time the length
of the run in the time that the flow needs for the box. Prints both next to the exact values and saves
build/packed_bed.png.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import materials, porous, runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=100, help="cells along the box")
p.add_argument("--grain", type=float, default=0.02, help="diameter of the grains (m)")
p.add_argument("--porosity", type=float, default=0.4)
p.add_argument("--speed", type=float, default=0.02, help="flow rate per area (m/s)")
p.add_argument("--rate", type=float, default=0.1, help="rate constant k (1/s)")
p.add_argument("--time", type=float, default=4.0)
args = p.parse_args()

box, x0, x1, D, u, k = 0.5, 0.15, 0.35, 1e-4, args.speed, args.rate
water = materials.water(293.15)
bed = porous.ergun(args.porosity, args.grain)
h = box / args.cells
sim = lf.Simulation((box, 16 * h), ref_length=box, cells=args.cells, ref_velocity=u, viscosity=water.viscosity,
                    density=water.density, lattice_velocity=0.005, periodic=(False, True), device=args.device)
sim.add_scalar(D, name="c")
sim.set_boundary("x-", "velocity", velocity=(u, 0.0), scalar=1.0)
sim.set_boundary("x+", "pressure_extrapolated")
sim.add_geometry(np.array([(x0, -h), (x1, -h), (x1, 17 * h), (x0, 17 * h)]), **bed)
sim.set_reaction("c", porous.in_bed(lambda c: -k * c, x=(x0, x1)))
sim.set_velocity((u, 0.0))
runner.Runner(sim, stop_time=args.time * box / u).run()

x, c, pressure = (np.arange(args.cells) + 0.5) * h, sim.scalar("c")[:, 8], sim.pressure()[:, 8].copy()
inside = (x > x0) & (x < x1)
pressure[inside] /= args.porosity
K, F, L = bed["permeability"], bed["forchheimer"], x1 - x0
deep = (x > x0 + 0.02) & (x < x1 - 0.02)
slope = -np.polyfit(x[deep], pressure[deep], 1)[0]
exact = water.density * (water.viscosity / K * u + F / K**0.5 * u**2)
P, a = u * L / D, (1 + 4 * k * D / u**2) ** 0.5
behind = 4 * a * np.exp(P / 2 * (1 - a)) / ((1 + a) ** 2 - (1 - a) ** 2 * np.exp(-a * P))
print(f"permeability {K:.3e} m2, Reynolds number of a grain {u * args.grain / water.viscosity:.0f}")
print(f"slope of the pressure in the bed {slope:.3f} Pa/m (exact {exact:.3f})")
print(f"c behind the bed {c[int(0.45 / h)]:.4f} (exact {behind:.4f})")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
    for ax, field, label in ((axes[0], pressure, "pressure (Pa)"), (axes[1], c, "c / c at the inlet")):
        ax.axvspan(100 * x0, 100 * x1, color="0.9")
        ax.plot(100 * x, field, color="#0072B2")
        ax.set(xlabel="x (cm), grey: the bed", ylabel=label)
    axes[1].plot(100 * x1, behind, "o", mfc="none", color="#D55E00", label="exact, behind the bed")
    axes[1].legend(frameon=False)
    pathlib.Path("build").mkdir(exist_ok=True)
    fig.savefig("build/packed_bed.png", dpi=110)
    print("saved build/packed_bed.png")

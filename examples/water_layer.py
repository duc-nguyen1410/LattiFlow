"""A layer of water, air or glycerine heated from below, with the properties of lattiflow.materials.

    python examples/water_layer.py [--device gpu|cpu] [--fluid water|air|glycerine] [--rayleigh 2e4]
                                   [--cells 32] [--time 60]

A flat layer of the height 1 cm at 300 K is warmer at its lower plate. The script takes viscosity,
diffusivity, density and thermal expansion from the temperature, and chooses the temperature difference
for the Rayleigh number that you give. All inputs of the simulation are in SI units:

    du/dt + u.grad u = -grad p / rho + nu lap u + g beta (T - T0) e_y
    dT/dt + u.grad T = kappa lap T

T is the temperature in K, about 300, and T0 = 300 K the reference value of add_scalar(): the scheme carries
T - T0, so that the small changes of the density do not act on the 300 K.

--time is the length of the run in H / U with U = sqrt(g beta dT H). Prints the Nusselt number in the
fluid and at the plates, which agree in a steady state, and the heat flux in W/m^2, and saves
build/water_layer.png. Glycerine needs its conductivity and heat capacity: they are given below as
round values, not from a reference.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import materials, runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--fluid", choices=("water", "air", "glycerine"), default="water")
p.add_argument("--rayleigh", type=float, default=2e4)
p.add_argument("--cells", type=int, default=32, help="cells across the layer")
p.add_argument("--time", type=float, default=60.0, help="length of the run in H / U")
args = p.parse_args()

T0, H, g = 300.0, 0.01, 9.81
fluid = getattr(materials, args.fluid)(T0)
if args.fluid == "glycerine":
    fluid = materials.Fluid(**{**vars(fluid), "conductivity": 0.29, "heat_capacity": 2400.0})
nu, kappa, beta = fluid.viscosity, fluid.diffusivity, fluid.expansion
dT = args.rayleigh * nu * kappa / (g * beta * H**3)
U = (g * beta * dT * H) ** 0.5
print(f"{args.fluid} at {T0:g} K: nu = {nu:.3e} m2/s, kappa = {kappa:.3e} m2/s, Pr = {fluid.prandtl:.2f}; "
      f"temperature difference {dT:.3f} K")

sim = lf.Simulation((2 * H, H), ref_length=H, cells=args.cells, ref_velocity=U, viscosity=nu,
                    density=fluid.density, periodic=(True, False), device=args.device)
sim.set_gravity((0.0, -g))
sim.add_scalar(kappa, name="T", expansion=beta, reference=T0)
sim.set_boundary("y-", "wall", scalar=T0 + dT / 2)
sim.set_boundary("y+", "wall", scalar=T0 - dT / 2)
sim.set_scalar(lambda x, y: T0 + dT * (0.5 - y / H + 0.05 * np.cos(np.pi * x / H) * np.sin(np.pi * y / H)), "T")
runner.Runner(sim, stop_time=args.time * H / U).run()
Nu = sim.nusselt("T")
print(f"Nu = {Nu['volume']:.4f} (volume average), {Nu['wall']:.4f} (at the walls); "
      f"heat flux {Nu['wall'] * fluid.conductivity * dT / H:.2f} W/m2")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
    image = ax.imshow(sim.scalar("T").T, origin="lower", extent=(0, 200 * H, 0, 100 * H), cmap="RdYlBu_r")
    u, v = sim.velocity()
    k, x = max(1, args.cells // 12), (np.arange(u.shape[0]) + 0.5) * 100 * H / args.cells
    ax.quiver(x[::k], x[:u.shape[1]:k], u[::k, ::k].T, v[::k, ::k].T)
    ax.set(xlabel="x (cm)", ylabel="y (cm)", title=f"{args.fluid}, Ra = {args.rayleigh:g}")
    fig.colorbar(image, ax=ax, label="T (K)")
    pathlib.Path("build").mkdir(exist_ok=True)
    fig.savefig("build/water_layer.png", dpi=110)
    print("saved build/water_layer.png")

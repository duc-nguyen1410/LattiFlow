"""Water between two plates, set up and read in physical (SI) units.

    python examples/channel_physical.py [--device gpu|cpu] [--cells 32]

Two resting plates 1 mm apart; a pressure gradient of 80 Pa/m drives water
(viscosity 1e-6 m^2/s, density 1000 kg/m^3) along x. The exact steady flow is
the parabola u(y) = G y (h - y) / (2 rho nu) with 1 cm/s in the middle
(Reynolds number 10), and each plate feels the shear stress G h / 2 = 0.04 Pa.

The script gives metres, seconds and pascals to lattiflow.Simulation, which
chooses the cell size and the time step, and prints the result in SI units.
Guide: docs/units-guide.md.
"""
import argparse

import numpy as np

import lattiflow
from progress import run

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=32, help="cells across the gap")
args = p.parse_args()

h, length = 1.0e-3, 0.5e-3            # gap between the plates, simulated length (m)
nu, rho = 1.0e-6, 1000.0              # water: kinematic viscosity (m^2/s), density (kg/m^3)
G = 80.0                              # pressure gradient that drives the flow (Pa/m)
u_max = G * h ** 2 / (8 * rho * nu)   # expected speed in the middle: 0.01 m/s

sim = lattiflow.Simulation(x=(0, length), y=(0, h), length=h, cells=args.cells,
                           velocity=u_max, viscosity=nu, density=rho,
                           periodic=(True, False),      # periodic along x, plates in y
                           collision="trt", device=args.device)
bottom = sim.set_boundary("y-", "wall")                 # to read the force on this plate
sim.set_body_force(pressure_gradient=(G, 0.0))
print(sim)
print(f"Reynolds number {sim.units.reynolds:g}, cell size {sim.units.dx * 1e6:.4g} um, "
      f"time step {sim.units.dt * 1e6:.4g} us, relaxation time {sim.units.tau:.4g}")

run(sim.solver, sim.units.steps(3.0))   # 3 seconds: three diffusion times h^2 / nu

x, y = sim.coordinates()              # cell centres (m)
u = sim.velocity()[0, 0]              # x velocity across the gap (m/s)
exact = G * y * (h - y) / (2 * rho * nu)
print(f"after {sim.time:.3f} s ({sim.solver.time_step} steps):")
print(f"  largest velocity     {u.max() * 100:.4f} cm/s   (exact at the cell centres "
      f"{exact.max() * 100:.4f})")
print(f"  largest error        {np.abs(u - exact).max() / u_max:.1e} of u_max")
print(f"  flow rate            {u.sum() * sim.units.dx * 1e6:.4f} mm^2/s   "
      f"(exact {G * h ** 3 / (12 * rho * nu) * 1e6:.4f})")
stress = sim.force(bottom)[0] / length                 # N/m per metre of plate = Pa
print(f"  shear stress, plate  {stress:.5f} Pa   (exact {G * h / 2:.5f})")

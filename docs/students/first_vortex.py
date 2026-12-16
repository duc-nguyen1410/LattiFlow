import numpy as np
import lattiflow

Re = 100.0                         # Reynolds number = U L / viscosity, with U = L = 1 below
nu = 1.0 / Re                      # viscosity

sim = lattiflow.Simulation(
    (1.0, 1.0),                    # domain: a square of side L = 1, periodic in x and y
    length=1.0, cells=64,          # reference length: the side, 64 cells across it
    velocity=1.0,                  # reference velocity: the largest speed at the start
    viscosity=nu, density=1.0)
print(sim)                         # cell size, time step, relaxation time, Mach number

x, y = sim.coordinates()           # cell centres
X, Y = np.meshgrid(x, y, indexing="ij")
k = 2 * np.pi                      # one wavelength across the box
start = np.stack([-np.cos(k * X) * np.sin(k * Y), np.sin(k * X) * np.cos(k * Y)])
sim.set_velocity(start)
print(lattiflow.check(sim))        # looks at the set-up before the run

for _ in range(5):
    sim.run(time=0.25)             # in units of L / U
    exact = start * np.exp(-2 * nu * k**2 * sim.time)
    error = np.abs(sim.velocity() - exact).max() / np.abs(exact).max()
    print(f"t = {sim.time:.2f}: largest speed {np.abs(sim.velocity()).max():.4f}, "
          f"exact {np.abs(exact).max():.4f}, largest error {error:.2%}")

import numpy as np
import lattiflow as lf

Re = 150
sim = lf.Simulation(x=(-3, 13), y=(-2, 2),
    ref_length=1, ref_velocity=1, cells=32,
    viscosity=1 / Re, periodic=(False, True))
sim.set_boundary("x-", "velocity", velocity=(1, 0))
sim.set_boundary("x+", "pressure_extrapolated")
heave = lambda t: (0, 0.8 * np.cos(0.9 * t))
pitch = lambda t: 0.6 * np.cos(0.9 * t)
body = lf.circle((0, 0), 0.5) * (0.4, 1)
sim.add_geometry(body, velocity=heave,
                 angular_velocity=pitch)
sim.add_noise(velocity=0.02)
sim.run(time=60)

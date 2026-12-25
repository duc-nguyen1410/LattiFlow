import numpy as np
import lattiflow as lf

sim = lf.Simulation((4, 1), ref_length=1,
    ref_velocity=1, cells=160, viscosity=1e-3,
    periodic=(True, False))
sim.set_gravity((0, -1))
sim.add_phase_field(density=(1, 3),
                    surface_tension=2e-3)
def height(x):
    return 0.5 + 0.02 * np.sin(2.5 * np.pi * x) \
               + 0.02 * np.sin(3.5 * np.pi * x + 1)
sim.set_phase(distance=lambda x, y: y - height(x))
sim.run(time=4)

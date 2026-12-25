import numpy as np
import lattiflow as lf

sim = lf.Simulation((256, 64, 32), ref_length=32,
    ref_velocity=0.2, cells=32, viscosity=1e-4,
    density=1000, smagorinsky=0.1, collision="trt",
    periodic=(True, True, False))
sim.set_boundary("z-", "free_slip")
sim.set_boundary("z+", "free_slip",
                 stress=(0.037, 0))
sim.set_rotation(1e-4)
def drift(z):
    return 0.068 * np.exp(0.21 * (z - 32)), 0
sim.set_stokes_drift(drift)
sim.add_noise(velocity=1e-3)
sim.run(time=14400)

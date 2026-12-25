import numpy as np
import lattiflow as lf

Re, Ri = 400, 0.1
sim = lf.Simulation(x=(0, 56), y=(-7, 7),
    ref_length=1, ref_velocity=1, cells=32,
    viscosity=1 / Re, periodic=(True, False),
    background_velocity=
        lambda x, y: (np.tanh(y), 0))
for face in ("y-", "y+"):
    sim.set_boundary(face, "free_slip")
sim.add_scalar(1 / Re, scheme="weno5",
               buoyancy=(0, Ri))
sim.set_scalar(lambda x, y: np.tanh(y))
sim.add_noise(velocity=0.02)
sim.run(time=120)

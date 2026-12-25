import lattiflow as lf

Ra, Pr = 4e6, 1.0
nu = (Pr / Ra)**0.5
kappa = nu / Pr
sim = lf.Simulation((4, 1), ref_length=1,
    ref_velocity=1, cells=160, viscosity=nu,
    periodic=(True, False))
sim.add_scalar(kappa, buoyancy=(0, 1))
sim.set_body_force((0.03, 0))
sim.set_boundary("y-", "wall", scalar=1)
sim.set_boundary("y+", "wall", scalar=0)
sim.add_noise(scalars=1e-3)
sim.run(time=24)

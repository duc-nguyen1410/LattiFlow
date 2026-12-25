import lattiflow as lf

Ra, Pr, tau, R = 8e5, 7.0, 0.01, 1.25
nu = (Pr / Ra)**0.5
kappa = nu / Pr
sim = lf.Simulation((4, 1), ref_length=1,
    ref_velocity=0.4, cells=160, viscosity=nu,
    periodic=(True, False))
sim.add_scalar(kappa, buoyancy=(0, 1))
sim.add_scalar(tau * kappa, scheme="weno5",
               buoyancy=(0, -1 / R))
for i in (0, 1):
    sim.set_scalar(lambda x, y: y > 0.5, i)
sim.add_noise(scalars=1e-2)
sim.run(time=40)

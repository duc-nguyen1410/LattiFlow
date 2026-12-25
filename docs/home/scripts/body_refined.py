import lattiflow as lf

Re = 150
sim = lf.Simulation(x=(-3, 13), y=(-2, 2),
    ref_length=1, ref_velocity=1, cells=16,
    viscosity=1 / Re, periodic=(False, True),
    refine=[((-1.5, -1.2), (9, 1.2), 1),
            ((-0.9, -0.9), (1.5, 0.9), 2)])
sim.set_boundary("x-", "velocity", velocity=(1, 0))
sim.set_boundary("x+", "pressure_extrapolated")
body = lf.circle((0, 0), 0.5) * (0.4, 1)
sim.add_geometry(body, porosity=0.7,
                 permeability=3e-4)
sim.add_noise(velocity=0.02)
sim.run(time=90)

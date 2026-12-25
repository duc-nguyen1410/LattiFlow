import lattiflow as lf
import matplotlib.pyplot as plt

Ra, Pr = 1e6, 1.0                          # Rayleigh and Prandtl number
nu = (Pr / Ra)**0.5                        # viscosity
kappa = nu / Pr                            # diffusivity of the temperature

sim = lf.Simulation((4, 1), ref_length=1,  # a box 4 wide and 1 high
    ref_velocity=1, cells=80, viscosity=nu,
    periodic=(True, False))
sim.add_scalar(kappa, buoyancy=(0, 1), name="T")
sim.set_boundary("y-", "wall", scalar=1)   # warm floor
sim.set_boundary("y+", "wall", scalar=0)   # cold ceiling
sim.add_noise(scalars=1e-3)
sim.run(time=24)

plt.imshow(sim["T"].T, origin="lower")     # a NumPy array
plt.savefig("plumes.png", bbox_inches="tight")

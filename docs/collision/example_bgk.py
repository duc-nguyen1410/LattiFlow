# BGK (the default): a lid-driven cavity, Re = U N / nu = 0.1 * 128 / 0.0333 = 384.
import lattiflow as lf

sim = lf.Solver((128, 128), tau=0.6)                   # collision="bgk" is the default
lid = sim.add_boundary("wall", velocity=(0.1, 0.0))
wall = sim.add_boundary("wall")
ids = sim.geometry
ids[0, :] = ids[-1, :] = ids[:, 0] = wall              # left, right, bottom walls
ids[1:-1, -1] = lid                                    # moving lid at the top
sim.geometry = ids
sim.run(20000)
u = sim.velocity()                                     # shape (2, 128, 128)
print(sim.collision, "nu =", sim.viscosity, "max |u_x| =", abs(u[0]).max(), f"{sim.mlups:.0f} MLUPS")

# TRT on a refined grid (RefinedSolver). Needs a build whose RefinedSolver
# takes collision= (see the guide, "Refined grids"). A body-force channel of
# 32 level-0 cells, refined to level 1 next to the walls.
import numpy as np
import lattiflow

sim = lattiflow.RefinedSolver((32, 32), tau=0.8, collision="trt", trt_lambda=3 / 16)
wall = sim.add_boundary("wall")
sim.build(lambda x, y: np.where((y < 1) | (y > 31), wall, 0),   # walls: first and last row
          refine_near={wall: 1})
sim.body_force = (1e-6, 0.0)
sim.run(3000)                                                  # still developing (steady: 1.125e-3)
u = sim.velocity(0)                                             # level-0 grid, shape (2, 32, 32)
print(sim.collision, "Lambda =", sim.trt_lambda, "centre-line u_x =", float(u[0][16, 16]))

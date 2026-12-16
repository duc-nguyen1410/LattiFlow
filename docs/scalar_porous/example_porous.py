"""A porous block in a channel: Darcy-Brinkman-Forchheimer drag, and a scalar through it.

    python docs/scalar_porous/example_porous.py      # about 5 s on the CPU
"""
import numpy as np

import lattiflow as lf

nx, H, G = 200, 40, 2e-6
sim = lf.Solver((nx, H + 2), tau=0.8, collision="trt")          # TRT: walls exact for any tau
wall = sim.add_boundary("wall")
block = sim.add_porous(porosity=0.4, permeability=2.0)          # K in cells^2; Ergun F_eps
ids = np.zeros(sim.shape, np.uint8)
ids[:, 0] = ids[:, -1] = wall
ids[80:120, 1:-1] = block                                        # cells stay fluid
sim.geometry = ids
sim.body_force = (G, 0.0)                                        # acts as eps G inside the block
dye = sim.add_scalar(0.02)
sim.set_scalar(np.where(np.indices(sim.shape)[0] < 40, 1.0, 0.0), dye)
sim.run(30000)
u = sim.velocity()[0]
print(f"flow rate per unit depth: clear fluid {u[40, 1:-1].sum():.4e}, "
      f"in the block {u[100, 1:-1].sum():.4e} (superficial velocity)")
print(f"centre-line u: clear {u[40, H // 2]:.3e}, block {u[100, H // 2]:.3e}")
print(f"dye total {sim.total_scalar(dye):.3f} (start {40 * H:.0f}: periodic in x, conserved)")

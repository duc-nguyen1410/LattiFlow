"""Two passive scalars in a channel: a dye from the inlet and heat from a warm wall.

    python docs/scalar_porous/example_scalar.py      # about 5 s on the CPU
"""
import numpy as np

import lattiflow as lf

nx, H, U = 240, 40, 0.05
sim = lf.Solver((nx, H + 2), tau=0.8)                           # D2Q9 flow; scalars use D2Q5
dye = sim.add_scalar(diffusivity=0.01)                          # scalar 0
heat = sim.add_scalar(diffusivity=0.05)                         # scalar 1
inlet = sim.add_boundary("velocity", velocity=(U, 0), scalar=[1.0, 0.0])   # dye 1, cold
outlet = sim.add_boundary("pressure_extrapolated")              # both scalars flow out
warm = sim.add_boundary("wall", scalar=[None, 1.0])             # dye: insulated, heat: held at 1
wall = sim.add_boundary("wall")                                 # insulated for both
ids = np.zeros(sim.shape, np.uint8)
ids[:, 0], ids[:, -1] = warm, wall
ids[0, 1:-1], ids[-1, 1:-1] = inlet, outlet
sim.geometry = ids
sim.set_uniform(1.0, (U, 0))
print(f"Peclet numbers U H / D: dye {U * H / 0.01:.0f}, heat {U * H / 0.05:.0f}")
sim.run(2400)                                                   # the dye front has travelled U t = 120 cells
c = sim.scalar(dye)
print("dye after 2400 steps, mean over the channel at x = 60, 120, 180:",
      " ".join(f"{c[x, 1:-1].mean():.3f}" for x in (60, 120, 180)))
sim.run(17600)                                                  # 20000 steps in all: steady
T = sim.scalar(heat)
print(f"temperature at the outlet, lower / upper half: "
      f"{T[-2, 1:H // 2 + 1].mean():.3f} / {T[-2, H // 2 + 1:-1].mean():.3f}")

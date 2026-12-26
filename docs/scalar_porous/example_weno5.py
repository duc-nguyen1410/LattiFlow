"""A sharp blob of dye carried around a periodic box until it is back in place, at a cell
Peclet number of about 600: the lattice scalar and two finite-volume scalars side by side.

    python docs/scalar_porous/example_weno5.py       # about 10 s on the CPU
"""
import numpy as np

import lattiflow as lf

N, U = 128, 0.05                          # cells per side, lattice speed along x
D = 1.0 / 70000 * U * N                   # kappa = 1/70000 in units of box and crossing time
sim = lf.Solver((N, N), tau=0.5 + 3 * 0.01 * U * N)
sim.set_uniform(1.0, (U, 0.5 * U))        # flow (1, 0.5): back in place after 2 crossings
lat = sim.add_scalar(D)                   # D2Q5 populations
weno5 = sim.add_scalar(D, scheme="weno5") # one value per cell, WENO5-Z face values
fv = sim.add_scalar(D, scheme="fv")       # the same with a limiter: no value outside [0, 1]
x, y = (np.indices(sim.shape) + 0.5) / N
blob = 0.5 * (1 - np.tanh((np.hypot(x - 0.5, y - 0.3) - 0.15) / 0.015))
for i in (lat, weno5, fv):
    sim.set_scalar(blob, i)
sim.run(int(2 * N / U))
for name, i in (("lattice", lat), ("weno5", weno5), ("fv", fv)):
    c = sim.scalar(i)
    err = np.sqrt(np.mean((c - blob) ** 2) / np.mean(blob ** 2))
    print(f"{name:8s} min {c.min():+.2e}  max {c.max():.4f}  "
          f"difference from the start {err:.3f}  total {sim.total_scalar(i):.6f}")
print(f"start    total {blob.sum():.6f}  (the exact solution is the start, smoothed by "
      f"diffusion over sqrt(2 kappa t) = {np.sqrt(4 / 70000) * N:.2f} cells)")

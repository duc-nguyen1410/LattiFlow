"""How fast a grid-scale (checkerboard) scalar pattern decays, against tau_s.

    python docs/scalar_porous/checkerboard.py      # a second on the CPU

Fluid at rest, periodic 16 x 16 box (D2Q5) and 16^3 (D3Q7), C = 1 + 0.01 (-1)^(x+y(+z)).
For a smooth mode of wavenumber k the amplitude decays like exp(-D k^2 t);
for the checkerboard (k = pi in every direction) the continuum rate would be
D d pi^2 per step, i.e. it should vanish in a step or two. Prints the
amplitude after 1, 10 and 100 steps, and the mean decay factor per step
over steps 10..100.
"""
import numpy as np

import lattiflow

lattiflow.initialize(num_threads=8)
for shape in ((16, 16), (16, 16, 16)):
    lat = "D2Q5" if len(shape) == 2 else "D3Q7"
    cs2 = 1 / 3 if len(shape) == 2 else 1 / 4
    sign = (-1.0) ** np.indices(shape).sum(axis=0)
    for tau_s in (0.51, 0.55, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0):
        sim = lattiflow.Solver(shape, tau=0.8, device="cpu")
        sim.add_scalar(cs2 * (tau_s - 0.5))
        sim.set_scalar(1 + 0.01 * sign)
        amp = []
        for n in (1, 9, 90):
            sim.run(n)
            amp.append(abs(np.mean((sim.scalar() - 1) * sign)) / 0.01)
        rate = (amp[2] / amp[1]) ** (1 / 90) if amp[1] > 0 else 0.0
        print(f"{lat} tau_s = {tau_s:4.2f}: amplitude after 1, 10, 100 steps "
              f"{amp[0]:.2e} {amp[1]:.2e} {amp[2]:.2e}; factor per step {rate:.3f}")

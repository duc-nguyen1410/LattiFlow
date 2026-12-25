"""Which scheme for which diffusivity: a sharp blob of dye carried twice around a periodic box
of 128 x 128 cells, for diffusivities from 0.03 to 0.0001 in lattice units. The exact solution
is known: the same blob, smoothed by diffusion. "bounds" is "weno5" with bounds=(0, 1).

    python docs/scalar_porous/which_scheme.py       # about 45 s on 8 CPU threads
"""
import numpy as np

import lattiflow as lf

N, U = 128, 0.05                          # cells per side, lattice speed along x
STEPS = int(2 * N / U)                    # flow (1, 0.5): back in place after 2 crossings
x, y = (np.indices((N, N)) + 0.5) / N
blob = 0.5 * (1 - np.tanh((np.hypot(x - 0.5, y - 0.3) - 0.15) / 0.015))
k = 2 * np.pi * np.fft.fftfreq(N)         # wavenumbers per cell
SCHEMES = {"lattice": {}, "weno5": {"scheme": "weno5"},
           "bounds": {"scheme": "weno5", "bounds": (0, 1)}, "fv": {"scheme": "fv"}}

print("cell Peclet        D | " + " | ".join(f"{s:>7s}: error  lowest" for s in SCHEMES))
for D in (3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4):
    decay = np.exp(-D * (k[:, None] ** 2 + k ** 2) * STEPS)
    exact = np.fft.ifft2(np.fft.fft2(blob) * decay).real
    sim = lf.Solver((N, N), tau=0.7)
    sim.set_uniform(1.0, (U, 0.5 * U))
    for options in SCHEMES.values():
        sim.set_scalar(blob, sim.add_scalar(D, **options))
    sim.run(STEPS)
    row = f"{np.hypot(U, U / 2) / D:11.1f} {D:8.0e}"
    for i in range(len(SCHEMES)):
        c = sim.scalar(i)
        error = np.sqrt(np.mean((c - exact) ** 2) / np.mean(exact ** 2))
        row += f" | {100 * error:12.2f} % {c.min():+7.4f}"
    print(row)

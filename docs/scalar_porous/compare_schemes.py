"""Zalesak's disc (a slotted disc of 1 in 0) after one turn of a solid rotation, without diffusion:
the finite-volume schemes side by side, those that leave [0, 1] also with bounds=(0, 1).

    python docs/scalar_porous/compare_schemes.py       # about a minute on the CPU
"""
import numpy as np

import lattiflow as lf

CASES = [(name, None) for name in ("fv", "fv-minmod", "weno5", "fv-upwind3", "fv-upwind1", "fv-centered2")]
CASES += [(name, (0, 1)) for name in ("weno5", "fv-upwind3", "fv-centered2")]
for n in (50, 100):                              # cells per side
    x, y = np.indices((n, n)) + 0.5 - n / 2      # from the axis of the rotation
    r = np.linspace(1e-6, n, 4001)               # speed: solid rotation, at rest near the sides
    u = 0.1 * np.where(r < 0.4 * n, r / (0.4 * n), np.clip((0.5 * n - r) / (0.1 * n), 0, 1))
    pressure = np.cumsum(3 * u**2 / r) * r[1]    # balances the centrifugal force
    rho = 1 + np.interp(np.hypot(x, y), r, pressure)
    turning = np.interp(np.hypot(x, y), r, u / r)
    slot = (np.abs(x) < 0.03 * n) & (y < 0.32 * n)
    disc = ((np.hypot(x, y - 0.25 * n) < 0.15 * n) & ~slot) * 1.0
    for scheme, bounds in CASES:
        sim = lf.Solver((n, n), tau=0.6)
        sim.add_scalar(1e-9, scheme=scheme, bounds=bounds)
        sim.set_scalar(disc)
        outside = 0.0
        for _ in range(round(2 * np.pi * 0.4 * n / 0.1 / 20)):    # one turn
            sim.set_fields(rho, np.stack([-turning * y, turning * x]))    # it would decay
            sim.run(20)
            c = sim.scalar()
            outside = max(outside, -c.min(), c.max() - 1)
        name = scheme + (", bounds" if bounds else "")
        print(f"{n:3d} cells  {name:20s}  error {np.abs(c - disc).sum() / disc.sum():.2f}  "
              f"outside [0, 1] by {outside:.0e}")

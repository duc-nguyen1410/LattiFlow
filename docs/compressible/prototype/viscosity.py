"""Shear viscosity at theta != 1: why the correction term psi is needed
(docs/compressible/design.md, section 4.0).

    python viscosity.py    # a few seconds; prints a table and writes viscosity.csv

A small shear wave (amplitude 1e-3) on a periodic 32 x 32 grid, fluid at rest,
decays as exp(-nu k^2 t). Two orientations: velocity along x varying in y
(only the shear stress Pi_xy acts) and the same wave turned by 45 degrees
(the normal stresses Pi_xx - Pi_yy act; these see the missing third-order
moments Q_xxx, Q_yyy of D2Q9). Measured nu / (mu / rho), after 200 steps,
mu = 0.01, sigma = 1 (pure projection) and sigma = 0.5.
Without psi the 45-degree wave decays far too fast when theta != 1.
"""
import csv

import numpy as np

from common import HERE
from hybrid import Hybrid, CS2

N, STEPS, MU, AMP = 32, 200, 0.01, 1e-3


def nu_ratio(theta, angle, sigma, psi_on):
    x = np.arange(N)[:, None] + 0.5
    y = np.arange(N)[None, :] + 0.5
    if angle == 0:
        ph = 2 * np.pi * y / N + 0 * x
        ex, ey, k2 = (1.0, 0.0), None, (2 * np.pi / N) ** 2
    else:
        ph = 2 * np.pi * (x + y) / N
        ex, k2 = (np.sqrt(0.5), -np.sqrt(0.5)), 2 * (2 * np.pi / N) ** 2
    a = AMP * np.sin(ph)
    rho = np.ones_like(ph)
    sim = Hybrid(rho, a * ex[0], a * ex[1], theta * CS2 * rho, mu=MU, sigma=sigma)
    sim.psi_on = psi_on
    sim.trace_fix = psi_on
    sim.run(STEPS)
    w = sim.ux * ex[0] + sim.uy * ex[1]
    amp = np.abs(2 * np.mean(w * np.exp(-1j * ph)))
    return -np.log(amp / AMP) / (STEPS * k2) / MU


def main():
    rows = []
    for theta in (1.0, 0.5):
        for angle in (0, 45):
            for sigma in (1.0, 0.5):
                for psi_on in (True, False):
                    r = nu_ratio(theta, angle, sigma, psi_on)
                    rows.append((theta, angle, sigma, int(psi_on), r))
                    print(f"theta {theta}, {angle:2d} deg, sigma {sigma}, psi {'on ' if psi_on else 'off'}:"
                          f" nu / nu_set = {r:.3f}")
    with open(HERE / "viscosity.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["theta", "angle_deg", "sigma", "psi_on", "nu_measured_over_set"])
        w.writerows(rows)


if __name__ == "__main__":
    main()

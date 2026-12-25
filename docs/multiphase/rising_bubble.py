"""2D rising bubble benchmark of Hysing et al. (2009, Int. J. Numer. Meth. Fluids 60, 1259):
domain 1 x 2, bubble radius 0.25 at (0.5, 0.5), no-slip top and bottom; the sides are
periodic here, which for this symmetric flow equals their free-slip sides.
  case 1: rho 1000 / 100, mu 10 / 1,   g 0.98, sigma 24.5  (Re 35, Eo 10)
  case 2: rho 1000 / 1,   mu 10 / 0.1, g 0.98, sigma 1.96  (Re 35, Eo 125)
Reference (their Tables V and XVI): case 1 Vc,max = 0.2417 at t = 0.921, yc(3) = 1.081;
case 2 Vc,max1 = 0.250-0.252 at t = 0.73, yc(3) = 1.125-1.138.
Bubble = cells with phi < 1/2; yc, Vc = mean height and vertical velocity over them.
Gravity: "full" = rho g with the full hydrostatic start, "reduced" = (rho - rho1) g
(body force +rho1 g) with its hydrostatic start.
This script starts from the hydrostatic pressure of each column of cells, and case 2 comes out
wrong with it (multiphase guide, section 6.4). examples/rising_bubble.py has the start pressure
that reproduces both cases.
Usage: python rising_bubble.py [case] [N] [T steps per unit] [device] [collision] [full|reduced] [rho2] [W] [M]"""
import sys
import time
import numpy as np
import lattiflow as lf

case = int(sys.argv[1]) if len(sys.argv) > 1 else 1
N = int(sys.argv[2]) if len(sys.argv) > 2 else 128
T = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
dev = sys.argv[4] if len(sys.argv) > 4 else "auto"
coll = sys.argv[5] if len(sys.argv) > 5 else "bgk"
mode = sys.argv[6] if len(sys.argv) > 6 else "full"
rho1, rho2, mu1, mu2, g, sigma = {1: (1000, 100, 10, 1, 0.98, 24.5),
                                  2: (1000, 1, 10, 0.1, 0.98, 1.96)}[case]
if len(sys.argv) > 7:                # diagnostics: other bubble density, same mu2
    rho2 = float(sys.argv[7])
W = float(sys.argv[8]) if len(sys.argv) > 8 else 4.0
M = float(sys.argv[9]) if len(sys.argv) > 9 else 0.02
s = 1.0 / rho2                       # density scale: bubble density 1 in lattice units
nu = lambda mu, rho: mu / rho * N * N / T
sim = lf.Solver((N, 2 * N + 2), device=dev, collision=coll, precision="double")
w = sim.add_boundary("wall")
ids = np.zeros(sim.shape, np.uint8)
ids[:, 0] = ids[:, -1] = w
sim.geometry = ids
sim.add_phase_field(rho2 * s, rho1 * s, nu(mu2, rho2), nu(mu1, rho1),
                    sigma * s * N**3 / T**2, W, M)
x, y = np.meshgrid((np.arange(N) + 0.5) / N, (np.arange(2 * N + 2) - 0.5) / N, indexing="ij")
phi0 = 0.5 + 0.5 * np.tanh(2 * (np.hypot(x - 0.5, y - 0.5) - 0.25) * N / W)
sim.gravity = (0, -g * N / T**2)
rho = s * (rho2 + phi0 * (rho1 - rho2))
ref = rho1 * s if mode == "reduced" else 0.0
sim.body_force = (0, ref * g * N / T**2)
if mode == "reduced":
    # inside the bubble p - p_hydrostatic(heavy) = rho1 g (y - yc): the bubble is weightless
    p0 = (1 - phi0) * rho1 * s * g * N / T**2 * (y - 0.5) * N
else:
    p0 = -g * N / T**2 * np.cumsum(rho, axis=1)  # column-wise hydrostatic
sim.set_phase(phi0, p0)
print(f"case {case}: N={N}, T={T}, nu = {nu(mu2, rho2):.4f} / {nu(mu1, rho1):.4f}, "
      f"tau min {3 * min(nu(mu2, rho2), nu(mu1, rho1)) + 0.5:.3f}")
rows, t0 = [], time.time()
every = T // 100
for k in range(301):
    phi = sim.phase()
    if not np.isfinite(phi).all():
        print("unstable at t =", k / 100); sys.exit(1)
    b = (phi < 0.5) & (ids == 0)
    v = sim.velocity()[1]
    rows.append((k / 100, y[b].mean(), v[b].mean() * T / N))
    if k < 300:
        sim.run(every)
rows = np.array(rows)
np.savetxt(f"bubble_case{case}_N{N}_T{T}_{coll}_{mode}_r{rho1 / rho2:g}.csv", rows, delimiter=",",
           header="t,yc,Vc", comments="")
i = np.argmax(rows[:, 2] * (rows[:, 0] < 1.3))
print(f"  {300 * every} steps in {time.time() - t0:.0f}s")
print(f"  Vc,max = {rows[i, 2]:.4f} at t = {rows[i, 0]:.2f};  yc(3) = {rows[-1, 1]:.4f}")

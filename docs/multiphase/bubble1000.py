"""Rising bubble at density ratio 1000, case A1 of Begmohammadi et al. (2020, PRE 102,
023305, Table IX): D = 100, Bo = 32.2, nu_h = 0.025, nu_l = 0.25, g = 4e-6, W = 5, M = 0.03,
periodic in both directions (their half domain 200 x 800 with a symmetry line; here the
full width 400 x 800). Buoyancy (rho - rho_h) g; start: p = 0 outside the bubble and
rho_h g (y - yc) inside (the bubble is weightless). Prints the rise velocity and the
Reynolds number Re = U D / nu_h, saves the final phi.
Usage: python bubble1000.py [t*_end] [device] [collision] [walls: 0/1, no-slip top and bottom]   (t* = t / sqrt(D / g))"""
import sys
import time
import numpy as np
import lattiflow as lf

t_end = float(sys.argv[1]) if len(sys.argv) > 1 else 7.5
dev = sys.argv[2] if len(sys.argv) > 2 else "auto"
coll = sys.argv[3] if len(sys.argv) > 3 else "bgk"
walls = len(sys.argv) > 4 and sys.argv[4] == "1"
D, Bo, nuh, nul, g, ratio = 100, 32.2, 0.025, 0.25, 4e-6, 1000.0
sigma = g * ratio * D * D / Bo
nx, ny = 4 * D, 8 * D
sim = lf.Solver((nx, ny), device=dev, collision=coll, precision="double")
if walls:
    ids = np.zeros((nx, ny), np.uint8)
    ids[:, 0] = ids[:, -1] = sim.add_boundary("wall")
    sim.geometry = ids
sim.add_phase_field(1.0, ratio, nul, nuh, sigma, 5.0, 0.03)
x, y = np.meshgrid(np.arange(nx) + 0.5, np.arange(ny) + 0.5, indexing="ij")
yc0 = 1.5 * D
phi0 = 0.5 + 0.5 * np.tanh(2 * (np.hypot(x - nx / 2, y - yc0) - D / 2) / 5.0)
sim.gravity = (0, -g)
sim.body_force = (0, ratio * g)          # buoyancy (rho - rho_h) g
sim.set_phase(phi0, (1 - phi0) * (ratio * g * (y - yc0) + sigma / (D / 2)))
T = np.sqrt(D / g)
rows, t0 = [], time.time()
every = int(T / 20)
for k in range(int(t_end * 20) + 1):
    phi = sim.phase()
    if not np.isfinite(phi).all():
        print(f"unstable at t* = {k / 20}"); break
    b = (phi < 0.5) if not walls else (phi < 0.5) & (ids == 0)
    rows.append((k / 20, y[b].mean(), sim.velocity()[1][b].mean(), b.sum() / (np.pi * D * D / 4)))
    sim.run(every)
rows = np.array(rows)
np.savetxt(f"bubble1000_A1_{coll}{'_walls' if walls else ''}.csv", rows, delimiter=",", header="t_star,yc,v_bubble,area_ratio",
           comments="")
np.save(f"bubble1000_A1_{coll}{'_walls' if walls else ''}_phi.npy", sim.phase().astype(np.float32))
vrise = np.polyfit(rows[-20:, 0] * T, rows[-20:, 1], 1)[0]
print(f"{len(rows) * every} steps in {time.time() - t0:.0f}s; last t* = {rows[-1, 0]}")
print(f"  rise velocity (last t* = 1): d yc/dt = {vrise:.4e}, mean v in bubble = "
      f"{rows[-20:, 2].mean():.4e}; Re = U D / nu_h = {vrise * D / nuh:.1f}; "
      f"bubble area / initial = {rows[-1, 3]:.3f}")

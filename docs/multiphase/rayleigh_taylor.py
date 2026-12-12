"""Single-mode Rayleigh-Taylor instability, 2D (He, Chen & Zhang 1999 setup):
domain L x 4L, walls at bottom and top, periodic in x, heavy fluid on top,
interface y = 2L + 0.1 L cos(2 pi x / L), At = (rhoH - rhoL)/(rhoH + rhoL),
Re = sqrt(g L) L / nu (equal kinematic viscosities), time t* = t / sqrt(L / g).
Records the bubble front (x = 0, light fluid rising) and the spike tip
(x = L/2, heavy fluid falling), and compares with
  - linear theory, early growth rate n = sqrt(At g k + nu^2 k^4) - nu k^2
  - Goncharov (2002) terminal bubble velocity, 2D: sqrt(2 At g / ((1 + At) 3 k))
The fluid starts at rest with the hydrostatic pressure; velocities are linear fits
over one t*.
The linear growth rate n is a least-squares fit of a = a0 cosh(n t) (growth from rest)
while a < 5 a0 (use a small amplitude a0, e.g. 0.01).
Usage: python rayleigh_taylor.py [L] [Re] [At] [t*_end] [device] [collision] [a0/L]"""
import sys
import time
import numpy as np
import lattiflow as lf

L = int(sys.argv[1]) if len(sys.argv) > 1 else 128
Re = float(sys.argv[2]) if len(sys.argv) > 2 else 256.0
At = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
t_end = float(sys.argv[4]) if len(sys.argv) > 4 else 5.0
dev = sys.argv[5] if len(sys.argv) > 5 else "auto"
coll = sys.argv[6] if len(sys.argv) > 6 else "bgk"
amp = float(sys.argv[7]) if len(sys.argv) > 7 else 0.1
U = 0.04                       # sqrt(g L), lattice units
g = U**2 / L
nu = U * L / Re
rhoL = 1.0
rhoH = rhoL * (1 + At) / (1 - At)
W, Pe = 4.0, 1000.0
M = U * L / Pe
sigma = 5e-5 * L / 256        # weak surface tension (as in Li et al. 2025 for L = 256)
nx, ny = L, 4 * L + 2         # + one wall row at the bottom and the top
sim = lf.Solver((nx, ny), device=dev, collision=coll, precision="double")
w = sim.add_boundary("wall")
ids = np.zeros((nx, ny), np.uint8)
ids[:, 0] = ids[:, -1] = w
sim.geometry = ids
sim.add_phase_field(rhoL, rhoH, nu, nu, sigma, W, M)
x, y = np.meshgrid(np.arange(nx) + 0.5, np.arange(ny) - 0.5, indexing="ij")  # y = 0 at the bottom wall
yi = 2 * L + amp * L * np.cos(2 * np.pi * x / L)
phi0 = 0.5 + 0.5 * np.tanh(2 * (y - yi) / W)
sim.set_phase(phi0, -g * np.cumsum(rhoL + phi0 * (rhoH - rhoL), axis=1))  # hydrostatic start
sim.gravity = (0, -g)

T = np.sqrt(L / g)
def fronts(phi):
    """Height (in L) of phi = 1/2 in the columns x = 0 (bubble) and x = L/2 (spike),
    by linear interpolation; bubble: top crossing, spike: bottom crossing."""
    out = []
    for col, pick in ((0, -1), (L // 2, 0)):
        c = 0.5 * (phi[col] + phi[col - 1]) if col == 0 else 0.5 * (phi[col] + phi[col - 1])
        c = c[1:-1]
        yc = np.arange(1, ny - 1) - 0.5
        s = np.where(np.diff(np.sign(c - 0.5)) != 0)[0]
        if len(s) == 0:
            out.append(np.nan); continue
        k = s[pick]
        out.append((yc[k] + (0.5 - c[k]) / (c[k + 1] - c[k])) / L)
    return out

rows = []
every = max(1, int(round(0.05 * T)))
nsteps = int(t_end * T)
t0 = time.time()
step = 0
while step <= nsteps:
    phi = sim.phase()
    if not np.isfinite(phi).all():
        print("unstable at t* =", step / T); break
    rows.append([step / T, step / (T / np.sqrt(At)), *fronts(phi), phi[:, 1:-1].sum()])
    sim.run(every)
    step += every
rows = np.array(rows)
tag = f"L{L}_Re{Re:g}_At{At:g}_a{amp:g}_{coll}"
np.savetxt(f"rt_{tag}.csv", rows, delimiter=",",
           header="t_star,t_star_At,y_bubble_over_L,y_spike_over_L,phi_total", comments="")
np.save(f"rt_{tag}_phi.npy", sim.phase().astype(np.float32))
k = 2 * np.pi / L
n_lin = np.sqrt(At * g * k + nu**2 * k**4) - nu * k**2
# growth rate of the amplitude a = (y_b - y_s)/2 in the early (linear) stage
a = 0.5 * (rows[:, 2] - rows[:, 3]) * L
a0 = amp * L
early = np.cumsum(a > 5 * a0) == 0
ns = np.linspace(0.2, 2, 3601) * n_lin
n_num = ns[np.argmin([np.sum((np.log(a[early] / a0) - np.log(np.cosh(q * rows[early, 0] * T)))**2)
                      for q in ns])]
vb_gon = np.sqrt(2 * At * g / ((1 + At) * 3 * k))


def vel(col, t):
    """Front velocity (lattice units) from a linear fit over t* in [t - 0.5, t + 0.5]."""
    m = np.abs(rows[:, 0] - t) <= 0.5
    return np.polyfit(rows[m, 0] * T, rows[m, col] * L, 1)[0]


print(f"{tag}: {nsteps} steps in {time.time() - t0:.0f}s; phi total drift {rows[-1, 4] / rows[0, 4] - 1:.1e}")
print(f"  linear growth rate: numerical {n_num:.4e}, theory {n_lin:.4e} ({100*(n_num/n_lin-1):+.1f}%)")
print(f"  bubble velocity at t*=2,3,4: " + ", ".join(
    f"{vel(2, t) / vb_gon:.3f}" for t in (2, 3, 4) if t + 0.5 <= rows[-1, 0]) + " x Goncharov")
print(f"  (Goncharov 2D: v_b = {vb_gon / U:.4f} sqrt(gL))")
for t in (1, 2, 3, 4, 5):
    if t <= rows[-1, 0]:
        print(f"  t*={t}: bubble y/L={np.interp(t, rows[:, 0], rows[:, 2]):.3f} "
              f"spike y/L={np.interp(t, rows[:, 0], rows[:, 3]):.3f}")

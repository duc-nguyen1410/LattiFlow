"""Checks of the boundary catalogue (docs/boundaries/boundary-guide.md).

    python docs/boundaries/boundary_check.py [--device cpu|gpu]   # about 1 min on a CPU

1. Free slip: a half channel (no-slip bottom, free-slip top) against the full
   channel and the exact parabola.
2. Partial slip: force-driven channel against the exact Navier-slip profile
   u = F/(2 nu) [(y - y0)(y1 - y) + H l_s] for l_s = 0, 1, 4, 16 (TRT and BGK).
3. Parabolic inlet profile into a zero-gradient outlet: flux at every section,
   profile at the outlet.
4. Time-varying inlet amplitude a(t) = 1 + 0.5 sin(2 pi t / T): flux next to
   the inlet against a(t) Q.
5. Pressure inlet: two pressure faces drive Poiseuille flow (flux constancy,
   Hagen-Poiseuille with the measured pressure gradient).
6. Scalar walls: fixed flux q and Robin h (C_inf - C_wall) against the exact
   steady linear profiles.
Prints the numbers (saved in boundary_check.txt) and saves boundary_check.png.
"""
import argparse
import pathlib

import numpy as np

import lattiflow

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="cpu")
args = p.parse_args()
DEV = args.device


def slab(bottom, top, H, collision="bgk", **kw):
    s = lattiflow.Solver((4, H + 2), tau=0.8, device=DEV, precision="double",
                         collision=collision)
    b, t = s.add_boundary(bottom, **kw), s.add_boundary(top, **kw)
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0], ids[:, -1] = b, t
    s.geometry = ids
    return s


# 1. free slip ----------------------------------------------------------------
H, Umax = 16, 0.01
half, full = slab("wall", "free_slip", H), slab("wall", "wall", 2 * H)
nu = half.viscosity
F = 8 * nu * Umax / (2 * H) ** 2
for s in (half, full):
    s.body_force = (F, 0)
    s.run(25000)
y = np.arange(1, H + 1)
uh, uf = half.velocity()[0, 1, 1:-1], full.velocity()[0, 1, 1:H + 1]
ex = F / (2 * nu) * (y - 0.5) * (2 * H + 0.5 - y)
print(f"1. free slip: max |u_half - u_full| / U = {np.abs(uh - uf).max() / Umax:.1e}, "
      f"max |u_half - exact| / U = {np.abs(uh - ex).max() / Umax:.1e}")

# 2. partial slip ---------------------------------------------------------------
H = 32
slip = {}
for collision in ("trt", "bgk"):
    for ls in (0.0, 1.0, 4.0, 16.0):
        s = slab("partial_slip", "partial_slip", H, collision=collision, slip_length=ls)
        nu = s.viscosity
        F = 8 * nu * Umax / H**2
        y = np.arange(1, H + 1)
        ex = F / (2 * nu) * ((y - 0.5) * (H + 0.5 - y) + H * ls)
        u0 = np.zeros((2,) + s.shape)
        u0[0, :, 1:-1] = ex
        s.set_fields(np.ones(s.shape), u0)
        s.body_force = (F, 0)
        s.run(20000)
        u = s.velocity()[0, 1, 1:-1]
        # slip length measured from the profile: fit u = a + b (y - y0)(y1 - y)
        A = np.stack([np.ones(H), (y - 0.5) * (H + 0.5 - y)], 1)
        a, b = np.linalg.lstsq(A, u, rcond=None)[0]
        slip[collision, ls] = (y, u, ex)
        print(f"2. partial slip {collision.upper()} l_s = {ls:4.1f}: "
              f"max |u - exact| / u_centre = {np.abs(u - ex).max() / ex[H // 2]:.1e}, "
              f"measured l_s = u_wall / (du/dn) = {a / (b * H):.3f}")


# 3-4. inlet profile, zero-gradient outlet, varying amplitude --------------------------
def duct(nx, H, U, amplitude=1.0):
    s = lattiflow.Solver((nx, H + 2), tau=0.8, device=DEV, precision="double")
    par = lambda x, y: (np.clip(4 * U * (y - 1) * (H + 1 - y) / H**2, 0, None), 0 * y)  # noqa
    wall = s.add_boundary("wall")
    inlet = s.add_boundary("velocity", velocity=par, amplitude=amplitude)
    outlet = s.add_boundary("zero_gradient")
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    ids[0, 1:-1], ids[-1, 1:-1] = inlet, outlet
    s.geometry = ids
    y = np.arange(1, H + 1)
    return s, 4 * U * (y - 0.5) * (H + 0.5 - y) / H**2


nx, H, U = 96, 16, 0.04
s, prof = duct(nx, H, U)
s.run(20000)
u = s.velocity()[0, :, 1:-1]
q = u[1:-1].sum(axis=1)
print(f"3. parabolic inlet -> zero-gradient outlet: max |Q(x) / Q_in - 1| = "
      f"{np.abs(q / prof.sum() - 1).max():.1e}, outlet profile max error / U = "
      f"{np.abs(u[-2] - prof).max() / U:.1e}")
duct_u = u

T = 2000
amp = lambda t: 1 + 0.5 * np.sin(2 * np.pi * t / T)  # noqa: E731
s, prof = duct(48, H, U, amplitude=amp)
s.run(T)
ts, qs = [], []
for _ in range(T // 25):
    s.run(25)
    ts.append(s.time_step)
    qs.append(s.velocity()[0, 1, 1:-1].sum() / prof.sum())
ts, qs = np.array(ts), np.array(qs)
print(f"4. varying amplitude: max |Q(x = 1, t) / Q_in - a(t)| = "
      f"{np.abs(qs - amp(ts - 1)).max():.1e}")

# 5. pressure inlet ------------------------------------------------------------
nx, H = 64, 16
s = lattiflow.Solver((nx, H + 2), tau=0.8, device=DEV, precision="double")
wall, pin, pout = (s.add_boundary("wall"), s.add_boundary("pressure", density=1.003),
                   s.add_boundary("pressure", density=1.0))
ids = np.zeros(s.shape, np.uint8)
ids[:, 0] = ids[:, -1] = wall
ids[0, 1:-1], ids[-1, 1:-1] = pin, pout
s.geometry = ids
s.run(30000)
u, rho = s.velocity()[0], s.density()
q = u[1:-1, 1:-1].sum(axis=1)
G = -(rho[3 * nx // 4, H // 2] - rho[nx // 4, H // 2]) / 3 / (nx // 2)
y = np.arange(1, H + 1)
ex = G / (2 * s.viscosity * rho[nx // 2, 1:-1]) * (y - 0.5) * (H + 0.5 - y)
print(f"5. pressure inlet: max |Q(x) / Q(1) - 1| = {np.abs(q / q[0] - 1).max():.1e}, "
      f"mid profile vs Hagen-Poiseuille max error / u_max = "
      f"{np.abs(u[nx // 2, 1:-1] - ex).max() / ex.max():.1e}")

# 6. scalar fixed flux and Robin --------------------------------------------------
H, D, C1 = 32, 0.1, 1.0
scal = {}
for name, kw, q in (("flux q = 2e-3", dict(scalar=2e-3, scalar_bc="flux"), 2e-3),
                    ("Robin h = 0.01, C_inf = 3", dict(scalar=3.0, scalar_bc="robin",
                                                       scalar_transfer=0.01),
                     0.01 * 2 / (1 + 0.01 * H / D)),
                    ("Robin h = 1, C_inf = 3", dict(scalar=3.0, scalar_bc="robin",
                                                    scalar_transfer=1.0),
                     1.0 * 2 / (1 + 1.0 * H / D))):
    s = lattiflow.Solver((4, H + 2), tau=0.8, device=DEV, precision="double")
    b, t = s.add_boundary("wall", **kw), s.add_boundary("wall", scalar=C1)
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0], ids[:, -1] = b, t
    s.geometry = ids
    s.add_scalar(D)
    s.run(int(6 * H * H / D))
    y = np.arange(1, H + 1)
    c, ex = s.scalar()[1, 1:-1], C1 + q / D * (H + 0.5 - y)
    scal[name] = (y, c, ex)
    print(f"6. scalar {name}: max |C - exact| / (q H / D) = "
          f"{np.abs(c - ex).max() / (q * H / D):.1e}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for ls in (0.0, 1.0, 4.0, 16.0):
    y, u, ex = slip["trt", ls]
    ax[0].plot(ex / Umax, y, "k-", lw=0.8)
    ax[0].plot(u / Umax, y, "o", ms=3, label=f"$l_s$ = {ls:g}")
ax[0].set_xlabel(r"$u / u_{max,\,no-slip}$")
ax[0].set_ylabel("y (cells)")
ax[0].set_title("partial slip (TRT): symbols LBM, lines exact", fontsize=9)
ax[0].legend(fontsize=8)
ax[1].plot(ts, amp(ts - 1), "k-", lw=0.8, label="a(t)")
ax[1].plot(ts, qs, "o", ms=3, label=r"$Q(x = 1) / Q_{in}$")
ax[1].set_xlabel("time step")
ax[1].set_title("time-varying parabolic inlet", fontsize=9)
ax[1].legend(fontsize=8)
for name, (y, c, ex) in scal.items():
    ax[2].plot(ex, y, "k-", lw=0.8)
    ax[2].plot(c, y, "o", ms=3, label=name)
ax[2].set_xlabel("C")
ax[2].set_ylabel("y (cells), value C = 1 on top")
ax[2].set_title("scalar walls at the bottom: symbols LBM, lines exact", fontsize=9)
ax[2].legend(fontsize=8)
fig.tight_layout()
out = pathlib.Path(__file__).with_suffix(".png")
fig.savefig(out, dpi=120)
print("saved", out)

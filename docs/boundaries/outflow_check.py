"""Quick before/after check of the convective outflow and the moving-wall density.

    python docs/boundaries/outflow_check.py [--device cpu|gpu]     # about 20 s on a CPU

1. An acoustic pulse leaves through the outlet (D2Q9, the set-up of
   test_boundaries.cpp): reflected / incident amplitude with the pressure
   outlet ("before") and the convective outflow ("after").
2. Couette flow in a fluid whose density varies by +-3 % across the gap: the
   moving lid as a "velocity" boundary (the old moving-wall term, density
   fixed at 1) and as a moving "wall" (the new term, local density). Max error
   of the velocity profile against the exact one.
Saves docs/boundaries/outflow_check.png.
"""
import argparse
import pathlib

import numpy as np

import lattiflow

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="cpu")
args = p.parse_args()


def pulse(kind):
    nx, x0, U, eps = 600, 400, 0.05, 1e-3
    s = lattiflow.Solver((nx, 2), tau=0.6, device=args.device, precision="double")
    inlet, outlet = s.add_boundary("velocity", velocity=(U, 0)), s.add_boundary(kind)
    ids = np.zeros(s.shape, np.uint8)
    ids[0], ids[-1] = inlet, outlet
    s.geometry = ids
    x = np.indices(s.shape)[0]
    u = np.zeros((2,) + s.shape)
    u[0] = U
    s.set_fields(1.0 + eps * np.exp(-((x - x0) / 8.0) ** 2), u)
    s.run(650)        # reflected wave near x = 420, the left-going half near x = 60
    rho = s.density()[:, 0]
    return np.abs(rho[300:561] - 1).max() / (0.5 * eps), rho


def couette(lid_kind):
    H, U, Fy = 32, 0.05, -6.25e-4
    s = lattiflow.Solver((4, H + 2), tau=0.8, device=args.device, precision="double")
    wall, lid = s.add_boundary("wall"), s.add_boundary(lid_kind, velocity=(U, 0))
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0], ids[:, -1] = wall, lid
    s.geometry = ids
    s.body_force = (0.0, Fy)                          # hydrostatic density 0.97 .. 1.03
    s.run(25000)
    u, rho = s.velocity()[0, 0, 1:-1], s.density()[0, 1:-1]
    y = np.arange(1, H + 1)
    b, a = np.polyfit(y, rho, 1)                      # rho = a + b y
    F = lambda yy: np.log(a + b * yy) / b             # int dy / rho
    exact = U * (F(y) - F(0.5)) / (F(H + 0.5) - F(0.5))
    return np.abs(u - exact).max() / U, y, u / U, exact / U


rp, rho_p = pulse("pressure")
rc, rho_c = pulse("outflow")
print(f"1. pulse, reflected / incident amplitude: pressure outlet {rp:.3f}, "
      f"convective outflow {rc:.4f}")
eo, y, uo, ex = couette("velocity")
en, _, un, _ = couette("wall")
print(f"2. stratified Couette, max |u - u_exact| / U: fixed density (old) {eo:.2e}, "
      f"local density (new) {en:.2e}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
x = np.arange(len(rho_p))
ax[0].plot(x, (rho_p - 1) / 5e-4, label=f"pressure outlet (R = {rp:.2f})")
ax[0].plot(x, (rho_c - 1) / 5e-4, label=f"convective outflow (R = {rc:.3f})")
ax[0].axvspan(300, 560, color="0.92", zorder=0)
ax[0].set_xlabel("x (cells), outlet at x = 599")
ax[0].set_ylabel(r"$(\rho - 1)\,/\,(\varepsilon/2)$")
ax[0].set_title("pulse at step 650 (grey: where reflection is measured)", fontsize=9)
ax[0].legend(fontsize=8)
ax[1].plot(uo - ex, y, label=f"fixed density 1 (old), max {eo:.1e}")
ax[1].plot(un - ex, y, label=f"local density (new), max {en:.1e}")
ax[1].set_xlabel(r"$(u - u_{exact})\,/\,U$")
ax[1].set_ylabel("y (cells), moving lid on top")
ax[1].set_title("Couette flow, density 0.97 .. 1.03", fontsize=9)
ax[1].legend(fontsize=8)
fig.tight_layout()
out = pathlib.Path(__file__).with_suffix(".png")
fig.savefig(out, dpi=120)
print("saved", out)

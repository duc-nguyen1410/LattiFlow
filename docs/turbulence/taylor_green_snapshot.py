"""Vorticity of the Taylor-Green vortex in two planes, from a field saved by taylor_green_re1600.py.

    python docs/turbulence/taylor_green_re1600.py --cells 128 --time 9 --device gpu --out . --snapshot tgv_t9.npz
    python docs/turbulence/taylor_green_snapshot.py tgv_t9.npz [--out taylor_green_re1600_snapshot.png]

Reads the velocity (in V0, on the cell centres of the periodic box of side
2 pi L), takes the vorticity by central differences, and draws its magnitude
in L / V0 in the plane x = pi L and in the plane z = pi L / 2. The colour
range is fixed: 0 to 12 V0 / L. Needs matplotlib.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("file", help="the npz file written with --snapshot")
p.add_argument("--out", default="taylor_green_re1600_snapshot.png")
args = p.parse_args()

data = np.load(args.file)
u, t = data["velocity"].astype("f8"), float(data["t"])
n = u.shape[1]
h = 2 * np.pi / n                                         # cell size in L


def d(a, axis):
    """Central difference in a periodic box."""
    return (np.roll(a, -1, axis) - np.roll(a, 1, axis)) / (2 * h)


omega = np.sqrt((d(u[2], 1) - d(u[1], 2))**2 + (d(u[0], 2) - d(u[2], 0))**2 + (d(u[1], 0) - d(u[0], 1))**2)
print(f"t = {t:.2f}, {n}^3 cells: largest vorticity {omega.max():.1f} V0 / L, enstrophy {0.5 * (omega**2).mean():.3f}")

i, k = n // 2, n // 8                                     # 2 k cells: a quarter of the box
planes = ((0.5 * (omega[i - 1] + omega[i]), "x = \u03c0 L", "y / L", "z / L"),
          (0.5 * (omega[:, :, 2 * k - 1] + omega[:, :, 2 * k]), "z = \u03c0 L / 2", "x / L", "y / L"))
fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2), layout="constrained")
for ax, (plane, where, xl, yl), label in zip(axes, planes, "ab"):
    im = ax.imshow(plane.T, origin="lower", extent=(0, 2 * np.pi, 0, 2 * np.pi), cmap="magma", vmin=0, vmax=12)
    ax.set(xlabel=xl, ylabel=yl, title=f"({label}) plane {where}")
    ax.set_xticks([0, np.pi, 2 * np.pi], ["0", "\u03c0", "2\u03c0"])
    ax.set_yticks([0, np.pi, 2 * np.pi], ["0", "\u03c0", "2\u03c0"])
fig.colorbar(im, ax=axes, shrink=0.85, label="vorticity magnitude, in $V_0 / L$")
fig.suptitle(f"Taylor\u2013Green vortex, Re = 1600, {n}\u00b3 cells, t = {t:.2f} $L / V_0$")
fig.savefig(args.out, dpi=100)
print("saved", args.out)

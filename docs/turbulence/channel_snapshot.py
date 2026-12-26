"""Streamwise velocity of the turbulent channel in two planes, from a field saved by channel_re180.py.

    python docs/turbulence/channel_re180.py --cells 32 --spinup 7 --average 1 --device gpu --out . --snapshot channel_t8.npz
    python docs/turbulence/channel_snapshot.py channel_t8.npz [--out channel_re180_snapshot.png]

Reads the velocity (in u_tau, on the cell centres) and draws its streamwise
component (a) in the plane parallel to the walls whose cells lie nearest to
y+ = 15, where the low-speed streaks are, and (b) in the plane across the
flow in the middle of the box. The colour range is fixed: 0 to 20 u_tau.
Needs matplotlib.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RE_TAU = 178.12                  # u_tau delta / nu, as in channel_re180.py

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("file", help="the npz file written with --snapshot")
p.add_argument("--out", default="channel_re180_snapshot.png")
args = p.parse_args()

data = np.load(args.file)
u, t, length, width = data["velocity"][0], float(data["t"]), float(data["length"]), float(data["width"])
nx, ny, nz = u.shape
n = ny // 2                                               # cells across delta
y_plus = (np.arange(ny) + 0.5) / n * RE_TAU               # distance from the lower wall in wall units
j, i = int(np.abs(y_plus - 15.0).argmin()), nx // 2
print(f"t = {t:.2f}, {nx} x {ny} x {nz} cells: plane (a) at y+ = {y_plus[j]:.1f} (row {j + 1} from the wall), "
      f"u there from {u[:, j].min():.1f} to {u[:, j].max():.1f}, mean {u[:, j].mean():.2f}; "
      f"plane (b) at x = {(i + 0.5) / n:.2f}; largest u {u.max():.1f}")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3), layout="constrained",
                         gridspec_kw={"width_ratios": [length / width, width / 2.0]})
kw = dict(origin="lower", cmap="turbo", vmin=0, vmax=20)
axes[0].imshow(u[:, j].T, extent=(0, length, 0, width), **kw)
axes[0].set(xlabel="x / \u03b4 (the flow goes to the right)", ylabel="z / \u03b4",
            title=f"(a) plane parallel to the walls at $y^+$ = {y_plus[j]:.1f}")
im = axes[1].imshow(u[i], extent=(0, width, 0, 2), **kw)
axes[1].set(xlabel="z / \u03b4", ylabel="y / \u03b4", title=f"(b) plane across the flow, x = {(i + 0.5) / n:.2f} \u03b4")
fig.colorbar(im, ax=axes, shrink=0.9, label="streamwise velocity, in $u_\\tau$")
fig.suptitle(f"Turbulent channel, $Re_\\tau$ = {RE_TAU:g}, {n} cells across \u03b4, t = {t:.2f} \u03b4 / $u_\\tau$")
fig.savefig(args.out, dpi=100)
print("saved", args.out)

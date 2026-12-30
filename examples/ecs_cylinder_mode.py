"""Plot the steady (unstable) cylinder wake and its leading eigenmode from
cyl_re{RE}_D{D}{TAG}/fields.npz (written by ecs_cylinder.py).

Run: python examples/ecs_cylinder_mode.py [--D 20] [--re 100]
Writes mode.png there.
"""
import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--D", type=int, default=20)
p.add_argument("--re", type=float, default=100.0)
p.add_argument("--tag", default="", help="output folder suffix, as in ecs_cylinder.py")
p.add_argument("--xlim", type=float, nargs=2, default=[-2.0, 24.0])
p.add_argument("--ylim", type=float, nargs=2, default=[-4.0, 4.0])
args = p.parse_args()
out = pathlib.Path(f"cyl_re{args.re:g}_D{args.D}{args.tag}")
f = np.load(out / "fields.npz")
D, U, cx, cy = float(f["D"]), float(f["U"]), float(f["cx"]), float(f["cy"])
lam = complex(f["eigenvalue"])
solid = f["geometry"] != 0
nx, ny = solid.shape
x, y = (np.arange(nx) - cx) / D, (np.arange(ny) - cy) / D
ix = (x >= args.xlim[0]) & (x <= args.xlim[1])
iy = (y >= args.ylim[0]) & (y <= args.ylim[1])


def vorticity(u):
    w = np.gradient(u[1], axis=0) - np.gradient(u[0], axis=1)
    w = np.where(solid, np.nan, w)
    return w[np.ix_(ix, iy)]


# make the mode's phase definite: real part carries the largest vorticity
m = f["mode_re"] + 1j * f["mode_im"]
w_m = vorticity(m.real) + 1j * vorticity(m.imag)
ph = 0.5 * np.angle(np.nansum(w_m * w_m))
w_m = w_m * np.exp(-1j * ph)
w_m /= np.nanmax(np.abs(w_m.real))
w_b = vorticity(f["base"]) * D / U

fig, axs = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)
X, Y = x[ix], y[iy]
panels = [
    (w_b, "Steady wake (Newton), vorticity ωD/U", 3.0, "RdBu_r"),
    (w_m.real, f"Leading eigenmode, Re part: λ = {lam.real:+.4f} {lam.imag:+.4f}i (D/U)", 1.0, "PuOr_r"),
    (w_m.imag, "Leading eigenmode, Im part (a quarter period apart)", 1.0, "PuOr_r"),
]
for ax, (w, title, vmax, cmap) in zip(axs, panels):
    c = ax.pcolormesh(X, Y, w.T, cmap=cmap, vmin=-vmax, vmax=vmax, shading="auto",
                      rasterized=True)
    ax.add_patch(plt.Circle((0, 0), 0.5, color="0.6"))
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)
    ax.set_ylabel("y / D")
    fig.colorbar(c, ax=ax, shrink=0.8, pad=0.01)
axs[0].contour(X, Y, (f["base"][0] * (~solid))[np.ix_(ix, iy)].T, levels=[0], colors="k",
               linewidths=0.8)  # u = 0: edge of the recirculation bubble
axs[-1].set_xlabel("x / D")
fig.tight_layout()
fig.savefig(out / "mode.png", dpi=150)
print("wrote", out / "mode.png")

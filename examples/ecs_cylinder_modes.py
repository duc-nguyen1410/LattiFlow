"""Leading eigenmodes of the cylinder wake: vorticity of the real part of each
mode (one per conjugate pair), with its eigenvalue and Ritz residual.
Reads cyl_re{RE}_D{D}{TAG}/fields.npz (ecs_cylinder.py --modes N),
writes modes.png there.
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
p.add_argument("--tag", default="")
p.add_argument("--xlim", type=float, nargs=2, default=[-2.0, 40.0])
p.add_argument("--ylim", type=float, nargs=2, default=[-6.0, 6.0])
args = p.parse_args()
out = pathlib.Path(f"cyl_re{args.re:g}_D{args.D}{args.tag}")
f = np.load(out / "fields.npz")
D, cx, cy = float(f["D"]), float(f["cx"]), float(f["cy"])
solid = f["geometry"] != 0
nx, ny = solid.shape
x, y = (np.arange(nx) - cx) / D, (np.arange(ny) - cy) / D
ix = (x >= args.xlim[0]) & (x <= args.xlim[1])
iy = (y >= args.ylim[0]) & (y <= args.ylim[1])


def vorticity(u):
    w = np.gradient(u[1], axis=0) - np.gradient(u[0], axis=1)
    return np.where(solid, np.nan, w)[np.ix_(ix, iy)]


modes, lams, res = f["modes"], f["eigenvalues"], f["residuals"]
n = len(modes)
ncol = 2
nrow = (n + 1) // ncol
fig, axs = plt.subplots(nrow, ncol, figsize=(12, 1.9 * nrow + 0.5), sharex=True, sharey=True,
                        squeeze=False)
for k, ax in enumerate(axs.flat):
    if k >= n:
        ax.axis("off")
        continue
    w = vorticity(modes[k, 0]) + 1j * vorticity(modes[k, 1])
    w = w * np.exp(-0.5j * np.angle(np.nansum(w * w)))   # real part carries the most
    w = w.real / np.nanmax(np.abs(w.real))
    ax.pcolormesh(x[ix], y[iy], w.T, cmap="PuOr_r", vmin=-1, vmax=1, shading="auto",
                  rasterized=True)
    ax.add_patch(plt.Circle((0, 0), 0.5, color="0.6"))
    ax.set_aspect("equal")
    l = complex(lams[k])
    ax.set_title(f"{k + 1}: λ = {l.real:+.4f} {'±' if abs(l.imag) > 1e-9 else ''}"
                 f"{abs(l.imag):.4f}i,  Ritz residual {res[k]:.1e}", fontsize=9)
for ax in axs[-1]:
    ax.set_xlabel("x / D")
for ax in axs[:, 0]:
    ax.set_ylabel("y / D")
fig.suptitle(f"Cylinder wake Re {args.re:g}: leading eigenmodes, vorticity (real part), λ in U/D", fontsize=11)
fig.tight_layout()
fig.savefig(out / "modes.png", dpi=130)
print("wrote", out / "modes.png")

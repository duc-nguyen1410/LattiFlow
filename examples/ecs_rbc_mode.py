"""Unstable eigenvector of the conduction state in 2D Rayleigh-Benard
(same box as ecs_rbc_validation.py): Newton for the conduction state, Arnoldi for the
leading mode (ecs.stability drops lattice odd-even modes), then temperature and
velocity of the mode from the solver outputs, (out(x + a m) - out(x)) / a.

Run: python examples/ecs_rbc_mode.py [--H 32 --ra 1900]
Writes rbc_onset_H{H}/mode_Ra{ra}.png and .npz.
"""
import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import lattiflow as lf
from lattiflow import ecs

p = argparse.ArgumentParser()
p.add_argument("--H", type=int, default=32)
p.add_argument("--ra", type=float, default=1900)
p.add_argument("--device", default="auto")
args = p.parse_args()
H, nx, ny = args.H, 2 * args.H, args.H + 2

s = lf.Solver((nx, ny), tau=0.8, device=args.device, precision="double")
hot, cold = s.add_boundary("wall", scalar=1.0), s.add_boundary("wall", scalar=0.0)
ids = np.zeros((nx, ny), np.uint8)
ids[:, 0], ids[:, -1] = hot, cold
s.geometry = ids
s.add_scalar(s.viscosity, expansion=1.0, reference=0.5)
s.gravity = (0.0, -args.ra * s.viscosity ** 2 / H ** 3)
s.set_scalar(np.tile(np.linspace(1, 0, ny), (nx, 1)))
t_diff = H * H / s.viscosity
steps = int(0.2 * t_diff) | 1

fmap = ecs.FlowMap(s)
x = ecs.newton(fmap, fmap.state(), steps, tol=1e-11 * np.linalg.norm(fmap.state())).x
st = ecs.stability(fmap, x, steps, n=60, tol=1e-6, nconv=6, nmodes=6)
i = 0  # leading mode (ecs.stability drops the lattice odd-even modes)
lam = st.growth_rate[i] * t_diff
m = st.modes[:, i]
m = np.real(m * np.exp(-0.5j * np.angle(np.sum(m * m))))  # real eigenvalue: make the vector real
m = fmap.project(m)
m /= np.linalg.norm(m)


def outputs(state):
    fmap.set_state(state)
    return s.scalar()[:, 1:-1].copy(), s.velocity()[:, :, 1:-1].copy()


a = 1e-5
T0, u0 = outputs(x)
T1, u1 = outputs(x + a * m)
dT, du = (T1 - T0) / a, (u1 - u0) / a
scale = np.abs(dT).max()
dT, du = dT / scale, du / scale  # normalise max |T'| = 1
# velocity in units of kappa / H (with T' max = 1)
du *= H / s.viscosity

xc, yc = (np.arange(nx) + 0.5) / H, (np.arange(H) + 0.5) / H
out = pathlib.Path(f"rbc_onset_H{H}")
out.mkdir(exist_ok=True)
np.savez(out / f"mode_Ra{args.ra:.0f}.npz", x=xc, y=yc, T=dT, ux=du[0], uy=du[1],
         growth_rate=lam)

fig, ax = plt.subplots(2, 1, figsize=(7, 6.2), gridspec_kw={"height_ratios": [3, 2]})
c = ax[0].pcolormesh(xc, yc, dT.T, cmap="RdBu_r", vmin=-1, vmax=1, shading="auto")
X, Y = np.meshgrid(xc, yc, indexing="ij")
k = max(1, H // 12)
ax[0].quiver(X[::k, ::k], Y[::k, ::k], du[0][::k, ::k], du[1][::k, ::k], color="k",
             width=0.003)
ax[0].streamplot(xc, yc, du[0].T, du[1].T, color="0.35", density=0.8, linewidth=0.6,
                 arrowsize=0)
ax[0].set_aspect("equal")
ax[0].set_xlabel("x / H")
ax[0].set_ylabel("y / H")
ax[0].set_title(f"Unstable mode of the conduction state, Ra = {args.ra:.0f}, H = {H}: "
                f"growth rate {lam.real:.3f} kappa/H^2", fontsize=10)
fig.colorbar(c, ax=ax[0], label="T' (max 1)", shrink=0.8)
# vertical structure at the x of max |T'|
j = np.argmax(np.abs(dT).max(1))
jv = np.argmax(np.abs(du[1]).max(1))
ax[1].plot(yc, dT[j] / np.abs(dT[j]).max(), label=f"T' at x/H = {xc[j]:.2f}")
ax[1].plot(yc, du[1][jv] / np.abs(du[1][jv]).max(), label=f"v' at x/H = {xc[jv]:.2f}")
ax[1].plot(yc, du[0][(jv + nx // 4) % nx] / np.abs(du[0]).max(), "--",
           label=f"u' at x/H = {xc[(jv + nx // 4) % nx]:.2f}")
ax[1].set_xlabel("y / H")
ax[1].set_ylabel("normalised")
ax[1].legend(fontsize=8)
ax[1].axhline(0, color="0.7", lw=0.5)
fig.tight_layout()
fig.savefig(out / f"mode_Ra{args.ra:.0f}.png", dpi=150)
print(f"growth rate {lam:.4f} kappa/H^2; max |u'|, |v'| (kappa/H, T' max 1): "
      f"{np.abs(du[0]).max():.3f}, {np.abs(du[1]).max():.3f}; x-spectrum of T': "
      f"{np.round(np.abs(np.fft.rfft(dT[:, H // 2]))[:4] / nx, 3)}")
print("wrote", out / f"mode_Ra{args.ra:.0f}.png")

"""Unstable eigenvector of the conduction state in 2D Rayleigh-Benard
(same box as ecs_rbc_validation.py): Newton for the conduction state, Arnoldi for the
leading mode (ecs.stability drops lattice odd-even modes), then temperature and
velocity of the mode from the fields of the simulation, (out(x + a m) - out(x)) / a.
The layer is periodic, so the place of the rolls along x is arbitrary and can change
from one computer to another.

The case is set up with lattiflow.Simulation in the units of ecs_onset.py, which states
the equations: lengths in H, times in H^2 / kappa, velocities in kappa / H.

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
H, nx = args.H, 2 * args.H                 # cells between the plates and along x

Pr = 1.0
nu, kappa = Pr, 1.0                        # viscosity and diffusivity: in front of lap u and lap T
# lattice_velocity, the unit kappa / H in cells per time step, sets the time step: with 0.1 / H
# the viscosity is 0.1 cells^2 per step.
sim = lf.Simulation((2.0, 1.0), ref_length=1.0, cells=H, ref_velocity=1.0, lattice_velocity=0.1 / H,
                    viscosity=nu, density=1.0, periodic=(True, False), device=args.device)
sim.add_scalar(kappa, buoyancy=(0.0, args.ra * Pr), reference=0.5, name="T")
sim.set_boundary("y-", "wall", scalar=1.0)                # hot
sim.set_boundary("y+", "wall", scalar=0.0)                # cold
sim.set_scalar(lambda x, y: 1.0 - y, "T")
steps = sim.units.steps(0.2)               # flow-map time 0.2 H^2 / kappa in time steps ...
steps -= 1 - steps % 2                     # ... an odd number

fmap = ecs.FlowMap(sim.solver)
x = ecs.newton(fmap, fmap.state(), steps, tol=1e-11 * np.linalg.norm(fmap.state())).x
st = ecs.stability(fmap, x, steps, n=60, tol=1e-6, nconv=6, nmodes=6)
i = 0  # leading mode (ecs.stability drops the lattice odd-even modes)
lam = st.growth_rate[i] / sim.units.dt     # per time step -> kappa / H^2
m = st.modes[:, i]
m = np.real(m * np.exp(-0.5j * np.angle(np.sum(m * m))))  # real eigenvalue: make the vector real
m = fmap.project(m)
m /= np.linalg.norm(m)


def outputs(state):
    fmap.set_state(state)
    return sim["T"], sim["u"]


a = 1e-5
T0, u0 = outputs(x)
T1, u1 = outputs(x + a * m)
dT, du = (T1 - T0) / a, (u1 - u0) / a
scale = np.abs(dT).max()
dT, du = dT / scale, du / scale  # normalise max |T'| = 1; velocity in kappa / H

xc, yc = sim.coordinates()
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

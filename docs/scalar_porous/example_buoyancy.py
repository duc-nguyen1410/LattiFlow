"""Rayleigh-Benard convection at Ra = 1e4, Pr = 0.71, with parameters from units.py.

    python docs/scalar_porous/example_buoyancy.py    # about 20 s on the CPU
"""
import os
import sys

import numpy as np

import lattiflow

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from units import lattice_parameters  # noqa: E402

Ra, Pr, H = 1e4, 0.71, 32
p = lattice_parameters(Ra, Pr, H, U=0.1)                        # nu, tau, kappa, tau_s, g beta dT
sim = lattiflow.Solver((2 * H, H + 2), tau=p["tau"])
hot = sim.add_boundary("wall", scalar=1.0)                      # bottom wall, T = 1
cold = sim.add_boundary("wall", scalar=0.0)                     # top wall, T = 0
ids = np.zeros(sim.shape, np.uint8)
ids[:, 0], ids[:, -1] = hot, cold
sim.geometry = ids
T = sim.add_scalar(p["kappa"], expansion=1.0, reference=0.5)    # dT = 1, so beta = 1
sim.gravity = (0.0, -p["g_beta_dT"])                             # g beta dT = U^2 / H
x, y = np.indices(sim.shape)
z = np.clip((y - 0.5) / H, 0, 1)
sim.set_scalar(1 - z + 1e-3 * np.sin(2 * np.pi * x / sim.shape[0]) * np.sin(np.pi * z), T)
sim.run(int(60 * H / 0.1))                                      # 60 free-fall times
nu = sim.nusselt(T, axis=1)
print(f"tau = {p['tau']:.4f}, tau_s = {p['tau_s']:.4f}, g beta dT = {p['g_beta_dT']:.3e}")
print(f"Ra = {nu['rayleigh']:.0f}, Pr = {nu['prandtl']:.2f}: Nu (wall) = {nu['wall']:.3f}, "
      f"Nu (volume) = {nu['volume']:.3f}")

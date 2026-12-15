"""Onset of Rayleigh-Benard convection by Newton and Arnoldi (lattiflow.ecs).

    python examples/ecs_onset.py [--device gpu|cpu] [--cells 16] [--time 0.2]

A layer of height H between a hot bottom plate and a cold top plate, periodic
in x with length 2 H, Prandtl number 1. Below the critical Rayleigh number
the fluid rests and heat crosses by conduction; above it this state still
exists but is unstable, and convection rolls grow. Time stepping cannot hold
an unstable state. Here it is found and tested directly:

1. Newton-Krylov (ecs.newton) solves F(x) = x for the conduction state, where
   F is the flow map: the solver run for a fixed time (--time, in diffusion
   times H^2 / kappa) from the state x.
2. Arnoldi (ecs.stability) finds the leading eigenvalue of that state: the
   growth rate of the fastest-growing small disturbance.

The script does both at Ra = 1500 and Ra = 1900 and prints the growth rates
in units of kappa / H^2. The rate changes sign between the two: the critical
Rayleigh number lies there (1708 for rolls of this wavelength; the script
prints the zero of the straight line through its two rates).

This example uses lattiflow.Solver in lattice units (lengths in cells, times
in steps): lattiflow.ecs works on a Solver and is not wrapped by
lattiflow.Simulation yet. It needs SciPy.

The default (32 x 16 cells) takes about TIMEDEFAULT on 8 CPU threads.
"""
import argparse

import numpy as np

import lattiflow
from lattiflow import ecs

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=16, help="cells between the plates")
p.add_argument("--time", type=float, default=0.2,
               help="time of the flow map in diffusion times H^2 / kappa")
args = p.parse_args()

H = args.cells                             # cells between the plates
device = args.device


def box(ra):
    """Box 2H x H, hot plate below, cold above, periodic in x, Pr = 1."""
    s = lattiflow.Solver((2 * H, H + 2), tau=0.8, device=device)
    hot, cold = s.add_boundary("wall", scalar=1.0), s.add_boundary("wall", scalar=0.0)
    ids = np.zeros((2 * H, H + 2), np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    s.geometry = ids
    s.add_scalar(s.viscosity, expansion=1.0, reference=0.5)   # kappa = nu
    s.gravity = (0.0, -ra * s.viscosity ** 2 / H ** 3)        # Ra = g dT H^3 / (nu kappa)
    s.set_scalar(np.tile(np.linspace(1, 0, H + 2), (2 * H, 1)))
    return s


rates = {}
for ra in (1500, 1900):
    sim = box(ra)
    t_diff = H * H / sim.viscosity         # diffusive time H^2 / kappa in steps
    steps = int(args.time * t_diff) | 1          # flow-map time: use an odd number of steps
    fmap = ecs.FlowMap(sim)                # state = populations of the active cells
    x0 = fmap.state()
    eq = ecs.newton(fmap, x0, steps, tol=1e-11 * np.linalg.norm(x0), krylov_dim=40)
    st = ecs.stability(fmap, eq.x, steps, n=40, tol=1e-8, nconv=2, nmodes=1)
    growth = st.growth_rate[0].real * t_diff
    print(f"Ra {ra}: Newton {'converged' if eq.success else 'FAILED'} "
          f"({len(eq.history) - 1} iterations), leading growth rate {growth:+.3f} kappa/H^2 "
          f"-> {'unstable' if growth > 0 else 'stable'}")
    rates[ra] = growth
critical = 1500 - rates[1500] * (1900 - 1500) / (rates[1900] - rates[1500])
print(f"growth rate zero at Ra = {critical:.0f} (straight line through the two; "
      f"1708 for rolls of wavelength 2 H)")

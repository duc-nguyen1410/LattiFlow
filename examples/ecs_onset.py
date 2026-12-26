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

The case is set up with lattiflow.Simulation in units of the diffusion time:
lengths in H, times in H^2 / kappa, temperatures in the difference dT between
the plates. With Ra = g beta dT H^3 / (nu kappa) and Pr = nu / kappa = 1 the
equations are

    du/dt + u.grad u = -grad p + Pr lap u + Ra Pr (T - 1/2) e_y,    div u = 0
    dT/dt + u.grad T = lap T
    T = 1 on the bottom plate, T = 0 on the top plate, u = 0 on both

lattiflow.ecs works on the solver of the simulation, sim.solver: the time of
the flow map and the growth rates are per time step there, and sim.units.dt
is the time step in the units above. It needs SciPy.

The default (32 x 16 cells) takes about 3 s on 8 CPU threads.
"""
import argparse

import numpy as np

import lattiflow as lf
from lattiflow import ecs

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=16, help="cells between the plates")
p.add_argument("--time", type=float, default=0.2,
               help="time of the flow map in diffusion times H^2 / kappa")
args = p.parse_args()

Pr = 1.0
nu, kappa = Pr, 1.0                        # viscosity and diffusivity: in front of lap u and lap T


def box(ra):
    """Layer 2 x 1 between a hot plate below and a cold one above, periodic in x."""
    # ref_velocity: the unit of the velocity, kappa / H. lattice_velocity, the same in cells per
    # time step, sets the time step: with 0.1 / cells the viscosity is 0.1 cells^2 per step.
    sim = lf.Simulation((2.0, 1.0), ref_length=1.0, cells=args.cells, ref_velocity=1.0,
                        lattice_velocity=0.1 / args.cells, viscosity=nu, density=1.0,
                        periodic=(True, False), device=args.device)
    sim.add_scalar(kappa, buoyancy=(0.0, ra * Pr), reference=0.5, name="T")
    sim.set_boundary("y-", "wall", scalar=1.0)                # hot
    sim.set_boundary("y+", "wall", scalar=0.0)                # cold
    sim.set_scalar(lambda x, y: 1.0 - y, "T")
    return sim


rates = {}
for ra in (1500, 1900):
    sim = box(ra)
    steps = sim.units.steps(args.time)     # flow-map time in time steps ...
    steps -= 1 - steps % 2                 # ... an odd number
    fmap = ecs.FlowMap(sim.solver)         # state = populations of the active cells
    x0 = fmap.state()
    eq = ecs.newton(fmap, x0, steps, tol=1e-11 * np.linalg.norm(x0), krylov_dim=40)
    st = ecs.stability(fmap, eq.x, steps, n=40, tol=1e-8, nconv=2, nmodes=1)
    growth = st.growth_rate[0].real / sim.units.dt            # per time step -> kappa / H^2
    print(f"Ra {ra}: Newton {'converged' if eq.success else 'FAILED'} "
          f"({len(eq.history) - 1} iterations), leading growth rate {growth:+.3f} kappa/H^2 "
          f"-> {'unstable' if growth > 0 else 'stable'}")
    rates[ra] = growth
critical = 1500 - rates[1500] * (1900 - 1500) / (rates[1900] - rates[1500])
print(f"growth rate zero at Ra = {critical:.0f} (straight line through the two; "
      f"1708 for rolls of wavelength 2 H)")

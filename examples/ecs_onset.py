"""Onset of Rayleigh-Benard convection with lattiflow.ecs: Newton finds the
steady conduction state, Arnoldi gives its leading growth rate. The growth
rate changes sign between Ra 1500 and 1900 (Ra_c = 1708 for a box of length
2H; with H = 16 cells this grid gives 1719).

Run: python examples/ecs_onset.py   (a few seconds on a GPU, a minute on a CPU)
"""
import numpy as np

import lattiflow
from lattiflow import ecs

H = 16                                     # cells between the plates
device = "gpu" if lattiflow.gpu_available() else "cpu"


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


for ra in (1500, 1900):
    sim = box(ra)
    t_diff = H * H / sim.viscosity         # diffusive time H^2 / kappa in steps
    steps = int(0.2 * t_diff) | 1          # flow-map time: use an odd number of steps
    fmap = ecs.FlowMap(sim)                # state = populations of the active cells
    x0 = fmap.state()
    eq = ecs.newton(fmap, x0, steps, tol=1e-11 * np.linalg.norm(x0), krylov_dim=40)
    st = ecs.stability(fmap, eq.x, steps, n=40, tol=1e-8, nconv=2, nmodes=1)
    growth = st.growth_rate[0].real * t_diff
    print(f"Ra {ra}: Newton {'converged' if eq.success else 'FAILED'} "
          f"({len(eq.history) - 1} iterations), leading growth rate {growth:+.3f} kappa/H^2 "
          f"-> {'unstable' if growth > 0 else 'stable'}")

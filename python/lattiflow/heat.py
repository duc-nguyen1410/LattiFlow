"""Density-based topology optimization of heat transfer (conjugate conduction
and convection, forced or natural) with the discrete adjoint of the flow and
the scalars (docs/adjoint-guide.md §14).

A design density x in [0, 1] (1 fluid, 0 solid) sets both the Brinkman field
and the diffusivity of scalar ``s`` (the temperature) per cell:

    x  --filter-->  x~  --projection-->  x_bar  --+--> alpha (Borrvall-Petersson, optimize.py)
                                                  +--> D = D_fluid K(x_bar)

with the RAMP-type conductivity interpolation of Alexandersen et al. (2014,
eq. 36), C = D_fluid / D_solid:

    K(x) = (x (C (1 + q_k) - 1) + 1) / (C (1 + q_k x)),   K(1) = 1, K(0) = 1 / C.

The constraint is a solid fraction: mean(1 - x_bar) <= solid_fraction. The
filter, projection and MMA are those of :mod:`lattiflow.optimize`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from .optimize import MMA, DensityFilter, bp_interpolation, projection


def ramp_conductivity(x, ratio: float, q: float):
    """K(x) of Alexandersen et al. (2014, eq. 36) with ratio = D_fluid / D_solid,
    and dK/dx."""
    x = np.asarray(x, dtype=np.float64)
    a = ratio * (1.0 + q) - 1.0
    den = ratio * (1.0 + q * x)
    k = (x * a + 1.0) / den
    dk = (a * den - (x * a + 1.0) * ratio * q) / den**2
    return k, dk


def steady_coupled(sim, chunk: int = 500, tol: float = 1e-10, max_steps: int = 2000000) -> int:
    """Run until velocity and scalars change by at most tol (relative to their
    largest value) over ``chunk`` steps, or for at most ``max_steps`` (whole
    chunks); returns the steps it ran."""
    def state():
        return [sim.velocity()] + [sim.scalar(i) for i in range(sim.num_scalars)]

    prev = state()
    for k in range(1, max_steps // chunk + 1):
        sim.run(chunk)
        cur = state()
        if all(np.abs(c - p).max() <= tol * max(np.abs(c).max(), 1e-300) for c, p in zip(cur, prev)):
            return k * chunk
        prev = cur
    return max_steps // chunk * chunk


@dataclass
class HeatResult:
    x: np.ndarray             # design densities (grid shape; 0 outside the design cells)
    x_bar: np.ndarray         # filtered and projected densities (1 fluid, 0 solid)
    alpha: np.ndarray         # Brinkman field of the final design
    diffusivity: np.ndarray   # diffusivity field of the final design
    objective: float          # J of the final design
    history: list = field(default_factory=list)  # per iteration: dict(J, solid, change, steps, ...)


def heat_topology_optimize(sim, objective, design, solid_fraction: float, alpha_max: float,
                           d_fluid: float, d_solid: float, s: int = 0, alpha_min: float = 0.0,
                           q_alpha=0.1, q_k=1.0, filter_radius: float = 1.5, beta=0.0,
                           eta: float = 0.5, iterations: int = 200, x0=None, move: float = 0.2,
                           tol_change: float = 1e-3, steady_tol: float = 1e-9,
                           adjoint_tol: float = 1e-8, callback=None, verbose: bool = True
                           ) -> HeatResult:
    """Minimize ``objective`` (a :class:`lattiflow.adjoint.Objective`; negate a
    heat rate to maximize it) over the density on the cells where ``design``
    is True, with solid fraction mean(1 - x_bar) at most ``solid_fraction``.

    ``sim``: a set-up :class:`lattiflow.Solver` with scalar ``s`` (geometry,
    boundaries, gravity and buoyancy, state). Outside ``design`` alpha = 0
    and D = d_fluid. ``q_alpha``, ``q_k`` and ``beta`` may be callables of the
    iteration number (continuation). Stops when the largest design change is
    below ``tol_change`` once the continuation has finished, or after
    ``iterations``. ``callback(it, x_bar, J)`` is called every iteration.
    """
    from . import _experimental  # noqa: PLC0415
    _experimental("Heat-sink optimization (lattiflow.heat.heat_topology_optimize)")
    design = np.asarray(design, bool)
    if design.shape != tuple(sim.shape):
        raise ValueError(f"design must have shape {tuple(sim.shape)}")
    if iterations < 1:
        raise ValueError(f"iterations must be at least 1, got {iterations}")
    nd = int(design.sum())
    qa = q_alpha if callable(q_alpha) else (lambda it: q_alpha)
    qk = q_k if callable(q_k) else (lambda it: q_k)
    bf = beta if callable(beta) else (lambda it: beta)
    ratio = d_fluid / d_solid
    filt = DensityFilter(design, filter_radius)
    x = np.full(nd, 1.0 - solid_fraction) if x0 is None else np.asarray(x0, dtype=np.float64)[design]
    mma = MMA(nd, move=move)
    hist = []
    scale = None

    def fields(x, it):
        grid = np.zeros(design.shape)
        grid[design] = x
        xb, dxb = projection(filt.apply(grid), bf(it), eta)
        a, da = bp_interpolation(xb, alpha_min, alpha_max, qa(it))
        k, dk = ramp_conductivity(xb, ratio, qk(it))
        alpha = np.where(design, a, 0.0)
        diff = np.where(design, d_fluid * k, d_fluid)
        return grid, xb, dxb, alpha, da, diff, d_fluid * dk

    for it in range(iterations):
        _, xb, dxb, alpha, da, diff, dd = fields(x, it)
        sim.set_brinkman(alpha)
        sim.set_diffusivity_field(diff, s)
        steps = steady_coupled(sim, tol=steady_tol)
        r = sim.adjoint(objective, tolerance=adjoint_tol)
        if not r["converged"]:
            warnings.warn(f"iteration {it}: the adjoint did not converge (residual "
                          f"{r['residual']:.1e}); the gradient is not reliable", stacklevel=2)
        J = r["objective"]
        g = r["gradient"] * da + r["diffusivity_gradient"][s] * dd
        dJ = filt.transpose(np.where(design, g * dxb, 0.0))[design]
        solid = 1.0 - xb[design].mean()
        dsolid = filt.transpose(np.where(design, -dxb / nd, 0.0))[design]
        if scale is None:
            scale = 1.0 / max(abs(J), 1e-300)
        xn = mma.update(x, J * scale, dJ * scale, solid / solid_fraction - 1.0, dsolid / solid_fraction)
        change = float(np.abs(xn - x).max())
        hist.append(dict(J=J, solid=solid, change=change, steps=steps, adjoint_steps=r["steps"],
                         adjoint_residual=r["residual"], q_alpha=qa(it), q_k=qk(it), beta=bf(it)))
        if verbose:
            print(f"it {it:4d}  J {J:.6e}  solid {solid:.4f}  change {change:.3e}  "
                  f"steps {steps} / {r['steps']}", flush=True)
        if callback is not None:
            callback(it, xb, J)
        x = xn
        settled = all(qa(k) == qa(it) and qk(k) == qk(it) and bf(k) == bf(it)
                      for k in range(it + 1, iterations))
        if settled and change < tol_change:
            break
    grid, xb, _, alpha, _, diff, _ = fields(x, it)
    sim.set_brinkman(alpha)
    sim.set_diffusivity_field(diff, s)
    steady_coupled(sim, tol=steady_tol)
    return HeatResult(grid, np.where(design, xb, 1.0), alpha, diff, sim.objective(objective), hist)

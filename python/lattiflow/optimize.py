"""Density-based topology optimization of a steady flow with the discrete
adjoint (docs/adjoint-guide.md, docs/algorithms/adjoint.md).

A design density x in [0, 1] on a set of cells (1 fluid, 0 solid) becomes the
Brinkman field of :meth:`lattiflow.Solver.set_brinkman` through

    x  --filter-->  x~  --projection-->  x_bar  --interpolation-->  alpha

* density filter (Bruns & Tortorelli 2001, Bourdin 2001): cone weights of
  radius r cells, renormalized over the design cells;
* projection (Wang, Lazarov & Sigmund 2011): tanh with sharpness beta and
  threshold eta; beta = 0 switches it off;
* interpolation (Borrvall & Petersson 2003):
  alpha = alpha_min + (alpha_max - alpha_min) q (1 - x_bar) / (q + x_bar).

The volume constraint is mean(x_bar) <= volume_fraction (fluid fraction). The
update is the method of moving asymptotes (MMA, Svanberg 1987) with this one
constraint, so its dual is a single variable found by bisection: compact and
robust, no SciPy needed. Every derivative goes back through the chain
alpha <- x_bar <- x~ <- x exactly.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

# ---- maps from the design to alpha ----------------------------------------------


def bp_interpolation(x, alpha_min: float, alpha_max: float, q: float):
    """Borrvall-Petersson alpha(x) and d alpha / dx; x = 1 fluid, 0 solid."""
    x = np.asarray(x, dtype=np.float64)
    a = alpha_min + (alpha_max - alpha_min) * q * (1.0 - x) / (q + x)
    da = -(alpha_max - alpha_min) * q * (1.0 + q) / (q + x) ** 2
    return a, da


def projection(x, beta: float, eta: float = 0.5):
    """tanh projection and its derivative (identity for beta = 0)."""
    x = np.asarray(x, dtype=np.float64)
    if beta <= 0:
        return x.copy(), np.ones_like(x)
    d = np.tanh(beta * eta) + np.tanh(beta * (1.0 - eta))
    t = np.tanh(beta * (x - eta))
    return (np.tanh(beta * eta) + t) / d, beta * (1.0 - t * t) / d


class DensityFilter:
    """Linear density filter with cone weights max(0, r - |d|) over the cells
    of ``mask`` (a boolean array of the grid shape); ``radius <= 1`` is the
    identity. apply() maps grid arrays, transpose() its adjoint."""

    def __init__(self, mask, radius: float):
        self.mask = np.asarray(mask, bool)
        self.radius = float(radius)
        n = int(np.floor(radius - 1e-12)) if radius > 1 else 0
        rng = range(-n, n + 1)
        dim = self.mask.ndim
        offs = np.array(np.meshgrid(*([rng] * dim), indexing="ij")).reshape(dim, -1).T
        w = np.maximum(0.0, radius - np.sqrt((offs**2).sum(1)))
        keep = w > 0
        self.offsets, self.weights, self.n = offs[keep], w[keep], n
        self.norm = self._conv(self.mask.astype(float))

    def _conv(self, a):
        if self.n == 0:
            return a.copy()
        n = self.n
        p = np.pad(a, n)
        out = np.zeros_like(a)
        for o, w in zip(self.offsets, self.weights):
            sl = tuple(slice(n + k, n + k + s) for k, s in zip(o, a.shape))
            out += w * p[sl]
        return out

    def apply(self, x):
        return np.where(self.mask, self._conv(np.where(self.mask, x, 0.0)) / np.maximum(self.norm, 1e-300), 0.0)

    def transpose(self, g):
        return np.where(self.mask, self._conv(np.where(self.mask, g, 0.0) / np.maximum(self.norm, 1e-300)), 0.0)


# ---- MMA with one constraint ------------------------------------------------------


class MMA:
    """Method of moving asymptotes (Svanberg 1987) for
    min f(x) s.t. g(x) <= 0, xmin <= x <= xmax, one constraint g. The
    subproblem's dual is one multiplier y >= 0, found by bisection."""

    def __init__(self, n: int, move: float = 0.2, asyinit: float = 0.5, asyincr: float = 1.2,
                 asydecr: float = 0.7):
        self.move, self.asyinit, self.asyincr, self.asydecr = move, asyinit, asyincr, asydecr
        self.x1 = self.x2 = None
        self.low = self.upp = None
        self.k = 0

    def update(self, x, f, df, g, dg, xmin=0.0, xmax=1.0):
        x = np.asarray(x, dtype=np.float64)
        span = np.broadcast_to(np.asarray(xmax - xmin, dtype=np.float64), x.shape)
        self.k += 1
        if self.k <= 2:
            low, upp = x - self.asyinit * span, x + self.asyinit * span
        else:
            s = (x - self.x1) * (self.x1 - self.x2)
            gam = np.where(s > 0, self.asyincr, np.where(s < 0, self.asydecr, 1.0))
            low = x - gam * (self.x1 - self.low)
            upp = x + gam * (self.upp - self.x1)
            low = np.clip(low, x - 10 * span, x - 0.01 * span)
            upp = np.clip(upp, x + 0.01 * span, x + 10 * span)
        lo = np.maximum.reduce([np.broadcast_to(xmin, x.shape), low + 0.1 * (x - low), x - self.move * span])
        hi = np.minimum.reduce([np.broadcast_to(xmax, x.shape), upp - 0.1 * (upp - x), x + self.move * span])
        eps = 1e-5 / span

        def pq(d):
            p = (upp - x) ** 2 * (1.001 * np.maximum(d, 0) + 0.001 * np.maximum(-d, 0) + eps)
            q = (x - low) ** 2 * (0.001 * np.maximum(d, 0) + 1.001 * np.maximum(-d, 0) + eps)
            return p, q

        p0, q0 = pq(np.asarray(df, dtype=np.float64))
        p1, q1 = pq(np.asarray(dg, dtype=np.float64))
        b = np.sum(p1 / (upp - x) + q1 / (x - low)) - g

        def xs(y):
            P, Q = np.sqrt(p0 + y * p1), np.sqrt(q0 + y * q1)
            return np.clip((low * P + upp * Q) / (P + Q), lo, hi)

        def h(y):
            z = xs(y)
            return np.sum(p1 / (upp - z) + q1 / (z - low)) - b

        y = 0.0
        if h(0.0) > 0:
            ya, yb = 0.0, 1.0
            while h(yb) > 0 and yb < 1e30:
                yb *= 10.0
            for _ in range(200):
                y = 0.5 * (ya + yb)
                if h(y) > 0:
                    ya = y
                else:
                    yb = y
                if yb - ya <= 1e-14 * max(1.0, yb):
                    break
            y = yb
        xn = xs(y)
        self.x2 = self.x1 if self.x1 is not None else x.copy()
        self.x1 = x.copy()
        self.low, self.upp = low, upp
        return xn


# ---- the driver -----------------------------------------------------------------------


def steady(sim, chunk: int = 500, tol: float = 1e-10, max_steps: int = 500000) -> int:
    """Run until max |u(t + chunk) - u(t)| <= tol * max |u|, or for at
    most ``max_steps`` (whole chunks); returns the steps it ran."""
    prev = sim.velocity()
    for k in range(1, max_steps // chunk + 1):
        sim.run(chunk)
        u = sim.velocity()
        if np.abs(u - prev).max() <= tol * max(np.abs(u).max(), 1e-300):
            return k * chunk
        prev = u
    return max_steps // chunk * chunk


@dataclass
class Result:
    x: np.ndarray             # design densities (grid shape; 0 outside the design cells)
    x_bar: np.ndarray         # filtered and projected densities
    alpha: np.ndarray         # Brinkman field of the final design
    objective: float          # J of the final design
    history: list = field(default_factory=list)  # per iteration: dict(J, volume, change, steps, ...)


def topology_optimize(sim, objective, design, volume_fraction: float, alpha_max: float,
                      alpha_min: float = 0.0, q=0.1, filter_radius: float = 1.5,
                      beta=0.0, eta: float = 0.5, iterations: int = 200, x0=None,
                      move: float = 0.2, tol_change: float = 1e-3, steady_tol: float = 1e-10,
                      adjoint_tol: float = 1e-8, callback=None, verbose: bool = True) -> Result:
    """Minimize ``objective`` (a :class:`lattiflow.adjoint.Objective`) over the
    density on the cells where ``design`` is True, with mean density (fluid
    fraction) at most ``volume_fraction``.

    ``sim`` is a set-up :class:`lattiflow.Solver` (geometry, boundaries, state);
    cells outside ``design`` keep alpha = 0. ``q`` and ``beta`` may be
    callables of the iteration number for continuation. Stops when the largest
    design change is below ``tol_change`` (after any continuation finished)
    or after ``iterations``. ``callback(it, x_bar, J)`` is called every iteration.
    """
    from . import _experimental  # noqa: PLC0415
    _experimental("Topology optimization (lattiflow.optimize.topology_optimize)")
    design = np.asarray(design, bool)
    if design.shape != tuple(sim.shape):
        raise ValueError(f"design must have shape {tuple(sim.shape)}")
    if iterations < 1:
        raise ValueError(f"iterations must be at least 1, got {iterations}")
    nd = int(design.sum())
    qf = q if callable(q) else (lambda it: q)
    bf = beta if callable(beta) else (lambda it: beta)
    filt = DensityFilter(design, filter_radius)
    x = np.full(nd, volume_fraction) if x0 is None else np.asarray(x0, dtype=np.float64)[design]
    mma = MMA(nd, move=move)
    hist = []
    scale = None
    for it in range(iterations):
        grid = np.zeros(design.shape)
        grid[design] = x
        xt = filt.apply(grid)
        xb, dxb = projection(xt, bf(it), eta)
        a, da = bp_interpolation(xb, alpha_min, alpha_max, qf(it))
        alpha = np.where(design, a, 0.0)
        sim.set_brinkman(alpha)
        steps = steady(sim, tol=steady_tol)
        r = sim.adjoint(objective, tolerance=adjoint_tol)
        if not r["converged"]:
            warnings.warn(f"iteration {it}: the adjoint did not converge (residual "
                          f"{r['residual']:.1e}); the gradient is not reliable", stacklevel=2)
        J = r["objective"]
        dJ = filt.transpose(np.where(design, r["gradient"] * da * dxb, 0.0))[design]
        vol = xb[design].mean()
        dvol = filt.transpose(np.where(design, dxb / nd, 0.0))[design]
        if scale is None:
            scale = 1.0 / max(abs(J), 1e-300)
        xn = mma.update(x, J * scale, dJ * scale, vol / volume_fraction - 1.0, dvol / volume_fraction)
        change = float(np.abs(xn - x).max())
        hist.append(dict(J=J, volume=vol, change=change, steps=steps, adjoint_steps=r["steps"],
                         adjoint_residual=r["residual"], q=qf(it), beta=bf(it)))
        if verbose:
            print(f"it {it:4d}  J {J:.6e}  vol {vol:.4f}  change {change:.3e}  "
                  f"steps {steps} / {r['steps']}", flush=True)
        if callback is not None:
            callback(it, xb, J)
        x = xn
        settled = all(qf(k) == qf(it) and bf(k) == bf(it) for k in range(it + 1, iterations))
        if settled and change < tol_change:
            break
    grid = np.zeros(design.shape)
    grid[design] = x
    xb, _ = projection(filt.apply(grid), bf(it), eta)
    a, _ = bp_interpolation(xb, alpha_min, alpha_max, qf(it))
    alpha = np.where(design, a, 0.0)
    sim.set_brinkman(alpha)
    steady(sim, tol=steady_tol)
    return Result(grid, np.where(design, xb, 0.0), alpha, sim.objective(objective), hist)

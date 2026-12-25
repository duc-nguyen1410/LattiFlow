"""Shape sensitivities: gradients of flow objectives with respect to the shape
of a body (docs/adjoint-guide.md "Shape sensitivities").

The body enters the step in one of two smooth ways, set on a
:class:`lattiflow.Solver`:

* markers (IBM, multi-direct forcing with Peskin's 4-point delta):
  :func:`set_markers` with positions and weights, e.g. from
  :meth:`FourierShape.markers`;
* links (interpolated bounce-back, Bouzidi): :func:`set_links` with the link
  cells, directions and wall fractions q, e.g. from :meth:`FourierShape.links`
  (2D).

:func:`adjoint` returns dJ/dX, dJ/dw and dJ/dq at a steady state; chain them to
the shape parameters with the Jacobians of :class:`FourierShape`
(:meth:`FourierShape.gradient`), or of :class:`CurveShape` for an outline of
your own.

Example (drag of a body at a steady state)::

    shape = FourierShape(center=(80, 50), area=np.pi * 10**2, modes=4)
    p = np.zeros(shape.num_params)
    X, w, dX, dw = shape.markers(p)
    set_markers(sim, X, w)
    sim.run(20000)
    r = adjoint(sim, marker_force=(1, 0))     # J = x-force on the body
    dJdp = shape.gradient(p, r)
"""
from __future__ import annotations

import numpy as np

from .adjoint import Objective

__all__ = ["FourierShape", "CurveShape", "set_markers", "set_links", "clear", "objective", "adjoint",
           "tangent_step", "adjoint_step", "D2Q9_C"]

# D2Q9 velocities in the solver's order (stencils.hpp)
D2Q9_C = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]])


# ---- solver wrappers --------------------------------------------------------------------
def set_markers(sim, positions, weights, velocity=(0.0, 0.0, 0.0)) -> None:
    """IBM markers of a body whose shape is a design variable: ``positions``
    (M, dim) or (M, 3) in lattice units (cell (i, j) has its centre at
    (i + 1/2, j + 1/2)), ``weights`` (M) (patch length in 2D, area in 3D) and
    the body velocity. From now on :meth:`Solver.run` uses the shape step."""
    X = np.asarray(positions, dtype=np.float64)
    X3 = np.zeros((X.shape[0], 3))
    X3[:, :X.shape[1]] = X
    if X.shape[1] == 2:
        X3[:, 2] = 0.5
    v = [float(a) for a in velocity] + [0.0] * (3 - len(velocity))
    sim._c.set_shape_markers(X3.ravel(), np.ascontiguousarray(weights, dtype=np.float64), v[:3])


def set_links(sim, cells, directions, fractions) -> None:
    """Interpolated bounce-back links: ``cells`` (L, dim) fluid cells,
    ``directions`` (L) the lattice direction k towards the wall (the cell
    cell + c_k must be a static Wall cell of the geometry) and ``fractions``
    (L), the distance to the wall in units of |c_k|, in (0, 1]."""
    c = np.asarray(cells, dtype=np.int32)
    c3 = np.zeros((c.shape[0], 3), dtype=np.int32)
    c3[:, :c.shape[1]] = c
    sim._c.set_shape_links(c3.ravel(), np.ascontiguousarray(directions, dtype=np.int32),
                           np.ascontiguousarray(fractions, dtype=np.float64))


def clear(sim) -> None:
    """Remove the shape markers and links."""
    sim._c.clear_shape()


def _dir3(d):
    d = [float(a) for a in (d if d is not None else ())]
    return (d + [0.0] * 3)[:3]


def _flow_only(obj):
    if obj.scalar is not None or obj.scalar_flux is not None or obj.flux_id:
        raise ValueError("shape: an objective with scalar terms is not supported (flow terms only)")
    return obj


def objective(sim, obj: Objective | None = None, marker_force=None) -> float:
    """J at the current state: ``obj`` (its wall-force term with the
    interpolated links) plus ``marker_force . (-sum_m w_m F_m)``, the force of
    the flow on the marker body along ``marker_force``."""
    obj = _flow_only(obj if obj is not None else Objective())
    return sim._c.shape_objective(*obj._args(sim), _dir3(marker_force))


def adjoint(sim, obj: Objective | None = None, marker_force=None, max_steps: int = 200000,
            tolerance: float = 1e-10, check_every: int = 100) -> dict:
    """Steady adjoint around the current (converged steady) state. Returns a
    dict: ``objective``, ``positions`` dJ/dX (M, 3), ``weights`` dJ/dw (M),
    ``fractions`` dJ/dq (L), ``steps``, ``residual``, ``converged``,
    ``mass_mode``."""
    obj = _flow_only(obj if obj is not None else Objective())
    r = sim._c.shape_adjoint(*obj._args(sim), _dir3(marker_force), int(max_steps), float(tolerance),
                             int(check_every))
    r["positions"] = r["positions"].reshape(-1, 3)
    return r


def tangent_step(sim, v, dpositions=None, dweights=None, dfractions=None) -> np.ndarray:
    """One shape step linearized at the current state: the change of the next
    populations for changes of the populations ``v`` (shape ``(*shape, q)``), the
    marker positions (M, 3), weights (M) and link fractions (L)."""
    def flat(a):
        return np.zeros(0) if a is None else np.ascontiguousarray(a, dtype=np.float64).ravel()
    out = sim._c.shape_tangent_step(flat(v), flat(dpositions), flat(dweights), flat(dfractions))
    return out.reshape(*sim.shape, -1)


def adjoint_step(sim, w):
    """Transpose of :func:`tangent_step`: ``(populations, positions (M, 3),
    weights, fractions)``."""
    p, x, wt, q = sim._c.shape_adjoint_step(np.ascontiguousarray(w, dtype=np.float64).ravel())
    return p.reshape(*sim.shape, -1), x.reshape(-1, 3), wt, q


# ---- a 2D shape: radial Fourier series ----------------------------------------------------
class FourierShape:
    """Closed 2D curve r(theta) = r0 + sum_{k=2..K} (a_k cos k theta + b_k sin k theta)
    around ``center``. Parameters p = (a_2..a_K, b_2..b_K); the k = 1 modes
    (translation) are left out. With ``area`` given, r0 follows from the
    fixed area A = pi r0^2 + pi/2 sum (a_k^2 + b_k^2); otherwise r0 = ``r0``.

    ``markers(p)``: N markers at theta_m = 2 pi (m + 1/2) / N on the curve,
    moved ``retraction`` inwards along the normal (as WallMethod::IBM), weight
    |dP/dtheta| 2 pi / N, with the Jacobians. ``links(p, nx, ny)``: the cells
    inside the curve and the interpolated bounce-back links of the fluid
    cells around it (D2Q9) with dq/dp."""

    def __init__(self, center, modes: int = 4, r0: float | None = None, area: float | None = None,
                 n_markers: int | None = None, retraction: float = 0.5):
        if (r0 is None) == (area is None):
            raise ValueError("give exactly one of r0 and area")
        self.center = np.asarray(center, dtype=np.float64)
        self.K = int(modes)
        self.r0_fixed, self.area = r0, area
        rr = r0 if r0 is not None else np.sqrt(area / np.pi)
        self.n = int(n_markers) if n_markers is not None else max(16, int(np.ceil(2 * np.pi * rr / 0.7)))
        self.retraction = float(retraction)

    @property
    def num_params(self) -> int:
        return 2 * (self.K - 1)

    def _ab(self, p):
        p = np.asarray(p, dtype=np.float64)
        return p[:self.K - 1], p[self.K - 1:]

    def r0(self, p):
        """r0 and dr0/dp."""
        if self.area is None:
            return self.r0_fixed, np.zeros(self.num_params)
        p = np.asarray(p, dtype=np.float64)
        s = self.area / np.pi - 0.5 * np.dot(p, p)
        if s <= 0:
            raise ValueError("FourierShape: the modes are too large for the area")
        r0 = np.sqrt(s)
        return r0, -0.5 * p / r0

    def radius(self, p, theta):
        """r, dr/dtheta, d2r/dtheta2 and dr/dp (len(theta), P), d(dr/dtheta)/dp."""
        a, b = self._ab(p)
        r0, dr0 = self.r0(p)
        th = np.asarray(theta, dtype=np.float64)
        k = np.arange(2, self.K + 1)
        C, S = np.cos(np.outer(th, k)), np.sin(np.outer(th, k))
        r = r0 + C @ a + S @ b
        rt = (-S * k) @ a + (C * k) @ b
        rtt = (-C * k**2) @ a + (-S * k**2) @ b
        drdp = np.hstack([C, S]) + dr0[None, :]
        drtdp = np.hstack([-S * k, C * k])
        return r, rt, rtt, drdp, drtdp

    def area_of(self, p):
        a, b = self._ab(p)
        r0, _ = self.r0(p)
        return np.pi * r0**2 + 0.5 * np.pi * (np.dot(a, a) + np.dot(b, b))

    def curve(self, p, n: int = 400):
        th = np.linspace(0, 2 * np.pi, n + 1)
        r = self.radius(p, th)[0]
        return self.center[0] + r * np.cos(th), self.center[1] + r * np.sin(th)

    def markers(self, p):
        """X (N, 2), w (N), dX/dp (N, 2, P), dw/dp (N, P)."""
        th = 2 * np.pi * (np.arange(self.n) + 0.5) / self.n
        dth = 2 * np.pi / self.n
        A, B, _, dA, dB = self.radius(p, th)
        er = np.stack([np.cos(th), np.sin(th)], 1)
        et = np.stack([-np.sin(th), np.cos(th)], 1)
        s = np.sqrt(A**2 + B**2)
        nrm = (A[:, None] * er - B[:, None] * et) / s[:, None]       # outward normal
        X = self.center + A[:, None] * er - self.retraction * nrm
        w = s * dth
        dn_dA = er / s[:, None] - nrm * (A / s**2)[:, None]
        dn_dB = -et / s[:, None] - nrm * (B / s**2)[:, None]
        dX_dA = er - self.retraction * dn_dA
        dX_dB = -self.retraction * dn_dB
        dX = dX_dA[:, :, None] * dA[:, None, :] + dX_dB[:, :, None] * dB[:, None, :]
        dw = ((A / s)[:, None] * dA + (B / s)[:, None] * dB) * dth
        return X, w, dX, dw

    def _g(self, p, P):
        """Level set g = |P - c| - r(theta) (> 0 outside), its gradient in P and dg/dp."""
        d = P - self.center
        rho = np.hypot(d[..., 0], d[..., 1])
        th = np.arctan2(d[..., 1], d[..., 0])
        r, rt, _, drdp, _ = self.radius(p, th.ravel())
        e_r = d / rho[..., None]
        e_t = np.stack([-e_r[..., 1], e_r[..., 0]], -1)
        grad = e_r - (rt.reshape(rho.shape) / rho)[..., None] * e_t
        return rho - r.reshape(rho.shape), grad, -drdp.reshape(rho.shape + (-1,))

    def links(self, p, nx: int, ny: int, solid=None):
        """Raster and links on an nx x ny D2Q9 grid. Returns ``solid`` (nx, ny)
        bool (cell centre inside the curve), ``cells`` (L, 2), ``dirs`` (L),
        ``q`` (L) and ``dq`` (L, P) (implicit differentiation of g(x + q c_k) = 0).
        Pass ``solid`` to keep a given raster (topology fixed, e.g. for finite
        differences); every link must then still cross the curve."""
        xs = np.arange(nx) + 0.5
        ys = np.arange(ny) + 0.5
        Pc = np.stack(np.meshgrid(xs, ys, indexing="ij"), -1)
        if solid is None:
            solid = self._g(p, Pc)[0] <= 0
        cells, dirs = [], []
        for k in range(1, 9):
            cx, cy = D2Q9_C[k]
            nb = np.roll(np.roll(solid, -cx, 0), -cy, 1)   # solid(x + c_k)
            ii, jj = np.nonzero(~solid & nb)
            cells += list(zip(ii, jj))
            dirs += [k] * len(ii)
        cells = np.array(cells, dtype=np.int64).reshape(-1, 2)
        dirs = np.array(dirs, dtype=np.int64)
        P0 = cells + 0.5
        ck = D2Q9_C[dirs].astype(np.float64)
        lo, hi = np.zeros(len(dirs)), np.ones(len(dirs))
        g0 = self._g(p, P0)[0]
        g1 = self._g(p, P0 + ck)[0]
        if np.any(g0 <= 0) or np.any(g1 > 0):
            raise ValueError("FourierShape.links: a link does not cross the curve (raster out of date)")
        for _ in range(60):  # bisection, then Newton polish
            mid = 0.5 * (lo + hi)
            gm = self._g(p, P0 + mid[:, None] * ck)[0]
            lo = np.where(gm > 0, mid, lo)
            hi = np.where(gm > 0, hi, mid)
        q = 0.5 * (lo + hi)
        for _ in range(3):
            g, gr, _ = self._g(p, P0 + q[:, None] * ck)
            q = q - g / np.einsum("la,la->l", gr, ck)
        g, gr, gp = self._g(p, P0 + q[:, None] * ck)
        dq = -gp / np.einsum("la,la->l", gr, ck)[:, None]
        return solid, cells, dirs, q, dq

    def gradient(self, p, result, links=None) -> np.ndarray:
        """dJ/dp from an :func:`adjoint` result: the marker parts (dX/dp, dw/dp
        of :meth:`markers`) and, with ``links`` = the dq/dp of :meth:`links`,
        the link part."""
        g = np.zeros(self.num_params)
        if len(result["weights"]):
            _, _, dX, dw = self.markers(p)
            g += np.einsum("ma,map->p", result["positions"][:, :2], dX) + result["weights"] @ dw
        if links is not None and len(result["fractions"]):
            g += result["fractions"] @ links
        return g


# ---- a 2D shape: any closed curve ---------------------------------------------------------
class CurveShape:
    """A smooth closed 2D curve of your own as a body with design variables:
    ``outline(p, s)`` returns x and y in lattice units at the positions ``s`` in
    [0, 2 pi], once around the body, for the design variables ``p`` (which should
    be of order one).

    ``n_markers``: enough that neighbours stay less than a cell apart for every
    shape that can come up; ``retraction`` as in :class:`FourierShape`. The
    derivative along the curve is taken by FFT, the Jacobians by central
    differences of ``outline`` with the step ``dp``."""

    def __init__(self, outline, n_markers: int, retraction: float = 0.5, dp: float = 1e-4):
        self.outline, self.n = outline, int(n_markers)
        self.retraction, self.dp = float(retraction), float(dp)

    def _markers(self, p):
        s = 2 * np.pi * (np.arange(self.n) + 0.5) / self.n
        P = np.stack(self.outline(p, s), 1)
        k = np.fft.rfftfreq(self.n, 1 / self.n)
        k[-1] *= self.n % 2                      # an even n: the highest wave has no derivative
        T = np.fft.irfft(1j * k[:, None] * np.fft.rfft(P, axis=0), self.n, axis=0)
        length = np.hypot(T[:, 0], T[:, 1])
        normal = np.stack([T[:, 1], -T[:, 0]], 1) / length[:, None]
        normal *= np.sign(np.sum(P * normal * length[:, None]))   # outward, whichever way s runs
        return P - self.retraction * normal, length * 2 * np.pi / self.n

    def markers(self, p):
        """The markers for the design variables ``p``: X (N, 2), w (N) and their
        derivatives dX/dp (N, 2, P), dw/dp (N, P)."""
        p = np.asarray(p, dtype=np.float64)
        steps = self.dp * np.eye(len(p))
        pairs = [(self._markers(p + h), self._markers(p - h)) for h in steps]
        dX = np.stack([(a[0] - b[0]) / (2 * self.dp) for a, b in pairs], -1)
        dw = np.stack([(a[1] - b[1]) / (2 * self.dp) for a, b in pairs], -1)
        return *self._markers(p), dX, dw

    def curve(self, p, n: int = 400):
        """x and y of the closed outline for the design variables ``p`` at ``n`` + 1
        points (the last one is the first again), in lattice units."""
        return self.outline(np.asarray(p, dtype=np.float64), np.linspace(0, 2 * np.pi, n + 1))

    def area_of(self, p, n: int = 4000):
        """Area inside the outline for the design variables ``p``, from ``n`` points."""
        x, y = self.curve(p, n)
        return 0.5 * abs(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))

    def gradient(self, p, result) -> np.ndarray:
        """dJ/dp at the design variables ``p`` from the ``result`` of :func:`adjoint`."""
        _, _, dX, dw = self.markers(p)
        return np.einsum("ma,map->p", result["positions"][:, :2], dX) + result["weights"] @ dw

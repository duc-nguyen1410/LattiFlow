"""Objectives for the discrete adjoint (docs/algorithms/adjoint.md).

An :class:`Objective` is a sum of optional terms over the fluid cells, with
rho and u the density and velocity the collision uses::

    J = sum [ a rho + b . (rho u) + c/2 |u - u_t|^2 ]
      + dissipation * sum [ sigma:sigma / (2 rho nu) + alpha rho |u|^2 ]
      + force_direction . F(force_id)
      + sum_s sum [ scalar_s C_s + scalar_flux_s . F_s ] + flux_scale * Q

with, for solvers with scalars, C_s the value of scalar s, F_s its flux per
cell (advective + diffusive) and Q the net flux of scalar ``flux_scalar`` from
boundary ``flux_id`` into the fluid per step (docs/adjoint-guide.md §14).

Use it with :meth:`lattiflow.Solver.objective` and :meth:`lattiflow.Solver.adjoint`.
The builders below give the common ones (lattice units throughout).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Objective:
    """Weights of J. Arrays have the solver shape (``a``, ``c``) or
    ``(dim, *shape)`` (``b``, ``u_target``); ``None`` leaves a term out."""

    a: np.ndarray | None = None
    b: np.ndarray | None = None
    c: np.ndarray | None = None
    u_target: np.ndarray | None = None
    dissipation: float = 0.0
    force_id: int = 0
    force_direction: tuple = (0.0, 0.0, 0.0)
    scalar: np.ndarray | None = None       # (num_scalars, *shape)
    scalar_flux: np.ndarray | None = None  # (num_scalars, dim, *shape)
    flux_id: int = 0                       # boundary id of the wall flux term (0: none)
    flux_scalar: int = 0
    flux_scale: float = 0.0

    def __add__(self, other: "Objective") -> "Objective":
        def add(p, q):
            if p is None:
                return q
            return p if q is None else p + q

        if self.u_target is not None and other.u_target is not None:
            raise ValueError("Objective: the sum of two velocity-target terms is not supported "
                             "(one u_target per objective). Run the adjoint once for each "
                             "objective and add the gradients.")
        if self.c is not None and other.c is not None and (
                self.u_target is not None or other.u_target is not None):
            raise ValueError("Objective: the sum of a velocity-target term and a |u|^2 term without "
                             "u_target is not supported (the target would apply to both). Run the "
                             "adjoint once for each objective and add the gradients.")
        if self.force_id and other.force_id and self.force_id != other.force_id:
            raise ValueError(
                f"Objective: the sum of forces on two boundaries (ids {self.force_id} and "
                f"{other.force_id}) is not supported (one boundary id per objective). Run the "
                "adjoint once for each and add the gradients.")
        fd = np.add(self.force_direction, other.force_direction) if (
            self.force_id and other.force_id) else (
            self.force_direction if self.force_id else other.force_direction)
        if self.flux_id and other.flux_id and (self.flux_id, self.flux_scalar) != (
                other.flux_id, other.flux_scalar):
            raise ValueError(
                "Objective: the sum of boundary fluxes on two boundaries or of two scalars is not "
                "supported (one boundary id and one scalar per objective). Run the adjoint once "
                "for each and add the gradients.")
        fs = self.flux_scale * bool(self.flux_id) + other.flux_scale * bool(other.flux_id)
        return Objective(add(self.a, other.a), add(self.b, other.b), add(self.c, other.c),
                         self.u_target if self.u_target is not None else other.u_target,
                         self.dissipation + other.dissipation, self.force_id or other.force_id,
                         tuple(float(v) for v in fd), add(self.scalar, other.scalar),
                         add(self.scalar_flux, other.scalar_flux), self.flux_id or other.flux_id,
                         self.flux_scalar if self.flux_id else other.flux_scalar, fs)

    def scaled(self, s: float) -> "Objective":
        """s * J."""
        m = (lambda v: None if v is None else s * v)
        return Objective(m(self.a), m(self.b), m(self.c), self.u_target, s * self.dissipation,
                         self.force_id, tuple(s * float(v) for v in self.force_direction),
                         m(self.scalar), m(self.scalar_flux), self.flux_id, self.flux_scalar,
                         s * self.flux_scale)

    def _args(self, solver) -> tuple:
        shape, dim = tuple(solver.shape), solver.dim

        def flat(v, shp, name):
            if v is None:
                return np.zeros(0)
            v = np.asarray(v, dtype=np.float64)
            if v.shape != shp:
                raise ValueError(f"Objective.{name} must have shape {shp}, got {v.shape}")
            return np.ascontiguousarray(v).ravel()

        fd = [float(v) for v in self.force_direction] + [0.0] * (3 - len(self.force_direction))
        return (flat(self.a, shape, "a"), flat(self.b, (dim,) + shape, "b"),
                flat(self.c, shape, "c"), flat(self.u_target, (dim,) + shape, "u_target"),
                float(self.dissipation), int(self.force_id), fd[:3])

    def _scalar_args(self, solver) -> tuple:
        shape, ns = tuple(solver.shape), solver.num_scalars

        def flat(v, shp, name):
            if v is None:
                return np.zeros(0)
            if ns == 0:
                raise ValueError(f"Objective.{name} needs a solver with scalars")
            v = np.asarray(v, dtype=np.float64)
            if v.shape != shp:
                raise ValueError(f"Objective.{name} must have shape {shp}, got {v.shape}")
            return np.ascontiguousarray(v).ravel()

        return (flat(self.scalar, (ns,) + shape, "scalar"),
                flat(self.scalar_flux, (ns, solver.dim) + shape, "scalar_flux"),
                int(self.flux_id), int(self.flux_scalar), float(self.flux_scale))


def _plane(shape, axis: int, index: int) -> np.ndarray:
    m = np.zeros(shape)
    sl = [slice(None)] * len(shape)
    sl[axis] = index
    m[tuple(sl)] = 1.0
    return m


def flow_rate(solver, axis: int, index: int) -> Objective:
    """Flow rate through the plane ``index`` normal to ``axis``: sum of rho u_axis."""
    shape = tuple(solver.shape)
    b = np.zeros((solver.dim,) + shape)
    b[axis] = _plane(shape, axis, index)
    return Objective(b=b)


def mean_pressure(solver, axis: int, index: int) -> Objective:
    """Mean pressure rho/3 over the fluid cells of a plane normal to ``axis``."""
    shape = tuple(solver.shape)
    m = _plane(shape, axis, index) * (solver.geometry == 0)
    return Objective(a=m / (3.0 * m.sum()))


def pressure_drop(solver, axis: int, upstream: int, downstream: int) -> Objective:
    """Mean pressure on plane ``upstream`` minus that on plane ``downstream``."""
    return mean_pressure(solver, axis, upstream) + mean_pressure(solver, axis, downstream).scaled(-1.0)


def dissipation(scale: float = 1.0) -> Objective:
    """Total dissipation, viscous plus Brinkman, times ``scale``."""
    return Objective(dissipation=float(scale))


def force(id: int, direction) -> Objective:
    """``direction . F``, F the momentum-exchange force on boundary ``id`` (drag, lift)."""
    return Objective(force_id=int(id), force_direction=tuple(float(v) for v in direction))


def velocity_target(target, weight) -> Objective:
    """``sum weight/2 |u - target|^2``: match a velocity profile where weight > 0."""
    return Objective(c=np.asarray(weight, dtype=np.float64),
                     u_target=np.asarray(target, dtype=np.float64))


# ---- scalar objectives (solvers with scalars; docs/adjoint-guide.md §14) ----
def _scalar_weight(solver, s: int, w) -> np.ndarray:
    out = np.zeros((solver.num_scalars,) + tuple(solver.shape))
    out[s] = w
    return out


def mean_scalar(solver, mask=None, s: int = 0) -> Objective:
    """Mean of scalar ``s`` (e.g. temperature) over the fluid cells where
    ``mask`` is True (default: all fluid cells)."""
    m = (solver.geometry == 0) if mask is None else (np.asarray(mask, bool) & (solver.geometry == 0))
    return Objective(scalar=_scalar_weight(solver, s, m / m.sum()))


def scalar_at(solver, points, s: int = 0) -> Objective:
    """Sum of scalar ``s`` at the cells ``points`` (a list of index tuples)."""
    w = np.zeros(tuple(solver.shape))
    for p in points:
        w[tuple(p)] += 1.0
    return Objective(scalar=_scalar_weight(solver, s, w))


def scalar_flux(solver, axis: int, index: int, s: int = 0) -> Objective:
    """Flux of scalar ``s`` (advective + diffusive) summed over the fluid cells
    of the plane ``index`` normal to ``axis``, in the +axis direction."""
    shape = tuple(solver.shape)
    q = np.zeros((solver.num_scalars, solver.dim) + shape)
    q[s, axis] = _plane(shape, axis, index) * (solver.geometry == 0)
    return Objective(scalar_flux=q)


def boundary_flux(id: int, s: int = 0, scale: float = 1.0) -> Objective:
    """``scale`` times the net flux of scalar ``s`` from boundary ``id`` into
    the fluid per step (heat rate of a heated wall), summed over its links."""
    return Objective(flux_id=int(id), flux_scalar=int(s), flux_scale=float(scale))


def nusselt(id: int, length: float, area: float, diffusivity: float, delta: float,
            s: int = 0) -> Objective:
    """Mean Nusselt number of boundary ``id``: Q L / (A D dT), Q its heat rate
    (:func:`boundary_flux`), L a length, A the wall area (lattice faces), D the
    fluid diffusivity and dT the temperature difference."""
    return boundary_flux(id, s, length / (area * diffusivity * delta))

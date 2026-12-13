"""Objectives for the discrete adjoint (docs/algorithms/adjoint.md).

An :class:`Objective` is a sum of optional terms over the fluid cells, with
rho and u the density and velocity the collision uses::

    J = sum [ a rho + b . (rho u) + c/2 |u - u_t|^2 ]
      + dissipation * sum [ sigma:sigma / (2 rho nu) + alpha rho |u|^2 ]
      + force_direction . F(force_id)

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

    def __add__(self, other: "Objective") -> "Objective":
        def add(p, q):
            if p is None:
                return q
            return p if q is None else p + q

        if self.u_target is not None and other.u_target is not None:
            raise ValueError("Objective: only one velocity target term")
        if self.force_id and other.force_id and self.force_id != other.force_id:
            raise ValueError("Objective: only one force term")
        fd = np.add(self.force_direction, other.force_direction) if (
            self.force_id and other.force_id) else (
            self.force_direction if self.force_id else other.force_direction)
        return Objective(add(self.a, other.a), add(self.b, other.b), add(self.c, other.c),
                         self.u_target if self.u_target is not None else other.u_target,
                         self.dissipation + other.dissipation, self.force_id or other.force_id,
                         tuple(float(v) for v in fd))

    def scaled(self, s: float) -> "Objective":
        """s * J."""
        m = (lambda v: None if v is None else s * v)
        return Objective(m(self.a), m(self.b), m(self.c), self.u_target, s * self.dissipation,
                         self.force_id, tuple(s * float(v) for v in self.force_direction))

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

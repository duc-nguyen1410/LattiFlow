"""Finite-volume schemes of a scalar, for ``add_scalar(..., scheme=...)``.

``scheme="fv"`` is ``FiniteVolume()`` and ``scheme="weno5"`` is
``FiniteVolume(advection=WENO())``. All of them keep one value C per cell and move
rho C between the cells with the mass that the lattice links carry through the faces;
they differ in the value C_f that this mass takes along. Below, c is the cell that the
flow comes from, b the cell behind it and d the cell beyond the face.
"""
from __future__ import annotations

from dataclasses import dataclass


def _check(what, value, allowed):
    if value not in allowed:
        raise ValueError(f"{what} must be {' or '.join(map(repr, allowed))}, got {value!r}")


@dataclass(frozen=True)
class MUSCL:
    """Face values from limited slopes: a scalar that starts between two values stays between
    them (to round-off, without sources), also with diffusion and at walls. Only a wall with a given
    flux takes it out, which is right, not an error: above the larger value if it adds scalar, below
    the smaller if it takes scalar out. Second order where the scalar is smooth; the limiter flattens
    maxima and minima. Two stages in time (SSP-RK2).

    Parameters
    ----------
    limiter : str
        ``"van_albada"`` (default): C_f = c + s/4 [(1 - s/3) (c - b) + (1 + s/3) (d - c)] with
        s = 2 (c - b) (d - c) / [(c - b)^2 + (d - c)^2], or 0 if the two differences have
        opposite signs. ``"minmod"``: C_f = c + half of the smaller of the two differences, or
        c if they have opposite signs; more diffusive.
    """
    limiter: str = "van_albada"

    def __post_init__(self):
        _check("MUSCL: limiter", self.limiter, ("van_albada", "minmod"))


@dataclass(frozen=True)
class WENO:
    """Fifth-order WENO-Z face values, the least diffusive for sharp fronts; the values can leave
    the bounds of the start by a small amount. Three stages in time (SSP-RK3). ``order``: 5."""
    order: int = 5

    def __post_init__(self):
        _check("WENO: order", self.order, (5,))


@dataclass(frozen=True)
class UpwindBiased:
    """Face values from the side that the flow comes from, without a limiter. Two stages in time
    (SSP-RK2).

    Parameters
    ----------
    order : int
        3 (default): C_f = (-b + 5 c + 2 d) / 6, with over- and undershoots at sharp fronts.
        1: C_f = c, which keeps the bounds and is very diffusive.
    """
    order: int = 3

    def __post_init__(self):
        _check("UpwindBiased: order", self.order, (3, 1))


@dataclass(frozen=True)
class Centered:
    """Face values C_f = (c + d) / 2: no diffusion of its own, but oscillations where the grid does
    not resolve the scalar. Three stages in time (SSP-RK3). ``order``: 2."""
    order: int = 2

    def __post_init__(self):
        _check("Centered: order", self.order, (2,))


# Names of the schemes in _core (kSchemes in bindings.cpp).
_NAMES = {MUSCL("van_albada"): "fv", MUSCL("minmod"): "fv-minmod", WENO(5): "weno5",
          UpwindBiased(3): "fv-upwind3", UpwindBiased(1): "fv-upwind1", Centered(2): "fv-centered2"}


@dataclass(frozen=True)
class FiniteVolume:
    """Finite-volume scheme of a scalar: ``sim.add_scalar(D, scheme=lf.FiniteVolume(...))``.
    :meth:`lattiflow.Solver.add_scalar` has the equations and the limits.

    Parameters
    ----------
    advection : MUSCL, WENO, UpwindBiased or Centered
        The values at the faces. Default ``MUSCL()``, which keeps the bounds of the scalar.
    bounds : None
        Not available yet: limits for the values of a scheme that does not keep them itself.
    """
    advection: MUSCL | WENO | UpwindBiased | Centered = MUSCL()
    bounds: None = None

    def __post_init__(self):
        if not isinstance(self.advection, (MUSCL, WENO, UpwindBiased, Centered)):
            raise TypeError("FiniteVolume: advection must be lf.MUSCL(), lf.WENO(), "
                            f"lf.UpwindBiased() or lf.Centered(), got {self.advection!r}")
        if self.bounds is not None:
            raise NotImplementedError("FiniteVolume: bounds is not available yet; "
                                      "advection=lf.MUSCL() keeps the bounds of the scalar")


def scheme_name(scheme) -> str:
    """The name of a scheme: that of a :class:`FiniteVolume`, or ``scheme`` itself."""
    if isinstance(scheme, FiniteVolume):
        return _NAMES[scheme.advection]
    names = ("lattice", *_NAMES.values())
    if scheme not in names:
        raise ValueError(f"scheme must be 'lattice', 'weno5', 'fv' or a lf.FiniteVolume(...), "
                         f"got {scheme!r}")
    return scheme

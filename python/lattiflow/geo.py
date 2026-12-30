"""Slow flow in the Earth: a viscosity that depends on the temperature, gravity towards a centre.

The scalar gets its name first: the viscosity reads it as ``T``.

::

    from lattiflow import geo
    sim.add_scalar(kappa, name="T", buoyancy=geo.radial_buoyancy(1.0, centre=(0.5, 0.5)))
    sim.set_viscosity(geo.viscosity(nu, contrast=100.0, cold=0.0, hot=1.0))
"""

from __future__ import annotations

import numpy as _np

from .reactions import _named, _number

__all__ = ["viscosity", "radial_buoyancy"]


def viscosity(viscosity: float, contrast: float, cold: float, hot: float, temperature: str = "T"):
    """``viscosity contrast^(-(T - cold) / (hot - cold))`` for :meth:`lattiflow.Simulation.set_viscosity`:
    the kinematic ``viscosity`` (m²/s) at the temperature ``cold``, ``contrast`` times smaller at ``hot``
    (the Frank-Kamenetskii form used for convection in the mantle). ``temperature``: name of the scalar."""
    nu, c = _number("viscosity", viscosity, True), _number("contrast", contrast, True)
    lo, hi = _number("cold", cold), _number("hot", hot)
    if lo == hi:
        raise ValueError("cold and hot must differ")
    rate = float(_np.log(c)) / (hi - lo)
    return _named([temperature], lambda T: nu * _np.exp(-rate * (T - lo)))


def radial_buoyancy(strength: float, centre, power: float = 0.0, radius: float = 1.0):
    """Buoyancy away from a centre, for ``buoyancy=`` of :meth:`lattiflow.Simulation.add_scalar`: gravity
    points to ``centre`` and warm fluid moves away from it.

    Parameters
    ----------
    strength : float
        Acceleration for a scalar larger by 1 (m/s² per unit): gravity times the expansion coefficient.
    centre : sequence of float
        Position of the centre (m), one number per axis.
    power, radius : float
        ``strength`` holds at the distance ``radius`` (m) and changes as (distance / radius)^power: 0 the
        same everywhere (default), 1 inside a uniform ball, -2 outside of a ball.
    """
    g, p, R = _number("strength", strength), _number("power", power), _number("radius", radius, True)
    c = [_number("centre", v) for v in centre]
    if len(c) not in (2, 3):
        raise ValueError("centre has one number per axis: 2 or 3")

    def field(*x):
        d = [xi - ci for xi, ci in zip(x, c)]
        r = _np.sqrt(sum(di * di for di in d))
        r = _np.where(r > 0, r, 1.0)  # at the centre itself d = 0: no force
        size = g * (r / R) ** p / r
        return tuple(size * di for di in d)
    return (lambda x, y: field(x, y)) if len(c) == 2 else (lambda x, y, z: field(x, y, z))

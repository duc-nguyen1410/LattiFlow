"""Air near the ground: the wind profile of an inlet and sources of smoke.

For the calls of :class:`lattiflow.Simulation` with inputs in SI units.

::

    from lattiflow import atmosphere
    sim.set_boundary("x-", "velocity", velocity=atmosphere.log_wind(5.0, height=10.0, roughness=0.03, dim=2))
    sim.set_scalar_source("smoke", field=atmosphere.smoke_source(1.0, centre=(20.0, 5.0), radius=1.0))
"""

from __future__ import annotations

import numpy as _np

from .reactions import _number

__all__ = ["log_wind", "power_wind", "smoke_source"]


def _inlet(speed_at, dim, ground):
    if dim == 2:
        return lambda x, y: (speed_at(y - ground), 0.0 * y)
    if dim == 3:
        return lambda x, y, z: (speed_at(z - ground), 0.0 * z, 0.0 * z)
    raise ValueError(f"dim is 2 or 3, got {dim!r}")


def log_wind(speed: float, height: float, roughness: float, dim: int = 3, ground: float = 0.0):
    """Mean wind near the ground without heating, ``speed ln(1 + z / z0) / ln(1 + height / z0)`` along x, for
    ``velocity=`` of an inlet (:meth:`lattiflow.Simulation.set_boundary`): ``speed`` (m/s) at the
    ``height`` (m), z0 the ``roughness`` length of the ground (m). The last axis points up, ``ground`` is
    its value at the ground. The 1 makes the wind zero at the ground. ``dim``: 2 or 3, that of the
    simulation."""
    U, z0 = _number("speed", speed), _number("roughness", roughness, True)
    scale = U / float(_np.log1p(_number("height", height, True) / z0))
    return _inlet(lambda z: scale * _np.log1p(_np.maximum(z, 0.0) / z0), dim, _number("ground", ground))


def power_wind(speed: float, height: float, exponent: float, dim: int = 3, ground: float = 0.0):
    """Mean wind ``speed (z / height)^exponent`` along x, as :func:`log_wind`. An ``exponent`` of 1/7 is the
    usual value over open flat land; it grows with the roughness. ``dim`` and ``ground`` as there."""
    U, h, p = _number("speed", speed), _number("height", height, True), _number("exponent", exponent, True)
    return _inlet(lambda z: U * (_np.maximum(z, 0.0) / h) ** p, dim, _number("ground", ground))


def smoke_source(rate: float, centre, radius: float):
    """A round source, for ``field=`` of :meth:`lattiflow.Simulation.set_scalar_source`: the amount
    ``rate`` per second (the scalar's unit times m³/s; m²/s in 2D) spread as a Gaussian of the standard
    deviation ``radius`` (m) around ``centre`` (m). Keep the radius above one cell. The source has its full
    amount if it is some radii away from walls and edges."""
    c, s = [_number("centre", v) for v in centre], _number("radius", radius, True)
    if len(c) not in (2, 3):
        raise ValueError("centre has one number per axis: 2 or 3")
    peak = _number("rate", rate) / (2.0 * _np.pi * s * s) ** (0.5 * len(c))

    def field(*x):
        return peak * _np.exp(-0.5 * sum((xi - ci) ** 2 for xi, ci in zip(x, c)) / (s * s))
    return (lambda x, y: field(x, y)) if len(c) == 2 else (lambda x, y, z: field(x, y, z))

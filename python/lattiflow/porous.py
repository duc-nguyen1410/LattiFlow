"""Beds of grains as porous media: permeability from the size of the grains, reactions in the bed.

For the calls of :class:`lattiflow.Simulation` with inputs in SI units.

::

    from lattiflow import porous
    sim.add_geometry(shape, **porous.ergun(porosity=0.4, diameter=1e-3))
"""

from __future__ import annotations

import numpy as _np

from .reactions import _named, _number

__all__ = ["ergun", "kozeny_carman", "in_bed"]


def _bed(porosity, diameter, constant):
    e, d = _number("porosity", porosity, True), _number("diameter", diameter, True)
    if e >= 1.0:
        raise ValueError(f"the porosity of a bed is below 1, got {e:g}")
    return e, e**3 * d * d / (constant * (1.0 - e) ** 2)


def ergun(porosity: float, diameter: float) -> dict:
    """A bed of spheres of one ``diameter`` (m) by the equation of S. Ergun, Chem. Eng. Prog. 48, 89
    (1952): the arguments ``porosity``, ``permeability`` = porosity³ d² / (150 (1 - porosity)²) and
    ``forchheimer`` = 1.75 / sqrt(150 porosity³) of :meth:`lattiflow.Simulation.add_geometry` and
    :meth:`~lattiflow.Simulation.add_porous`."""
    e, K = _bed(porosity, diameter, 150.0)
    return {"porosity": e, "permeability": K, "forchheimer": 1.75 / (150.0 * e**3) ** 0.5}


def kozeny_carman(porosity: float, diameter: float) -> dict:
    """As :func:`ergun` for slow flow alone (Reynolds number of a grain below about 1), by the equation of
    Kozeny and Carman: ``permeability`` = porosity³ d² / (180 (1 - porosity)²), without the quadratic
    drag. ``diameter`` d of the grains in m."""
    e, K = _bed(porosity, diameter, 180.0)
    return {"porosity": e, "permeability": K, "forchheimer": 0.0}


def in_bed(rate, x=None, y=None, z=None):
    """A reaction only inside a box, for :meth:`lattiflow.Simulation.set_reaction`: ``rate`` is a function of
    scalars, and ``x``, ``y``, ``z`` are the ``(from, to)`` of the bed (m), None: everywhere on this axis::

        sim.set_reaction("c", porous.in_bed(lambda c: -2.0 * c, x=(0.1, 0.3)))

    The rate is per volume of the whole bed, grains included."""
    import inspect

    if not callable(rate):
        raise TypeError("in_bed takes a function of the scalars, e.g. lambda c: -2.0 * c")
    box = {a: (_number(a, r[0]), _number(a, r[1])) for a, r in (("x", x), ("y", y), ("z", z)) if r is not None}
    own = list(inspect.signature(rate).parameters)
    names = own + [a for a in box if a not in own]

    def f(*values):
        value = dict(zip(names, values))
        r = rate(*(value[n] for n in own))
        for a, (lo, hi) in box.items():
            r = _np.where(value[a] < lo, 0.0, _np.where(value[a] > hi, 0.0, r))
        return r
    return _named(names, f)

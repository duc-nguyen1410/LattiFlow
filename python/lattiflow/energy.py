"""Heating and cooling: heat fluxes and heat sources in watts, and the Nusselt number along a channel.

For the calls of :class:`lattiflow.Simulation` with inputs in SI units.

::

    from lattiflow import energy, materials
    water = materials.water(300.0)
    sim.set_boundary("y-", "wall", scalar=energy.wall_flux(500.0, water), scalar_bc="flux")
    sim.set_scalar_source("T", rate=energy.heating(2e4, water))
"""

from __future__ import annotations

import numpy as _np

from .reactions import _number

__all__ = ["wall_flux", "heating", "channel_nusselt", "NUSSELT_CHANNEL"]

#: Nusselt number far from the inlet of a channel between two plates in laminar flow, with twice the
#: distance of the plates as length: both plates at one temperature, or both with one heat flux
#: (R. K. Shah, A. L. London, Laminar Flow Forced Convection in Ducts, 1978).
NUSSELT_CHANNEL = {"temperature": 7.541, "flux": 8.235}


def _capacity(fluid):
    if fluid.heat_capacity is None:
        raise ValueError(f"{fluid.name}: its heat capacity is not known here; make a materials.Fluid with it")
    return fluid.density * fluid.heat_capacity


def wall_flux(heat_flux: float, fluid) -> float:
    """Heat flux of a wall in W/m² as ``scalar=`` with ``scalar_bc="flux"`` of
    :meth:`lattiflow.Simulation.set_boundary` (K m/s). Positive heats the fluid. ``fluid``: of
    :mod:`lattiflow.materials`. ``heat_flux`` in W/m²."""
    return _number("heat_flux", heat_flux) / _capacity(fluid)


def heating(power: float, fluid) -> float:
    """Heat released in the fluid in W/m³ as ``rate=`` of :meth:`lattiflow.Simulation.set_scalar_source`
    (K/s). ``power`` in W/m³; ``fluid``: of :mod:`lattiflow.materials`."""
    return _number("power", power) / _capacity(fluid)


def channel_nusselt(velocity, temperature, wall_temperature: float, height: float):
    """Nusselt number along a 2D channel with both walls (y- and y+) at ``wall_temperature``::

        Nu(x) = 2 height q / (conductivity (wall_temperature - bulk temperature))

    q the mean heat flux of the two walls into the fluid, and the bulk temperature the mean of T weighted
    with the velocity. ``velocity`` and ``temperature``: ``sim.velocity()`` and ``sim.scalar("T")`` on a
    regular grid; ``height`` in m. Returns one number per column of cells: compare with
    ``NUSSELT_CHANNEL["temperature"]`` far from the inlet."""
    u, T = _np.asarray(velocity)[0], _np.asarray(temperature)
    if u.ndim != 2 or T.shape != u.shape:
        raise ValueError("channel_nusselt needs the fields of a 2D run")
    h, Tw = _number("height", height, True) / T.shape[1], _number("wall_temperature", wall_temperature)
    bulk = (u * T).sum(1) / u.sum(1)

    def slope(a, b):  # gradient at the wall of the parabola through it and two cells: h/2 and 3h/2
        return (8.0 * Tw - 9.0 * a + b) / (3.0 * h)
    q = 0.5 * (slope(T[:, 0], T[:, 1]) + slope(T[:, -1], T[:, -2]))
    return 2.0 * height * q / (Tw - bulk)

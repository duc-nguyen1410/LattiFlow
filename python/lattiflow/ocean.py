"""Inputs for the upper ocean: waves, wind, cooling at the surface and the density of seawater.

``surface`` is the z of the water surface, here the top of a box from 0 to 40 m.

::

    from lattiflow import ocean
    sim.set_boundary("z+", "free_slip", stress=(ocean.wind_stress(10.0), 0.0))
    sim.set_stokes_drift(ocean.stokes_drift(amplitude=0.8, wavelength=60.0, surface=40.0))
"""

from __future__ import annotations

import numpy as _np

from .reactions import _number

__all__ = ["stokes_drift", "wind_stress", "surface_flux", "seawater_density", "seawater_expansion"]


def stokes_drift(amplitude: float, wavelength: float, surface: float = 0.0, direction: float = 0.0,
                 gravity: float = 9.81):
    """Stokes drift of a regular wave on deep water, for :meth:`lattiflow.Simulation.set_stokes_drift`::

        a² omega k exp(2 k (z - surface)),    k = 2 pi / wavelength,    omega = sqrt(gravity k)

    a the ``amplitude`` (m; half of the height from trough to crest), ``surface`` the z of the water
    surface (m), ``direction`` the angle of the wave from x towards y (degrees)."""
    k = 2.0 * _np.pi / _number("wavelength", wavelength, True)
    top, angle = _number("surface", surface), _np.deg2rad(_number("direction", direction))
    speed = _number("amplitude", amplitude) ** 2 * (_number("gravity", gravity, True) * k) ** 0.5 * k
    along, across = float(speed * _np.cos(angle)), float(speed * _np.sin(angle)) if direction else 0.0

    def profile(z):
        fade = _np.exp(2.0 * k * (z - top))
        return along * fade, across * fade
    return profile


def wind_stress(speed: float, air_density: float = 1.22) -> float:
    """Stress of the wind on the sea (Pa), ``air_density Cd speed²``, for ``stress=`` of
    :meth:`lattiflow.Simulation.set_boundary`. ``speed``: 10 m above the sea (m/s), 4 to 25 m/s. Cd = 1.2e-3
    below 11 m/s, else (0.49 + 0.065 speed) 1e-3 (W. G. Large, S. Pond, J. Phys. Oceanogr. 11, 324, 1981)."""
    U = _number("speed", speed)
    if not 4.0 <= U <= 25.0:
        raise ValueError(f"wind_stress holds for a wind of 4 to 25 m/s, got {U:g}")
    return _number("air_density", air_density, True) * (1.2e-3 if U < 11.0 else (0.49 + 0.065 * U) * 1e-3) * U * U


def surface_flux(heat_flux: float, density: float = 1026.0, heat_capacity: float = 3991.87) -> float:
    """Flux of temperature (K m/s) of a heat flux (W/m²), ``heat_flux / (density heat_capacity)``: for
    ``scalar=`` with ``scalar_bc="flux"`` of :meth:`lattiflow.Simulation.set_boundary`. Positive warms the
    water; a surface that cools has a negative one. Default heat capacity: that of the seawater standard
    TEOS-10."""
    return _number("heat_flux", heat_flux) / (_number("density", density, True)
                                              * _number("heat_capacity", heat_capacity, True))


_S_EOS = dict(rho0=1026.0, a0=0.1655, b0=0.76554, l1=0.05952, l2=7.4914e-4, m1=1.497e-4, m2=1.109e-5, nu=2.4341e-3)


def seawater_density(temperature, salinity, depth=0.0):
    """Density of seawater (kg/m³) at a temperature (°C), a salinity (g/kg) and a depth (m); numbers or
    arrays. The effect of the pressure on the density itself is left out, as the flow does not feel it.

    Simplified equation of state of F. Roquet et al., J. Phys. Oceanogr. 45, 2564 (2015), with the
    constants of the settings file of the NEMO ocean model (the small quadratic one of the salinity is
    7.4914e-4 there and 5.4914e-4 in its source code). With t = temperature - 10, s = salinity - 35::

        1026 - 0.1655 (1 + 0.02976 t + 1.497e-4 depth) t
             + 0.76554 (1 - 3.7457e-4 s - 1.109e-5 depth) s - 2.4341e-3 t s"""
    c, t, s = _S_EOS, temperature - 10.0, salinity - 35.0
    return (c["rho0"] - c["a0"] * (1.0 + 0.5 * c["l1"] * t + c["m1"] * depth) * t
            + c["b0"] * (1.0 - 0.5 * c["l2"] * s - c["m2"] * depth) * s - c["nu"] * t * s)


def seawater_expansion(temperature: float, salinity: float, depth: float = 0.0) -> tuple[float, float]:
    """``expansion=`` of the temperature (1/K) and of the salinity (kg/g, negative: salt makes water
    heavier) for :meth:`lattiflow.Simulation.add_scalar`: the slopes of :func:`seawater_density` around
    this state, divided by the density there. Arguments as there, ``depth`` in m."""
    c, t, s = _S_EOS, temperature - 10.0, salinity - 35.0
    rho = seawater_density(temperature, salinity, depth)
    return (float((c["a0"] * (1.0 + c["l1"] * t + c["m1"] * depth) + c["nu"] * s) / rho),
            float(-(c["b0"] * (1.0 - c["l2"] * s - c["m2"] * depth) - c["nu"] * t) / rho))

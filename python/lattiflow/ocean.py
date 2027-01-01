"""Inputs for the ocean and lakes: waves, wind, cooling at the surface, the density of seawater and fresh water,
and the numbers of double diffusion.

``surface`` is the z of the water surface, here the top of a box from 0 to 40 m.

::

    from lattiflow import ocean
    sim.set_boundary("z+", "free_slip", stress=(ocean.wind_stress(10.0), 0.0))
    sim.set_stokes_drift(ocean.stokes_drift(amplitude=0.8, wavelength=60.0, surface=40.0))
"""

from __future__ import annotations

import numpy as _np

from .reactions import _named, _number, formula

__all__ = ["stokes_drift", "wind_stress", "surface_flux", "seawater_density", "seawater_expansion", "freshwater_density",
           "buoyancy", "density_ratio", "turner_angle", "flux_ratio"]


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
    return _S_EOS["rho0"] + _seawater(temperature, salinity, depth)


def _seawater(temperature, salinity, depth):
    """seawater_density() - 1026: small, so that single precision holds small differences of it."""
    c, t, s = _S_EOS, temperature - 10.0, salinity - 35.0
    return (-c["a0"] * (1.0 + 0.5 * c["l1"] * t + c["m1"] * depth) * t
            + c["b0"] * (1.0 - 0.5 * c["l2"] * s - c["m2"] * depth) * s - c["nu"] * t * s)


def seawater_expansion(temperature: float, salinity: float, depth: float = 0.0) -> tuple[float, float]:
    """``expansion=`` of the temperature (1/K) and of the salinity (kg/g, negative: salt makes water
    heavier) for :meth:`lattiflow.Simulation.add_scalar`: the slopes of :func:`seawater_density` around
    this state, divided by the density there. Arguments as there, ``depth`` in m."""
    c, t, s = _S_EOS, temperature - 10.0, salinity - 35.0
    rho = seawater_density(temperature, salinity, depth)
    return (float((c["a0"] * (1.0 + c["l1"] * t + c["m1"] * depth) + c["nu"] * s) / rho),
            float(-(c["b0"] * (1.0 - c["l2"] * s - c["m2"] * depth) - c["nu"] * t) / rho))


def freshwater_density(temperature):
    """Density of fresh water (kg/m³) between 0 and about 10 °C, largest at 4 °C; a number or an array::

        1000 (1 - 9.30e-6 |temperature - 4|^1.895)

    The form of B. Gebhart, J. C. Mollendorf, Deep-Sea Res. 24, 831 (1977), with the rounded constants of
    Q. Wang et al., J. Fluid Mech. (2019), doi 10.1017/jfm.2019.286."""
    return 1000.0 + _freshwater(temperature)


def _freshwater(temperature):
    return -9.30e-3 * abs(temperature - 4.0) ** 1.895


def buoyancy(gravity, temperature: float, salinity: float | None = None, depth: float = 0.0, names=("T", "S")):
    """Buoyancy from the density of water itself in place of a straight line, for ``acceleration=`` of
    :meth:`lattiflow.Simulation.set_body_force_field`::

        sim.add_scalar(1.4e-7, name="T", reference=2.0)
        sim.add_scalar(1.0e-9, name="S", reference=34.0, scheme="weno5")
        sim.set_body_force_field(acceleration=ocean.buoyancy((0.0, -9.81), temperature=2.0, salinity=34.0))

    The solver evaluates ``gravity (rho - rho_0) / rho_0`` in every cell, rho_0 the density at ``temperature``
    (°C) and ``salinity`` (g/kg). The scalars then need no ``expansion`` and no ``buoyancy``.

    Parameters
    ----------
    gravity : sequence of float
        Vector of gravity (m/s²), one number per axis.
    temperature, salinity : float
        State without buoyancy. Choose it so that its density is about the mean density of the water: the force
        then has no large constant part, for which a run warns. With a ``salinity`` the density is that of
        :func:`seawater_density`; without it, that of :func:`freshwater_density`, and only the temperature is read.
    depth : float
        Depth (m) for :func:`seawater_density`, the same in the whole domain.
    names : sequence of str
        Names of the scalars of temperature and salinity.
    """
    g = [_number("gravity", v) for v in gravity]
    T, S, z = _number("temperature", temperature), salinity, _number("depth", depth)
    weight = _freshwater if S is None else lambda t, s: _seawater(t, s, z)
    state = (T,) if S is None else (T, _number("salinity", S))
    start = weight(*state)
    rho = (1000.0 if S is None else _S_EOS["rho0"]) + start

    def force(*water):  # the difference first: density / rho - 1 has few digits in single precision
        heavier = (weight(*water) - start) / rho
        return tuple(v * heavier if v else 0.0 for v in g)
    return formula(_named(names[:len(state)], force))


def _parts(heat, salt, temperature, salinity, depth):
    """What heat and salt do to the density, with the expansion at this state; both positive for more of each."""
    a, b = seawater_expansion(temperature, salinity, depth)
    return a * heat, -b * salt


def density_ratio(temperature_change, salinity_change, temperature: float, salinity: float, depth: float = 0.0):
    """``alpha dT / (beta dS)``: what heat does to the density over what salt does. ``temperature_change`` (K) and
    ``salinity_change`` (g/kg) are differences over the same height or gradients, numbers or arrays; alpha and
    beta those of :func:`seawater_expansion` at ``temperature``, ``salinity`` and ``depth``. With both larger at
    the top, salt fingers grow for ratios from 1 to the ratio of the diffusivities of heat and salt."""
    heat, salt = _parts(temperature_change, salinity_change, temperature, salinity, depth)
    return heat / salt


def turner_angle(temperature_change, salinity_change, temperature: float, salinity: float, depth: float = 0.0):
    """Turner angle (degrees), ``atan2(alpha dT + beta dS, alpha dT - beta dS)``, with ``temperature_change`` (K) and
    ``salinity_change`` (g/kg) upwards, or their gradients dT/dz and dS/dz: 45 to 90 salt fingers, -90 to -45
    diffusive convection, between -45 and 45 stable, beyond ±90 the water overturns. ``temperature``, ``salinity``
    and ``depth`` of the water as in :func:`density_ratio`."""
    heat, salt = _parts(temperature_change, salinity_change, temperature, salinity, depth)
    return _np.rad2deg(_np.arctan2(heat + salt, heat - salt))


def flux_ratio(heat_flux, salt_flux, temperature: float, salinity: float, depth: float = 0.0):
    """``beta F_S / (alpha F_T)``: the flux of density by salt over that by heat, from the total fluxes of the two
    scalars in the same direction, ``heat_flux`` (K m/s) and ``salt_flux`` (g/kg m/s). Without flow it is
    1 / (Le R), Le the ratio of the diffusivities of heat and salt and R the :func:`density_ratio`. For salt
    fingers many papers give the inverse. ``temperature``, ``salinity`` and ``depth`` of the water as in
    :func:`density_ratio`."""
    heat, salt = _parts(heat_flux, salt_flux, temperature, salinity, depth)
    return salt / heat

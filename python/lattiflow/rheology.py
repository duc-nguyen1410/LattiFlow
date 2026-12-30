"""Fluids whose viscosity depends on the shear rate, for :meth:`lattiflow.Simulation.set_viscosity`::

    from lattiflow import rheology
    sim.set_viscosity(rheology.power_law(consistency=0.02, n=0.6, density=1000.0))

Every function takes the dynamic viscosity (Pa s) and the density (kg/m³) and returns the kinematic
viscosity (m²/s) as a function of the shear rate (1/s). It can be called with an array, to plot it.
The laws and their names: R. B. Bird, R. C. Armstrong, O. Hassager, Dynamics of Polymeric Liquids 1
(1987). Constants belong to one material: take them from a measurement."""

from __future__ import annotations

import numpy as _np

from .reactions import _number

__all__ = ["power_law", "cross", "carreau", "bingham", "herschel_bulkley", "casson", "channel_flow"]


def power_law(consistency: float, n: float, density: float, smallest_shear: float = 1e-3):
    """``K shear_rate^(n - 1)``, K the consistency (Pa s^n); n < 1: thinner when sheared, n > 1:
    thicker. Below ``smallest_shear`` (1/s) the viscosity stays constant: for n < 1 it would grow
    without limit. ``set_viscosity(..., lowest=, highest=)`` limits it further. ``density`` in kg/m³."""
    K, n = _number("consistency", consistency, True) / _number("density", density, True), _number("n", n)
    g0 = _number("smallest_shear", smallest_shear, True)
    return lambda shear_rate: K * _np.maximum(shear_rate, g0) ** (n - 1.0)


def cross(mu_zero: float, mu_inf: float, time: float, n: float, density: float):
    """``mu_inf + (mu_zero - mu_inf) / (1 + (time shear_rate)^n)`` (Cross 1965): mu_zero at rest,
    mu_inf at a high shear rate (Pa s), ``time`` in s. ``density`` in kg/m³."""
    rho = _number("density", density, True)
    lo, d = _number("mu_inf", mu_inf) / rho, (_number("mu_zero", mu_zero, True) - mu_inf) / rho
    time, n = _number("time", time, True), _number("n", n, True)
    return lambda shear_rate: lo + d / (1.0 + (time * shear_rate) ** n)


def carreau(mu_zero: float, mu_inf: float, time: float, n: float, density: float):
    """``mu_inf + (mu_zero - mu_inf) (1 + (time shear_rate)²)^((n - 1) / 2)`` (Carreau): mu_zero at
    rest, mu_inf at a high shear rate (Pa s), ``time`` in s. With the constants of blood:
    :func:`lattiflow.bio.carreau`. ``density`` in kg/m³."""
    rho = _number("density", density, True)
    lo, d = _number("mu_inf", mu_inf) / rho, (_number("mu_zero", mu_zero, True) - mu_inf) / rho
    time, p = _number("time", time, True), 0.5 * (_number("n", n) - 1.0)
    return lambda shear_rate: lo + d * (1.0 + (time * shear_rate) ** 2) ** p


def bingham(yield_stress: float, viscosity: float, density: float, smoothing: float):
    """A fluid that flows only above the ``yield_stress`` (Pa), then with the plastic ``viscosity``
    (Pa s): :func:`herschel_bulkley` with n = 1. ``smoothing`` (s) as there, ``density`` in kg/m³."""
    return herschel_bulkley(yield_stress, viscosity, 1.0, density, smoothing)


def herschel_bulkley(yield_stress: float, consistency: float, n: float, density: float, smoothing: float):
    """``yield_stress (1 - exp(-smoothing shear_rate)) / shear_rate + K shear_rate^(n - 1)``: a fluid
    that flows only above the yield stress (Pa), then as a :func:`power_law` with the consistency K
    (Pa s^n).

    The factor with ``smoothing`` (s) replaces the solid part by a very viscous fluid
    (T. C. Papanastasiou, J. Rheol. 31, 385, 1987): its viscosity is about ``yield_stress smoothing``.
    A larger value is closer to a solid; 100 divided by the shear rate of the flow is a usual start.
    The limits of ``set_viscosity`` can cut this viscosity: a warning says so. ``density`` in kg/m³."""
    rho = _number("density", density, True)
    ty, K = _number("yield_stress", yield_stress) / rho, _number("consistency", consistency, True) / rho
    n, m = _number("n", n, True), _number("smoothing", smoothing, True)

    def law(shear_rate):
        g = _np.maximum(shear_rate, 1e-3 / m)  # below it the first term is constant within 0.1 %
        return ty * (1.0 - _np.exp(-m * g)) / g + (K if n == 1.0 else K * g ** (n - 1.0))
    return law


def casson(yield_stress: float, viscosity: float, density: float, smallest_shear: float):
    """``(sqrt(yield_stress / shear_rate) + sqrt(viscosity))²`` (Casson 1959), with
    ``smallest_shear`` (1/s) added to the shear rate, so that the viscosity stays finite at rest.
    About 1 % of the shear rate of the flow is a usual value. With the constants of blood:
    :func:`lattiflow.bio.casson`. ``density`` in kg/m³."""
    rho = _number("density", density, True)
    ty = (_number("yield_stress", yield_stress) / rho) ** 0.5
    mu, g0 = (_number("viscosity", viscosity, True) / rho) ** 0.5, _number("smallest_shear", smallest_shear, True)
    return lambda shear_rate: (ty / _np.sqrt(shear_rate + g0) + mu) ** 2


def channel_flow(law, height: float, acceleration: float, points: int = 201):
    """Steady flow between two plates at rest for any law of this module: ``(y, u)`` with y from 0 to
    ``height`` (m) and the velocity u (m/s), driven by ``acceleration`` (m/s²; a pressure gradient over
    the density). It solves ``nu(g) g = acceleration |height / 2 - y|`` for the shear rate g at every
    height and integrates it: a reference for a simulation of the same channel. The stress of the law
    must grow with the shear rate. ``points``: number of heights."""
    H, G = _number("height", height, True), _number("acceleration", acceleration, True)
    fine = 20 * (int(points) - 1) + 1
    y = _np.linspace(0.0, H, fine)
    stress = G * _np.abs(0.5 * H - y)
    lo, hi = _np.zeros(fine), _np.ones(fine)
    for _ in range(400):
        small = law(hi) * hi < stress
        if not small.any():
            break
        hi[small] *= 2.0
    else:
        raise ValueError("the stress of this law stays below that of the channel")
    for _ in range(80):
        g = 0.5 * (lo + hi)
        below = law(g) * g < stress
        lo, hi = _np.where(below, g, lo), _np.where(below, hi, g)
    g = _np.where(y < 0.5 * H, 1.0, -1.0) * 0.5 * (lo + hi)
    u = _np.concatenate([[0.0], _np.cumsum(0.5 * (g[1:] + g[:-1]) * _np.diff(y))])
    return y[::20], u[::20]

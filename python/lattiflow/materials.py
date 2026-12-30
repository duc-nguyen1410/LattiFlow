"""Properties of water, air, glycerine and oils at a temperature, as inputs of a simulation::

    from lattiflow import materials
    water = materials.water(293.15)                    # T below is the difference to this temperature
    sim = lf.Simulation((0.1, 0.02), ref_length=0.02, cells=64, ref_velocity=0.01,
                        viscosity=water.viscosity, density=water.density)
    sim.add_scalar(water.diffusivity, name="T", expansion=water.expansion)

Temperatures are in kelvin, all values in SI units. In the simulation let the scalar be the difference to a
reference temperature: with values near 300 and differences of a few kelvin the errors grow with the 300."""

from __future__ import annotations

from dataclasses import dataclass as _dataclass

import numpy as _np

from .reactions import _number

__all__ = ["Fluid", "water", "air", "glycerine", "oil"]


@_dataclass(frozen=True)
class Fluid:
    """Properties of a fluid at one temperature. A value that the source does not give is None."""

    name: str
    temperature: float  #: K
    density: float  #: kg/m³
    viscosity: float  #: kinematic viscosity, m²/s: ``viscosity=`` of Simulation
    expansion: float | None = None  #: thermal expansion coefficient, 1/K: ``expansion=`` of add_scalar
    conductivity: float | None = None  #: thermal conductivity, W/(m K)
    heat_capacity: float | None = None  #: at constant pressure, J/(kg K)

    @property
    def dynamic_viscosity(self) -> float:
        """Dynamic viscosity (Pa s)."""
        return self.viscosity * self.density

    @property
    def diffusivity(self) -> float | None:
        """Diffusivity of heat (m²/s): the first argument of add_scalar for a temperature."""
        if self.conductivity is None or self.heat_capacity is None:
            return None
        return self.conductivity / (self.density * self.heat_capacity)

    @property
    def prandtl(self) -> float | None:
        """Prandtl number, viscosity over diffusivity of heat."""
        return None if self.diffusivity is None else self.viscosity / self.diffusivity


def _kelvin(T, low, high, what):
    T = _number("temperature", T)
    if not low <= T <= high:
        raise ValueError(f"{what}: the temperature must be between {low:g} and {high:g} K, got {T:g} "
                         "(0 °C is 273.15 K)")
    return T


def water(temperature: float) -> Fluid:
    """Liquid water at 0.1 MPa, 273.15 to 372.7 K. Source: IAPWS, Revised Supplementary Release on
    Properties of Liquid Water at 0.1 MPa, SR6-08 (2011), equations 2, 7 and 8 and table 2. ``temperature`` in
    K."""
    T = _kelvin(temperature, 273.15, 372.7, "water")
    R, TR = 461.51805, 10.0
    a, b = TR / (593.0 - T), TR / (T - 232.0)
    v = [(0, 1.93763157e-2, 1, 5.78545292e-3), (4, 6.74458446e3, 2, -1.53195665e-2),
         (5, -2.22521604e5, 3, 3.11337859e-2), (7, 1.00231247e8, 4, -4.23546241e-2),
         (8, -1.63552118e9, 5, 3.38713507e-2), (9, 8.32299658e9, 6, -1.19946761e-2)]
    volume = R * TR / 1e5 * sum(p * a**n + q * b**m for n, p, m, q in v)
    slope = R / 1e5 * sum(n * p * a ** (n + 1) - m * q * b ** (m + 1) for n, p, m, q in v)
    g = [(4, -1.661470539e5, 2, -8.237426256e-1), (5, 2.708781640e6, 3, 1.908956353),
         (7, -1.557191544e8, 4, -2.017597384), (0, 0.0, 5, 8.546361348e-1)]
    cp = -R * (-8.983025854 + T / TR * sum(n * (n + 1) * p * a ** (n + 2) + m * (m + 1) * q * b ** (m + 2)
                                           for n, p, m, q in g))
    t = T / 300.0
    mu = 1e-6 * (280.68 * t**-1.9 + 511.45 * t**-7.7 + 61.131 * t**-19.6 + 0.45903 * t**-40.0)
    k = 1.6630 * t**-1.15 - 1.7781 * t**-3.4 + 1.1567 * t**-6.0 - 0.432115 * t**-7.6
    return Fluid("water", T, 1.0 / volume, mu * volume, slope / volume, k, cp)


def air(temperature: float, pressure: float = 101325.0) -> Fluid:
    """Dry air at ``pressure`` (Pa), 200 to 600 K: an ideal gas with two atoms per molecule
    (density p / (R T) with R = 287.05 J/(kg K), heat capacity 7/2 R, expansion 1 / T) with the
    viscosity and the conductivity of Sutherland's law (1.716e-5 Pa s, 111 K; 0.0241 W/(m K), 194 K,
    both at 273 K). Slow flow: the solver takes the density as constant. ``temperature`` in K."""
    T = _kelvin(temperature, 200.0, 600.0, "air")
    R = 287.05
    rho = _number("pressure", pressure, True) / (R * T)

    def sutherland(value, S):
        return value * (T / 273.0) ** 1.5 * (273.0 + S) / (T + S)
    return Fluid("air", T, rho, sutherland(1.716e-5, 111.0) / rho, 1.0 / T, sutherland(0.0241, 194.0), 3.5 * R)


def glycerine(temperature: float) -> Fluid:
    """Pure glycerine (glycerol), 273.15 to 373.15 K. Viscosity: N.-S. Cheng, Ind. Eng. Chem. Res. 47,
    3285 (2008), equation 22; density 1273 - 0.612 (T - 273.15): A. Volk, C. J. Kähler, Exp. Fluids 59,
    75 (2018). A little water lowers the viscosity much: measure it for a real sample. ``temperature`` in
    K."""
    T = _kelvin(temperature, 273.15, 373.15, "glycerine")
    c = T - 273.15
    rho = 1273.0 - 0.612 * c
    mu = 12.1 * _np.exp((-1233.0 + c) * c / (9900.0 + 70.0 * c))
    return Fluid("glycerine", T, rho, float(mu) / rho, 0.612 / rho)


def oil(temperature: float, viscosity_40: float, viscosity_100: float, density: float) -> Fluid:
    """An oil from its data sheet: the kinematic viscosities at 40 and 100 °C in mm²/s (the same number
    as centistokes) and the density (kg/m³). Between and near them Walther's equation holds, as in the
    standard ASTM D341: ``log10(log10(nu + 0.7)) = A - B log10(T)``, nu in mm²/s. ``viscosity_40`` and
    ``viscosity_100`` are these two, ``temperature`` in K."""
    T = _kelvin(temperature, 253.15, 423.15, "oil")
    v1, v2 = _number("viscosity_40", viscosity_40, True), _number("viscosity_100", viscosity_100, True)
    if not v1 > v2 > 0.3:
        raise ValueError("oil: viscosity_40 must be larger than viscosity_100, both in mm²/s and above 0.3")
    w1, w2 = (_np.log10(_np.log10(v + 0.7)) for v in (v1, v2))
    B = (w1 - w2) / _np.log10(373.15 / 313.15)
    nu = 10.0 ** 10.0 ** (w1 - B * _np.log10(T / 313.15)) - 0.7
    return Fluid("oil", T, _number("density", density, True), float(nu) * 1e-6)

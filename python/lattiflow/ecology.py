"""Populations that grow, eat and drift with the flow, for :meth:`lattiflow.Simulation.set_reaction`::

    from lattiflow import ecology
    for name, rate in ecology.predator_prey(growth=1.0, capacity=1.0, attack=2.0, half_saturation=0.4,
                                            conversion=0.5, mortality=0.4).items():
        sim.set_reaction(name, rate)

Every population is a scalar. The functions return the rate of every scalar by its name. The
constants belong to one species: take them from a measurement."""

from __future__ import annotations

import numpy as _np

from .reactions import _named, _number, logistic

__all__ = ["logistic", "predator_prey", "plankton"]


def predator_prey(growth: float, capacity: float, attack: float, half_saturation: float, conversion: float,
                  mortality: float, prey: str = "prey", predator: str = "predator") -> dict:
    """Prey N that grows to a ``capacity`` K and predators P that get full (M. L. Rosenzweig,
    R. H. MacArthur, Am. Nat. 97, 209, 1963)::

        eaten = attack N P / (half_saturation + N)
        dN/dt = growth N (1 - N / K) - eaten
        dP/dt = conversion eaten - mortality P

    ``growth``, ``attack`` and ``mortality`` in 1/s. Both live together at
    ``N = mortality half_saturation / (conversion attack - mortality)`` if this is below K; the numbers go
    up and down for ever if it is also below ``(K - half_saturation) / 2``. ``prey`` and ``predator``: the
    names of the two scalars. Returns a formula for each of them."""
    r, K, a = _number("growth", growth), _number("capacity", capacity, True), _number("attack", attack)
    h, e, m = _number("half_saturation", half_saturation, True), _number("conversion", conversion), _number(
        "mortality", mortality)
    names = (prey, predator)
    return {prey: _named(names, lambda N, P: N * (r * (1.0 - N / K) - a * P / (h + N))),
            predator: _named(names, lambda N, P: P * (e * a * N / (h + N) - m))}


def plankton(growth: float, half_saturation: float, loss: float, attenuation: float = 0.0, surface: float = 0.0,
             axis: str = "z", nutrient: str = "nutrient", plankton: str = "plankton") -> dict:
    """Plankton P that lives on a dissolved nutrient N and on light, which fades with the depth::

        uptake = growth N / (half_saturation + N) exp(-attenuation (surface - z)) P
        dN/dt = loss P - uptake
        dP/dt = uptake - loss P

    What dies becomes nutrient again, so N + P changes only by the flow. ``growth`` (at the surface) and
    ``loss`` in 1/s, ``attenuation`` in 1/m, ``surface`` the height of the water surface (m) on ``axis``
    ("y" in 2D). ``attenuation=0``: the same light everywhere. The simplest of the models reviewed by
    P. J. S. Franks, J. Oceanogr. 58, 379 (2002), without animals that eat the plankton."""
    g, h = _number("growth", growth), _number("half_saturation", half_saturation, True)
    m, k, top = _number("loss", loss), _number("attenuation", attenuation), _number("surface", surface)
    names = (nutrient, plankton) + ((axis,) if k else ())

    def gain(N, P, z=None):
        light = _np.exp(-k * (top - z)) if k else 1.0
        return P * (g * light * N / (h + N) - m)
    return {nutrient: _named(names, lambda *v: -1.0 * gain(*v)), plankton: _named(names, gain)}

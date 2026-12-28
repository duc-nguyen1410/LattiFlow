"""Chemical reactions of scalars, for :meth:`lattiflow.Simulation.set_reaction`::

    from lattiflow import chemistry
    for name, rate in chemistry.combine(k=5.0, a="a", b="b").items():
        sim.set_reaction(name, rate)

``decay``, ``second_order`` and ``michaelis_menten`` are those of :mod:`lattiflow.reactions`."""

from __future__ import annotations

import numpy as _np

from .reactions import _named, _number, decay, michaelis_menten, second_order

__all__ = ["arrhenius", "combine", "decay", "michaelis_menten", "second_order"]

GAS_CONSTANT = 8.314462618  #: J/(mol K), CODATA 2018


def combine(k: float, a: str = "a", b: str = "b", product: str | None = "product") -> dict:
    """The reaction a + b -> product with the rate ``k a b``: the rate of every scalar by its name. ``k`` is in
    1 / (unit of the scalars x s). ``product=None``: the product is not followed."""
    rates = {a: second_order(-k, a, b), b: second_order(-k, a, b)}
    if product is not None:
        rates[product] = second_order(k, a, b)
    return rates


def arrhenius(factor: float, activation_energy: float, reactants, temperature: str = "T"):
    """``factor exp(-activation_energy / (R T)) c1 c2 ...``: a rate that grows with the temperature
    (Arrhenius), R the gas constant.

    Parameters
    ----------
    factor : float
        Rate at infinite temperature. Negative for a scalar that is used up; for the temperature itself
        multiply by the heat of the reaction over the heat capacity.
    activation_energy : float
        In J/mol.
    reactants : str or sequence of str
        Names of the scalars whose product is taken; a name given twice counts twice.
    temperature : str
        Name of the scalar that is the temperature, in kelvin. Give this scalar a ``reference`` near its
        mean, ``add_scalar(..., name="T", reference=300.0)``.
    """
    A, Ta = _number("factor", factor), _number("activation_energy", activation_energy) / GAS_CONSTANT
    reactants = [reactants] if isinstance(reactants, str) else list(reactants)
    names = list(dict.fromkeys([temperature, *reactants]))

    def rate(*values):
        value = dict(zip(names, values))
        r = A * _np.exp(-Ta / value[temperature])
        for name in reactants:
            r = r * value[name]
        return r
    return _named(names, rate)

"""Reactions that make patterns and fronts, for :meth:`lattiflow.Simulation.set_reaction`.

The dictionary has one reaction per scalar name.

::

    from lattiflow import patterns
    for name, rate in patterns.gray_scott(feed=0.02, kill=0.059).items():
        sim.set_reaction(name, rate)
"""

from __future__ import annotations

from .reactions import _named, _number, logistic

__all__ = ["gray_scott", "brusselator", "fisher", "fisher_speed"]


def gray_scott(feed: float, kill: float, u: str = "U", v: str = "V") -> dict:
    """Spots and stripes: U is fed, V eats it and is removed (J. E. Pearson, Science 261, 189, 1993)::

        dU/dt = -U V² + feed (1 - U),    dV/dt = U V² - (feed + kill) V

    Pearson takes the diffusivities 2e-5 and 1e-5 in a periodic square of 2.5 x 2.5, and starts from
    U = 1, V = 0 with a small square of U = 1/2, V = 1/4. Returns the rates by the names ``u`` and ``v``
    of the two scalars."""
    F, k = _number("feed", feed), _number("kill", kill)
    return {u: _named((u, v), lambda U, V: F * (1.0 - U) - U * V * V),
            v: _named((u, v), lambda U, V: V * (U * V - (F + k)))}


def brusselator(a: float, b: float, u: str = "U", v: str = "V") -> dict:
    """A chemical clock (I. Prigogine, R. Lefever, J. Chem. Phys. 48, 1695, 1968)::

        dU/dt = a + U² V - (b + 1) U,    dV/dt = b U - U² V

    At rest U = a, V = b / a; for ``b > 1 + a²`` this state swings by itself. Returns the rates by the
    names ``u`` and ``v`` of the two scalars."""
    a, b = _number("a", a, True), _number("b", b)
    return {u: _named((u, v), lambda U, V: a + U * (U * V - (b + 1.0))),
            v: _named((u, v), lambda U, V: U * (b - U * V))}


def fisher(r: float):
    """``r C (1 - C)``: with diffusion a front that runs into the region with C = 0
    (:func:`fisher_speed`). The same as ``lattiflow.reactions.logistic(r)``."""
    return logistic(r)


def fisher_speed(r: float, diffusivity: float) -> float:
    """Speed (m/s) that the front of :func:`fisher` reaches after a long time, ``2 sqrt(r diffusivity)``.
    It is approached slowly from below: at the time t the front is slower by about
    ``1.5 sqrt(diffusivity / r) / t``."""
    return 2.0 * (_number("r", r, True) * _number("diffusivity", diffusivity, True)) ** 0.5

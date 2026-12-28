"""Blood flow: the viscosity of blood, a heartbeat at the inlet, the Womersley number::

    from lattiflow import bio
    sim.set_viscosity(bio.carreau())
    sim.set_boundary("x-", "velocity", velocity=bio.pulse(mean=(0.2, 0.0), period=0.9))

Vessel walls are rigid. A dissolved drug is a scalar (:meth:`lattiflow.Simulation.add_scalar`) with
its breakdown or uptake from :mod:`lattiflow.reactions` (``decay``, ``michaelis_menten``). Blood
differs from person to person: the constants below are arguments. Not a medical device."""

from __future__ import annotations

import numpy as _np

from . import rheology as _rheology
from .reactions import _number

__all__ = ["carreau", "casson", "pulse", "womersley"]


def carreau(mu_zero: float = 0.056, mu_inf: float = 0.00345, time: float = 3.313, n: float = 0.3568,
            density: float = 1060.0):
    """Viscosity of blood by the Carreau law, for :meth:`lattiflow.Simulation.set_viscosity`:
    :func:`lattiflow.rheology.carreau` with the constants of Y. I. Cho, K. R. Kensey, Biorheology 28,
    241 (1991): mu_zero and mu_inf in Pa s, ``time`` in s. Density in kg/m³. ``n`` is the exponent,
    ``density`` in kg/m³."""
    return _rheology.carreau(mu_zero, mu_inf, time, n, density)


def casson(yield_stress: float = 0.00747, viscosity: float = 0.0032022, density: float = 1060.0,
           smallest_shear: float = 0.1):
    """Viscosity of blood by the Casson law, for :meth:`lattiflow.Simulation.set_viscosity`:
    :func:`lattiflow.rheology.casson` with the yield stress (Pa) and the Casson viscosity (Pa s) of one
    healthy donor with a hematocrit of 41.6 % (donor I of Farrington et al., Rheologica Acta 2023, doi
    10.1007/s00397-023-01402-2). ``smallest_shear`` (1/s): about 1 % of the shear rate of the flow. The first
    is ``yield_stress``; ``density`` in kg/m³."""
    return _rheology.casson(yield_stress, viscosity, density, smallest_shear)


def pulse(mean, period: float, amplitude: float = 1.0, harmonics=None):
    """A flow that beats, as a function of the time for ``velocity=`` of
    :meth:`lattiflow.Simulation.set_boundary` (or ``acceleration=`` of ``set_body_force``)::

        mean (1 + amplitude sin(2 pi t / period))

    Parameters
    ----------
    mean : float or sequence of float
        Mean over one beat: a number, or a vector with one component per axis.
    period : float
        Time of one beat (s).
    amplitude : float
        1 (default): the flow stops once in every beat; above 1 it turns back.
    harmonics : sequence of pairs, optional
        For a measured curve, in place of ``amplitude``: its Fourier coefficients ``(a_n, b_n)``,
        n = 1, 2, ..., divided by the mean: ``mean (1 + sum a_n cos(2 pi n t / period) + b_n sin(...))``.
    """
    w = 2.0 * _np.pi / _number("period", period, True)
    pairs = [(0.0, _number("amplitude", amplitude))] if harmonics is None else [
        (_number("a_n", a), _number("b_n", b)) for a, b in harmonics]
    vector = _np.ndim(mean) > 0
    m = tuple(_number("mean", v) for v in mean) if vector else _number("mean", mean)

    def f(t):
        s = 1.0 + sum(a * _np.cos((k + 1) * w * t) + b * _np.sin((k + 1) * w * t)
                      for k, (a, b) in enumerate(pairs))
        return tuple(v * s for v in m) if vector else m * s
    return f


def womersley(radius: float, period: float, viscosity: float) -> float:
    """Womersley number ``radius sqrt(2 pi / (period viscosity))`` of a pulsating flow, with the
    kinematic viscosity (m²/s). Below about 1 the flow follows the pressure at once; far above, only a
    thin layer at the wall feels the viscosity."""
    return float(radius) * (2.0 * _np.pi / (_number("period", period, True)
                                            * _number("viscosity", viscosity, True))) ** 0.5

"""Small channels: resistance, slip at the wall, mixing of two streams.

For the calls of :class:`lattiflow.Simulation` with inputs in SI units.

::

    from lattiflow import microfluidics
    sim.set_boundary("y-", "partial_slip", slip_length=microfluidics.slip_length(68e-9))
"""

from __future__ import annotations

import numpy as _np

from .reactions import _number

__all__ = ["slip_length", "pressure_drop", "mixing_index", "two_streams"]


def slip_length(mean_free_path: float, accommodation: float = 1.0) -> float:
    """Slip length of a gas at a wall by Maxwell's formula, ``(2 - a) / a mean_free_path`` (m), for
    ``slip_length=`` of :meth:`lattiflow.Simulation.set_boundary` with "partial_slip". ``accommodation`` a:
    the part of the molecules that the wall sends back in any direction, 0 to 1. For a mean free path below
    about a tenth of the channel height."""
    a = _number("accommodation", accommodation, True)
    if a > 1.0:
        raise ValueError(f"accommodation is between 0 and 1, got {a:g}")
    return (2.0 - a) / a * _number("mean_free_path", mean_free_path, True)


def pressure_drop(flow_rate: float, width: float, height: float, length: float, viscosity: float) -> float:
    """Pressure drop (Pa) of the steady laminar ``flow_rate`` (m³/s) in a channel with a rectangular cross
    section and the dynamic ``viscosity`` (Pa s): the exact series of the Stokes equation. ``width``,
    ``height`` and ``length`` of the channel in m."""
    a, b = sorted((_number("width", width, True), _number("height", height, True)))  # a <= b
    n = _np.arange(1, 200, 2)
    part = 1.0 - 192.0 * a / (_np.pi**5 * b) * _np.sum(_np.tanh(0.5 * n * _np.pi * b / a) / n**5)
    return float(12.0 * _number("viscosity", viscosity, True) * _number("length", length, True)
                 * _number("flow_rate", flow_rate) / (b * a**3 * part))


def two_streams(y, distance: float, height: float, speed: float, diffusivity: float):
    """Two streams side by side in a channel with the uniform ``speed`` (m/s) that mix by diffusion only:
    the scalar at the heights ``y`` (m), ``distance`` (m) after they meet, 1 in the lower half and 0 in the
    upper half at first. Exact for walls without friction; diffusion along the channel is included.
    ``height``: of the channel (m), ``diffusivity`` in m²/s."""
    H, U, D = _number("height", height, True), _number("speed", speed, True), _number("diffusivity", diffusivity, True)
    y, c = _np.asarray(y, dtype=float), 0.5
    for n in range(1, 400, 2):
        q = n * _np.pi / H
        fade = 2.0 * D * q * q / (U + (U * U + 4.0 * D * D * q * q) ** 0.5)  # decaying solution of U c' = D (c'' - q² c)
        c = c + 2.0 / (n * _np.pi) * _np.sin(0.5 * n * _np.pi) * _np.exp(-fade * distance) * _np.cos(q * y)
    return c


def mixing_index(scalar, axis: int = -1, low: float = 0.0, high: float = 1.0):
    """How well two streams are mixed in each cross section, 0 (apart) to 1 (mixed):
    ``1 - standard deviation / largest standard deviation`` of ``scalar`` along ``axis`` (an axis or a tuple
    of axes across the channel), for streams that start with the values ``low`` and ``high``."""
    c = (_np.asarray(scalar, dtype=float) - low) / (high - low)
    mean = c.mean(axis)
    most = _np.sqrt(_np.maximum(mean * (1.0 - mean), 1e-300))
    return 1.0 - c.std(axis) / most

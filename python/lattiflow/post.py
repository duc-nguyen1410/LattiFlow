"""Statistics of LattiFlow fields: Fourier transforms and spectra, PDFs and
moments, frequency analysis of signals, and a recorder for time series.

These act on arrays (NumPy, or CuPy: the computation then stays on the GPU)
and are also reachable from a :class:`lattiflow.Solver` (``sim.pdf``,
``sim.energy_spectrum``, ...), which picks the fluid cells and the periodic
axes. Derivatives, integrals and time averages are native (on the device):
see ``Solver.grad``, ``Solver.integrate``, ``Solver.start_averaging``.

Conventions (docs/algorithms/statistics.md):

- :func:`fft` uses ``norm="forward"``: the coefficient of wavenumber k is the
  mean of f exp(-i k x), so Parseval reads ``mean(|f|^2) = sum(|f_k|^2)``.
- Wavenumbers are ``k = 2 pi m / (n dx)``. Spectra are densities in k:
  ``sum(E) * dk = (1/2) mean(|u|^2)`` (the kinetic energy per cell volume).
- A Fourier transform assumes a periodic field. Only periodic axes are
  transformed; a spectrum is averaged over the other axes (e.g. a channel:
  E(k_x) averaged over the wall-normal axis). Transforming a non-periodic
  axis yourself puts the jump between the two ends into every coefficient
  (leakage): window the data first.
"""
from __future__ import annotations

import math as _math

import numpy as _np

__all__ = ["fft", "wavenumbers", "energy_spectrum", "scalar_spectrum", "time_spectrum",
           "dominant_frequency", "strouhal", "pdf", "joint_pdf", "skewness", "flatness",
           "TimeSeries", "periodic_axes"]


def _xp(a):
    """numpy or cupy, whichever owns ``a``."""
    mod = type(a).__module__.split(".")[0]
    if mod == "cupy":
        import cupy  # noqa: PLC0415

        return cupy
    return _np


def periodic_axes(sim) -> tuple[int, ...]:
    """Axes along which ``sim``'s flow wraps around: some cell of the first
    plane and its periodic neighbour in the last plane are both fluid (not a
    boundary id 1..127). A channel with walls on y is periodic in x only."""
    ids = sim.geometry
    fluid = (ids == 0) | (ids >= 128)
    out = []
    for a in range(sim.dim):
        first, last = _np.take(fluid, 0, axis=a), _np.take(fluid, ids.shape[a] - 1, axis=a)
        if (first & last).any():
            out.append(a)
    return tuple(out)


# ---------------------------------------------------------------------------
# Fourier transforms and spectra
# ---------------------------------------------------------------------------
def fft(field, axes=None):
    """Forward FFT of ``field`` over ``axes`` (default: all), normalized so
    the coefficients are means: ``mean(|f|^2) = sum(|f_k|^2)``.

    Use :meth:`lattiflow.Solver.fft` to transform a solver field over its
    periodic axes.
    """
    xp = _xp(field)
    return xp.fft.fftn(field, axes=axes, norm="forward")


def wavenumbers(n: int, dx: float = 1.0):
    """Wavenumbers 2 pi m / (n dx) of an n-point FFT axis (FFT order)."""
    return 2 * _math.pi * _np.fft.fftfreq(n, d=dx)


def _spectrum(coef2, shape, axes, dx, axis):
    """Bin |f_k|^2 (summed over components and averaged over non-transformed
    axes) into a 1D spectrum along ``axis`` or in shells of |k|."""
    xp = _xp(coef2)
    kk = [xp.asarray(wavenumbers(shape[a], dx)) for a in axes]
    dk = min(2 * _math.pi / (shape[a] * dx) for a in axes)
    if axis is not None:
        if axis not in axes:
            raise ValueError(f"axis {axis} is not periodic (periodic axes: {axes})")
        j = axes.index(axis)
        kmag = xp.abs(kk[j])
        other = tuple(i for i in range(len(axes)) if i != j)
        e = coef2.sum(axis=other) if other else coef2
        dk = 2 * _math.pi / (shape[axis] * dx)
    else:
        grids = xp.meshgrid(*kk, indexing="ij")
        kmag = xp.sqrt(sum(g * g for g in grids)).ravel()
        e = coef2.ravel()
    m = xp.rint(kmag / dk).astype(xp.int64)
    E = xp.bincount(m, weights=0.5 * e) / dk
    return dk * xp.arange(E.shape[0]), E


def energy_spectrum(u, dx: float = 1.0, axes=None, axis: int | None = None):
    """Kinetic-energy spectrum of a velocity field ``u`` (``(dim, *shape)``).

    Transforms ``axes`` (default all spatial axes; non-transformed axes are
    averaged over) and returns ``(k, E)``:

    - ``axis=None``: shell average, E(|k|) in shells of width
      dk = 2 pi / (largest periodic length), centred on m dk;
    - ``axis=a``: the 1D spectrum E(k_a), k_a >= 0 (both signs folded).

    E is a density: ``sum(E) * dk = (1/2) mean(|u|^2)``.
    """
    nd = u.ndim - 1
    axes = tuple(range(nd)) if axes is None else tuple(sorted(a % nd for a in axes))
    c = fft(u, axes=tuple(a + 1 for a in axes))
    xp = _xp(c)
    c2 = (xp.abs(c) ** 2).sum(axis=0)
    avg = tuple(a for a in range(nd) if a not in axes)
    if avg:
        c2 = c2.mean(axis=avg)
    return _spectrum(c2, u.shape[1:], axes, dx, axis)


def scalar_spectrum(c, dx: float = 1.0, axes=None, axis: int | None = None):
    """Spectrum of a scalar field ``c`` (``shape``): as :func:`energy_spectrum`
    with ``sum(E) * dk = (1/2) mean(c^2)``. Subtract the mean first for the
    variance spectrum."""
    return energy_spectrum(c[None], dx, axes, axis)


def time_spectrum(signal, dt: float = 1.0, nperseg: int | None = None):
    """One-sided power spectral density of a sampled signal: ``(f, P)``, f in
    cycles per unit time, ``sum(P) * df ~ var(signal)``.

    Welch's method (Hann windows, half overlap; ``scipy.signal.welch``) when
    SciPy is installed, else one Hann-windowed periodogram. ``nperseg``:
    samples per Welch segment (default: all, the finest frequency step).
    """
    x = _np.asarray(signal, dtype=float)
    x = x - x.mean()
    n = len(x)
    nperseg = n if nperseg is None else int(nperseg)
    try:
        from scipy.signal import welch  # noqa: PLC0415

        return welch(x, fs=1.0 / dt, nperseg=nperseg)
    except ImportError:
        w = _np.hanning(nperseg)
        X = _np.fft.rfft(x[:nperseg] * w)
        P = _np.abs(X) ** 2 * dt / (w * w).sum()
        P[1:-1 if nperseg % 2 == 0 else None] *= 2
        return _np.fft.rfftfreq(nperseg, dt), P


def dominant_frequency(signal, dt: float = 1.0) -> float:
    """Frequency of the highest peak of the signal's spectrum (f > 0),
    refined by a parabola through the peak and its neighbours (log power)."""
    f, P = time_spectrum(signal, dt)
    k = 1 + int(_np.argmax(P[1:]))
    if 1 <= k < len(P) - 1 and min(P[k - 1], P[k], P[k + 1]) > 0:
        a, b, c = _np.log(P[k - 1]), _np.log(P[k]), _np.log(P[k + 1])
        den = a - 2 * b + c
        shift = 0.5 * (a - c) / den if den != 0 else 0.0
        return float(f[k] + shift * (f[1] - f[0]))
    return float(f[k])


def strouhal(signal, dt: float, length: float, velocity: float) -> float:
    """Strouhal number f L / U of the dominant frequency of ``signal``
    (e.g. the lift coefficient behind a cylinder of diameter L)."""
    return dominant_frequency(signal, dt) * length / velocity


# ---------------------------------------------------------------------------
# PDFs and moments
# ---------------------------------------------------------------------------
def _select(values, region):
    xp = _xp(values)
    v = values if region is None else values[xp.asarray(region, dtype=bool)]
    return xp.ravel(v), xp


def pdf(values, bins=50, range=None, region=None):  # noqa: A002
    """Probability density of ``values`` (the cells where ``region`` is
    true): ``(centres, density)`` with ``sum(density * width) = 1``."""
    v, xp = _select(values, region)
    h, edges = xp.histogram(v, bins=bins, range=range, density=True)
    return 0.5 * (edges[1:] + edges[:-1]), h


def joint_pdf(a, b, bins=50, range=None, region=None):  # noqa: A002
    """Joint probability density of two fields: ``(centres_a, centres_b,
    density)``, ``density[i, j]`` for bin i of a and bin j of b."""
    va, xp = _select(a, region)
    vb, _ = _select(b, region)
    h, ea, eb = xp.histogram2d(va, vb, bins=bins, range=range, density=True)
    return 0.5 * (ea[1:] + ea[:-1]), 0.5 * (eb[1:] + eb[:-1]), h


def _moment(values, region, p):
    v, xp = _select(values, region)
    d = v - v.mean()
    s2 = (d * d).mean()
    return float((d**p).mean() / s2 ** (p / 2))


def skewness(values, region=None) -> float:
    """<(f - <f>)^3> / sigma^3 (0 for a symmetric distribution)."""
    return _moment(values, region, 3)


def flatness(values, region=None) -> float:
    """<(f - <f>)^4> / sigma^4 (kurtosis; 3 for a Gaussian)."""
    return _moment(values, region, 4)


# ---------------------------------------------------------------------------
# Time series
# ---------------------------------------------------------------------------
class TimeSeries:
    """Scalar diagnostics recorded while a solver runs::

        ts = TimeSeries(sim, energy=sim.kinetic_energy,
                        nu=lambda: sim.nusselt()["volume"])
        ts.run(20000, every=200)
        ts["energy"], ts.time_step      # NumPy arrays
        ts.save("results/series.csv")

    Each quantity is a function of no arguments returning a number.
    """

    def __init__(self, sim, **quantities):
        self.sim = getattr(sim, "solver", sim)  # of a Simulation: run() counts steps
        self.quantities = quantities
        self._data = {name: [] for name in quantities}
        self._steps = []

    def record(self) -> None:
        """Evaluate every quantity now."""
        self._steps.append(self.sim.time_step)
        for name, f in self.quantities.items():
            self._data[name].append(float(f()))

    def run(self, steps: int, every: int = 1) -> "TimeSeries":
        """Run ``steps`` steps, recording after every ``every`` steps. When
        ``every`` does not divide ``steps`` the remaining steps are run too,
        without a record after them (as ``Solver.run_probes``)."""
        steps, every = int(steps), int(every)
        if every < 1:
            raise ValueError("every must be >= 1")
        for _ in range(steps // every):
            self.sim.run(every)
            self.record()
        if steps % every:
            self.sim.run(steps % every)
        return self

    @property
    def time_step(self) -> _np.ndarray:
        return _np.asarray(self._steps)

    def __getitem__(self, name: str) -> _np.ndarray:
        return _np.asarray(self._data[name])

    def __len__(self) -> int:
        return len(self._steps)

    def save(self, path) -> None:
        """Write a CSV file: time_step and one column per quantity."""
        names = list(self.quantities)
        cols = _np.column_stack([self.time_step] + [self[n] for n in names])
        _np.savetxt(path, cols, delimiter=",", header=",".join(["time_step"] + names),
                    comments="")

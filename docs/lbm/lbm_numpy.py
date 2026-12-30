"""A small, independent NumPy implementation of the formulas of docs/lbm-guide.md.

Used by the check scripts to compare LattiFlow with the guide. Nothing here
calls LattiFlow; the velocity order follows include/lattiflow/detail/cell/stencils.hpp
(check_lattice.py checks that it is the order the code uses).

    c, w = velocity_set("D2Q9")         # c: (Q, D) integers, w: (Q,)
    f = feq(rho, u, c, w)               # rho: (...), u: (D, ...)  ->  f: (..., Q)
    f = step(f, tau, F, c, w)           # one pull-stream + BGK-Guo collision (periodic)
"""
import numpy as np

CS2 = 1.0 / 3.0  # speed of sound squared, lattice units

_FACES = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
_EDGES = [(1, 1, 0), (-1, 1, 0), (1, -1, 0), (-1, -1, 0),
          (1, 0, 1), (-1, 0, 1), (1, 0, -1), (-1, 0, -1),
          (0, 1, 1), (0, -1, 1), (0, 1, -1), (0, -1, -1)]
_CORNERS = [(1, 1, 1), (-1, 1, 1), (1, -1, 1), (-1, -1, 1),
            (1, 1, -1), (-1, 1, -1), (1, -1, -1), (-1, -1, -1)]


def velocity_set(name):
    """Velocities c (Q, D) and weights w (Q,) in LattiFlow's order."""
    if name == "D2Q9":
        c = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]
        w = [4 / 9] + [1 / 9] * 4 + [1 / 36] * 4
    elif name == "D3Q19":
        c = [(0, 0, 0)] + _FACES + _EDGES
        w = [1 / 3] + [1 / 18] * 6 + [1 / 36] * 12
    elif name == "D3Q27":
        c = [(0, 0, 0)] + _FACES + _EDGES + _CORNERS
        w = [8 / 27] + [2 / 27] * 6 + [1 / 54] * 12 + [1 / 216] * 8
    else:
        raise ValueError(name)
    return np.array(c, dtype=int), np.array(w)


def _dot(c, v):
    """c_i . v for every i: v has shape (D, ...), result (..., Q)."""
    return np.moveaxis(np.tensordot(c.astype(float), v, axes=(1, 0)), 0, -1)


def feq(rho, u, c, w):
    """Second-order equilibrium, f_i = w_i rho [1 + 3 cu + 9/2 cu^2 - 3/2 u.u]."""
    rho = np.asarray(rho, float)
    u = np.asarray(u, float)
    cu = _dot(c, u)
    usq = (u * u).sum(axis=0)[..., None]
    return w * rho[..., None] * (1 + 3 * cu + 4.5 * cu ** 2 - 1.5 * usq)


def guo(u, F, c, w):
    """Guo forcing term, F_i = w_i [3 c.F + 9 (c.u)(c.F) - 3 u.F] (without (1 - omega/2))."""
    u = np.asarray(u, float)
    F = np.broadcast_to(np.asarray(F, float).reshape((len(u),) + (1,) * (u.ndim - 1)), u.shape)
    cu, cF = _dot(c, u), _dot(c, F)
    uF = (u * F).sum(axis=0)[..., None]
    return w * (3 * cF + 9 * cu * cF - 3 * uF)


def moments(f, c, F=None):
    """rho and u = (sum_i c_i f_i + F/2) / rho of pre-collision populations f (..., Q)."""
    rho = f.sum(axis=-1)
    j = np.moveaxis(f @ c.astype(float), -1, 0)  # (D, ...)
    if F is not None:
        j = j + 0.5 * np.asarray(F, float).reshape((len(j),) + (1,) * rho.ndim)
    return rho, j / rho


def stream(fpost, c):
    """Pull streaming on a periodic grid: f_i(x) = f*_i(x - c_i)."""
    out = np.empty_like(fpost)
    D = c.shape[1]
    for i, ci in enumerate(c):
        out[..., i] = np.roll(fpost[..., i], shift=tuple(ci), axis=tuple(range(D)))
    return out


def collide(f, tau, F, c, w):
    """BGK + Guo: f* = f - (f - feq)/tau + (1 - 1/(2 tau)) F_i, u with the half force."""
    F = np.zeros(c.shape[1]) if F is None else np.asarray(F, float)
    rho, u = moments(f, c, F)
    om = 1.0 / tau
    return f - om * (f - feq(rho, u, c, w)) + (1 - 0.5 * om) * guo(u, F, c, w)


def step(fpost, tau, F, c, w):
    """One LattiFlow time step on post-collision populations: stream, then collide."""
    return collide(stream(fpost, c), tau, F, c, w)

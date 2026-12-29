"""A small, independent NumPy implementation of the two-phase step of
docs/multiphase-guide.md (conservative Allen-Cahn + velocity-based flow).

Used by check_formulas.py to compare LattiFlow with the guide. Nothing here
calls LattiFlow. It follows the order of operations of
include/lattiflow/detail/uniform/phase_step.hpp (PhaseSum, PhaseStreamCollide) and
phase_field.hpp (phase_cell), BGK collision for both distributions, stationary
walls only, each with its contact angle.

    c, w = velocity_set("D2Q9")                  # from docs/lbm/lbm_numpy.py
    pp = params(rho_l, rho_h, nu_l, nu_h, sigma, W, M, g=(0, 0))
    g, h = initial(phi, p, wall, pp, w)          # what set_phase() stores
    g, h, out = step(g, h, wall, pp, c, w)       # one time step
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lbm"))
from lbm_numpy import feq, velocity_set  # noqa: E402,F401  (re-exported)

CS2 = 1.0 / 3.0


def params(rho_l, rho_h, nu_l, nu_h, sigma, W, M, g=None, f=None, angle=90.0):
    """PhaseParams of phase_field.hpp, as solver_impl.hpp phase_params() sets them.
    angle: contact angle of the walls in degrees, one number or one for each cell."""
    sigma = sigma / (1 - 4 / (3 * W ** 2) + 3 / W ** 4)  # the part that an interface of W cells carries, guide 6.2
    return dict(rho_l=rho_l, rho_h=rho_h, nu_l=nu_l, nu_h=nu_h,
                beta=12 * sigma / W, kappa=1.5 * sigma * W, four_over_w=4 / W,
                omega_phi=1 / (3 * M + 0.5), k=4 / W * np.cos(np.radians(angle)),
                g=np.zeros(3) if g is None else np.pad(np.asarray(g, float), (0, 3 - len(g))),
                f=np.zeros(3) if f is None else np.pad(np.asarray(f, float), (0, 3 - len(f))))


def properties(pp, phi):
    """rho and nu = mu / rho with rho and mu = rho nu linear in the clipped phi."""
    c = np.clip(phi, 0.0, 1.0)
    rho = pp["rho_l"] + c * (pp["rho_h"] - pp["rho_l"])
    mu = pp["rho_l"] * pp["nu_l"] + c * (pp["rho_h"] * pp["nu_h"] - pp["rho_l"] * pp["nu_l"])
    return rho, mu / rho


def chemical_potential(pp, phi, lap):
    """mu_phi = 4 beta phi (phi - 1)(phi - 1/2) - kappa lap phi."""
    return 4 * pp["beta"] * phi * (phi - 1) * (phi - 0.5) - pp["kappa"] * lap


def neighbours(phi, wall, c, k):
    """phi(x + c_i) for every i, shape (..., Q). For a wall cell: phi behind the wall, guide (2.7) with
    k = 4 cos(contact angle) / W, from the fluid cell in front of that wall cell."""
    D, X = c.shape[1], np.indices(phi.shape)
    k = np.broadcast_to(k, phi.shape)

    def at(d):                                                # the cell x + d
        return tuple((X[a] + d[a]) % phi.shape[a] for a in range(D))

    out = np.empty(phi.shape + (len(c),))
    for i, ci in enumerate(c):
        nb = at(ci)
        # the cell in front of a wall cell x + c_i: no step along an axis where the cell beside x is a wall
        front = at([np.where(wall[at(ci * (np.arange(D) == a))], 0, ci[a]) for a in range(D)])
        p = np.where(wall[front], phi, phi[front])
        q = np.clip(p, 0.0, 1.0)
        out[..., i] = np.where(wall[nb], p - q + q / (q + (1 - q) * np.exp(-k[nb])), phi[nb])
    return out


def gradients(phi, wall, c, w, k=0.0):
    """Isotropic differences: grad = 3 sum w_i c_i phi(x + c_i), lap = 6 sum w_i (phi(x + c_i) - phi)."""
    nb = neighbours(phi, wall, c, k)
    grad = np.moveaxis((w * nb) @ c.astype(float), -1, 0)  # (D, ...)
    lap = 6 * (w * (nb - phi[..., None])).sum(axis=-1)
    return 3 * grad, lap


def pressure_eq(ps, u, c, w):
    """g_i^eq = w_i [p* + 3 c.u + 4.5 (c.u)^2 - 1.5 u.u] = p* w_i + Gamma_i(u) - w_i."""
    cu = np.moveaxis(np.tensordot(c.astype(float), u, axes=(1, 0)), 0, -1)
    usq = (u * u).sum(axis=0)[..., None]
    return w * (ps[..., None] + 3 * cu + 4.5 * cu ** 2 - 1.5 * usq)


def opposite(c):
    return np.array([np.flatnonzero((c == -ci).all(axis=1))[0] for ci in c])


def pull(fpost, wall, c):
    """Pull streaming with half-way bounce-back: f_i(x) = f*_i(x - c_i), or f*_opp(i)(x) at a wall."""
    D = c.shape[1]
    axes = tuple(range(D))
    opp = opposite(c)
    out = np.empty_like(fpost)
    for i, ci in enumerate(c):
        upstream_wall = np.roll(wall, shift=tuple(ci), axis=axes)
        out[..., i] = np.where(upstream_wall, fpost[..., opp[i]],
                               np.roll(fpost[..., i], shift=tuple(ci), axis=axes))
    return out


def initial(phi, p, wall, pp, w):
    """set_phase(): fluid at rest, h_i = w_i phi, g_i = w_i p*, p* = p / (rho c_s^2)."""
    phi = np.where(wall, 0.0, phi)
    p = np.where(wall, 0.0, p)
    rho, _ = properties(pp, phi)
    return w * (3 * p / rho)[..., None], w * phi[..., None]


def step(g, h, wall, pp, c, w):
    """One time step: returns the post-collision g*, h* and the outputs phi, rho, p, u, F."""
    D = c.shape[1]
    cf = c.astype(float)
    gs, hs = pull(g, wall, c), pull(h, wall, c)
    phi = hs.sum(axis=-1)                                     # PhaseSum
    grad, lap = gradients(phi, wall, c, w, pp["k"])
    mu = chemical_potential(pp, phi, lap)
    rho, nu = properties(pp, phi)
    rho_m, _ = properties(pp, phi + lap / 4)                  # mean density of the cell and its neighbours
    omega = 1 / (3 * nu + 0.5)
    drho = (pp["rho_h"] - pp["rho_l"]) * grad

    ps = gs.sum(axis=-1)
    j = np.moveaxis(gs @ cf, -1, 0)
    F = np.array([mu * grad[a] + rho_m * pp["g"][a] + pp["f"][a] - ps * drho[a] / 3
                  for a in range(D)])
    u = j + F / (2 * rho_m)
    # viscous force from the non-equilibrium stress, with this first u
    d = gs - pressure_eq(ps, u, c, w)
    Pi = np.einsum("ia,ib,...i->ab...", cf, cf, d)
    Fmu = -3 * nu * omega * np.einsum("ab...,b...->a...", Pi, drho)
    F = F + Fmu
    u = u + Fmu / (2 * rho_m)

    # collision of g (BGK + simple forcing F_i = w_i c_i.F / (rho_m c_s^2))
    Fi = 3 * w * np.moveaxis(np.tensordot(cf, F, axes=(1, 0)), 0, -1) / rho_m[..., None]
    om = omega[..., None]
    gnew = gs - om * (gs - pressure_eq(ps, u, c, w)) + (1 - 0.5 * om) * Fi

    # collision of h (conservative Allen-Cahn)
    gn = np.sqrt((grad ** 2).sum(axis=0))
    s = np.where(gn > 1e-12, pp["four_over_w"] * phi * (1 - phi) / np.where(gn > 0, gn, 1), 0.0)
    R = w * (s[..., None] * np.moveaxis(np.tensordot(cf, grad, axes=(1, 0)), 0, -1))
    wp = pp["omega_phi"]
    hnew = hs - wp * (hs - feq(phi, u, c, w)) + (1 - 0.5 * wp) * R

    # wall cells are not updated by the code: keep their old values
    gnew = np.where(wall[..., None], g, gnew)
    hnew = np.where(wall[..., None], h, hnew)
    out = dict(phi=phi, rho=rho, p=ps * rho / 3, u=u, F=F, mu=mu, grad=grad, lap=lap)
    return gnew, hnew, out

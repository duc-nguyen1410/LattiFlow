"""Exact solution of the 1D Riemann problem for an ideal gas (Toro 1999, ch. 4).

    rho, u, p = exact_riemann((rhoL, uL, pL), (rhoR, uR, pR), gamma, xi)

xi = (x - x0) / t is the similarity variable (array).
"""
import numpy as np


def _fk(p, rho, pk, g):
    """Pressure function f_K and its derivative (Toro eq. 4.6, 4.7)."""
    a = np.sqrt(g * pk / rho)
    if p > pk:  # shock
        A, B = 2 / ((g + 1) * rho), (g - 1) / (g + 1) * pk
        q = np.sqrt(A / (p + B))
        return (p - pk) * q, q * (1 - 0.5 * (p - pk) / (p + B))
    r = (p / pk) ** ((g - 1) / (2 * g))  # rarefaction
    return 2 * a / (g - 1) * (r - 1), (p / pk) ** (-(g + 1) / (2 * g)) / (rho * a)


def star_state(L, R, g):
    rl, ul, pl = L
    rr, ur, pr = R
    p = 0.5 * (pl + pr)
    for _ in range(100):
        fl, dl = _fk(p, rl, pl, g)
        fr, dr = _fk(p, rr, pr, g)
        dp = (fl + fr + ur - ul) / (dl + dr)
        p = max(p - dp, 1e-12)
        if abs(dp) < 1e-14 * p:
            break
    fl, _ = _fk(p, rl, pl, g)
    fr, _ = _fk(p, rr, pr, g)
    return p, 0.5 * (ul + ur) + 0.5 * (fr - fl)


def exact_riemann(L, R, g, xi):
    rl, ul, pl = L
    rr, ur, pr = R
    ps, us = star_state(L, R, g)
    al, ar = np.sqrt(g * pl / rl), np.sqrt(g * pr / rr)
    gm = (g - 1) / (g + 1)
    rho, u, p = (np.empty_like(xi) for _ in range(3))
    for k, x in enumerate(xi):
        if x < us:  # left of the contact
            if ps > pl:  # left shock
                sl = ul - al * np.sqrt((g + 1) / (2 * g) * ps / pl + (g - 1) / (2 * g))
                st = (rl * (ps / pl + gm) / (gm * ps / pl + 1), us, ps)
                rho[k], u[k], p[k] = (rl, ul, pl) if x < sl else st
            else:  # left rarefaction
                ast = al * (ps / pl) ** ((g - 1) / (2 * g))
                if x < ul - al:
                    rho[k], u[k], p[k] = rl, ul, pl
                elif x > us - ast:
                    rho[k], u[k], p[k] = rl * (ps / pl) ** (1 / g), us, ps
                else:
                    c = 2 / (g + 1) + gm / al * (ul - x)
                    rho[k] = rl * c ** (2 / (g - 1))
                    u[k] = 2 / (g + 1) * (al + (g - 1) / 2 * ul + x)
                    p[k] = pl * c ** (2 * g / (g - 1))
        else:  # right of the contact
            if ps > pr:  # right shock
                sr = ur + ar * np.sqrt((g + 1) / (2 * g) * ps / pr + (g - 1) / (2 * g))
                st = (rr * (ps / pr + gm) / (gm * ps / pr + 1), us, ps)
                rho[k], u[k], p[k] = (rr, ur, pr) if x > sr else st
            else:  # right rarefaction
                ast = ar * (ps / pr) ** ((g - 1) / (2 * g))
                if x > ur + ar:
                    rho[k], u[k], p[k] = rr, ur, pr
                elif x < us + ast:
                    rho[k], u[k], p[k] = rr * (ps / pr) ** (1 / g), us, ps
                else:
                    c = 2 / (g + 1) - gm / ar * (ur - x)
                    rho[k] = rr * c ** (2 / (g - 1))
                    u[k] = 2 / (g + 1) * (-ar + (g - 1) / 2 * ur + x)
                    p[k] = pr * c ** (2 * g / (g - 1))
    return rho, u, p

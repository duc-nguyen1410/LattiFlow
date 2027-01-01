"""The reference of ice_current.py: the same equations by finite volumes on a stretched grid, with SciPy and without LattiFlow.

    python docs/ice/ice_current_reference.py       # prints two grids and writes ice_current_reference.csv beside this file

Steady water with the speed u = y over flat ice at y = 0, for C = T (degrees) and C = S (g/kg):

    y dC/dx = D (d2C/dx2 + d2C/dy2),    C = 2 or 35 at the inlet x = 0 and at the top y = 1,    dC/dx = 0 at the end x = 2.

On the ice    kappa dT/dy = 80 m,    D_S dS/dy = m S,    T = -0.057 S    with the melting rate m(x).
"""
import pathlib

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as la

KAPPA, LEWIS = 2e-3, 10.0                    # diffusivity of heat, and how many times faster heat spreads than salt
WATER, SALT, LATENT, SLOPE = 2.0, 35.0, 80.0, 0.057
LENGTH = 2.0


def edges(n, first, length):
    """Edges of n cells from 0 to length. Each cell is larger than the one before by the same factor."""
    low, high = 1.0 + 1e-9, 2.0
    for _ in range(100):
        q = 0.5 * (low + high)
        low, high = (q, high) if first * (q**n - 1) / (q - 1) < length else (low, q)
    return np.concatenate([[0.0], first * np.cumsum(q ** np.arange(n))])


def second(e):
    """d2/dx2 times the cell size: the matrix, and what a value given at the first and at the last edge adds in the cell there."""
    x, h = 0.5 * (e[1:] + e[:-1]), np.diff(e)
    g = 1.0 / np.diff(x)
    below, above = np.concatenate([[0.0], g]), np.concatenate([g, [0.0]])
    return sp.diags([g, -(below + above), g], [-1, 0, 1], format="csr"), 2.0 / h[0], 2.0 / h[-1]


def melting(n):
    """x, the melting rate and the salinity on the ice, with 2 n cells along the ice and n across the water."""
    ex, ey = edges(2 * n, 0.2 / n, LENGTH), edges(n, 0.1 / n, 1.0)
    x, y, hx, hy = 0.5 * (ex[1:] + ex[:-1]), 0.5 * (ey[1:] + ey[:-1]), np.diff(ex), np.diff(ey)
    Dx, inlet, _ = second(ex)                                       # no gradient at the end
    Dy, ice, top = second(ey)
    part = hx[1:] / (hx[1:] + hx[:-1])                              # weight of the cell before an edge
    left, right = sp.diags([np.append(part, 1.0)], [0]), sp.diags([1.0 - part], [1], shape=(2 * n, 2 * n))
    at_edge = (left + right).tocsr()                                # value at the edge behind each cell
    along = at_edge - sp.diags([np.ones(2 * n - 1)], [-1]) @ at_edge
    first, last = np.eye(2 * n)[0], np.eye(n)[-1]
    beside = np.eye(n)[0]                                           # the row of cells at the ice

    def matrix(d):
        return (sp.kron(along, sp.diags(y * hy)) - d * sp.kron(Dx - sp.diags(inlet * first), sp.diags(hy))
                - d * sp.kron(sp.diags(hx), Dy - sp.diags(top * last))).tocsc()

    def far(d, value):                                              # the inlet and the top
        return value * (np.kron(first, y * hy) + d * inlet * np.kron(first, hy) + d * top * np.kron(hx, last))

    heat = la.splu((matrix(KAPPA) + KAPPA * ice * sp.kron(sp.diags(hx), sp.diags(beside))).tocsc())
    d, m = KAPPA / LEWIS, np.full(2 * n, 4e-4)
    for _ in range(40):
        k = d * ice * m / (d * ice + m)                             # flux of salt to the ice over the salinity of the first cell
        S = la.spsolve((matrix(d) + sp.kron(sp.diags(hx * k), sp.diags(beside))).tocsc(), far(d, SALT)).reshape(2 * n, n)
        s = S[:, 0] * k / m                                         # salinity on the ice
        T = heat.solve(far(KAPPA, WATER) - KAPPA * ice * SLOPE * np.kron(hx * s, beside)).reshape(2 * n, n)
        old, m = m, KAPPA * ice * (T[:, 0] + SLOPE * s) / LATENT
        if np.abs(m / old - 1).max() < 1e-12:
            return x, m, s
    raise RuntimeError("no convergence")


if __name__ == "__main__":
    at = (0.25, 0.5, 1.0, 1.5)
    for n in (140, 280):
        x, m, s = melting(n)
        print(f"{2 * n} x {n} cells: melting rate at x =", ", ".join(f"{q:g}: {np.interp(q, x, m):.5e}" for q in at),
              f"| salinity on the ice {np.interp(0.25, x, s):.3f} to {np.interp(1.75, x, s):.3f}")
    file = pathlib.Path(__file__).with_name("ice_current_reference.csv")
    np.savetxt(file, np.c_[x, m, s][x > 0.02][::4], fmt="%.6e", delimiter=",", comments="", header="x,melting_rate,salinity_on_the_ice")
    print(f"saved {file.name}")

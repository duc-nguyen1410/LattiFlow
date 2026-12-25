"""Linear growth rate of the Rayleigh-Taylor instability of rayleigh_taylor.py for the interface
that the solver has.

rayleigh_taylor.py prints the formula n = sqrt(At g k + nu^2 k^4) - nu k^2 beside the measured growth
rate. The formula is an approximation for a density that jumps at a surface. Here the density changes
over the tanh of W cells, and the linear equations of the viscous flow between the two walls are solved
for the mode exp(i k x + n t), without surface tension: staggered grid in y, two points per cell.
Unknowns: u (times i), v, the pressure p and the change r of the density:
    rho n u = -k p - 2 mu k^2 u + [mu (u' + k v)]'
    rho n v = -p' - g r + (2 mu v')' - k mu (u' + k v)
      n r   = -rho' v,      0 = v' - k u,      mu = nu rho
Usage: python rt_linear.py [L] [Re] [At] [W]"""
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigs

L = int(sys.argv[1]) if len(sys.argv) > 1 else 128
Re = float(sys.argv[2]) if len(sys.argv) > 2 else 3000.0
At = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
W = float(sys.argv[4]) if len(sys.argv) > 4 else 4.0
U = 0.04                       # sqrt(g L) in lattice units, as in rayleigh_taylor.py
g, nu, k = U**2 / L, U * L / Re, 2 * np.pi / L
n_formula = np.sqrt(At * g * k + nu**2 * k**4) - nu * k**2

h = 0.5                        # grid spacing in cells
N = int(4 * L / h)
y = (np.arange(N) + 0.5) * h - 2 * L          # centres: u, p
yf = np.arange(1, N) * h - 2 * L              # faces between them: v, r (v = 0 at the walls)
jump = 2 * At / (1 - At)                      # rho_light = 1, rho_heavy = 1 + jump
rho, rhof = (1 + jump * (0.5 + 0.5 * np.tanh(2 * a / W)) for a in (y, yf))
mu, muf = sp.diags(nu * rho), sp.diags(nu * rhof)
D = sp.diags([1.0, -1.0], [0, -1], shape=(N, N - 1)) / h      # d/dy from the faces to the centres
G = -D.T                                                      # d/dy from the centres to the faces
wall = np.zeros(N)
wall[[0, -1]] = -2 / h**2                                     # no slip: u = 0 half a spacing away
I, If = sp.identity(N), sp.identity(N - 1)
A = sp.bmat([[-2 * k**2 * mu + D @ muf @ G + mu @ sp.diags(wall), k * D @ muf, -k * I, None],
             [-k * muf @ G, 2 * G @ mu @ D - k**2 * muf, -G, -g * If],
             [-k * I, D, None, None],
             [None, -sp.diags(np.diff(rho) / h), None, sp.csr_matrix((N - 1, N - 1))]], format="csc")
B = sp.block_diag([sp.diags(rho), sp.diags(rhof), sp.csr_matrix((N, N)), If], format="csc")
n = max(eigs(A, k=6, M=B, sigma=1.02 * n_formula, return_eigenvectors=False).real)
print(f"L {L}, Re {Re:g}, At {At:g}, W {W:g}: growth rate {n:.4e}, "
      f"{100 * (n / n_formula - 1):+.1f} % from the formula ({n_formula:.4e})")

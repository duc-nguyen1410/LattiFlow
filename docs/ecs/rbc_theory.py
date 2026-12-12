"""Linear stability of the conduction state of Rayleigh-Benard convection
between two rigid walls (no slip, fixed temperature), by Chebyshev
collocation. An independent reference for docs/ecs/onset_rbc.py.

Units: depth H, time H^2/kappa. A normal mode (w, theta)(z) exp(i k x + s t)
of the Boussinesq equations linearised about T = 1 - z satisfies

    (s / Pr) (D^2 - k^2) w = (D^2 - k^2)^2 w - Ra k^2 theta
     s theta              = w + (D^2 - k^2) theta

with w = Dw = theta = 0 at z = 0 and 1 (D = d/dz).

    python docs/ecs/rbc_theory.py    # checks: Ra_c = 1707.76 at k = 3.117
"""
import numpy as np
import scipy.linalg
import scipy.optimize


def cheb(N):
    """Chebyshev differentiation matrix and points on [-1, 1] (Trefethen 2000, cheb.m)."""
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.hstack([2, np.ones(N - 1), 2]) * (-1) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    Dm = np.outer(c, 1 / c) / (dX + np.eye(N + 1))
    Dm -= np.diag(Dm.sum(axis=1))
    return Dm, x


def growth_rates(ra, k, pr=1.0, N=40):
    """Eigenvalues s (units kappa / H^2), largest real part first."""
    Dm, _ = cheb(N)
    D1 = 2 * Dm                            # z = (xi + 1) / 2 on [0, 1]
    D2 = D1 @ D1
    I = np.eye(N + 1)
    L = D2 - k * k * I
    Z = np.zeros_like(I)
    A = np.block([[L @ L, -ra * k * k * I], [I, L]])
    B = np.block([[L / pr, Z], [Z, I]])
    n = N + 1
    # boundary rows (no time derivative): w = 0, Dw = 0 at both ends, theta = 0
    for row, vec in ((0, np.hstack([I[0], Z[0]])), (N, np.hstack([I[N], Z[0]])),
                     (1, np.hstack([D1[0], Z[0]])), (N - 1, np.hstack([D1[N], Z[0]])),
                     (n, np.hstack([Z[0], I[0]])), (n + N, np.hstack([Z[0], I[N]]))):
        A[row], B[row] = vec, 0
    s = scipy.linalg.eigvals(A, B)
    s = s[np.isfinite(s) & (np.abs(s) < 1e6)]
    return s[np.argsort(-s.real)]


def critical_ra(k, pr=1.0):
    """Ra at which the leading growth rate at wavenumber k is zero."""
    return scipy.optimize.brentq(lambda ra: growth_rates(ra, k, pr)[0].real, 1000, 3000, xtol=1e-6)


if __name__ == "__main__":
    kc = scipy.optimize.minimize_scalar(critical_ra, bracket=(2.8, 3.1, 3.4), tol=1e-8).x
    print(f"minimum over k: Ra_c = {critical_ra(kc):.3f} at k_c = {kc:.4f}   (literature 1707.76, 3.117)")
    print(f"k = pi: Ra_c = {critical_ra(np.pi):.3f}")
    for N in (30, 40, 50):
        print(f"N = {N}: growth rate at Ra 1900, k = pi: {growth_rates(1900, np.pi, N=N)[0].real:.8f}")

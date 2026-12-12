"""Discrete adjoint of a D2Q9 lattice Boltzmann solver, in plain NumPy.

Companion to docs/adjoint-guide.md. A force-driven channel flow with a
porous (Brinkman-type) damping field alpha(x, y); the objective is the flow
rate after N steps, J = sum of rho*u_x over the fluid cells. The adjoint
gives dJ/dalpha at every cell from ONE forward and ONE backward run; the
script checks it against finite differences.

    python docs/adjoint/adjoint_demo.py            # checks + sensitivity map
    python docs/adjoint/adjoint_demo.py --no-plot  # checks only

Needs numpy (matplotlib for the figure). Runs in a few seconds.
"""
import argparse
import os

import numpy as np

# ---- D2Q9 lattice ----------------------------------------------------------
C = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]])
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])

NX, NY = 32, 16          # fluid cells; solid walls lie just below y = 0 and above y = NY - 1
TAU = 0.8
OMEGA = 1.0 / TAU
G = np.array([1e-5, 0.0])  # body force per unit mass (drives the flow in x)
N_STEPS = 400


def streaming_map():
    """Index array src: f_new.ravel() = f_post.ravel()[src] (pull streaming,
    periodic in x, half-way bounce-back at the walls in y)."""
    idx = np.arange(9 * NX * NY).reshape(9, NX, NY)
    src = np.empty_like(idx)
    for i in range(9):
        for x in range(NX):
            for y in range(NY):
                xs, ys = (x - C[i, 0]) % NX, y - C[i, 1]
                if 0 <= ys < NY:
                    src[i, x, y] = idx[i, xs, ys]
                else:  # the population came from a wall: bounce-back
                    src[i, x, y] = idx[OPP[i], x, y]
    return src.ravel()


SRC = streaming_map()


def stream(fp):
    return fp.ravel()[SRC].reshape(fp.shape)


def stream_T(lam):
    """Transpose of stream(). Streaming is a permutation, so its transpose is
    the inverse permutation: pull streaming backwards (= push)."""
    out = np.zeros(lam.size)
    np.add.at(out, SRC, lam.ravel())
    return out.reshape(lam.shape)


# ---- collision (BGK with velocity-shift forcing and Brinkman damping) -------
def moments(f, alpha):
    rho = f.sum(0)
    m = np.einsum("ia,ixy->axy", C, f)
    meff = (1.0 - alpha) * m + rho * G[:, None, None] / OMEGA  # damped momentum + forcing
    return rho, m, meff / rho


def collide(f, alpha):
    rho, _, u = moments(f, alpha)
    cu = np.einsum("ia,axy->ixy", C, u)
    usq = (u ** 2).sum(0)
    feq = W[:, None, None] * rho * (1 + 3 * cu + 4.5 * cu ** 2 - 1.5 * usq)
    return f - OMEGA * (f - feq)


def collide_T(f, alpha, mu):
    """Transposed Jacobians of collide() at state f, applied to mu.
    Returns ((dC/df)^T mu, (dC/dalpha)^T mu): local, cell by cell."""
    rho, m, u = moments(f, alpha)
    cu = np.einsum("ia,axy->ixy", C, u)
    usq = (u ** 2).sum(0)
    # feq_i = w_i (rho + 3 c.M + 4.5 (c.M)^2 / rho - 1.5 M^2 / rho), M = meff
    A = W[:, None, None] * (1 - 4.5 * cu ** 2 + 1.5 * usq)                   # d feq_i / d rho
    B = W[:, None, None, None] * (3 * C[:, :, None, None]
                                  + 9 * cu[:, None] * C[:, :, None, None]
                                  - 3 * u[None])                              # d feq_i / d M  (i, a, x, y)
    a = np.einsum("ixy,ixy->xy", mu, A)
    b = np.einsum("ixy,iaxy->axy", mu, B)
    # d M / d f_j = (1 - alpha) c_j + g / omega ;  d rho / d f_j = 1
    dMdf = (1 - alpha)[None, None] * C[:, :, None, None] + (G / OMEGA)[None, :, None, None]
    lam = (1 - OMEGA) * mu + OMEGA * (a[None] + np.einsum("axy,jaxy->jxy", b, dMdf))
    dalpha = OMEGA * np.einsum("axy,axy->xy", b, -m)   # d M / d alpha = -m
    return lam, dalpha


# ---- forward and adjoint runs ------------------------------------------------
def forward(alpha, keep=False):
    f = np.repeat(W[:, None, None], NX * NY, axis=1).reshape(9, NX, NY).copy()  # rest, rho = 1
    states = []
    for _ in range(N_STEPS):
        if keep:
            states.append(f)
        f = stream(collide(f, alpha))
    J = np.einsum("i,ixy->", C[:, 0].astype(float), f)   # flow rate: sum of rho u_x
    return J, f, states


def adjoint(alpha):
    J, f_end, states = forward(alpha, keep=True)
    lam = np.broadcast_to(C[:, 0, None, None].astype(float), f_end.shape).copy()  # dJ/df^N
    grad = np.zeros_like(alpha)
    for f in reversed(states):           # n = N-1 ... 0
        mu = stream_T(lam)               # through streaming (backwards)
        lam, dalpha = collide_T(f, alpha, mu)
        grad += dalpha
    return J, grad


# ---- checks ------------------------------------------------------------------
def dot_test(rng):
    """<A x, y> == <x, A^T y> for streaming and for the collision Jacobian."""
    x, y = rng.standard_normal((2, 9, NX, NY))
    s = abs(np.vdot(stream(x), y) - np.vdot(x, stream_T(y))) / abs(np.vdot(stream(x), y))
    f0 = W[:, None, None] * (1 + 0.05 * rng.standard_normal((9, NX, NY)))
    alpha = 0.3 * rng.random((NX, NY))
    eps = 1e-7
    Jx = (collide(f0 + eps * x, alpha) - collide(f0 - eps * x, alpha)) / (2 * eps)  # J x by FD
    c = abs(np.vdot(Jx, y) - np.vdot(x, collide_T(f0, alpha, y)[0])) / abs(np.vdot(Jx, y))
    return s, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(1)

    s, c = dot_test(rng)
    print(f"dot-product test, streaming:        rel. error {s:.1e}")
    print(f"dot-product test, collision Jacobian: rel. error {c:.1e}")

    alpha = np.zeros((NX, NY))
    alpha[12:20, 5:11] = 0.2           # a porous block in the channel
    J, grad = adjoint(alpha)
    print(f"J = {J:.6e} (flow rate after {N_STEPS} steps)")

    # Central finite differences (error ~1e-7 here) and the complex step
    # dJ/dalpha ~ Im J(alpha + i h) / h, exact to round-off for code that is
    # plain arithmetic, as this one is.
    eps, h = 1e-5, 1e-30
    print(" cell     adjoint dJ/dalpha     finite diff. (rel.)  complex step (rel.)")
    worst_fd = worst_cs = 0.0
    cells = [(15, 8), (12, 5), (2, 0), (25, 15), (19, 10)]
    for (x, y) in cells:
        e = np.zeros_like(alpha)
        e[x, y] = 1.0
        fd = (forward(alpha + eps * e)[0] - forward(alpha - eps * e)[0]) / (2 * eps)
        cs = forward(alpha + 1j * h * e)[0].imag / h
        rf, rc = abs(grad[x, y] - fd) / abs(fd), abs(grad[x, y] - cs) / abs(cs)
        worst_fd, worst_cs = max(worst_fd, rf), max(worst_cs, rc)
        print(f"({x:2d},{y:2d})   {grad[x, y]: .12e}   {rf:.1e}              {rc:.1e}")
    v = rng.standard_normal(alpha.shape)  # whole gradient along a random direction
    fd = (forward(alpha + eps * v)[0] - forward(alpha - eps * v)[0]) / (2 * eps)
    cs = forward(alpha + 1j * h * v)[0].imag / h
    rf, rc = abs(np.vdot(grad, v) - fd) / abs(fd), abs(np.vdot(grad, v) - cs) / abs(cs)
    worst_fd, worst_cs = max(worst_fd, rf), max(worst_cs, rc)
    print(f"random v  {np.vdot(grad, v): .12e}   {rf:.1e}              {rc:.1e}")
    ok = s < 1e-12 and c < 1e-6 and worst_fd < 1e-5 and worst_cs < 1e-10
    print("PASS" if ok else "FAIL")

    if not args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        im = ax.imshow(grad.T, origin="lower", cmap="viridis")
        ax.contour(alpha.T, levels=[0.1], colors="w", linewidths=1)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(r"$\partial J/\partial\alpha$ (white: porous block)")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sensitivity.png")
        fig.savefig(out, dpi=150)
        print("wrote", out)


if __name__ == "__main__":
    main()

"""One adjoint step of Lattiflow against an independent NumPy reference.

The case is the channel of adjoint_demo.py: D2Q9, 32 x 16 fluid cells between
two walls (rows y = 0 and y = 17 of an 32 x 18 grid), periodic in x, tau = 0.8,
a body force 1e-5 along x, a Brinkman block alpha = 0.2 at x = 12..19,
y = 6..11 (the demo's y = 5..10 shifted by the wall row).

adjoint_demo.py itself uses a simpler model (collide-then-stream, a
velocity-shift Brinkman force), so its numbers are not Lattiflow's. The
reference here is written in Lattiflow's conventions instead: pull streaming
with half-way bounce-back, then the collision with Guo forcing and the
implicit Brinkman drag (docs/algorithms/adjoint.md). It has only a forward
step; its transpose J^T w is built column by column with the complex step
d/dx g(x) = Im g(x + i h) / h, exact to round-off. Nothing of Lattiflow's
hand-written adjoint is reused.

Checks: (1) 400 forward steps from rest agree with Lattiflow; (2) J^T w of one
step, for the populations and for alpha, agrees with Solver.adjoint_step.

    PYTHONPATH=build/release/python python docs/adjoint/adjoint_step_check.py
"""

import numpy as np

import lattiflow as lf

C = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]])
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])
NX, NY = 32, 18
TAU = 0.8
OMEGA = 1.0 / TAU
FB = np.array([1e-5, 0.0])
N_STEPS = 400

WALL = np.zeros((NX, NY), bool)
WALL[:, 0] = WALL[:, -1] = True
FLUID = ~WALL


def step(f, alpha):
    """One Lattiflow step f* -> f*, arrays (..., NX, NY, 9), real or complex."""
    pre = np.empty_like(f)
    for i in range(9):
        src = np.roll(f[..., i], (C[i, 0], C[i, 1]), axis=(-2, -1))   # f*_i(x - c_i)
        from_wall = np.roll(WALL, (C[i, 0], C[i, 1]), axis=(0, 1))     # x - c_i is a wall
        pre[..., i] = np.where(from_wall, f[..., OPP[i]], src)         # bounce-back
    rho = pre.sum(-1)
    j = np.einsum("...i,id->...d", pre, C.astype(float))
    v = (j + 0.5 * FB) / rho[..., None]
    u = v / (1.0 + 0.5 * alpha)[..., None]
    F = FB - (alpha * rho)[..., None] * u
    cu = np.einsum("...d,id->...i", u, C.astype(float))
    cF = np.einsum("...d,id->...i", F, C.astype(float))
    usq = (u * u).sum(-1)[..., None]
    uF = (u * F).sum(-1)[..., None]
    feq = W * rho[..., None] * (1 + 3 * cu + 4.5 * cu**2 - 1.5 * usq)
    Fi = W * (3 * cF + 9 * cu * cF - 3 * uF)
    out = pre - OMEGA * (pre - feq) + (1 - 0.5 * OMEGA) * Fi
    return np.where(FLUID[..., None], out, f)   # wall cells are not updated


def transpose(f, alpha, w, h=1e-30, batch=576):
    """J^T w of step() at (f, alpha) by complex step, populations and alpha."""
    n = f.size
    gp = np.zeros(n)
    for k0 in range(0, n, batch):
        ks = np.arange(k0, min(n, k0 + batch))
        x = np.repeat(f.astype(complex)[None], len(ks), axis=0).reshape(len(ks), -1)
        x[np.arange(len(ks)), ks] += 1j * h
        d = step(x.reshape(len(ks), *f.shape), alpha).imag / h
        gp[ks] = np.einsum("bxyi,xyi->b", d, np.where(FLUID[..., None], w, 0.0))
    gp = gp.reshape(f.shape) * FLUID[..., None]
    ga = np.zeros(NX * NY)
    for k in range(NX * NY):
        a = alpha.astype(complex).ravel()
        a[k] += 1j * h
        d = step(f, a.reshape(NX, NY)).imag / h
        ga[k] = np.sum(d * w * FLUID[..., None])
    return gp, ga.reshape(NX, NY) * FLUID


def main():
    alpha = np.zeros((NX, NY))
    alpha[12:20, 6:12] = 0.2

    sim = lf.Solver((NX, NY), tau=TAU)
    wall = sim.add_boundary("wall")
    g = np.zeros((NX, NY), np.uint8)
    g[WALL] = wall
    sim.geometry = g
    sim.body_force = tuple(FB)
    sim.set_uniform(1.0, (0.0, 0.0))
    sim.set_brinkman(alpha)
    f = np.repeat(W[None, None, :], NX * NY, axis=0).reshape(NX, NY, 9).copy()
    sim.run(N_STEPS)
    for _ in range(N_STEPS):
        f = step(f, alpha)
    fl = sim.populations()
    e_fwd = np.abs(fl - f)[FLUID].max() / np.abs(f[FLUID]).max()
    print(f"forward, {N_STEPS} steps:  max |f_lattiflow - f_numpy| / max |f| = {e_fwd:.2e}")

    rng = np.random.default_rng(3)
    w = rng.standard_normal((NX, NY, 9))
    lp, la, _ = sim.adjoint_step(w)
    gp, ga = transpose(fl, alpha, w)
    e_p = np.abs(lp - gp).max() / np.abs(gp).max()
    e_a = np.abs(la - ga).max() / np.abs(ga).max()
    print(f"adjoint step, populations: max |diff| / max |ref| = {e_p:.2e}")
    print(f"adjoint step, alpha:       max |diff| / max |ref| = {e_a:.2e}")
    ok = e_fwd < 1e-12 and e_p < 1e-12 and e_a < 1e-12
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

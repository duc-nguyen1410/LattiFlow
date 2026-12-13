"""Check that Lattiflow's HRR collision equals the formulas of docs/collision-guide.md §6.

    python docs/collision/check_hrr.py

A small periodic grid gets random populations near a sheared equilibrium
(the post-collision state at time t) and a body force; Lattiflow runs one step
(CPU, double). An independent NumPy implementation does the same step:

  stream            f_i(x) = f*_i(x - c_i)
  moments           rho, u = (sum c f + F/2) / rho
  strain            central differences of the velocities at time t,
                    u_t = (sum c f* - F/2) / sum f*, of the face neighbours
  stress            a1 = sigma Pi_neq - (1 - sigma) rho c_s^2 tau (grad u + grad u^T)
  collision         f* = feq + w H3 terms of rho u u u
                         + (1 - 1/tau) w [H2 : a1 / (2 c_s^4) + H3 terms of a1^(3)]
                         + F_Guo / 2

The third-order Hermite terms are written in the explicit form of Coreixas
et al. (2017): all of H3 : a3 / (6 c_s^6) for D2Q9 and D3Q27, and for D3Q19
  [(H_xxy + H_yzz)(a_xxy + a_yzz) + ...] / (2 c_s^6)
  + [(H_xxy - H_yzz)(a_xxy - a_yzz) + ...] / (6 c_s^6).
Prints the largest difference per case (expected: round-off, ~1e-16).
"""
import itertools

import numpy as np

import lattiflow

TAU, FORCE = 0.7, (2e-4, -1e-4, 5e-5)
CS2 = 1 / 3


def velocities(name):
    """Velocities and weights in Lattiflow's order (stencils.hpp)."""
    if name == "D2Q9":
        c = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]
        c = np.array([(x, y, 0) for x, y in c], float)
        w = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
        return c, w
    cx = [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1]
    cy = [0, 0, 0, 1, -1, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, -1]
    cz = [0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1]
    c = np.array([cx, cy, cz], float).T
    if name == "D3Q19":
        return c[:19], np.array([1 / 3] + [1 / 18] * 6 + [1 / 36] * 12)
    return c, np.array([8 / 27] + [2 / 27] * 6 + [1 / 54] * 12 + [1 / 216] * 8)


def h3(c):
    """H3[i, a, b, g] = c_a c_b c_g - cs2 (c_a d_bg + c_b d_ag + c_g d_ab)."""
    d = np.eye(3)
    return (np.einsum("ia,ib,ig->iabg", c, c, c)
            - CS2 * (np.einsum("ia,bg->iabg", c, d) + np.einsum("ib,ag->iabg", c, d)
                     + np.einsum("ig,ab->iabg", c, d)))


def third(name, c, w, T):
    """w_i times the third-order Hermite terms of the symmetric tensor T."""
    H = h3(c)
    if name != "D3Q19":
        return w * np.einsum("iabg,abg->i", H, T) / (6 * CS2 ** 3)
    x, y, z = 0, 1, 2
    out = 0
    for A, B in [((x, x, y), (y, z, z)), ((x, z, z), (x, y, y)), ((y, y, z), (x, x, z))]:
        hp, hm = H[(slice(None),) + A] + H[(slice(None),) + B], H[(slice(None),) + A] - H[(slice(None),) + B]
        out = out + hp * (T[A] + T[B]) / (2 * CS2 ** 3) + hm * (T[A] - T[B]) / (6 * CS2 ** 3)
    return w * out


def reference(name, fstar, sigma):
    c, w = velocities(name)
    D = 2 if name == "D2Q9" else 3
    shape = fstar.shape[:-1]
    Fb = np.array(FORCE[:D] + (0.0,) * (3 - D))
    ci = c[:, :D].astype(int)
    f = np.stack([np.roll(fstar[..., i], tuple(ci[i]), axis=tuple(range(D))) for i in range(len(w))], -1)
    ut = (fstar @ c - Fb / 2) / fstar.sum(-1)[..., None]  # velocities at time t
    grad = np.zeros(shape + (3, 3))  # grad[..., a, b] = d u_a / d x_b
    for b in range(D):
        grad[..., :, b] = 0.5 * (np.roll(ut, -1, axis=b) - np.roll(ut, 1, axis=b))
    out = np.empty_like(f)
    for idx in itertools.product(*map(range, shape)):
        fi = f[idx]
        rho = fi.sum()
        u = (fi @ c + Fb / 2) / rho
        cu, cF = c @ u, c @ Fb
        feq = w * rho * (1 + 3 * cu + 4.5 * cu ** 2 - 1.5 * u @ u)
        F = w * (3 * cF + 9 * cu * cF - 3 * u @ Fb)
        Pi = np.einsum("ia,ib,i->ab", c, c, fi - feq + F / 2)
        g = grad[idx]
        a1 = sigma * Pi - (1 - sigma) * rho * CS2 * TAU * (g + g.T)
        a3 = (np.einsum("a,bg->abg", u, a1) + np.einsum("b,ag->abg", u, a1)
              + np.einsum("g,ab->abg", u, a1))
        H2 = np.einsum("ia,ib->iab", c, c) - CS2 * np.eye(3)
        f1 = w * np.einsum("iab,ab->i", H2, a1) / (2 * CS2 ** 2) + third(name, c, w, a3)
        eq = feq + third(name, c, w, rho * np.einsum("a,b,g->abg", u, u, u))
        out[idx] = eq + (1 - 1 / TAU) * f1 + 0.5 * F
    return out


def lattiflow_step(name, fstar, sigma):
    shape = fstar.shape[:-1]
    sim = lattiflow.Solver(shape, lattice=name, tau=TAU, device="cpu", collision="hrr",
                           hrr_sigma=sigma)
    sim.set_populations(fstar)
    sim.body_force = FORCE[:len(shape)]
    sim.run(1)
    return sim.populations()


def main():
    rng = np.random.default_rng(1)
    worst = 0.0
    for name, shape in (("D2Q9", (6, 5)), ("D3Q19", (5, 4, 4)), ("D3Q27", (5, 4, 4))):
        c, w = velocities(name)
        D = len(shape)
        X = np.meshgrid(*[np.arange(n) * 2 * np.pi / n for n in shape], indexing="ij")
        u = np.zeros(shape + (3,))
        u[..., 0] = 0.05 * np.sin(X[1])  # a shear flow, plus a bit of everything
        u[..., 1] = 0.03 * np.cos(X[0])
        if D == 3:
            u[..., 2] = 0.02 * np.sin(X[0] + X[2])
        cu = u @ c.T
        usq = (u * u).sum(-1)[..., None]
        fstar = w * (1 + 3 * cu + 4.5 * cu ** 2 - 1.5 * usq)
        fstar *= 1 + 0.02 * rng.standard_normal(fstar.shape)
        for sigma in (0.995, 0.5, 0.0):
            d = np.abs(lattiflow_step(name, fstar, sigma) - reference(name, fstar, sigma)).max()
            worst = max(worst, d)
            print(f"{name:6s} HRR sigma = {sigma:5.3f}  max |f*_lattiflow - f*_formula| = {d:.1e}")
    print("all match to round-off" if worst < 1e-14 else f"MISMATCH (worst {worst:.1e})")


if __name__ == "__main__":
    main()

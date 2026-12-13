"""Lattiflow vs the formulas of docs/lbm-guide.md, to round-off.

    python docs/lbm/check_formulas.py

For D2Q9, D3Q19 and D3Q27 (CPU, double precision):

1. Equilibrium: set_fields(rho, u) stores f_i = f_i^eq(rho, u) (§3); compared
   with feq() of lbm_numpy.py. density() and velocity() return rho and u.
2. Moments of the equilibrium (§3): sum f^eq = rho, sum c f^eq = rho u,
   sum c c f^eq = rho cs^2 I + rho u u exactly; the third moment differs from
   the Maxwellian's by rho u u u (an O(u^3) error, printed as a ratio).
3. Moments of the Guo term (§7): sum F_i = 0, sum c F_i = F,
   sum c c F_i = u F + F u.
4. Time step (§4): a random periodic field with a body force, 1 and 20 steps
   of Lattiflow against stream() + collide() of lbm_numpy.py.
5. Output velocity (§4.4): velocity() = (sum_i c_i f*_i - F/2) / rho of the
   stored post-collision populations.
6. Uniform force in a periodic box (§7.4): u after n steps = u0 + n F / rho
   (set_uniform stores f^eq(u0 + F/2rho), so velocity() reads u0 at n = 0).
"""
import numpy as np

import lattiflow
from lbm_numpy import CS2, collide, feq, guo, stream, velocity_set

SHAPES = {"D2Q9": (7, 5), "D3Q19": (5, 4, 3), "D3Q27": (5, 4, 3)}
TAU = 0.7
worst = {}


def report(label, value, tol=1e-14):
    worst[label] = max(worst.get(label, 0.0), value)
    flag = "ok" if value < tol else "MISMATCH"
    print(f"   {label:52s} {value:9.1e}  {flag}")


def random_fields(rng, shape, D, amp=0.05):
    rho = 1 + 0.02 * rng.standard_normal(shape)
    u = amp * rng.standard_normal((D,) + shape)
    return rho, u


def main():
    rng = np.random.default_rng(2)
    for name, shape in SHAPES.items():
        c, w = velocity_set(name)
        D = c.shape[1]
        cf = c.astype(float)
        F = np.array([2e-4, -1e-4, 5e-5][:D])
        print(f"{name}  grid {shape}")
        sim = lattiflow.Solver(shape, lattice=name, tau=TAU, device="cpu")

        # 1. equilibrium and outputs
        rho, u = random_fields(rng, shape, D)
        sim.set_fields(rho, u)
        f = sim.populations()
        report("1. populations() - feq(rho, u)", np.abs(f - feq(rho, u, c, w)).max())
        report("1. density() - rho", np.abs(sim.density() - rho).max())
        report("1. velocity() - u", np.abs(sim.velocity() - u).max())

        # 2. moments of feq
        fe = feq(rho, u, c, w)
        m0 = fe.sum(-1)
        m1 = np.einsum("...i,ia->a...", fe, cf)
        m2 = np.einsum("...i,ia,ib->ab...", fe, cf, cf)
        target2 =CS2 * np.einsum("ab,...->ab...", np.eye(D), rho) + rho * np.einsum("a...,b...->ab...", u, u)
        report("2. sum f^eq - rho", np.abs(m0 - rho).max())
        report("2. sum c f^eq - rho u", np.abs(m1 - rho * u).max())
        report("2. sum c c f^eq - (rho cs^2 I + rho u u)", np.abs(m2 - target2).max())
        m3 = np.einsum("...i,ia,ib,ic->abc...", fe, cf, cf, cf)
        dlt = np.eye(D)
        maxw3 = CS2 * (np.einsum("ab,c...->abc...", dlt, rho * u) + np.einsum("ac,b...->abc...", dlt, rho * u)
                       + np.einsum("bc,a...->abc...", dlt, rho * u)) \
            + rho * np.einsum("a...,b...,c...->abc...", u, u, u)
        err3 = np.abs(m3 - maxw3).max()
        print(f"   2. third moment: max |sum ccc f^eq - Maxwellian| / max(rho |u|^3) = "
              f"{err3 / (rho * np.sqrt((u * u).sum(0)) ** 3).max():.2f}  (O(u^3), not round-off)")

        # 3. moments of the Guo term
        Fi = guo(u, F, c, w)
        Fb = F.reshape((D,) + (1,) * D)
        report("3. sum F_i", np.abs(Fi.sum(-1)).max())
        report("3. sum c F_i - F", np.abs(np.einsum("...i,ia->a...", Fi, cf) - Fb).max())
        uF = np.einsum("a...,b...->ab...", u, np.broadcast_to(Fb, u.shape))
        report("3. sum c c F_i - (u F + F u)",
               np.abs(np.einsum("...i,ia,ib->ab...", Fi, cf, cf) - uF - np.swapaxes(uF, 0, 1)).max())

        # 4. time steps with a body force
        rho, u = random_fields(rng, shape, D)
        f0 = feq(rho, u, c, w) * (1 + 0.01 * rng.standard_normal(shape + (len(w),)))
        sim.set_populations(f0)
        sim.body_force = tuple(F)
        ref = f0.copy()
        for n in range(1, 21):
            sim.run(1)
            ref = collide(stream(ref, c), TAU, F, c, w)  # pull streaming, then BGK + Guo
            if n in (1, 20):
                report(f"4. populations after {n:2d} step(s) - NumPy",
                       np.abs(sim.populations() - ref).max())

        # 5. output velocity from the post-collision populations
        fs = sim.populations()
        rho_s = fs.sum(-1)
        u_s = (np.einsum("...i,ia->a...", fs, cf) - 0.5 * Fb) / rho_s
        report("5. velocity() - (sum c f* - F/2)/rho", np.abs(sim.velocity() - u_s).max())

        # 6. uniform force in a periodic box
        u0 = np.array([0.01, -0.02, 0.005][:D])
        sim.set_uniform(1.0, u0)
        nsteps = 50
        report("6. uniform force: velocity() after set_uniform - u0",
               np.abs(sim.velocity() - u0.reshape((D,) + (1,) * D)).max())
        sim.run(nsteps)
        exact = u0 + nsteps * F
        report("6. uniform force: u - (u0 + n F)",
               np.abs(sim.velocity() - exact.reshape((D,) + (1,) * D)).max())
    ok = all(v < 1e-14 for v in worst.values())
    print("all checks match to round-off" if ok else "MISMATCH")


if __name__ == "__main__":
    main()

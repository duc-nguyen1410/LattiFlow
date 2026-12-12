"""Velocity sets of docs/lbm-guide.md §2: weights, isotropy and the code's tables.

    python docs/lbm/check_lattice.py          # needs the lattiflow module
    python docs/lbm/check_lattice.py --no-code  # moment identities only (NumPy)

1. The moment identities that the Navier-Stokes limit needs,

     sum_i w_i                       = 1
     sum_i w_i c_a                   = 0
     sum_i w_i c_a c_b               = cs^2 d_ab
     sum_i w_i c_a c_b c_c           = 0
     sum_i w_i c_a c_b c_c c_d       = cs^4 (d_ab d_cd + d_ac d_bd + d_ad d_bc)
     sum_i w_i c_a c_b c_c c_d c_e   = 0

   are checked component by component for D2Q9, D3Q19 and D3Q27, together with
   the sixth-order identity, which no standard set satisfies.
2. Lattiflow's own c_i and w_i are read back through the Python module: after
   set_uniform(1, 0) every population equals w_i, and the difference of the
   equilibria at u = +e and u = -e is 6 w_i eps c_i exactly. They must equal the
   NumPy tables of lbm_numpy.py, in the same order.
"""
import itertools
import sys

import numpy as np

from lbm_numpy import CS2, velocity_set


def isotropic(order, D):
    """cs^order times the sum of products of Kronecker deltas over all pairings."""
    T = np.zeros((D,) * order)
    if order % 2:
        return T
    for idx in itertools.product(range(D), repeat=order):
        # number of perfect pairings of idx with equal indices in every pair
        def pairings(rest):
            if not rest:
                return 1
            a, tail = rest[0], rest[1:]
            return sum(pairings(tail[:k] + tail[k + 1:]) for k in range(len(tail)) if tail[k] == a)
        T[idx] = pairings(list(idx))
    return CS2 ** (order // 2) * T


def moment(c, w, order):
    if order == 0:
        return np.array(w.sum())
    letters = "abcdef"[:order]
    expr = "i," + ",".join("i" + l for l in letters) + "->" + letters
    return np.einsum(expr, w, *([c.astype(float)] * order))


def check_identities():
    print("Moment identities  max |sum_i w_i c...c - isotropic tensor|")
    print(f"{'set':6s}" + "".join(f"{'order ' + str(n):>11s}" for n in range(7)))
    for name in ("D2Q9", "D3Q19", "D3Q27"):
        c, w = velocity_set(name)
        D = c.shape[1]
        errs = []
        for n in range(7):
            target = np.array(1.0) if n == 0 else isotropic(n, D)
            errs.append(np.abs(moment(c, w, n) - target).max())
        print(f"{name:6s}" + "".join(f"{e:11.1e}" for e in errs))
        # which sixth-order components fail
        M6, T6 = moment(c, w, 6), isotropic(6, D)
        bad = {tuple(sorted(idx)) for idx in itertools.product(range(D), repeat=6)
               if abs(M6[idx] - T6[idx]) > 1e-12}
        names = sorted({"".join("xyz"[k] for k in b) for b in bad})
        print(f"{'':6s}  order 6 fails for: " + ", ".join(names))
        assert max(errs[:6]) < 1e-15, name


def check_code():
    import lattiflow
    print("\nLattiflow's tables (read back through the Python module, CPU)")
    eps = 0.1
    for name, shape in (("D2Q9", (2, 2)), ("D3Q19", (2, 2, 2)), ("D3Q27", (2, 2, 2))):
        c, w = velocity_set(name)
        D = c.shape[1]
        sim = lattiflow.Solver(shape, lattice=name, tau=0.8, device="cpu")
        sim.set_uniform(1.0, (0.0,) * D)
        w_code = sim.populations()[(0,) * D]
        c_code = np.zeros_like(c, dtype=float)
        for a in range(D):
            e = np.zeros(D)
            e[a] = eps
            sim.set_uniform(1.0, e)
            fp = sim.populations()[(0,) * D]
            sim.set_uniform(1.0, -e)
            fm = sim.populations()[(0,) * D]
            c_code[:, a] = (fp - fm) / (6 * eps * w_code)
        dw = np.abs(w_code - w).max()
        dc = np.abs(c_code - c).max()
        print(f"{name:6s} Q = {len(w):2d}   max |w_code - w| = {dw:.1e}   max |c_code - c| = {dc:.1e}")
        assert dw < 1e-15 and dc < 1e-12, name
    print("code tables = guide tables, same order")


if __name__ == "__main__":
    check_identities()
    if "--no-code" not in sys.argv:
        check_code()

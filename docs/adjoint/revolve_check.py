"""Binomial checkpointing (revolve) as used by Solver.unsteady_adjoint
(include/lattiflow/detail/adjoint/unsteady_adjoint.hpp), checked against dynamic
programming, then the solver's own step counts.

The adjoint visits the states x_N, ..., x_0 in reverse. F(l, c) is the least
number of forward steps that visits l states x_a .. x_{a+l-1}, x_a stored,
with c more free slots:

    F(1, c) = 0,  F(l, 0) = l (l - 1) / 2,
    F(l, c) = min_j [ j + F(l - j, c - 1) + F(j, c) ]

(go j steps, store x_{a+j}, do the right part with one slot fewer, then the
left part). The solver splits at j = max(1, beta(s, t-2), l - beta(s-1, t)),
s = c + 1, beta(s, t) = C(s + t, s), t the smallest with beta(s, t) >= l, and
the minimum is t l - C(s + t, t - 1) (Griewank 1992).

    python docs/adjoint/revolve_check.py                  # the DP part, ~10 s
    PYTHONPATH=build/release/python python docs/adjoint/revolve_check.py --solver
Saved output of the --solver run: docs/adjoint/revolve_check.txt.
"""
import sys
from math import comb

L, C = 300, 10


def beta(s, t):
    return comb(s + t, s) if t >= 0 else 0


def t_of(l, s):
    t = 0
    while beta(s, t) < l:
        t += 1
    return t


def split(l, c):  # as revolve_split() in unsteady_adjoint.hpp
    s = c + 1
    t = t_of(l, s)
    return max(1, beta(s, t - 2), l - beta(s - 1, t))


def optimum(l, K):  # K stored states in all (c = K - 1)
    t = t_of(l, K)
    return t * l - comb(K + t, t - 1) if t >= 1 else 0


F = [[0] * (C + 1) for _ in range(L + 1)]
best = {}
for l in range(1, L + 1):
    F[l][0] = l * (l - 1) // 2
for c in range(1, C + 1):
    for l in range(2, L + 1):
        vals = [j + F[l - j][c - 1] + F[j][c] for j in range(1, l)]
        F[l][c] = min(vals)
        best[(l, c)] = {j + 1 for j, v in enumerate(vals) if v == F[l][c]}

n_split = sum(split(l, c) not in js for (l, c), js in best.items())
n_form = sum(F[l][c] != optimum(l, c + 1) for l in range(1, L + 1) for c in range(C + 1))
print(f"l <= {L}, c <= {C}: split not optimal in {n_split} of {len(best)} cases; "
      f"closed form wrong in {n_form} of {L * (C + 1)}")
print("forward steps / N for N = 1000:",
      ", ".join(f"K={K}: {optimum(1001, K) / 1000:.2f}" for K in (2, 5, 10, 20, 50, 1001)))

if "--solver" in sys.argv:
    import numpy as np

    import lattiflow as lf
    from lattiflow import adjoint as adj

    s = lf.Solver((16, 8), tau=0.7, device="cpu")
    g = np.zeros(s.shape, np.uint8)
    g[:, 0] = g[:, -1] = s.add_boundary("wall")
    s.geometry = g
    s.body_force = (1e-5, 0)
    bad = 0
    for N in (0, 1, 5, 17, 64, 200):
        for K in (1, 2, 3, 6, 10, 300):
            r = s.unsteady_adjoint(adj.dissipation(), N, 0, checkpoints=K)
            bad += r["forward_steps"] != (N if K >= N + 1 else optimum(N + 1, K))
    print(f"solver: forward steps differ from the optimum in {bad} of 36 (N, K)")

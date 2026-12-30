"""Print the MRT matrices M and the equilibrium moments M f^eq of LattiFlow.

    python docs/collision/mrt_matrix.py      # plain Python, no lattiflow needed

Copies the row polynomials m_k(c), norms n2(k), relaxation classes and rates
of MrtBasis<D2Q9> / MrtBasis<D3Q19> (include/lattiflow/detail/cell/collision.hpp)
and the velocity order of stencils.hpp, checks M M^T = diag(n2), and computes
the moment equilibria of the second-order f^eq (with j = rho u) exactly,
with fractions.
Output: Markdown tables, as in docs/collision-guide.md section 4.
"""
from fractions import Fraction as Fr

# velocity sets in LattiFlow's order (stencils.hpp)
D2Q9 = list(zip([0, 1, 0, -1, 0, 1, -1, -1, 1], [0, 0, 1, 0, -1, 1, 1, -1, -1], [0] * 9))
_X = [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0]
_Y = [0, 0, 0, 1, -1, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1]
_Z = [0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1]
D3Q19 = list(zip(_X, _Y, _Z))
W2 = [Fr(4, 9)] + [Fr(1, 9)] * 4 + [Fr(1, 36)] * 4
W3 = [Fr(1, 3)] + [Fr(1, 18)] * 6 + [Fr(1, 36)] * 12


def rows_d2q9(x, y, z):
    c2 = x * x + y * y
    return [1, -4 + 3 * c2, 4 - Fr(21, 2) * c2 + Fr(9, 2) * c2 * c2, x,
            (-5 + 3 * c2) * x, y, (-5 + 3 * c2) * y, x * x - y * y, x * y]


def rows_d3q19(x, y, z):
    c2 = x * x + y * y + z * z
    return [1, 19 * c2 - 30, Fr(1, 2) * (21 * c2 * c2 - 53 * c2 + 24), x, (5 * c2 - 9) * x,
            y, (5 * c2 - 9) * y, z, (5 * c2 - 9) * z, 3 * x * x - c2,
            (3 * c2 - 5) * (3 * x * x - c2), y * y - z * z, (3 * c2 - 5) * (y * y - z * z),
            x * y, y * z, x * z, (y * y - z * z) * x, (z * z - x * x) * y, (x * x - y * y) * z]


BASES = {
    "D2Q9": dict(c=D2Q9, w=W2, rows=rows_d2q9,
                 names=["ρ", "e", "ε", "j_x", "q_x", "j_y", "q_y", "p_xx", "p_xy"],
                 n2=[9, 36, 36, 6, 12, 6, 12, 4, 4], kind=[0, 3, 3, 0, 2, 0, 2, 1, 1],
                 rate=[0, 1.64, 1.54, 0, 0, 0, 0, 0, 0]),
    "D3Q19": dict(c=D3Q19, w=W3, rows=rows_d3q19,
                  names=["ρ", "e", "ε", "j_x", "q_x", "j_y", "q_y", "j_z", "q_z", "3p_xx", "3π_xx",
                         "p_ww", "π_ww", "p_xy", "p_yz", "p_xz", "m_x", "m_y", "m_z"],
                  n2=[19, 2394, 252, 10, 40, 10, 40, 10, 40, 36, 72, 12, 24, 4, 4, 4, 8, 8, 8],
                  kind=[0, 3, 3, 0, 2, 0, 2, 0, 2, 1, 3, 1, 3, 1, 1, 1, 2, 2, 2],
                  rate=[0, 1.19, 1.4, 0, 0, 0, 0, 0, 0, 0, 1.4, 0, 1.4, 0, 0, 0, 0, 0, 0]),
}
RATE = {0: "conserved", 1: "1/τ (shear; local with LES)", 2: "ω₋ from Λ"}


def fmt(coef):
    """Markdown/LaTeX of sum coef[term] * term."""
    out = ""
    for term, v in coef.items():
        if v == 0:
            continue
        sign = "-" if v < 0 else "+"
        a = abs(v)
        num = "" if (a == 1 and term != "1") else (str(a) if a.denominator == 1 else
                                                   f"\\tfrac{{{a.numerator}}}{{{a.denominator}}}")
        out += f" {sign} {num}" + ("" if term == "1" else term)
    out = out.strip()
    out = out[2:] if out.startswith("+ ") else out
    return out or "0"


def main():
    J = ["j_x", "j_y", "j_z"]
    for name, b in BASES.items():
        c = b["c"]
        Q, D = len(c), (2 if name == "D2Q9" else 3)
        M = [[Fr(b["rows"](*ci)[k]) for ci in c] for k in range(Q)]
        for k in range(Q):
            for l in range(Q):
                g = sum(M[k][i] * M[l][i] for i in range(Q))
                assert g == (b["n2"][k] if k == l else 0), f"{name}: rows {k}, {l} not orthogonal"
        print(f"\n### {name}: M (rows k, columns i = velocity index); M M^T = diag(n2) checked\n")
        print("| k: moment | " + " | ".join(str(i) for i in range(Q)) + " |")
        print("|---|" + "---|" * Q)
        print("| c_i | " + " | ".join("(" + ",".join(str(v) for v in ci[:D]) + ")" for ci in c) + " |")
        for k in range(Q):
            print(f"| {k}: {b['names'][k]} | " + " | ".join(str(M[k][i]) for i in range(Q)) + " |")
        # m^eq_k = sum_i m_k(c_i) w_i rho (1 + 3 c.u + 9/2 (c.u)^2 - 3/2 u^2), rho u = j
        print("\n| k | moment | n2(k) | m^eq | rate |\n|---|---|---|---|---|")
        for k in range(Q):
            w = b["w"]
            A = sum(w[i] * M[k][i] for i in range(Q))
            coef = {"\\rho": A}
            for a in range(D):
                coef[J[a]] = 3 * sum(w[i] * M[k][i] * c[i][a] for i in range(Q))
            for a in range(D):
                for bb in range(a, D):
                    C = sum(w[i] * M[k][i] * c[i][a] * c[i][bb] for i in range(Q))
                    v = Fr(9, 2) * C * (1 if a == bb else 2) - (Fr(3, 2) * A if a == bb else 0)
                    coef[f"{J[a]}{J[bb]}/\\rho" if a != bb else f"{J[a]}^2/\\rho"] = v
            kind = b["kind"][k]
            rate = RATE.get(kind, f"{b['rate'][k]} (fixed)")
            print(f"| {k} | {b['names'][k]} | {b['n2'][k]} | ${fmt(coef)}$ | {rate} |")


if __name__ == "__main__":
    main()

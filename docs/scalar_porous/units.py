"""Lattice parameters for a buoyant flow from Ra, Pr, the height H in cells and
a free-fall velocity U (guide §4.3). No Lattiflow needed.

    python docs/scalar_porous/units.py                         # the worked example: Ra 1e5, Pr 0.71, H 128
    python docs/scalar_porous/units.py 1e6 7 256 0.05 3        # Ra Pr H U dim

    U = sqrt(g beta dT H)            free-fall velocity (keep <= ~0.1)
    nu = U H sqrt(Pr / Ra)           tau   = 3 nu + 1/2
    kappa = nu / Pr                  tau_s = kappa / cs2 + 1/2  (cs2 = 1/3 D2Q5, 1/4 D3Q7)
    g beta dT = U^2 / H              (set dT = 1, gravity g = U^2 / H and expansion 1)
"""
import sys


def lattice_parameters(Ra, Pr, H, U=0.1, dim=2):
    cs2 = 1 / 3 if dim == 2 else 1 / 4
    nu = U * H * (Pr / Ra) ** 0.5
    kappa = nu / Pr
    return {
        "nu": nu, "tau": 3 * nu + 0.5,
        "kappa": kappa, "tau_s": kappa / cs2 + 0.5,
        "g_beta_dT": U**2 / H,
        "free-fall time H/U (steps)": H / U,
        "diffusion time H^2/kappa (steps)": H**2 / kappa,
        "Mach number U/c_s": U * 3**0.5,
        "grid Peclet U/kappa": U / kappa,
        "check Ra": (U**2 / H) * H**3 / (nu * kappa),
    }


if __name__ == "__main__":
    a = [float(x) for x in sys.argv[1:]]
    Ra, Pr, H, U, dim = (a + [1e5, 0.71, 128, 0.1, 2][len(a):])
    print(f"Ra = {Ra:g}, Pr = {Pr:g}, H = {int(H)} cells, U = {U:g}, {int(dim)}D "
          f"({'D2Q9 + D2Q5' if int(dim) == 2 else 'D3Q19 + D3Q7'})")
    for k, v in lattice_parameters(Ra, Pr, H, U, int(dim)).items():
        print(f"  {k:34s} {v:.6g}")

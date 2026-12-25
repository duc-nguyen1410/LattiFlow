"""Langmuir cells in a layer with constant stress and constant drift gradient:
growth rates, onset and steady cells (docs/source-sponge-guide.md section 8.6).

    python docs/langmuir/langmuir_cells.py growth --device gpu     # growth rates and the critical R
    python docs/langmuir/langmuir_cells.py steady --device gpu     # steady cells against Dedalus

A layer of depth d on a wall, wind stress tau along x on the flat surface, Stokes
drift u_s = S z. The wind drives the current u_E = U' z, U' = tau / (rho nu).
Rolls along x (wavenumber l across the wind) grow when

    R = U' S d^4 / nu^2

is above R_c = 669.0 at l d = 2.086 (computed from the linear equations as in this
script; R_c is also quoted in
Thorpe, Annu. Rev. Fluid Mech. 36, 2004, p. 65). u_E plays the part of the
temperature of convection at Prandtl number 1, with a fixed flux at the top.

The box is 3D and 4 cells long along x. Units: d and the largest speed U' d + S d;
U' = S. The results are given in the units d and d^2 / nu.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import scipy.linalg

import lattiflow as lf

HERE = Path(__file__).resolve().parent
WAVENUMBER = 2.0855


def growth_rate(R, l, N=40):
    """Largest growth rate (nu / d^2) of rolls with wavenumber l (1 / d) from the linear
    equations, Chebyshev collocation: (D2 - l2) u - w = s u,
    (D2 - l2)^2 w + R l2 u = s (D2 - l2) w; stress on top, no slip at the bottom."""
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.r_[2, np.ones(N - 1), 2] * (-1.0) ** np.arange(N + 1)
    dx = x[:, None] - x[None]
    D = np.outer(c, 1 / c) / (dx + np.eye(N + 1))
    D = 2 * (D - np.diag(D.sum(1)))                # z = (x + 1) / 2; row 0 is the surface
    n, one, D2 = N + 1, np.eye(N + 1), D @ D
    L = D2 - l * l * one
    A = np.block([[L, -one], [R * l * l * one, L @ L]])
    B = np.block([[one, 0 * one], [0 * one, L]])
    for row, u, w in ((0, D[0], None), (N, one[N], None),            # u' = 0, u = 0
                      (n, None, one[0]), (n + N, None, one[N]),      # w = 0
                      (n + 1, None, D2[0]), (n + N - 1, None, D[N])):  # w'' = 0, w' = 0
        A[row] = B[row] = 0
        A[row, :n] = 0 if u is None else u
        A[row, n:] = 0 if w is None else w
    s = scipy.linalg.eig(A, B, right=False)
    s = s[np.isfinite(s) & (np.abs(s) < 1e6)]
    return s.real.max()


def layer(R, l, cells, speed, args):
    """The simulation at rest in units of d, U' d + S d = 1; returns it with nu and U'."""
    shear = 0.5                                    # U' = S
    nu = shear / np.sqrt(R)
    ny = round(2 * np.pi / l * cells)              # one pair of rolls, whole cells
    sim = lf.Simulation((4 / cells, ny / cells, 1.0), ref_length=1.0, cells=cells, ref_velocity=1.0,
                        viscosity=nu, lattice_velocity=speed, periodic=(True, True, False),
                        collision=args.collision, device=args.device)
    sim.set_boundary("z+", "free_slip", stress=(nu * shear, 0.0))
    sim.set_stokes_drift(lambda z: (shear * z, 0.0))
    return sim, nu, shear, 2 * np.pi * cells / ny


def start(sim, l, shear, amplitude):
    """The current of the wind, the drift and weak rolls."""
    a = amplitude
    sim.set_velocity(lambda x, y, z: (2 * shear * z + a * np.cos(l * y) * np.sin(np.pi * z / 2),
                                      a * np.pi / l * np.sin(l * y) * np.cos(np.pi * z),
                                      -a * np.cos(l * y) * np.sin(np.pi * z)))


def growth(args):
    rows = []
    for R in (640.0, 700.0, 800.0, 1000.0):
        sim, nu, shear, l = layer(R, WAVENUMBER, args.cells, args.speed, args)
        start(sim, l, shear, 1e-6)
        wave = np.exp(-1j * l * sim.coordinates()[1])

        def size():                                # amplitude of the wave in w, over the height
            return np.sqrt((np.abs((sim.velocity()[2, 0] * wave[:, None]).mean(0)) ** 2).mean())

        times, sizes = [], []
        for t in np.linspace(1.0, 2.0, 6):         # after one viscous time only the first mode is left
            sim.run(time=t / nu - sim.time)
            times.append(sim.time * nu), sizes.append(size())
        s = np.polyfit(times, np.log(sizes), 1)[0]
        exact = growth_rate(R, l)
        rows.append((R, s, exact))
        print(f"R = {R:g}, l = {l:.4f}: growth rate {s:.4f} nu/d^2, linear theory {exact:.4f}, "
              f"difference {s - exact:+.4f}  ({sim.solver.time_step} steps)", flush=True)
    R, s, exact = np.array(rows).T
    print(f"zero of the growth rate: R_c = {np.roots(np.polyfit(R, s, 2)).min():.2f}; the same fit to "
          f"the linear theory gives {np.roots(np.polyfit(R, exact, 2)).min():.2f}")


def steady(args):
    reference = {float(r["R"]): r for r in csv.DictReader(open(HERE / "langmuir_cells_reference.csv"))
                 if int(r["Nz"]) == 48}
    for R in args.R:
        sim, nu, shear, l = layer(R, WAVENUMBER, args.cells, args.speed, args)
        start(sim, l, shear, 0.02)
        last = np.inf
        while True:
            sim.run(time=1.0 / nu)
            w = sim.velocity()[2].max() / nu       # strongest upwelling, nu / d
            if abs(w - last) < 1e-5 * w or sim.time * nu > 60:
                break
            last = w
        mean = (sim.velocity() - sim.stokes_drift())[0].mean((0, 1)) / shear
        surface = mean[-1] + 0.5 / args.cells      # half a cell with the slope of the stress, 1
        down = -sim.velocity()[2].min() / nu
        ref = reference.get(R)
        print(f"R = {R:g}: mean surface current {surface:.5f} U'd, largest upwelling {w:.4f} and "
              f"downwelling {down:.4f} nu/d after {sim.time * nu:.0f} d^2/nu"
              + (f"; Dedalus {float(ref['surface']):.5f}, {float(ref['up']):.4f}, {float(ref['down']):.4f}"
                 if ref else ""), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("case", choices=("growth", "steady"))
    p.add_argument("--device", default="auto")
    p.add_argument("--cells", type=int, default=32, help="cells over the depth")
    p.add_argument("--speed", type=float, default=0.05, help="lattice velocity of the largest speed")
    p.add_argument("--collision", default="trt")
    p.add_argument("--R", type=float, nargs="+", default=[800.0, 1000.0, 2000.0],
                   help="values of R, only for the case steady")
    args = p.parse_args()
    {"growth": growth, "steady": steady}[args.case](args)

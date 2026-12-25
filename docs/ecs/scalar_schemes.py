"""The schemes of a finite-volume scalar with lattiflow.ecs (docs/ecs-guide.md section 2.7).

    python docs/ecs/scalar_schemes.py        # about 5 min on 4 CPU threads, writes scalar_schemes.csv

Convection rolls at Ra = 3000 in the box of the other scripts (rbc_box.py: H = 16 cells, T = 513 steps),
at Pr = 1 and 4, with the temperature as a lattice scalar and with each finite-volume scheme:

1. ecs.newton, at most 9 iterations, from what 5000 time steps give: rolls at any position (random start),
   and rolls with the mirror symmetry, which symmetry= keeps.
2. The forward and the backward difference of the flow map at the solution, in a random direction v with
   |h v| = 1e-6: |J+ v - J- v| / |J+ v + J- v|. It is proportional to h for a smooth scheme. A limiter has a
   kink where a maximum lies between two cells, and there it does not fall with h.
3. The multiplier of a shift of the rolls along the layer: 1 if they move freely over the grid.
"""
import csv
from pathlib import Path

import numpy as np

import lattiflow as lf
from lattiflow import ecs

HERE = Path(__file__).resolve().parent
SCHEMES = ["lattice", "weno5", "fv", "fv-minmod", "fv-upwind3", "fv-upwind1", "fv-centered2"]
H, RA, T = 16, 3000.0, 513


def box(scheme, prandtl, noise):
    s = lf.Solver((2 * H, H + 2), tau=0.8, precision="double")
    hot, cold = s.add_boundary("wall", scalar=1.0), s.add_boundary("wall", scalar=0.0)
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    s.geometry = ids
    kappa = s.viscosity / prandtl
    s.add_scalar(kappa, expansion=1.0, reference=0.5, scheme=scheme)
    s.gravity = (0.0, -RA * s.viscosity * kappa / H ** 3)
    x, y = np.meshgrid((np.arange(2 * H) + 0.5) / H, np.arange(H + 2) / (H + 1), indexing="ij")
    roll = 0.02 * np.random.default_rng(3).standard_normal(s.shape) if noise else \
        0.1 * np.cos(np.pi * x) * np.sin(np.pi * y)
    s.set_scalar(1 - y + roll)
    s.run(5000)
    return s


rows = []
for prandtl in (1, 4):
    for scheme in SCHEMES:
        s = box(scheme, prandtl, noise=True)
        fmap = ecs.FlowMap(s)
        x0 = fmap.state()
        size = float(fmap.xp.linalg.norm(x0))
        free = ecs.newton(fmap, x0, T, tol=1e-12 * size, max_iter=9, krylov_dim=40)
        fmap.set_state(free.x)
        v, c = s.velocity()[1][:, 1:-1], s.scalar()[:, 1:-1]
        nusselt = 1 + (v * c).mean() * H / s.scalar_diffusivity(0)
        v = fmap.project(fmap.xp.asarray(np.random.default_rng(1).standard_normal(x0.size)))
        h = 1e-6 / float(fmap.xp.linalg.norm(v))
        fx = fmap(free.x, T)
        forward, backward = fmap(free.x + h * v, T) - fx, fx - fmap(free.x - h * v, T)
        kink = float(fmap.xp.linalg.norm(forward - backward) / fmap.xp.linalg.norm(forward + backward))
        st = ecs.stability(fmap, free.x, T, n=40, tol=1e-8, nconv=1, nmodes=1)
        shift = st.multiplier[np.argmin(np.abs(st.multiplier[:3] - 1))].real

        fsym = ecs.FlowMap(box(scheme, prandtl, noise=False))
        sym = ecs.newton(fsym, fsym.state(), T, tol=1e-12 * size, max_iter=9, krylov_dim=40,
                         symmetry=lambda w: fsym.reflect(w, 0))
        rows.append([prandtl, scheme, nusselt, len(free.history) - 1, free.residual / size, len(sym.history) - 1,
                     sym.residual / size, kink, shift - 1])
        print(f"Pr {prandtl} {scheme:12s} Nu {nusselt:.4f} | Newton: {rows[-1][3]} iterations to {rows[-1][4]:.1e}, "
              f"with symmetry= {rows[-1][5]} to {rows[-1][6]:.1e} | kink {kink:.1e} | "
              f"shift multiplier 1 {shift - 1:+.1e}", flush=True)
with open(HERE / "scalar_schemes.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["prandtl", "scheme", "nusselt", "iterations", "relative_residual", "iterations_symmetry",
                "relative_residual_symmetry", "kink", "shift_multiplier_minus_1"])
    w.writerows(rows)

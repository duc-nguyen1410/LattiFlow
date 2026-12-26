"""Steady states, waves and orbits of unbounded salt fingers at a diffusivity ratio of 0.01:
solutions of the spectral code DECS, converged again with lattiflow.ecs
(docs/examples/salt_fingers_unbounded.md).

    python docs/ecs/salt_finger_solutions.py --device gpu                       # RPO2, stored in the repository
    python docs/ecs/salt_finger_solutions.py WF --start wf.npz --stability 60   # another one, from its own file

    WF    steady state               box 0.6 H x H
    TM1   travelling wave along y    box 0.6 H x H
    PO3   periodic orbit             box 0.8 H x H
    RPO2  orbit that comes back      box 0.8 H x H
          shifted by half the box

The equations are those of examples/salt_fingers_unbounded.py: the deviations T' and S' from
uniform gradients, in units of H and kappa_T, with Ra_T = 1e5, density ratio 40, Pr = 7. The solver
carries T' / 10 and S' / 1000, so that flow, heat and salt have a similar size in the state of the
Newton solver; the buoyancy coefficients are larger by the same factors.

--start: npz file with u, v, T', S' on a periodic grid (point i at x = i L / n), or a result of this
script (--out), for example from a coarser grid. DECS keeps the solutions as files in its
repository (github.com/duc-nguyen1410/decs, examples). One solution takes about an hour on a GPU."""
import argparse
import logging
import pathlib
import sys

import numpy as np

import lattiflow as lf
from lattiflow import ecs

HERE = pathlib.Path(__file__).resolve().parent
# box length, first guess of the flow-map time or period, and of the shift along y in that time
CASES = {"WF": (0.6, 0.2, None), "TM1": (0.6, 0.2, -0.244636), "PO3": (0.8, 0.215225, None),
         "RPO2": (0.8, 0.0738027, None)}
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("case", nargs="?", choices=CASES, default="RPO2")
p.add_argument("--start", help="npz file of the solution (default for RPO2: the stored orbit)")
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=80, help="cells per H, a multiple of 10")
p.add_argument("--scheme", default="weno5", help="finite-volume scheme of the salt: weno5, fv, fv-minmod, "
                                                 "fv-upwind3, fv-upwind1, fv-centered2")
p.add_argument("--forcing", default="guo", choices=["guo", "first_order"], help="force term of the flow")
p.add_argument("--tol", type=float, default=1e-7, help="residual, relative to the size of the solution")
p.add_argument("--iterations", type=int, default=12, help="largest number of Newton iterations")
p.add_argument("--stability", type=int, default=0, help="Arnoldi vectors for the growth rates (0: none; 60)")
p.add_argument("--out", help="npz file for the result")
args = p.parse_args()
if args.start is None and args.case != "RPO2":
    p.error(f"{args.case} needs --start; only RPO2 is stored in the repository")
if args.cells % 10:
    p.error("--cells must be a multiple of 10")
logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

Ra, Pr, tau, ratio = 1e5, 7.0, 0.01, 40.0
L, time, shift = CASES[args.case]
T_unit, S_unit = 10.0, 1000.0
n, nx = args.cells, round(L * args.cells)
dt = 0.5 / (Pr * n ** 2)              # viscosity 1/2 in lattice units
speed = 16.0                          # largest velocity expected
sim = lf.Simulation((L, 1.0), ref_length=1.0, cells=n, ref_velocity=speed, lattice_velocity=speed * dt * n,
                    viscosity=Pr, density=1.0, periodic=(True, True), collision="trt",
                    forcing=args.forcing, device=args.device)
sim.add_scalar(1.0, buoyancy=(0.0, Pr * Ra * T_unit), background_gradient=(0.0, 1 / T_unit), name="T")
sim.add_scalar(tau, buoyancy=(0.0, -Pr * Ra / ratio * S_unit), background_gradient=(0.0, 1 / S_unit),
               name="S", scheme=args.scheme)
rest = np.concatenate([sim.solver.populations(-1).ravel(), sim.solver.populations(0).ravel(),
                       np.zeros(2 * nx * n)])


def at_cells(a, offset):
    """Fourier interpolation to the cell centres; the points of a are at (i + offset) / size."""
    waves = [np.exp(2j * np.pi * np.outer((np.arange(k) + 0.5) / k - offset / m, np.fft.fftfreq(m, 1 / m)))
             for k, m in zip((nx, n), a.shape)]
    return (waves[0] @ (np.fft.fft2(a) / a.size) @ waves[1].T).real


start = np.load(args.start or HERE.parent / "examples" / "reference" / "salt_fingers_rpo2.npz")
offset = 0.5 if "x" in start else 0.0   # a result of this script is at cell centres
sim.set_velocity(np.array([at_cells(start[k], offset) for k in "uv"]))
sim.set_scalar(at_cells(start["T"], offset) / T_unit, "T")
sim.set_scalar(at_cells(start["S"], offset) / S_unit, "S")
sim.run(steps=33)                       # the populations adjust to the start

fmap = ecs.FlowMap(sim.solver)
xp, n_flow, n_T = fmap.xp, fmap.n_flow, 5 * nx * n
# directions of D2Q9 in the order of the populations
cx, cy = xp.asarray([[0, 1, 0, -1, 0, 1, -1, -1, 1], [0, 0, 1, 0, -1, 1, 1, -1, -1]], dtype=float)


def project(v):
    """v without its means of density, momentum, T and S: nothing in the periodic box fixes them."""
    v = xp.array(v, dtype=float)
    f, heat, salt = v[:n_flow].reshape(-1, 9), v[n_flow:n_flow + n_T], v[n_flow + n_T:].reshape(-1, 2)
    f -= f.mean()
    m = f.mean(axis=0)
    f -= (m @ cx) / 6 * cx + (m @ cy) / 6 * cy
    heat -= heat.mean()
    salt -= salt.mean(axis=0)
    return v


def rotate(v):
    """Rotation by 180 degrees with T' -> -T', S' -> -S', the symmetry of WF."""
    v = fmap.reflect(fmap.reflect(v, 0), 1)
    v[n_flow:] *= -1
    return v


def fluxes():
    v, T, S = sim["u"][1], sim["T"] * T_unit, sim["S"] * S_unit
    return 1 - (v * T).mean(), 1 - (v * S).mean() / tau


fmap.project = project
x0 = start["x"] if "x" in start and start["x"].size == fmap.size() else fmap.state()
size = float(np.linalg.norm(x0 - rest))
search, steps = {}, int(time / dt) // 2 * 2 + 1
if args.case == "WF":
    search = dict(symmetry=rotate)
elif args.case == "TM1":
    search = dict(symmetry=lambda v: fmap.reflect(v, 0), search_shift=1, shift=shift * n * steps * dt / time)
else:
    search, steps = dict(search_period=True), time / dt
    if args.case == "RPO2":
        search.update(search_shift=0, shift=nx / 2)
print(sim)
r = ecs.newton(fmap, x0, steps, tol=args.tol * size, max_iter=args.iterations, krylov_dim=60, krylov_dim_min=10,
               gmres_rel_tol=1e-3, trust_radius=0.2 * size, trust_radius_max=size, eps=1e-6 * size, **search)
steps = r.period or steps
print(f"{args.case}, {n} cells per H, {args.scheme}: residual {r.residual / size:.1e} of the size of the solution, "
      f"{'converged' if r.success else 'NOT converged'} after {len(r.history) - 1} iterations")
fmap.set_state(r.x)
if args.out:
    np.savez_compressed(args.out, u=sim["u"][0], v=sim["u"][1], T=sim["T"] * T_unit, S=sim["S"] * S_unit, x=r.x)
rows, times = [fluxes()], [0.0]
if r.period:
    for m in np.diff(np.linspace(0, r.period, 101).round().astype(int)):
        sim.run(steps=int(m))
        rows.append(fluxes())
        times.append(times[-1] + m * dt)
    Nu, Sh = np.trapezoid(rows, times, axis=0) / times[-1]
    print(f"period {r.period * dt:.6f} H^2 / kappa_T, mean Nu {Nu:.4f}, mean Sh {Sh:.1f}")
else:
    speed = f", speed along y {r.shift / n / (steps * dt):.4f} kappa_T / H" if args.case == "TM1" else ""
    print(f"Nu {rows[0][0]:.5f}, Sh {rows[0][1]:.3f}{speed}")
if args.stability:
    moving = {} if r.shift is None else dict(shift=r.shift, shift_axis=search["search_shift"])
    st = ecs.stability(fmap, r.x, steps, n=args.stability, tol=1e-5, nconv=6, nmodes=1, eps=1e-6 * size,
                       project_neutral=True, **moving)
    print("growth rates in kappa_T / H^2:", "  ".join(f"{z:.3f}" for z in st.growth_rate[:8].astype(complex) / dt))

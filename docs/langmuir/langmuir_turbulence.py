"""Langmuir turbulence under wind, waves and weak cooling: the case of the
Oceananigans example "Langmuir turbulence", with the wind stress and the Stokes
drift of Simulation.

    python docs/langmuir/langmuir_turbulence.py --device gpu --out langmuir_lattiflow.csv
    python docs/langmuir/langmuir_turbulence.py --device gpu --no-waves --out langmuir_lattiflow_nowaves.csv

A box of water 128 m x 128 m x 64 m under a flat surface, 128 x 128 x 64 cells,
periodic along x and y. Wind stress 3.72e-5 m^2/s^2 (over the density) along x,
Coriolis parameter 1e-4 1/s, surface waves 60 m long with an amplitude of 0.8 m,
buoyancy loss 2.307e-8 m^2/s^3 at the surface, a mixed layer 33 m deep over water
with N^2 = 1.936e-5 1/s^2. The fluid starts at rest in the Lagrangian mean (u = 0) with
small noise; statistics are means over the last --average seconds of --time.

    du/dt + u.grad u = -grad p - f_eff x u + b e_z + div(2 nu_t S),  div u = 0
    db/dt + u.grad b = kappa lap b

nu_t: the Smagorinsky eddy viscosity (Oceananigans has no closure there: its ninth
order upwind scheme takes out the smallest scales). b: the weno5 scalar; the
surface flux is a sink in the uppermost cells. The force of the initial profile
of b is balanced by a pressure and left out, else the column starts to slosh.
"""
import argparse
import time

import numpy as np

import lattiflow as lf

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=128, help="cells along 128 m")
p.add_argument("--time", type=float, default=4 * 3600.0, help="seconds")
p.add_argument("--average", type=float, default=1800.0, help="length of the time mean at the end")
p.add_argument("--smagorinsky", type=float, default=0.1)
p.add_argument("--viscosity", type=float, default=1e-4, help="m^2/s, below the eddy viscosity")
p.add_argument("--scheme", default="weno5", help="scheme of the buoyancy: weno5, fv or lattice")
p.add_argument("--diffusivity", type=float, help="of the buoyancy, m^2/s (default: the viscosity)")
p.add_argument("--turbulent-prandtl", type=float, help="Pr_t: the buoyancy also diffuses with nu_t / Pr_t (default: not)")
p.add_argument("--collision", default="trt")
p.add_argument("--lattice", default="D3Q19")
p.add_argument("--speed", type=float, default=0.08, help="lattice velocity of 0.2 m/s")
p.add_argument("--precision", default="double")
p.add_argument("--no-waves", action="store_true")
p.add_argument("--seed", type=int, default=1)
p.add_argument("--out", default="langmuir_lattiflow.csv", help="profiles")
p.add_argument("--slices", help="npz file for w at 2.5 m depth, on a vertical plane, and b")
p.add_argument("--frames", help="npz file for w at 2.5 m depth and on a vertical plane every 4 minutes (langmuir_movie.py)")
args = p.parse_args()

L, H = 128.0, 64.0
tau, J, N2, f = 3.72e-5, 2.307e-8, 1.936e-5, 1e-4     # stress / rho, buoyancy loss, stratification
g, amplitude, k = 9.80665, 0.8, 2 * np.pi / 60.0
Us = 0.0 if args.no_waves else amplitude**2 * k * (g * k) ** 0.5
friction = tau**0.5
dx = L / args.cells

options = {"smagorinsky": args.smagorinsky} if args.smagorinsky else {}
sim = lf.Simulation((L, L, H), ref_length=H, cells=round(H / dx), ref_velocity=0.2, viscosity=args.viscosity,
                    lattice_velocity=args.speed, periodic=(True, True, False), collision=args.collision,
                    lattice=args.lattice, precision=args.precision, device=args.device, **options)
sim.set_boundary("z+", "free_slip", stress=(tau, 0.0))
sim.set_boundary("z-", "free_slip")
sim.set_rotation((0.0, 0.0, f))
if Us:
    sim.set_stokes_drift(lambda z: (Us * np.exp(2 * k * (z - H)), 0.0))
cooling = np.zeros(sim.shape)
cooling[..., -1] = -J / dx
b = sim.add_scalar(args.diffusivity or args.viscosity, buoyancy=(0.0, 0.0, 1.0), scheme=args.scheme, source=cooling,
                   turbulent_prandtl=args.turbulent_prandtl)

rng = np.random.default_rng(args.seed)
x, y, z = sim.coordinates()
noise = lambda: rng.standard_normal(sim.shape) * np.exp((z - H) / 4.0)
rest = N2 * np.minimum(z - H, -33.0) * np.ones(sim.shape)
sim.set_body_force_field(acceleration=np.stack([0 * rest, 0 * rest, -rest]))   # its hydrostatic pressure left out
sim.set_scalar(rest + 0.1 * noise() * N2 * H, b)
sim.set_velocity(np.stack([0.1 * friction * noise(), 0 * noise(), 0.1 * friction * noise()]))
print(f"lattiflow {lf.__version__}: {sim.shape} cells, time step {sim.units.dt:.3f} s, u* = {friction:.4e} m/s, "
      f"Us = {Us:.4f} m/s", flush=True)

names = ("u", "v", "b", "wu", "wv", "ww", "uu", "vv", "wb")


def means():
    u, B = sim.velocity().astype(float), sim.scalar(b).astype(float)
    m = lambda a: a.mean((0, 1))
    U, V, W, Bm = m(u[0]), m(u[1]), m(u[2]), m(B)
    du, dv, dw = u[0] - U, u[1] - V, u[2] - W
    return np.array([U, V, Bm, m(dw * du), m(dw * dv), m(dw * dw), m(du * du), m(dv * dv), m(dw * B)]), u, B


start, total, count, report = time.time(), 0.0, 0, 0.0
frames = []
while sim.time < args.time - 0.5 * sim.units.dt:
    sim.run(time=min(60.0, args.time - sim.time))
    late = sim.time > args.time - args.average
    if args.frames and sim.time >= 240.0 * (len(frames) + 1) - 0.5 * sim.units.dt:
        w = sim.velocity()[2].astype(np.float32)
        frames.append((sim.time, w[:, :, -round(2 / dx) - 1], w[:, 0]))
    if late or sim.time >= report:
        profile, u, B = means()
        if not np.isfinite(profile).all():
            raise SystemExit(f"the run blew up before t = {sim.time:.0f} s")
        if late:
            total, count = total + profile, count + 1
        if sim.time >= report:
            report += 1200.0
            print(f"t = {sim.time / 3600:.2f} h: max |u|, |v|, |w| = {np.abs(u).max((1, 2, 3)).round(4)} m/s, "
                  f"largest <w'w'> = {profile[5].max() / tau:.2f} u*^2, momentum {profile[0].mean():.3e} "
                  f"{profile[1].mean():.3e} m/s ({time.time() - start:.0f} s)", flush=True)
total /= count
height = z[0, 0] if np.ndim(z) == 3 else np.unique(z)
np.savetxt(args.out, np.column_stack([height - H, *total]), delimiter=",", header="z," + ",".join(names),
           comments="", fmt="%.8e")
if args.frames:
    np.savez_compressed(args.frames, **{k: np.array(q) for k, q in zip(("time", "w_plane", "w_section"), zip(*frames))})
if args.slices:
    np.savez_compressed(args.slices, w_plane=u[2][:, :, -round(2 / dx) - 1], w_section=u[2][:, 0], b_section=B[:, 0])
print(f"largest <w'w'> = {total[5].max() / tau:.3f} u*^2 at z = {height[total[5].argmax()] - H:.1f} m; "
      f"{sim.solver.time_step} steps in {time.time() - start:.0f} s; profiles in {args.out}")

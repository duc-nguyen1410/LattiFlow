"""Taylor-Green vortex at Re = 1600: transition to turbulence and decay, against a spectral solution.

    python docs/turbulence/taylor_green_re1600.py [--cells 128] [--device gpu|cpu]
                                                  [--precision double] [--collision bgk]
                                                  [--lattice-velocity 0.05] [--time 20] [--out DIR]
                                                  [--snapshot FILE]
    python docs/turbulence/taylor_green_re1600.py --plot [--reference FILE] [--out DIR]

The problem of the workshops on high-order methods (C3.3, later C3.5): a periodic
box of side 2 pi L starts from

    u =  V0 sin(x/L) cos(y/L) cos(z/L),    v = -V0 cos(x/L) sin(y/L) cos(z/L),    w = 0,
    p = p0 + rho V0^2 / 16 (cos(2x/L) + cos(2y/L)) (cos(2z/L) + 2)

with Re = V0 L / nu = 1600. The vortices stretch each other, break up into
turbulence near t = 9 L / V0 and decay. With lengths in L, velocities in V0 and
times in L / V0 the equations are those of Navier and Stokes with the
viscosity 1 / Re; the script passes these numbers to lf.Simulation.

Recorded every 0.05 L / V0, as means over the box:

    E           kinetic energy (1/2) <|u|^2>
    enstrophy   (1/2) <|omega|^2>, vorticity by central differences of the velocity
    eps_moments dissipation rate 2 nu <S_ij S_ij> with the strain rate from the
                populations (no differences of the velocity)

and from E the rate -dE/dt by central differences in time. In an exact
incompressible solution -dE/dt = 2 nu enstrophy = eps_moments; the difference
between the first and the other two is dissipation by the numerical method.

Reference: the pseudo-spectral solution with 512^3 modes that the workshop
gives (file spectral_Re1600_512.gdiag with t, E, -dE/dt, enstrophy; van Rees,
Leonard, Pullin & Koumoutsakos 2011, J. Comput. Phys. 230, 2794). --plot draws
every taylor_green_re1600_N*.csv of --out with it and prints the peak of
-dE/dt of each run beside the peak of the reference.

Two calls go to sim.solver in lattice units: set_fields, to start with the
pressure above (lf.Simulation.set_velocity starts with a uniform pressure,
which sends out sound waves), and the sums kinetic_energy, enstrophy and
dissipation, which are computed on the device.

Writes taylor_green_re1600_N<cells>_<collision>.csv into --out (default: the
folder of this script). With --snapshot FILE it also saves the velocity field
at the end of the run (FILE.npz: t, velocity in V0 with the shape
3 x cells x cells x cells); taylor_green_snapshot.py draws the vorticity from
it. For the field at the dissipation peak stop the run there: --time 9.
"""
import argparse
import math
import pathlib
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
RE = 1600.0                                               # V0 L / nu

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--cells", type=int, default=128, help="cells along each side of the box")
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="double")
p.add_argument("--collision", default="bgk", help="bgk, trt, mrt or hrr")
p.add_argument("--lattice-velocity", type=float, default=0.05,
               help="V0 in lattice units; the Mach number is 1.73 times this")
p.add_argument("--time", type=float, default=20.0, help="length of the run in L / V0")
p.add_argument("--out", default=str(HERE), help="folder of the CSV files and the figure")
p.add_argument("--snapshot", metavar="FILE", help="also save the velocity field at the end of the run (npz)")
p.add_argument("--plot", action="store_true", help="draw the CSV files of --out, do not run")
p.add_argument("--reference", default=str(HERE / "reference" / "spectral_Re1600_512.gdiag"),
               help="file of the spectral solution")
args = p.parse_args()
out = pathlib.Path(args.out)


def rate(t, e):
    """-dE/dt by central differences (one-sided at the two ends)."""
    return -np.gradient(e, t)


def simulate():
    import lattiflow as lf
    from lattiflow import runner

    n, side = args.cells, 2 * math.pi                     # lengths in L: the box is 2 pi long
    nu = 1.0 / RE                                         # viscosity, in front of the Laplacian of u
    sim = lf.Simulation((side, side, side), ref_length=side, cells=n, ref_velocity=1.0, viscosity=nu,
                        density=1.0, lattice_velocity=args.lattice_velocity, device=args.device,
                        precision=args.precision, collision=args.collision)
    print(sim)
    print(f"Taylor-Green vortex, Re = {RE:g}: {n}^3 cells, {args.collision}, {args.precision} precision, "
          f"Mach number {args.lattice_velocity * 3**0.5:.3f}")

    # The start, in lattice units: velocity V0 = lattice_velocity, pressure p = rho / 3.
    x, y, z = np.meshgrid(*sim.coordinates(), indexing="ij", sparse=True)
    v0 = args.lattice_velocity
    u = np.zeros((3, n, n, n))
    u[0] = v0 * np.sin(x) * np.cos(y) * np.cos(z)
    u[1] = -v0 * np.cos(x) * np.sin(y) * np.cos(z)
    rho = 1.0 + 3.0 * v0**2 / 16.0 * (np.cos(2 * x) + np.cos(2 * y)) * (np.cos(2 * z) + 2.0)
    sim.solver.set_fields(rho, u)
    del u, rho

    c, dt, cells = sim.units.dx / sim.units.dt, sim.units.dt, n**3   # c: velocity of one lattice unit
    rows = []

    def record(run=None):
        energy = sim.solver.kinetic_energy() / cells * c**2
        enstrophy = sim.solver.enstrophy() / cells / dt**2
        eps = float(np.mean(sim.solver.dissipation(method="moments"))) * c**2 / dt
        rows.append((sim.time, energy, enstrophy, eps))
        if run is not None and not energy < 1.01 * rows[0][1]:        # also true for nan
            run.stop("the energy rose above the start")

    record()
    run = runner.Runner(sim, stop_time=args.time, progress=30.0)      # a progress line every 30 s
    run.add_callback(record, runner.EveryTime(0.05))
    start = time.time()
    run.run()
    seconds = time.time() - start

    t, energy, enstrophy, eps = np.array(rows).T
    loss = rate(t, energy)
    name = out / f"taylor_green_re1600_N{n}_{args.collision}.csv"
    np.savetxt(name, np.column_stack([t, energy, loss, enstrophy, 2 * nu * enstrophy, eps]), fmt="%.10g",
               delimiter=",", comments="", header="t,E,minus_dEdt,enstrophy,two_nu_enstrophy,eps_moments")
    k = int(np.nanargmax(loss))
    ended = "" if sim.time >= args.time - 1e-9 else f" STOPPED at t = {sim.time:.2f}: {run.stop_reason};"
    print(f"N = {n}, {args.collision}:{ended} peak of -dE/dt {loss[k]:.6f} at t = {t[k]:.2f}; "
          f"2 nu enstrophy there {2 * nu * enstrophy[k]:.6f}; E at the end {energy[-1]:.6f}; "
          f"{sim.units.steps(sim.time)} steps in {seconds:.0f} s")
    print(f"saved {name}")
    if args.snapshot:
        np.savez_compressed(args.snapshot, t=sim.time, velocity=sim.velocity().astype("f4"))
        print(f"saved the velocity at t = {sim.time:.2f} in {args.snapshot}")


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = sorted(out.glob("taylor_green_re1600_N*.csv"), key=lambda f: int(f.stem.split("_N")[1].split("_")[0]))
    if not files:
        raise SystemExit(f"no taylor_green_re1600_N*.csv in {out}: run the script first")
    ref = None
    if pathlib.Path(args.reference).exists():
        ref = np.loadtxt(args.reference, comments="#")     # t, E, -dE/dt, enstrophy
        k = int(ref[:, 2].argmax())
        print(f"reference (pseudo-spectral, 512^3): peak of -dE/dt {ref[k, 2]:.6f} at t = {ref[k, 0]:.2f}, "
              f"E at t = {ref[-1, 0]:g}: {ref[-1, 1]:.6f}")
    else:
        print(f"no reference file {args.reference}: the runs are drawn alone")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharex=True)
    for f in files:
        t, energy, loss, _, two_nu_z, eps = np.loadtxt(f, delimiter=",", skiprows=1).T
        label = f.stem.split("re1600_")[1].replace("_", ", ")
        k = int(np.nanargmax(loss))
        line = f"{label}: peak of -dE/dt {loss[k]:.6f} at t = {t[k]:.2f}"
        if ref is not None:
            near = np.interp(t, ref[:, 0], ref[:, 2])
            line += (f" ({100 * (loss[k] / ref[:, 2].max() - 1):+.1f} %), largest difference of the curve "
                     f"{100 * np.nanmax(np.abs(loss - near)) / ref[:, 2].max():.1f} % of the reference peak, "
                     f"E at the end {energy[-1]:.6f} ({100 * (energy[-1] / np.interp(t[-1], ref[:, 0], ref[:, 1]) - 1):+.1f} %)")
        print(line + f"; 2 nu enstrophy peak {two_nu_z.max():.6f}, eps from the moments peak {np.nanmax(eps):.6f}")
        axes[0].plot(t, loss, lw=1.2, label=label)
        axes[1].plot(t, two_nu_z, lw=1.2, label=label)
    if ref is not None:
        axes[0].plot(ref[:, 0], ref[:, 2], "k--", lw=1.0, label="spectral, 512^3")
        axes[1].plot(ref[:, 0], 2 / RE * ref[:, 3], "k--", lw=1.0, label="spectral, 512^3")
    axes[0].set(xlabel="t V0 / L", ylabel="-dE/dt  (V0^3 / L)", xlim=(0, 20), title="(a) loss of kinetic energy")
    axes[1].set(xlabel="t V0 / L", ylabel="2 nu enstrophy  (V0^3 / L)", title="(b) resolved dissipation")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "taylor_green_re1600.png", dpi=130)
    print(f"saved {out / 'taylor_green_re1600.png'}")


if args.plot:
    plot()
else:
    simulate()

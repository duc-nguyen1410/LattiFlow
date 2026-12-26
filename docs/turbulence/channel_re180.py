"""Turbulent channel flow at Re_tau = 180: mean velocity and Reynolds stresses against a spectral DNS.

    python docs/turbulence/channel_re180.py [--cells 64] [--length 6.25] [--width 3.125]
                                            [--spinup 25] [--average 30] [--device gpu|cpu]
                                            [--precision double] [--collision bgk]
                                            [--lattice-velocity 0.08] [--out DIR]
                                            [--snapshot FILE]
    python docs/turbulence/channel_re180.py --plot [--reference DIR] [--out DIR]

Fully developed turbulent flow between two walls at the distance 2 delta. A
uniform force drives it along x; the flow is periodic along x (length
--length) and across it, along z (--width); y points from wall to wall. The
force fixes the friction velocity u_tau = sqrt(wall shear stress / density):
force per unit mass = u_tau^2 / delta. With lengths in delta, velocities in
u_tau and times in delta / u_tau the equations are

    du/dt + u.grad u = -grad p + (1 / Re_tau) lap u + e_x,     div u = 0,
    u = 0 at y = 0 and y = 2,

with Re_tau = u_tau delta / nu = 178.12, the value of the reference. The
script passes these numbers to lf.Simulation: viscosity 1 / Re_tau, force 1.
--cells is the number of cells across delta: the cell size in wall units is
Re_tau / cells (2.8 for 64 cells), the same in all directions.

Start: a mean profile of the shape of the turbulent one (logarithmic away from
the walls) plus large disturbances without divergence, zero at the walls. The
flow needs some delta / u_tau to forget this start (--spinup); then the
velocity and its products are averaged over --average delta / u_tau on the
device, and at the end over x and z and over the two halves of the channel.

Reference: Moser, Kim & Mansour (1999, Phys. Fluids 11, 943), a spectral DNS
(Fourier along x and z, Chebyshev along y; method of Kim, Moin & Moser 1987)
in a box 4 pi delta long and 4 pi delta / 3 wide; their files chan180.means and
chan180.reystress hold the profiles. The default box here, 6.25 delta by
3.125 delta, is smaller.

Three calls go to sim.solver in lattice units: start_averaging, time_average
and reynolds_stress.

Writes into --out (default: the folder of this script)
    channel_re180_n<cells>_series.csv     while it runs: t, bulk velocity, wall shear stress at
                                          the two walls, rms of v
    channel_re180_n<cells>.csv            profiles: y, y+, U, <uu>, <vv>, <ww>, <uv>, and the
                                          difference of the two halves in U
and prints the centre-line velocity and the largest error of the balance of
the shear stress, nu dU/dy - <uv> = 1 - y. With --snapshot FILE it also saves
the velocity field at the end of the run (FILE.npz: t, length, width, velocity
in u_tau with the shape 3 x nx x ny x nz); channel_snapshot.py draws it.
"""
import argparse
import pathlib
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
RE_TAU = 178.12                  # u_tau delta / nu of the reference (header of chan180.means)
U_CENTRE = 18.3                  # centre-line velocity of the reference in u_tau (chan180.means: 18.301)

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--cells", type=int, default=64, help="cells across delta, half the distance of the walls")
p.add_argument("--length", type=float, default=6.25, help="length of the box along the flow, in delta")
p.add_argument("--width", type=float, default=3.125, help="width of the box, in delta")
p.add_argument("--spinup", type=float, default=25.0, help="time before the averaging starts, in delta / u_tau")
p.add_argument("--average", type=float, default=30.0, help="length of the averaging, in delta / u_tau")
p.add_argument("--disturbance", type=float, default=4.0, help="largest disturbance at the start, in u_tau")
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="double")
p.add_argument("--collision", default="bgk", help="bgk, trt, mrt or hrr")
p.add_argument("--lattice-velocity", type=float, default=0.08,
               help="the centre-line velocity in lattice units; the Mach number is 1.73 times this")
p.add_argument("--out", default=str(HERE), help="folder of the CSV files and the figure")
p.add_argument("--snapshot", metavar="FILE", help="also save the velocity field at the end of the run (npz)")
p.add_argument("--plot", action="store_true", help="draw the CSV files of --out, do not run")
p.add_argument("--reference", default=str(HERE / "reference"),
               help="folder with chan180.means and chan180.reystress")
args = p.parse_args()
out = pathlib.Path(args.out)


def start_velocity(x, y, z, length, width):
    """Mean profile plus disturbances from two vector potentials (so the divergence is zero)."""
    wall = np.minimum(y, 2.0 - y) * RE_TAU                       # distance from the nearer wall, wall units
    mean = np.log1p(0.41 * wall) / 0.41 + 7.8 * (1 - np.exp(-wall / 11) - wall / 11 * np.exp(-wall / 3))
    g, dg = (y * (2 - y))**2, 2 * y * (2 - y) * (2 - 2 * y)      # zero with zero slope at the walls
    rng = np.random.default_rng(1)
    u = np.zeros(np.broadcast_shapes(x.shape, y.shape, z.shape))
    v, w = np.zeros_like(u), np.zeros_like(u)
    kx, kz = 2 * np.pi / length, 2 * np.pi / width
    for mx, mz in ((1, 1), (2, 1), (1, 2), (2, 3), (3, 2)):      # a = g(y) sin(.) cos(.): u = da/dy, v = -da/dx
        fx, fz = rng.uniform(0, 2 * np.pi, 2)
        u += dg * np.sin(mx * kx * x + fx) * np.cos(mz * kz * z + fz) / (mx * kx)
        v -= g * np.cos(mx * kx * x + fx) * np.cos(mz * kz * z + fz)
    for mx, mz in ((0, 2), (0, 3), (1, 4), (1, 2), (2, 5)):      # b = g(y) cos(.) sin(.): v = db/dz, w = -db/dy
        fx, fz = rng.uniform(0, 2 * np.pi, 2)
        v += g * np.cos(mx * kx * x + fx) * np.cos(mz * kz * z + fz)
        w -= dg * np.cos(mx * kx * x + fx) * np.sin(mz * kz * z + fz) / (mz * kz)
    scale = args.disturbance / np.sqrt(u**2 + v**2 + w**2).max()
    return np.stack([mean + scale * u, scale * v, scale * w])


def wall_slope(profile, h):
    """dU/dy at the two walls from the two cells next to each (U = 0 at the wall, half a cell away)."""
    return (9 * profile[0] - profile[1]) / (3 * h), (9 * profile[-1] - profile[-2]) / (3 * h)


def simulate():
    import lattiflow as lf
    from lattiflow import runner

    n, nu = args.cells, 1.0 / RE_TAU                       # nu: viscosity, in front of the Laplacian of u
    for name, value in (("--length", args.length), ("--width", args.width)):
        if abs(value * n - round(value * n)) > 1e-9:
            p.error(f"{name} times --cells must be a whole number of cells, got {value * n:g}")
    # ref_velocity: the largest mean speed expected, which gets the lattice value --lattice-velocity
    sim = lf.Simulation((args.length, 2.0, args.width), ref_length=1.0, cells=n, ref_velocity=U_CENTRE,
                        viscosity=nu, density=1.0, lattice_velocity=args.lattice_velocity,
                        periodic=(True, False, True), device=args.device, precision=args.precision,
                        collision=args.collision)
    sim.set_body_force(acceleration=(1.0, 0.0, 0.0))
    x, y, z = np.meshgrid(*sim.coordinates(), indexing="ij", sparse=True)
    sim.set_velocity(start_velocity(x, y, z, args.length, args.width))
    h, turnover = 1.0 / n, sim.units.steps(1.0)
    print(sim)
    print(f"Channel at Re_tau = {RE_TAU:g}: {n} cells across delta (cell size {RE_TAU / n:.2f} wall units), box "
          f"{args.length:g} x 2 x {args.width:g}, {args.collision}, {args.precision} precision, Mach number "
          f"{args.lattice_velocity * 3**0.5:.3f}, {turnover} steps per delta / u_tau")

    series = out / f"channel_re180_n{n}_series.csv"
    series.write_text("t,bulk_velocity,wall_stress_lower,wall_stress_upper,rms_v\n")

    def monitor(run):
        u = sim.velocity()
        mean = u[0].mean(axis=(0, 2))                      # over x and z
        low, up = wall_slope(mean, h)
        row = (sim.time, mean.mean(), nu * low, nu * up, float(np.sqrt((u[1].astype("f8")**2).mean())))
        with open(series, "a") as fh:
            fh.write(",".join(f"{a:.6g}" for a in row) + "\n")
        print(f"t = {row[0]:7.2f}: bulk velocity {row[1]:.3f}, wall shear stress {row[2]:.3f} and {row[3]:.3f}, "
              f"rms of v {row[4]:.3f}", flush=True)
        if not np.isfinite(row[1]):
            run.stop("the velocity is not finite")
        elif sim.time > 5.0 and row[4] < 0.05:
            run.stop("the disturbances died out: the flow is laminar")

    def profiles(run=None):
        c = sim.units.dx / sim.units.dt                    # velocity of one lattice unit
        mean = np.asarray(sim.solver.time_average("velocity"), dtype="f8") * c       # (3, nx, ny, nz)
        stress = np.asarray(sim.solver.reynolds_stress(), dtype="f8") * c**2         # (3, 3, nx, ny, nz), in time
        j0 = sim.origin[1]                                 # the solver has a layer of boundary cells below and above
        mean, stress = mean[:, :, j0:j0 + sim.shape[1]], stress[:, :, :, j0:j0 + sim.shape[1]]
        prof = mean.mean(axis=(1, 3))                      # (3, ny): mean in time, x and z
        full = np.empty((3, 3, prof.shape[1]))
        for i in range(3):
            for j in range(3):                             # <u_i u_j> - <u_i><u_j>, the means over time, x and z
                full[i, j] = (stress[i, j] + mean[i] * mean[j]).mean(axis=(0, 2)) - prof[i] * prof[j]
        del mean, stress
        half = prof.shape[1] // 2
        fold = lambda a, sign=1.0: 0.5 * (a[:half] + sign * a[::-1][:half])           # the two halves together
        yc = (np.arange(half) + 0.5) * h
        table = np.column_stack([yc, yc * RE_TAU, fold(prof[0]), fold(full[0, 0]), fold(full[1, 1]),
                                 fold(full[2, 2]), fold(full[0, 1], -1.0), prof[0][:half] - prof[0][::-1][:half]])
        samples = sim.solver.averaging_samples
        np.savetxt(out / f"channel_re180_n{n}.csv", table, fmt="%.8g", delimiter=",", comments="",
                   header=f"# averaged from t = {args.spinup:g} to {sim.time:.2f} delta/u_tau, {samples} samples\n"
                          "y,y_plus,U,uu,vv,ww,uv,U_lower_minus_upper")
        total = nu * np.gradient(table[:, 2], yc) - table[:, 6]        # nu dU/dy - <uv>, exact: 1 - y
        inner = slice(1, half - 1)
        print(f"profiles at t = {sim.time:.2f} ({samples} samples): U at the centre {table[-1, 2]:.3f}, largest "
              f"<uu> {table[:, 3].max():.3f} at y+ = {table[table[:, 3].argmax(), 1]:.1f}, shear stress balance "
              f"off by at most {np.abs(total - (1 - yc))[inner].max():.3f}", flush=True)

    start = time.time()
    run = runner.Runner(sim, stop_time=args.spinup, progress=None)
    run.add_callback(monitor, runner.EveryTime(0.25))
    run.run()
    if run.stop_reason != "stop_time":
        raise SystemExit(f"stopped at t = {sim.time:.2f}: {run.stop_reason}")
    sim.solver.start_averaging(["velocity"], every=max(1, turnover // 300), products=True)
    run = runner.Runner(sim, stop_time=args.spinup + args.average, progress=None)
    run.add_callback(monitor, runner.EveryTime(0.25))
    run.add_callback(profiles, runner.EveryTime(5.0))      # also keeps the result if the job is cut short
    run.run()
    profiles()
    print(f"{sim.units.steps(sim.time)} steps in {time.time() - start:.0f} s; {run.stop_reason}")
    print(f"saved {out / f'channel_re180_n{n}.csv'}")
    if args.snapshot:
        np.savez_compressed(args.snapshot, t=sim.time, length=args.length, width=args.width,
                            velocity=sim.velocity().astype("f4"))
        print(f"saved the velocity at t = {sim.time:.2f} in {args.snapshot}")


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = sorted((f for f in out.glob("channel_re180_n*.csv") if "series" not in f.name),
                   key=lambda f: int(f.stem.split("_n")[1]))
    if not files:
        raise SystemExit(f"no channel_re180_n*.csv in {out}: run the script first")
    ref = pathlib.Path(args.reference)
    means = stress = None
    if (ref / "chan180.means").exists() and (ref / "chan180.reystress").exists():
        means = np.loadtxt(ref / "chan180.means", comments="#")          # y, y+, Umean, ...
        stress = np.loadtxt(ref / "chan180.reystress", comments="#")     # y, y+, R_uu, R_vv, R_ww, R_uv, ...
        k = int(stress[:, 2].argmax())
        print(f"reference (spectral DNS): U at the centre {means[-1, 2]:.3f}, largest <uu> {stress[k, 2]:.3f} "
              f"at y+ = {stress[k, 1]:.1f}")
    else:
        print(f"no chan180.means and chan180.reystress in {ref}: the runs are drawn alone")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for f in files:
        y, yp, U, uu, vv, ww, uv, _ = np.loadtxt(f, delimiter=",", skiprows=2).T
        label = f"{f.stem.split('_n')[1]} cells across delta"
        line = f"{label}: U at the centre {U[-1]:.3f}, largest <uu> {uu.max():.3f} at y+ = {yp[uu.argmax()]:.1f}"
        if means is not None:
            du = U - np.interp(yp, means[:, 1], means[:, 2])
            line += (f"; U against the reference: {100 * (U[-1] / means[-1, 2] - 1):+.2f} % at the centre, "
                     f"at most {np.abs(du).max():.3f} u_tau (at y+ = {yp[np.abs(du).argmax()]:.1f}); largest <uu> "
                     f"{100 * (uu.max() / stress[:, 2].max() - 1):+.1f} %")
        print(line)
        axes[0].semilogx(yp, U, lw=1.2, label=label)
        for a, s in ((uu, "-"), (vv, "--"), (ww, ":")):
            axes[1].plot(yp, np.sqrt(np.maximum(a, 0)), s, lw=1.2, color=axes[0].lines[-1].get_color())
        axes[2].plot(yp, -uv, lw=1.2, label=label)
    if means is not None:
        axes[0].semilogx(means[1:, 1], means[1:, 2], "k--", lw=1.0, label="spectral DNS")
        for col in (2, 3, 4):
            axes[1].plot(stress[:, 1], np.sqrt(stress[:, col]), "k", lw=0.6)
        axes[2].plot(stress[:, 1], -stress[:, 5], "k--", lw=1.0, label="spectral DNS")
    axes[0].set(xlabel="y+", ylabel="U / u_tau", title="(a) mean velocity")
    axes[1].set(xlabel="y+", ylabel="rms / u_tau", title="(b) rms of u (solid), v (dashed), w (dotted); black: DNS")
    axes[2].set(xlabel="y+", ylabel="-<uv> / u_tau^2", title="(c) Reynolds shear stress")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "channel_re180.png", dpi=130)
    print(f"saved {out / 'channel_re180.png'}")


if args.plot:
    plot()
else:
    simulate()

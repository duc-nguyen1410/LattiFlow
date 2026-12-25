"""Post-processing tour: decaying 2D turbulence in a periodic box (D2Q9).

    python examples/statistics.py [--device gpu|cpu] [--n 256] [--steps 4000] [--gif PATH]

A square box of side L, periodic in both directions, starts from random
vortices about L / 8 apart with the largest velocity U, and the flow decays:

    du/dt + u.grad u = -grad p + 1 / Re lap u,    div u = 0,    Re = U L / nu,

with lengths in L, velocities in U and times in L / U. The script gives the
viscosity 1 / Re to lattiflow.Simulation. --n is the number of cells along
the side; Re is 25 for each of them (6400 with the 256 of the default), and
U is 0.05 cells per time step, so the 4000 steps of the default are 0.78 L / U.
The relaxation time is then 0.506 for any n, and Simulation warns that it is
close to 1/2; the energy budget that the script prints says how well the grid
resolves the flow (dE/dt and -eps differ by 1.5 % with the default).

The script records the kinetic energy, enstrophy and dissipation while the
flow decays (lattiflow.post.TimeSeries), checks the energy budget
dE/dt = -eps, time-averages the velocity, and at the end computes the
vorticity, Q criterion, energy spectrum and vorticity PDF. The spectrum and
the PDF come from lattiflow.post, which takes arrays in any units. The other
calls (kinetic_energy, enstrophy, integrate, norm, max, start_averaging,
time_average, vorticity, q_criterion, reynolds_number, write_vtk) are made on
sim.solver, in lattice units; the script converts the values with sim.units.
Writes build/media/statistics/flow.vti (with derived fields for ParaView, in
lattice units), series.csv, and statistics.png if matplotlib is installed;
with --gif PATH also an animation of the vorticity over the run (30 frames;
needs Pillow).

Reference: docs/examples/reference/statistics_dedalus.py runs the same case
with a spectral code and compares the energy and the enstrophy in time.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import post, runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--n", type=int, default=256, help="cells along the side of the box")
p.add_argument("--steps", type=int, default=4000)
p.add_argument("--gif", metavar="PATH", help="also save an animation of the vorticity")
args = p.parse_args()
out = pathlib.Path("build/media/statistics")
out.mkdir(parents=True, exist_ok=True)

n = args.n
Re = 25 * n                      # Reynolds number U L / nu
nu = 1 / Re                      # viscosity: the coefficient in front of lap u
# ref_length, ref_velocity: the side of the box and the largest velocity at the start;
# lattice_velocity is that velocity in cells per time step.
sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=n, ref_velocity=1.0, viscosity=nu,
                    density=1.0, lattice_velocity=0.05, device=args.device)   # periodic in x and y
print(sim)

# Random stream function with energy near the wavenumber k0, u = dpsi/dy, v = -dpsi/dx.
rng = np.random.default_rng(0)
k = 2 * np.pi * np.fft.fftfreq(n, 1 / n)
kx, ky = np.meshgrid(k, k, indexing="ij")
kk = np.hypot(kx, ky)
k0 = 2 * np.pi * 8
kinv = np.divide(1.0, kk, out=np.zeros_like(kk), where=kk > 0)
psi_k = kinv * np.exp(-((kk / k0) ** 2)) * np.exp(2j * np.pi * rng.random((n, n)))
u = np.stack([np.fft.ifft2(1j * ky * psi_k).real, np.fft.ifft2(-1j * kx * psi_k).real])
u /= np.abs(u).max()
sim.set_velocity(u)
sim.run(steps=100)  # let the initial pressure waves settle

# Native diagnostics are reductions on the device: cheap to record often. They are
# methods of the solver, in lattice units; V and dx are one lattice unit of velocity
# and of length in the units of the simulation.
solver, V, dx = sim.solver, sim.units.factor("velocity"), sim.units.dx


def energy():
    """Kinetic energy, half the integral of |u|^2 over the box."""
    return solver.kinetic_energy() * V**2 * dx**2


ts = post.TimeSeries(sim, time=lambda: sim.time, energy=energy,
                     enstrophy=lambda: solver.enstrophy() * V**2,
                     eps=lambda: solver.integrate("dissipation") * V**3 * dx,
                     omega_max=lambda: solver.norm("vorticity", np.inf) * V / dx)
solver.start_averaging(["velocity"], every=10)
run = runner.Runner(sim, stop_step=100 + args.steps)       # prints the progress lines
run.add_callback(lambda run: ts.record(), runner.EverySteps(50))
frames = []                                                # vorticity fields for --gif
if args.gif:
    run.add_callback(lambda run: frames.append(solver.vorticity() * V / dx),
                     runner.EverySteps(max(1, args.steps // 30)))
run.run()
ts.save(out / "series.csv")

E, eps, t = ts["energy"], ts["eps"], ts["time"]
dEdt = np.gradient(E, t)
print(f"energy {E[0]:.4e} -> {E[-1]:.4e} over {ts.time_step[-1] - ts.time_step[0]} steps")
print(f"energy budget: mean |dE/dt + eps| / eps = {np.mean(np.abs(dEdt + eps) / eps):.2e}")
print(f"periodic box: 2 nu enstrophy / eps = {np.mean(2 * nu * ts['enstrophy'] / eps):.6f}")
print(f"Reynolds number u_rms l / nu with l = L / 8: {solver.reynolds_number(n / 8):.0f}")

# Fields at the end.
w = solver.vorticity() * V / dx                            # in U / L
Q = solver.q_criterion()                                   # lattice units: its sign is used
kq, Ek = post.energy_spectrum(sim.velocity(), dx)          # k in 1 / L, E in U^2 L
dk = kq[1] - kq[0]
c, pdf = post.pdf(w / w.std(), bins=60, range=(-6, 6))
print(f"Parseval: sum(E) dk / kinetic energy = {Ek.sum() * dk / energy():.12f}")   # the box has area 1
print(f"vorticity: skewness {post.skewness(w):.3f}, flatness {post.flatness(w):.2f} (Gaussian: 3)")
print(f"Q > 0 in {100 * np.mean(Q > 0):.0f} % of the cells; max |omega| at {solver.max('vorticity')[1]}")
print(f"{solver.averaging_samples} samples averaged; "
      f"max |<u>| = {np.abs(solver.time_average()).max() * V:.3e}")
path = solver.write_vtk(out / "flow", extra=("vorticity", "q_criterion", "liutex", "avg:velocity"))
print("wrote", path, "and", out / "series.csv")

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    lim = np.percentile(np.abs(w), 99)
    ax[0].imshow(w.T, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim, extent=(0, 1, 0, 1))
    ax[0].set_title("vorticity")
    ax[1].loglog(kq[1:], Ek[1:])
    ax[1].loglog(kq[4:40], Ek[8] * (kq[4:40] / kq[8]) ** -3, "k--", label="$k^{-3}$")
    ax[1].set_xlabel("k L")
    ax[1].set_title("energy spectrum")
    ax[1].legend()
    ax[2].semilogy(c, pdf)
    ax[2].semilogy(c, np.exp(-c**2 / 2) / np.sqrt(2 * np.pi), "k--", label="Gaussian")
    ax[2].set_xlabel(r"$\omega / \sigma_\omega$")
    ax[2].set_title("vorticity PDF")
    ax[2].legend()
    ax[3].plot(t, -dEdt, label="$-dE/dt$")
    ax[3].plot(t, eps, "--", label=r"$\varepsilon = 2\nu\int S:S$")
    ax[3].set_xlabel("time, L / U")
    ax[3].set_title("energy budget")
    ax[3].legend()
    fig.tight_layout()
    fig.savefig(out / "statistics.png", dpi=100)
    print("saved", out / "statistics.png")

    if args.gif:                                           # the same colours in every frame
        from matplotlib import animation
        fig = plt.figure(figsize=(4.8, 4.8), dpi=100)      # 480 x 480 pixels
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        lim = np.percentile(np.abs(frames[0]), 99)
        im = ax.imshow(frames[0].T, origin="lower", cmap=plt.get_cmap("RdBu_r", 16),
                       vmin=-lim, vmax=lim, interpolation="nearest")
        movie = animation.FuncAnimation(fig, lambda k: im.set_data(frames[k].T),
                                        frames=len(frames))
        movie.save(args.gif, writer=animation.PillowWriter(fps=10))
        print(f"saved {args.gif} ({len(frames)} frames)")

"""Dedalus 3 run of the case of examples/statistics.py: decaying 2D turbulence in a
periodic box, as a spectral reference. Needs Dedalus 3 (https://dedalus-project.org).

    python statistics_dedalus.py [--n 256] [--steps 4000] [--series PATH]

    python examples/statistics.py                    # writes build/media/statistics/series.csv
    OMP_NUM_THREADS=1 python docs/examples/reference/statistics_dedalus.py \
        --series build/media/statistics/series.csv   # 1 to 4 minutes on one core

The same problem as the example: a square box of side 1, periodic in x and y,

    du/dt + u.grad u = -grad p + 1 / Re lap u,   div u = 0,   Re = 25 n,

from the same start: the velocity of the example on its n x n points, built by
the same lines from the same random numbers (the largest velocity is 1). Its
spectrum ends far below the highest wavenumber of the grid, so n Fourier modes
hold it without loss. The time counts from that start in both codes; the
example lets 100 of its time steps (0.05 / n each) pass before it records.

Fourier modes in both directions (n each, 3/2 dealiasing), RK443 with a fixed
time step: a tenth of the 50 steps between two records of the example. The run
ends at the last record of the example, at the time (100 + steps) 0.05 / n.

Writes statistics_dedalus.csv next to this file: the time, the kinetic energy
E = <|u|^2> / 2 and the enstrophy Z = <omega^2> / 2 (means over the box) at the
times of the records of the example and, with --series PATH (the series.csv
that the example wrote), the values of the example beside them. Prints both
at the end of the run, their differences, and how well each code meets the
exact relation of a periodic box, dE/dt = -2 nu Z: at each time, and summed
over the run (the energy lost over the time integral of 2 nu Z, which is 1).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import dedalus.public as d3

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--n", type=int, default=256, help="cells of the example along the side")
parser.add_argument("--steps", type=int, default=4000, help="time steps of the example after its first 100")
parser.add_argument("--series", help="series.csv of examples/statistics.py, to compare with")
args = parser.parse_args()

n = args.n
nu = 1 / (25 * n)                               # viscosity = 1 / Re
record = 50 * 0.05 / n                          # time between two records of the example
records = 2 + args.steps // 50                  # its last record is at the time records * record
time_step = record / 10                         # (the name dt is the time derivative of Dedalus)

# The start of the example (the same lines): random stream function with energy near k0.
rng = np.random.default_rng(0)
k = 2 * np.pi * np.fft.fftfreq(n, 1 / n)
kx, ky = np.meshgrid(k, k, indexing="ij")
kk = np.hypot(kx, ky)
k0 = 2 * np.pi * 8
kinv = np.divide(1.0, kk, out=np.zeros_like(kk), where=kk > 0)
psi_k = kinv * np.exp(-((kk / k0) ** 2)) * np.exp(2j * np.pi * rng.random((n, n)))
start = np.stack([np.fft.ifft2(1j * ky * psi_k).real, np.fft.ifft2(-1j * kx * psi_k).real])
start /= np.abs(start).max()

coords = d3.CartesianCoordinates("x", "y")
dist = d3.Distributor(coords, dtype=np.float64)
xb = d3.RealFourier(coords["x"], size=n, bounds=(0, 1), dealias=3 / 2)
yb = d3.RealFourier(coords["y"], size=n, bounds=(0, 1), dealias=3 / 2)
u = dist.VectorField(coords, name="u", bases=(xb, yb))
p = dist.Field(name="p", bases=(xb, yb))
tau_p = dist.Field(name="tau_p")
problem = d3.IVP([u, p, tau_p], namespace=locals())
problem.add_equation("dt(u) + grad(p) - nu*lap(u) = - u@grad(u)")
problem.add_equation("div(u) + tau_p = 0")
problem.add_equation("integ(p) = 0")
solver = problem.build_solver(d3.RK443)
u["g"] = start                                  # a periodic box: where the first point lies does not matter

omega = -d3.div(d3.skew(u))
energy = d3.Average(u @ u, ("x", "y")) / 2
enstrophy = d3.Average(omega * omega, ("x", "y")) / 2


def row():
    return (solver.sim_time, float(energy.evaluate()["g"].flat[0]),
            float(enstrophy.evaluate()["g"].flat[0]))


t0, rows = time.time(), [row()]
for _ in range(10 * records):
    solver.step(time_step)
    rows.append(row())
    if not np.isfinite(rows[-1][1]):
        raise SystemExit("blew up")
seconds = time.time() - t0
t, E, Z = np.array(rows).T


def budget(t, E, Z):
    """How well dE/dt = -2 nu Z holds: the mean of |dE/dt + 2 nu Z| / (2 nu Z), dE/dt by central
    differences, and the energy lost over the time integral of 2 nu Z (trapezoid rule)."""
    local = np.mean(np.abs(np.gradient(E, t) + 2 * nu * Z)[1:-1] / (2 * nu * Z[1:-1]))
    lost = (E[0] - E[-1]) / np.sum(nu * (Z[1:] + Z[:-1]) * np.diff(t))
    return f"mean |dE/dt + 2 nu Z| / (2 nu Z) = {local:.1e}, energy lost / integral of 2 nu Z = {lost:.5f}"


at = slice(30, None, 10)                        # the records of the example: from its step 150 on
table, header = [t[at], E[at], Z[at]], "time,E_dedalus,Z_dedalus"
print(f"Dedalus, {n} x {n} modes, {10 * records} steps in {seconds:.0f} s: "
      f"E = {E[-1]:.6f}, Z = {Z[-1]:.4f} at t = {t[-1]:.4f}")
print(f"Dedalus, every step:   {budget(t, E, Z)}")
print(f"Dedalus, the records:  {budget(t[at], E[at], Z[at])}")
if args.series:
    series = np.genfromtxt(args.series, delimiter=",", names=True)
    if len(series) != len(table[0]) or not np.allclose(series["time"], table[0], rtol=1e-9):
        raise SystemExit(f"{args.series} is not the series of --n {n} --steps {args.steps}")
    Eb, Zb = series["energy"], series["enstrophy"]
    table += [Eb, Zb]
    header += ",E_lattiflow,Z_lattiflow"
    dE, dZ = Eb / E[at] - 1, Zb / Z[at] - 1
    print(f"LattiFlow, the records: {budget(series['time'], Eb, Zb)}")
    print(f"LattiFlow: E = {Eb[-1]:.6f}, Z = {Zb[-1]:.4f} at the end; against Dedalus: "
          f"E {100 * dE[-1]:+.2f} %, Z {100 * dZ[-1]:+.2f} %; largest over the run: "
          f"E {100 * np.abs(dE).max():.2f} %, Z {100 * np.abs(dZ).max():.2f} %")
out = Path(__file__).resolve().parent / "statistics_dedalus.csv"
np.savetxt(out, np.column_stack(table), delimiter=",", header=header, comments="", fmt="%.10g")
print("wrote", out)

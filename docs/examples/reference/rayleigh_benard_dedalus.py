"""Dedalus 3 run of the case of examples/rayleigh_benard.py: the spectral reference
of docs/examples/rayleigh_benard.md. Needs Dedalus 3 (https://dedalus-project.org).

    python rayleigh_benard_dedalus.py Ra Pr Lx Nx Nz t_end
    python rayleigh_benard_dedalus.py 1e4 0.71 2 64 32 400     # the check case of the example page

The same problem as the example: a layer of height 1 between a hot bottom wall
(T = 1) and a cold top wall (T = 0), no-slip, periodic in x with length Lx,
in free-fall units,

    du/dt + u.grad u = -grad p + sqrt(Pr / Ra) lap u + T e_z,   div u = 0
    dT/dt + u.grad T = 1 / sqrt(Ra Pr) lap T

(the constant 1/2 of the example's buoyancy term is part of the pressure).
Start: conduction profile plus noise of size 1e-3 on T. Fourier in x, Chebyshev
in z, RK222, time step from the CFL condition (safety 0.5, at most 0.05).

Appends one line to rayleigh_benard_dedalus.csv: Nu at the end (volume mean,
Nu = 1 + <w T> / kappa, and at the bottom wall), its mean and its range over
the second half of the run, the largest vertical velocity and the number of
steps. Prints the seconds of the time loop (without the build of the solver).
"""
import sys
import time
from pathlib import Path

import numpy as np
import dedalus.public as d3

Ra, Pr, Lx = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
Nx, Nz, t_end = int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
nu, kappa = (Pr / Ra) ** 0.5, (Ra * Pr) ** -0.5

coords = d3.CartesianCoordinates("x", "z")
dist = d3.Distributor(coords, dtype=np.float64)
xb = d3.RealFourier(coords["x"], size=Nx, bounds=(0, Lx), dealias=3 / 2)
zb = d3.ChebyshevT(coords["z"], size=Nz, bounds=(0, 1), dealias=3 / 2)
p = dist.Field(name="p", bases=(xb, zb))
b = dist.Field(name="b", bases=(xb, zb))
u = dist.VectorField(coords, name="u", bases=(xb, zb))
tau_p = dist.Field(name="tau_p")
tau_b1, tau_b2 = dist.Field(name="tau_b1", bases=xb), dist.Field(name="tau_b2", bases=xb)
tau_u1 = dist.VectorField(coords, name="tau_u1", bases=xb)
tau_u2 = dist.VectorField(coords, name="tau_u2", bases=xb)
x, z = dist.local_grids(xb, zb)
ex, ez = coords.unit_vector_fields(dist)
lift = lambda A: d3.Lift(A, zb.derivative_basis(1), -1)
grad_u = d3.grad(u) + ez * lift(tau_u1)
grad_b = d3.grad(b) + ez * lift(tau_b1)

problem = d3.IVP([p, b, u, tau_p, tau_b1, tau_b2, tau_u1, tau_u2], namespace=locals())
problem.add_equation("trace(grad_u) + tau_p = 0")
problem.add_equation("dt(b) - kappa*div(grad_b) + lift(tau_b2) = - u@grad(b)")
problem.add_equation("dt(u) - nu*div(grad_u) + grad(p) - b*ez + lift(tau_u2) = - u@grad(u)")
problem.add_equation("b(z=0) = 1")
problem.add_equation("u(z=0) = 0")
problem.add_equation("b(z=1) = 0")
problem.add_equation("u(z=1) = 0")
problem.add_equation("integ(p) = 0")
solver = problem.build_solver(d3.RK222)
solver.stop_sim_time = t_end

b.fill_random("g", seed=42, distribution="normal", scale=1e-3)
b["g"] *= z * (1 - z)
b["g"] += 1 - z

cfl = d3.CFL(solver, initial_dt=0.01, cadence=10, safety=0.5, threshold=0.05,
             max_change=1.5, min_change=0.5, max_dt=0.05)
cfl.add_velocity(u)
nu_vol = 1 + d3.Average(u @ ez * b, ("x", "z")) / kappa
nu_wall = -d3.Average(d3.Differentiate(b, coords["z"])(z=0), "x")

t0, hist, next_sample = time.time(), [], 0.5
while solver.proceed:
    solver.step(cfl.compute_timestep())
    if solver.sim_time >= next_sample:
        hist.append((solver.sim_time, float(nu_vol.evaluate()["g"].flat[0])))
        next_sample += 0.5
        if not np.isfinite(hist[-1][1]):
            raise SystemExit("blew up")
seconds = time.time() - t0

nu_end = float(nu_vol.evaluate()["g"].flat[0])
late = np.array([v for t, v in hist if t >= t_end / 2])
out = Path(__file__).resolve().parent / "rayleigh_benard_dedalus.csv"
if not out.exists():
    out.write_text("Ra,Pr,Lx,Nx,Nz,t_end,Nu,Nu_wall,Nu_mean_late,Nu_range_late,wmax,steps\n")
with open(out, "a") as fh:
    fh.write(f"{Ra:g},{Pr:g},{Lx:g},{Nx},{Nz},{t_end:g},{nu_end:.8f},"
             f"{float(nu_wall.evaluate()['g'].flat[0]):.8f},{late.mean():.8f},{np.ptp(late):.2e},"
             f"{float(np.abs(u['g'][1]).max()):.6f},{solver.iteration}\n")
print(f"Ra {Ra:g}, {Nx} x {Nz}: Nu = {nu_end:.6f}, {solver.iteration} steps, {seconds:.1f} s in the time loop")

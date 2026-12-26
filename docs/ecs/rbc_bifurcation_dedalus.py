"""Reference for rbc_bifurcation.py: steady two-dimensional convection rolls
with the spectral code Dedalus 3 (Fourier in x, Chebyshev in z), by time
stepping until the Nusselt number stops changing.

    python docs/ecs/rbc_bifurcation_dedalus.py Ra Pr Lx Nx Nz
    python docs/ecs/rbc_bifurcation_dedalus.py 5000 1 2 64 32         # case A
    python docs/ecs/rbc_bifurcation_dedalus.py 5000 0.71 2.01578 64 32   # case B, Lx = 2 pi / 3.117

Needs Dedalus 3 (https://dedalus-project.org), which LattiFlow does not
install. Each run appends one line to rbc_bifurcation_reference.csv.

No-slip walls at z = 0 (T = 1) and z = 1 (T = 0), periodic in x with length
Lx. Units: depth H, time H^2 / kappa, temperature difference.

    du/dt + u.grad u = -grad p + Pr lap u + Ra Pr T e_z,   div u = 0
    dT/dt + u.grad T = lap T

Nu = 1 + <w T> (volume mean); Nu_wall = -<dT/dz> at z = 0 is a second measure
of the same number. Second-order Runge-Kutta (RK222), time step 2e-4; the run
stops when Nu changes by less than 1e-10 over 0.5 time units.
"""
import sys
import time
from pathlib import Path

import numpy as np
import dedalus.public as d3

Ra, Pr, Lx = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
Nx, Nz = int(sys.argv[4]), int(sys.argv[5])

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
problem.add_equation("dt(b) - div(grad_b) + lift(tau_b2) = - u@grad(b)")
problem.add_equation("dt(u) - Pr*div(grad_u) + grad(p) - Ra*Pr*b*ez + lift(tau_u2) = - u@grad(u)")
problem.add_equation("b(z=0) = 1")
problem.add_equation("u(z=0) = 0")
problem.add_equation("b(z=1) = 0")
problem.add_equation("u(z=1) = 0")
problem.add_equation("integ(p) = 0")
solver = problem.build_solver(d3.RK222)

b["g"] = 1 - z + 0.1 * np.cos(2 * np.pi * x / Lx) * np.sin(np.pi * z)
nu_vol = 1 + d3.Average(u @ ez * b, ("x", "z"))
nu_wall = -d3.Average(d3.Differentiate(b, coords["z"])(z=0), "x")

dt, t0, hist = 2e-4, time.time(), []
while True:
    for _ in range(2500):
        solver.step(dt)
    hist.append(float(nu_vol.evaluate()["g"].flat[0]))
    if not np.isfinite(hist[-1]):
        raise SystemExit("blew up")
    steady = len(hist) > 1 and abs(hist[-1] - hist[-2]) < 1e-10 and hist[-1] - 1 > 1e-6
    if steady or solver.sim_time > 150:
        break

out = Path(__file__).resolve().parent / "rbc_bifurcation_reference.csv"
if not out.exists():
    out.write_text("Ra,Pr,Lx,Nx,Nz,Nu,Nu_wall,wmax,time,last_change,seconds\n")
with open(out, "a") as fh:
    fh.write(f"{Ra:g},{Pr:g},{Lx:.6f},{Nx},{Nz},{hist[-1]:.8f},{float(nu_wall.evaluate()['g'].flat[0]):.8f},"
             f"{float(np.abs(u['g'][1]).max()):.6f},{solver.sim_time:.2f},"
             f"{abs(hist[-1] - hist[-2]) if len(hist) > 1 else 1:.1e},{time.time() - t0:.0f}\n")
print(f"Ra {Ra:g}: Nu = {hist[-1]:.8f} after {solver.sim_time:.1f} time units")

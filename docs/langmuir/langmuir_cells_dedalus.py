"""Reference for langmuir_cells.py: steady Langmuir cells with the spectral code
Dedalus 3 (Fourier in y, Chebyshev in z), by time stepping to the steady state.

    python docs/langmuir/langmuir_cells_dedalus.py R Ny Nz

Needs Dedalus 3 (https://dedalus-project.org), which Lattiflow does not install.
Each run appends one line to langmuir_cells_reference.csv.

Flow independent of x (the wind direction) under a constant stress and a constant
drift gradient, on a wall. Units: depth d, time d^2 / nu, u (the Eulerian mean
along x) in U' d, v and w in nu / d. The vortex force along x balances the
advection of the drift; its vertical part -R (u + u_s) loses its u_s part to p:

    du/dt + v u_y + w u_z = lap u
    d(v, w)/dt + (v, w).grad (v, w) = -grad p + lap (v, w) - R u e_z,   v_y + w_z = 0
    z = 0: u = v = w = 0;   z = 1: u_z = 1, v_z = 0, w = 0
"""
import sys
import time
from pathlib import Path

import numpy as np
import dedalus.public as d3

R, Ny, Nz = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
cells = 32                                        # the wavelength of langmuir_cells.py, whole cells
Ly = round(2 * np.pi / 2.0855 * cells) / cells

coords = d3.CartesianCoordinates("y", "z")
dist = d3.Distributor(coords, dtype=np.float64)
yb = d3.RealFourier(coords["y"], size=Ny, bounds=(0, Ly), dealias=3 / 2)
zb = d3.ChebyshevT(coords["z"], size=Nz, bounds=(0, 1), dealias=3 / 2)
p, b = dist.Field(name="p", bases=(yb, zb)), dist.Field(name="b", bases=(yb, zb))    # b: u along x
u = dist.VectorField(coords, name="u", bases=(yb, zb))
tau_p = dist.Field(name="tau_p")
tau_b1, tau_b2 = dist.Field(name="tau_b1", bases=yb), dist.Field(name="tau_b2", bases=yb)
tau_u1 = dist.VectorField(coords, name="tau_u1", bases=yb)
tau_u2 = dist.VectorField(coords, name="tau_u2", bases=yb)
y, z = dist.local_grids(yb, zb)
ey, ez = coords.unit_vector_fields(dist)
lift = lambda A: d3.Lift(A, zb.derivative_basis(1), -1)
dz = lambda A: d3.Differentiate(A, coords["z"])
grad_u = d3.grad(u) + ez * lift(tau_u1)
grad_b = d3.grad(b) + ez * lift(tau_b1)

problem = d3.IVP([p, b, u, tau_p, tau_b1, tau_b2, tau_u1, tau_u2], namespace=locals())
problem.add_equation("trace(grad_u) + tau_p = 0")
problem.add_equation("dt(b) - div(grad_b) + lift(tau_b2) = - u@grad(b)")
problem.add_equation("dt(u) - div(grad_u) + grad(p) + R*b*ez + lift(tau_u2) = - u@grad(u)")
problem.add_equation("b(z=0) = 0")
problem.add_equation("u(z=0) = 0")
problem.add_equation("dz(b)(z=1) = 1")
problem.add_equation("dz(ey@u)(z=1) = 0")
problem.add_equation("(ez@u)(z=1) = 0")
problem.add_equation("integ(p) = 0")
solver = problem.build_solver(d3.RK222)

b["g"] = z + 0.1 * np.cos(2 * np.pi * y / Ly) * np.sin(np.pi * z / 2)
surface = d3.Average(b(z=1), "y")
dt, t0, hist = min(5e-4, 0.5 / R), time.time(), []
while True:
    for _ in range(int(round(0.5 / dt))):
        solver.step(dt)
    hist.append(float(surface.evaluate()["g"].flat[0]))
    if not np.isfinite(hist[-1]):
        raise SystemExit("blew up")
    steady = len(hist) > 1 and abs(hist[-1] - hist[-2]) < 1e-9 and hist[-1] < 0.999
    if steady or solver.sim_time > 60:
        break
u.change_scales(4)                                # extrema on a finer grid
w = u["g"][1]
out = Path(__file__).resolve().parent / "langmuir_cells_reference.csv"
if not out.exists():
    out.write_text("R,Ly,Ny,Nz,surface,up,down,time,last_change\n")
with open(out, "a") as fh:
    fh.write(f"{R:g},{Ly:.6f},{Ny},{Nz},{hist[-1]:.8f},{w.max():.6f},{-w.min():.6f},{solver.sim_time:.1f},"
             f"{abs(hist[-1] - hist[-2]):.1e}\n")
print(f"R {R:g}: surface {hist[-1]:.8f}, up {w.max():.5f}, down {-w.min():.5f}, t {solver.sim_time:.1f}, "
      f"{time.time() - t0:.0f} s")

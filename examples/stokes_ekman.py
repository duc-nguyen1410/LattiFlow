"""Wind-driven layer on a rotating Earth, without and with the Stokes drift of the waves.

    python examples/stokes_ekman.py [--device gpu|cpu] [--cells 32] [--time 20]

A layer of water of depth H under a flat surface. The wind pushes the surface
along x with the stress tau, the frame rotates about the vertical z with the
Coriolis parameter f, the bottom is a wall. Surface waves that travel along x
add the Stokes drift u_s(z) = U_s exp(2 k (z - H)) (Craik-Leibovich
equations). The flow depends on the height alone, so the box is 4 cells wide.

Lengths are in H, velocities in U = tau / (rho sqrt(nu f)), the speed that
this wind gives the surface of a deep layer, and times in H / U. The inputs
are the Reynolds number Re = U H / nu, the Ekman number E = nu / (f H^2), the
drift at the surface U_s / U and the wavenumber k H. For the velocity u that
LattiFlow solves, the Lagrangian mean u = u_E + u_s, the equations are

    du/dt + u.grad u = -grad p - f_eff x u + nu lap u - nu d2u_s/dz2,    div u = 0
    f_eff = (0, -du_s/dz, f)
    nu = 1 / Re,  f = 1 / (E Re),  tau / rho = sqrt(nu f)
    bottom z = 0: u = u_s;   surface z = 1: nu du/dz = tau / rho + nu du_s/dz

The steady Eulerian mean W = u_E + i v_E solves i f (W + u_s) = nu W'' with
W(0) = 0 and nu W'(1) = tau / rho. Without the drift it is the Ekman layer
W = tau sinh(lam z) / (rho nu lam cosh(lam)), lam = (1 + i) sqrt(f / (2 nu));
the drift adds C exp(2 k (z - 1)) + a sinh(lam z) + b cosh(lam z) with
C = i f U_s / (4 nu k^2 - i f) (function exact() below).

The script runs both cases to the steady state and compares
sim.velocity() - sim.stokes_drift() with these profiles. Prints the largest
error of each and saves stokes_ekman.png. The default takes about 20 s on one CPU thread.
Guide: docs/source-sponge-guide.md section 8.
"""
import argparse

import numpy as np

import lattiflow as lf
from progress import run

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=32, help="cells over the depth H")
p.add_argument("--time", type=float, default=20.0,
               help="length of each run in H / U (20 = 5 viscous times H^2 / nu)")
p.add_argument("--reynolds", type=float, default=4.0, help="U H / nu")
p.add_argument("--ekman", type=float, default=1.0 / 18.0,
               help="nu / (f H^2); 1/18 makes the layer 3 Ekman depths sqrt(2 nu / f) deep")
p.add_argument("--drift", type=float, default=1.0, help="Stokes drift at the surface, U_s / U")
p.add_argument("--wavenumber", type=float, default=2.0, help="k H of the waves")
args = p.parse_args()

Re, E, Us, k = args.reynolds, args.ekman, args.drift, args.wavenumber
nu = 1.0 / Re                    # viscosity: the coefficient in front of lap u
f = 1.0 / (E * Re)               # Coriolis parameter: the coefficient of the rotation term
stress = (nu * f) ** 0.5         # wind stress tau (density 1): surface speed 1 on a deep layer


def drift(z):
    """Stokes drift (u_s, v_s) at the height z."""
    return Us * np.exp(2 * k * (z - 1.0)), 0.0


def exact(z, Us):
    """Steady Eulerian mean u_E + i v_E at the height z."""
    lam = (1 + 1j) * (f / (2 * nu)) ** 0.5
    C = 1j * f * Us / (4 * nu * k**2 - 1j * f)
    b = -C * np.exp(-2 * k)
    a = (stress / nu - 2 * k * C - b * lam * np.sinh(lam)) / (lam * np.cosh(lam))
    return C * np.exp(2 * k * (z - 1.0)) + a * np.sinh(lam * z) + b * np.cosh(lam * z)


def layer(with_drift):
    """Run one case to the steady state; returns z and the Eulerian mean u_E + i v_E."""
    d = 1.0 / args.cells
    # ref_length, ref_velocity: the depth H and the largest speed expected (it fixes the time
    # step); lattice_velocity is chosen so that the lattice viscosity is 0.2 on every grid: the
    # time step goes with the square of the cell size and the error too (guide, section 8.5).
    sim = lf.Simulation((4 * d, 4 * d, 1.0), ref_length=1.0, cells=args.cells, ref_velocity=1.0,
                        viscosity=nu, periodic=(True, True, False),
                        lattice_velocity=0.2 * Re / args.cells, device=args.device)
    sim.set_boundary("z+", "free_slip", stress=(stress, 0.0))   # the wind; the bottom is a wall
    sim.set_rotation((0.0, 0.0, f))
    if with_drift:
        sim.set_stokes_drift(drift)
        sim.set_velocity(lambda x, y, z: (drift(z)[0], 0 * z, 0 * z))   # at rest but for the drift
    print(sim)
    run(sim.solver, sim.units.steps(args.time), "with the drift: " if with_drift else "wind alone: ")
    mean = (sim.velocity() - sim.stokes_drift())[:, 0, 0]              # Eulerian mean, one column
    return sim.coordinates()[2], mean[0] + 1j * mean[1]


print(f"Re = {Re:g}, E = {E:.4g}: viscosity {nu:g}, Coriolis parameter {f:g}, wind stress "
      f"{stress:.4f}, Ekman depth {(2 * nu / f) ** 0.5:.4f} H")
results = []
for with_drift in (False, True):
    z, W = layer(with_drift)
    W_exact = exact(z, Us if with_drift else 0.0)
    results.append((W, W_exact, np.abs(W - W_exact).max() / np.abs(W_exact).max()))
    print(f"surface current {'with the drift' if with_drift else 'wind alone'}: "
          f"({W[-1].real:.4f}, {W[-1].imag:.4f}) U at z = {z[-1]:.4f} H, "
          f"exact ({W_exact[-1].real:.4f}, {W_exact[-1].imag:.4f})")
print(f"largest error of the Eulerian mean, of its largest speed: wind alone {results[0][2]:.2e}, "
      f"with the drift {results[1][2]:.2e}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fine = np.linspace(0.0, 1.0, 201)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.0), constrained_layout=True)
    for (W, _, _), U0, name, colour in zip(results, (0.0, Us), ("wind alone", "with the Stokes drift"),
                                           ("C0", "C1")):
        line = exact(fine, U0)
        for ax, part in zip(axes, (np.real, np.imag)):
            ax.plot(part(line), fine, color=colour, label=f"exact, {name}")
            ax.plot(part(W), z, "o", color=colour, mfc="none", ms=4, label=f"LattiFlow, {name}")
        axes[2].plot(line.real, line.imag, color=colour)
        axes[2].plot(W.real, W.imag, "o", color=colour, mfc="none", ms=4)
    axes[0].plot(drift(fine)[0], fine, "k:", label="Stokes drift $u_s$")
    axes[0].set_xlabel("$u_E$ / U (along the wind)"), axes[0].set_ylabel("z / H")
    axes[1].set_xlabel("$v_E$ / U (across the wind)")
    axes[2].set_xlabel("$u_E$ / U"), axes[2].set_ylabel("$v_E$ / U")
    axes[2].set_title("hodograph")
    axes[1].legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8,
                   loc="lower left")
    fig.suptitle(f"Wind-driven layer, E = {E:.3g}, {args.cells} cells over the depth: "
                 "Eulerian mean current")
    fig.savefig("stokes_ekman.png", dpi=110)
    print("saved stokes_ekman.png")

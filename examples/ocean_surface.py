"""The top of the sea with wind, waves and cooling: inputs of lattiflow.ocean in a small 3D box.

    python examples/ocean_surface.py [--device gpu|cpu] [--cells 32] [--time 1200] [--wind 10]

A box of 40 m x 40 m x 40 m under the surface. The wind pushes the water, the waves add their Stokes
drift, and the surface loses heat, so cold water sinks. The numbers come from the add-on:

    wind stress from the wind speed (Large and Pond), Stokes drift from height and length of the waves,
    flux of temperature from a heat flux in W/m^2, thermal expansion of seawater at 15 degrees

Small eddies are modelled (Smagorinsky); there is no rotation of the Earth, so two totals are exact: the
mean current grows as stress t / (rho H), and the mean temperature falls as flux t / H. Prints both next
to the simulation and saves build/ocean_surface.png. --time is in seconds.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import ocean, runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=32, help="cells along each side")
p.add_argument("--time", type=float, default=1200.0, help="length of the run (s)")
p.add_argument("--wind", type=float, default=10.0, help="wind speed 10 m above the sea (m/s)")
args = p.parse_args()

H, rho = 40.0, 1026.0
stress, flux = ocean.wind_stress(args.wind), ocean.surface_flux(-400.0)
beta, _ = ocean.seawater_expansion(15.0, 35.0)
sim = lf.Simulation((H, H, H), ref_length=H, cells=args.cells, ref_velocity=0.4, viscosity=5e-3, density=rho,
                    periodic=(True, True, False), smagorinsky=0.16, device=args.device)
sim.set_gravity((0.0, 0.0, -9.81))
sim.add_scalar(5e-3, name="T", expansion=beta)          # T: difference to 15 degrees
sim.set_boundary("z-", "free_slip")
sim.set_boundary("z+", "free_slip", stress=(stress, 0.0), scalar=flux, scalar_bc="flux")
sim.set_stokes_drift(ocean.stokes_drift(amplitude=0.8, wavelength=60.0, surface=H))
drift = sim.stokes_drift()[0]
sim.set_velocity(lambda x, y, z: (ocean.stokes_drift(0.8, 60.0, surface=H)(z)[0], 0 * z, 0 * z))  # no current yet
sim.add_noise(velocity=0.005, seed=1)
start = (sim.velocity()[0] - drift).mean()
runner.Runner(sim, stop_time=args.time).run()
u = sim.velocity()
print(f"wind stress {stress:.4f} Pa, Stokes drift at the surface {drift.max():.4f} m/s")
print(f"mean current {(u[0] - drift).mean() - start:.6f} m/s (exact {stress * sim.time / (rho * H):.6f})")
print(f"cooling {-sim.scalar('T').mean():.6f} K (exact {-flux * sim.time / H:.6f})")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    top = u[2][:, :, -max(1, args.cells // 8)]
    fig.colorbar(axes[0].imshow(100 * top.T, origin="lower", extent=(0, H, 0, H), cmap="RdBu_r"), ax=axes[0],
                 label="w (cm/s)")
    axes[0].set(title="vertical velocity near the surface", xlabel="x (m), along the wind", ylabel="y (m)")
    z = (np.arange(args.cells) + 0.5) * H / args.cells - H
    axes[1].plot(100 * (u[0] - drift).mean(axis=(0, 1)), z, label="current")
    axes[1].plot(100 * drift.mean(axis=(0, 1)) if drift.ndim == 3 else 100 * drift, z, "--", label="Stokes drift")
    axes[1].set(xlabel="mean speed (cm/s)", ylabel="z (m)")
    axes[1].legend(frameon=False)
    pathlib.Path("build").mkdir(exist_ok=True)
    fig.savefig("build/ocean_surface.png", dpi=110)
    print("saved build/ocean_surface.png")

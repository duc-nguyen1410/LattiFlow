"""Lee waves: stratified flow past a cylinder, with a scalar source term and sponge layers.

    python examples/lee_waves.py [--device gpu|cpu] [--precision single|double]

The fluid is linearly stratified, T = Gamma y + T'. Only the perturbation T' is
computed: the background gradient enters its equation as the source term
-Gamma v (set_scalar_source), and the buoyancy force is g alpha T'. The cylinder
lifts the stratified fluid, which then oscillates at the buoyancy frequency
N = sqrt(g alpha Gamma) while it is carried downstream: a train of lee waves
of wavelength 2 pi U / N behind and above the cylinder.

Sponge layers (set_sponge) at the top, the bottom and in front of the outlet
relax the flow to (U, 0) and T' to 0, so that the waves leave without
reflection; the top and bottom faces themselves are periodic.

Saves lee_waves.png (T' and the vertical velocity) and prints the wavelength
measured on the line through the cylinder centre.
"""
import argparse

import numpy as np

import lattiflow
from progress import run

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="double")
p.add_argument("--steps", type=int, default=10_000)
p.add_argument("--diameter", type=int, default=16, help="cylinder diameter in cells")
p.add_argument("--froude", type=float, default=0.4, help="U / (N D)")
p.add_argument("--re", type=float, default=100.0)
args = p.parse_args()

D, U = args.diameter, 0.05
nx, ny = 24 * D, 12 * D
nu = U * D / args.re
N = U / (args.froude * D)                       # buoyancy frequency
sim = lattiflow.Solver((nx, ny), tau=3 * nu + 0.5, device=args.device, precision=args.precision)
print(sim, f"Re={args.re:g}, Fr={args.froude:g}, N={N:.5f}, lee wavelength {2 * np.pi * U / N:.1f} cells")

# Inlet on the left, outlet on the right, periodic in y; the cylinder is a sharp wall.
inlet = sim.add_boundary("velocity", velocity=(U, 0), scalar=0.0)
outlet = sim.add_boundary("pressure", density=1.0)
ids = np.zeros(sim.shape, dtype=np.uint8)
ids[0, :], ids[-1, :] = inlet, outlet
sim.geometry = ids
cx, cy = 6 * D, ny // 2
sim.add_geometry(lattiflow.circle((cx, cy), D / 2))

# T' with buoyancy g alpha T' (upward) and the background gradient Gamma as a source:
# N^2 = g alpha Gamma. Here alpha = 1 and g = Gamma = N.
sim.add_scalar(nu, expansion=1.0)               # Prandtl number 1
sim.gravity = (0.0, -N)
sim.set_scalar_source(0, velocity=(0.0, -N))    # Q = -Gamma v

# Sponges: zero at their inner edge, quadratic rise to the peak rate at the face.
rate = lattiflow.sponge_ramp(sim.shape, {"x+": 4 * D, "y-": 2 * D, "y+": 2 * D}, rate=0.02)
sim.set_sponge(rate, velocity=(U, 0), scalars=[0.0])
sim.set_uniform(1.0, (U, 0))

seconds = run(sim, args.steps)
print(f"{args.steps} steps in {seconds:.1f} s ({sim.mlups:.0f} MLUPS)")

T, v = sim.scalar(), sim.velocity()[1]
# wavelength from the zero crossings of v on the centre line behind the cylinder
line = v[cx + 2 * D:nx - 5 * D, cy]
cross = np.nonzero(line[:-1] * line[1:] < 0)[0]
if len(cross) > 2:
    zeros = cross + line[cross] / (line[cross] - line[cross + 1])
    print(f"wavelength behind the cylinder: {2 * np.mean(np.diff(zeros)):.1f} cells "
          f"(2 pi U / N = {2 * np.pi * U / N:.1f})")
print(f"largest |v| / U in the last cells before the top and the outlet: "
      f"{np.abs(v[:, -2:]).max() / U:.1e}, {np.abs(v[-3:-1, :]).max() / U:.1e}")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, axes = plt.subplots(2, 1, figsize=(9, 8.6), sharex=True)
ext = (-cx / D, (nx - cx) / D, -cy / D, (ny - cy) / D)
for ax, field, scale, title in ((axes[0], T / (N * D), 0.5, "T' / (Gamma D)"),
                                (axes[1], v / U, 0.5, "vertical velocity v / U")):
    im = ax.imshow(field.T, origin="lower", cmap="RdBu_r", vmin=-scale, vmax=scale, extent=ext)
    ax.contour(rate.T, levels=[1e-9], colors="0.4", linewidths=0.8, linestyles="--", extent=ext)
    ax.add_patch(plt.Circle((0, 0), 0.5, color="0.3"))
    ax.set_title(title + "   (dashed: inner edge of the sponge layers)", fontsize=10)
    ax.set_ylabel("y / D")
    fig.colorbar(im, ax=ax, shrink=0.8)
axes[1].set_xlabel("x / D")
fig.tight_layout()
fig.savefig("lee_waves.png", dpi=110)
print("saved lee_waves.png")

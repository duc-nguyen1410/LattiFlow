"""Post-processing from Python (docs/post-guide.md section 9.1): a 2D
periodic double shear layer at Re = 10000 on 256^2 cells, then derived
fields, reductions, a time series, time averages, a spectrum, a PDF and a
VTK file with extra fields.

    python docs/post/example_usage.py     # about 10 s; writes into /tmp (or %TEMP%)
"""
import tempfile
from pathlib import Path

import numpy as np

import lattiflow
from lattiflow import post

lattiflow.initialize(num_threads=4)
N, U, Re = 256, 0.05, 10000
nu = U * N / Re
sim = lattiflow.Solver((N, N), tau=3 * nu + 0.5)

# double shear layer (Brown & Minion 1995): two thin layers and a small kink
x, y = np.indices((N, N)) / N
u = np.where(y <= 0.5, np.tanh(80 * (y - 0.25)), np.tanh(80 * (0.75 - y)))
v = 0.05 * np.sin(2 * np.pi * (x + 0.25))
sim.set_fields(np.ones((N, N)), U * np.stack([u, v]))

# a time series of scalar diagnostics while the layers roll up
ts = sim.monitor(energy=sim.kinetic_energy, enstrophy=sim.enstrophy,
                 wmax=lambda: sim.max("vorticity")[0])
ts.run(4000, every=200)
print(f"E: {ts['energy'][0]:.4f} -> {ts['energy'][-1]:.4f}; max |omega|: {ts['wmax'][-1]:.4f}")

# fields: vorticity, Q, strain rate from the moments, stream function
w = sim.vorticity()                          # (N, N) in 2D
Q = sim.q_criterion()
S = sim.strain_rate(method="moments")       # (2, 2, N, N)
psi = sim.stream_function()
print(f"Q > 0 on {100 * (Q > 0).mean():.1f}% of the cells; max |S_xy| = {np.abs(S[0, 1]).max():.2e}")

# reductions over the fluid cells, here a box (lo, hi) and a mask
val, cell = sim.max("vorticity")
print(f"max |omega| = {val:.4f} at {cell}; mean |omega| in the lower half: "
      f"{sim.mean(np.abs(w), region=((0, 0), (None, N // 2))):.4e}")
print(f"enstrophy where Q > 0: {sim.integrate('enstrophy_density', region=Q > 0):.4e} "
      f"of {sim.enstrophy():.4e}")

# time averages and Reynolds stresses over the next 2000 steps
sim.start_averaging(["velocity"], every=10)
sim.run(2000)
print(f"{sim.averaging_samples} samples; max <u'u'> = {sim.reynolds_stress()[0, 0].max():.3e}")

# spectrum (both axes periodic here) and PDF of the vorticity
k, E = sim.energy_spectrum()
print(f"Parseval: sum(E) dk = {E.sum() * k[1]:.6e}, (1/2) mean|u|^2 = "
      f"{0.5 * (sim.velocity() ** 2).sum(0).mean():.6e}")
c, p = sim.pdf("vorticity", bins=60)
print(f"vorticity flatness = {sim.flatness('vorticity'):.2f}; "
      f"PDF integral = {(p * (c[1] - c[0])).sum():.6f}")

# VTK with derived fields (":" becomes "_": avg_velocity)
out = Path(tempfile.gettempdir()) / "lattiflow_post_example"
path = sim.write_vtk(out, extra=("vorticity", "q_criterion", "avg:velocity", "reynolds_stress"))
print("wrote", path)
ts.save(Path(tempfile.gettempdir()) / "lattiflow_post_series.csv")

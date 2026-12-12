# TRT with Lambda = 3/16: a body-force channel whose bounce-back walls sit
# exactly half-way for any tau, so the parabola is exact (to round-off).
import numpy as np
import lattiflow

H, G, tau = 16, 1e-6, 1.5
sim = lattiflow.Solver((4, H + 2), tau=tau, collision="trt", trt_lambda=3 / 16)
wall = sim.add_boundary("wall")
ids = sim.geometry
ids[:, 0] = ids[:, -1] = wall
sim.geometry = ids
sim.body_force = (G, 0.0)
nu = sim.viscosity
sim.run(int(6 * H * H / nu))
y = np.arange(1, H + 1) - 0.5                         # cell centres; walls at 0 and H
exact = G / (2 * nu) * y * (H - y)
err = abs(sim.velocity()[0][0, 1:H + 1] - exact).max() / (G * H * H / (8 * nu))
print(f"TRT, tau = {tau}: max error / u_max = {err:.1e}")   # BGK would give 1.7e-2

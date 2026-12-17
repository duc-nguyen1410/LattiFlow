# MRT (D2Q9 and D3Q19 only): a 3D Taylor-Green vortex on D3Q19 at low viscosity.
import numpy as np
import lattiflow as lf

N, U = 32, 0.05
sim = lf.Solver((N, N, N), tau=0.51, collision="mrt")          # trt_lambda=3/16 sets the odd moments
k = 2 * np.pi / N
X, Y, Z = np.meshgrid(*(np.arange(N) * k,) * 3, indexing="ij")
u = np.zeros((3, N, N, N))
u[0] = U * np.sin(X) * np.cos(Y) * np.cos(Z)
u[1] = -U * np.cos(X) * np.sin(Y) * np.cos(Z)
sim.set_fields(np.ones((N, N, N)), u)
sim.run(1000)
v = sim.velocity()
print("MRT: kinetic energy / initial =", (v * v).sum() / (u * u).sum())

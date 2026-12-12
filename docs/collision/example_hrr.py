# HRR (hybrid recursive regularized BGK): the 3D Taylor-Green vortex at
# Re = 19 200 on a 32^3 grid without any LES model (plain BGK blows up).
import numpy as np
import lattiflow

N, U, Re = 32, 0.1, 19200
tau = 0.5 + 3 * U * N / Re                                     # 0.5005
sim = lattiflow.Solver((N, N, N), tau=tau, collision="hrr", hrr_sigma=0.995)
k = 2 * np.pi / N
X, Y, Z = np.meshgrid(*(np.arange(N) * k,) * 3, indexing="ij")
u = np.zeros((3, N, N, N))
u[0] = U * np.sin(X) * np.cos(Y) * np.cos(Z)
u[1] = -U * np.cos(X) * np.sin(Y) * np.cos(Z)
sim.set_fields(np.ones((N, N, N)), u)
for _ in range(5):
    sim.run(500)
    v = sim.velocity()
    print("HRR: E / E0 =", round(float((v * v).sum() / (u * u).sum()), 4))

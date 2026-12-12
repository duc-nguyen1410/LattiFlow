"""Layered two-phase Poiseuille flow between walls at y = -h, h, driven by a
uniform force G: heavy fluid A (phi = 1) below y = 0, light fluid B above.
Exact: u = G h^2/(2 mu) [-(y/h)^2 + (y/h)(muA - muB)/(muA + muB) + 2 mu/(muA + muB)]
Diffuse-interface reference (as in Li et al. 2025, after Lai et al.): with the
model's mu(y) = mu_B + phi (mu_A - mu_B) of the tanh profile, mu u' = C - G y, u(-h) = u(h) = 0.
Usage: python poiseuille.py rhoA rhoB nuA nuB [h] [steps] [device] [collision] [W]"""
import sys
import numpy as np
import lattiflow as lf

rhoA, rhoB, nuA, nuB = (float(v) for v in sys.argv[1:5])
h = int(sys.argv[5]) if len(sys.argv) > 5 else 32
steps = int(sys.argv[6]) if len(sys.argv) > 6 else 100000
dev = sys.argv[7] if len(sys.argv) > 7 else "auto"
coll = sys.argv[8] if len(sys.argv) > 8 else "bgk"
W = float(sys.argv[9]) if len(sys.argv) > 9 else 4.0
M, sigma = 0.02, 1e-3
muA, muB = rhoA * nuA, rhoB * nuB
umax_target = 1e-2
nx, ny = 4, 2 * h + 2
y = np.arange(ny) + 0.5 - ny / 2  # cell centres, walls at +-h


def exact(G, yy):
    mu = np.where(yy < 0, muA, muB)
    return G * h**2 / (2 * mu) * (-(yy / h) ** 2 + (yy / h) * (muA - muB) / (muA + muB)
                                  + 2 * mu / (muA + muB))


G = umax_target / exact(1.0, y[1:-1]).max()  # peak velocity umax_target
sim = lf.Solver((nx, ny), device=dev, collision=coll, precision="double")
w = sim.add_boundary("wall")
ids = np.zeros((nx, ny), np.uint8)
ids[:, 0] = ids[:, -1] = w
sim.geometry = ids
sim.add_phase_field(rhoB, rhoA, nuB, nuA, sigma, W, M)  # light = B, heavy = A
sim.set_phase(np.tile(0.5 - 0.5 * np.tanh(2 * y / W), (nx, 1)))
sim.body_force = (G, 0)
sim.run(steps)
u = sim.velocity()[0, 0, 1:-1]
yy = y[1:-1]
ue = exact(G, yy)
# diffuse-interface solution on a fine grid
s = np.linspace(-h, h, 200001)
ph = np.clip(0.5 - 0.5 * np.tanh(2 * s / W), 0, 1)
mus = muB + ph * (muA - muB)  # the model: mu linear in phi
cum = lambda f: np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(s))])
I1, Is = cum(1 / mus), cum(s / mus)
C = G * Is[-1] / I1[-1]
ud = np.interp(yy, s, C * I1 - G * Is)
L2 = lambda a, b: np.sqrt(np.sum((a - b) ** 2) / np.sum(b**2))
print(f"rhoA/rhoB={rhoA/rhoB:g} muA/muB={muA/muB:g} h={h} {coll}: L2 error vs sharp "
      f"{100*L2(u, ue):.2f}%, vs diffuse {100*L2(u, ud):.3f}%  umax {u.max():.4e}")
np.savetxt(f"poiseuille_rho{rhoA/rhoB:g}_mu{muA/muB:g}_h{h}_W{W:g}_{coll}.csv", np.c_[yy, u, ue, ud],
           delimiter=",", header="y,u,u_sharp,u_diffuse", comments="")
heavy = yy < -2 * W
print(f"  heavy layer (y < -2W): u / u_diffuse = {np.mean(u[heavy] / ud[heavy]):.3f}")

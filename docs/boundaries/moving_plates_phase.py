"""Drift of travelling convection rolls between moving plates, from the phase
speed of the x-Fourier mode of the scalar (no Newton; outflow guide §6.4).

    COL=bgk|trt python docs/boundaries/moving_plates_phase.py rolls|passive TAU [H] [U] [KFAC] [SPINUP]

rolls: the set-up of moving_plates_drift.py (Ra 3000, Pr 1, U = 0.01).
passive: no gravity; a scalar pattern carried by the uniform flow U between
plates moving at U (the flow is exactly uniform), isolating the scalar."""
import sys
import numpy as np
import lattiflow

case, tau = sys.argv[1], float(sys.argv[2])
H = int(sys.argv[3]) if len(sys.argv) > 3 else 16
U = float(sys.argv[4]) if len(sys.argv) > 4 else 0.01
kfac = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
import os
col = os.environ.get("COL", "bgk")
s = lattiflow.Solver((2 * H, H + 2), tau=tau, device="cpu", precision="double", collision=col)
hot = s.add_boundary("wall", velocity=(U, 0.0), scalar=1.0)
cold = s.add_boundary("wall", velocity=(U, 0.0), scalar=0.0)
ids = np.zeros((2 * H, H + 2), np.uint8)
ids[:, 0], ids[:, -1] = hot, cold
s.geometry = ids
s.set_uniform(1.0, (U, 0.0))
s.add_scalar(kfac * s.viscosity, expansion=1.0 if case == "rolls" else 0.0, reference=0.5)
if case == "rolls":
    s.gravity = (0.0, -3000 * s.viscosity ** 2 / H ** 3)
x, y = np.meshgrid(np.arange(2 * H), np.arange(H + 2), indexing="ij")
s.set_scalar(1 - y / (H + 1) + 0.1 * np.cos(2 * np.pi * x / (2 * H)) * np.sin(np.pi * y / (H + 1)))
k = 2 * np.pi / (2 * H)
spin = int(sys.argv[6]) if len(sys.argv) > 6 else (20000 if case == "rolls" else 0)
s.run(spin)
def phase():
    c = s.scalar()[:, 1:-1]
    return np.angle((c * np.exp(-1j * k * np.arange(2 * H))[:, None]).sum())
n, every = (40, 100) if case == "rolls" else (40, 10)
ph = []
for _ in range(n):
    ph.append(phase())
    s.run(every)
ph = np.unwrap(ph)
speed = -np.polyfit(np.arange(n) * every, ph, 1)[0] / k
amp = abs((s.scalar()[:, 1:-1] * np.exp(-1j * k * np.arange(2 * H))[:, None]).sum())
print(f"{col} {case} tau={tau} H={H} U={U} kfac={kfac}: drift/U - 1 = {100 * (speed / U - 1):+.4f} %  "
      f"(mode amplitude {amp:.2e}, rho wall {s.density()[:, 1].mean():.4f})")

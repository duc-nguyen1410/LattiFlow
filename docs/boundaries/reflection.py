"""How much an outlet reflects: an acoustic pulse and a vortex leaving the domain.

    python docs/boundaries/reflection.py [--device gpu|cpu]

1. Acoustic pulse (D2Q9, D3Q19, D3Q27; the same set-up as test_boundaries.cpp):
   quasi-1D channel, periodic across, mean flow U = 0.05 from a velocity
   inlet at x = 0 to the outlet at x = 599. A density bump eps exp(-(x-400)^2/64)
   splits in two; the right-going half (amplitude eps/2) leaves through the
   outlet. At step 650 the reflected wave is near x = 420 and the left-going
   half near x = 60: R = max |rho - 1| over 300 <= x <= 560 divided by eps/2.
2. Vortex (D2Q9): a Gaussian vortex (radius 10, peak speed 0.01) in pressure
   balance, carried by U = 0.05 out of a 400 x 200 channel (periodic in y).
   While it crosses the outlet (steps 1800, 2100, 2400, 2700) the fields in
   x < 380 are compared with a 1600-cell long domain, whose outlet is too far
   away to matter by then: the largest difference in u and in p - p_mean,
   relative to the vortex's peak speed and to its pressure dip, is what the
   outlet sends back.
Writes docs/boundaries/reflection.csv.
"""
import argparse
import csv
import pathlib

import numpy as np

import lattiflow

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
args = p.parse_args()
rows = []


def pulse(lattice, kind):
    nx, x0, U, eps, sigma = 600, 400, 0.05, 1e-3, 8.0
    shape = (nx, 2) if lattice == "D2Q9" else (nx, 2, 2)
    s = lattiflow.Solver(shape, lattice=lattice, tau=0.6, device=args.device, precision="double")
    inlet = s.add_boundary("velocity", velocity=(U, 0, 0)[: len(shape)])
    outlet = s.add_boundary(kind)
    ids = np.zeros(shape, np.uint8)
    ids[0], ids[-1] = inlet, outlet
    s.geometry = ids
    x = np.indices(shape)[0]
    u = np.zeros((len(shape),) + shape)
    u[0] = U
    s.set_fields(1.0 + eps * np.exp(-((x - x0) / sigma) ** 2), u)
    s.run(650)
    rho = s.density()[(slice(300, 561),) + (0,) * (len(shape) - 1)]
    return np.abs(rho - 1).max() / (0.5 * eps)


def vortex(kind, nx=400, times=(1800, 2100, 2400, 2700)):
    """Fields in x < 380 at the given times while a vortex crosses the outlet at x = nx - 1."""
    ny, U, R, umax, x0 = 200, 0.05, 10.0, 0.01, 300
    s = lattiflow.Solver((nx, ny), tau=0.56, device=args.device, precision="double")
    inlet = s.add_boundary("velocity", velocity=(U, 0))
    outlet = s.add_boundary(kind)
    ids = np.zeros(s.shape, np.uint8)
    ids[0], ids[-1] = inlet, outlet
    s.geometry = ids
    x, y = np.indices(s.shape).astype(float)
    dx, dy = x - x0, y - ny / 2
    G = umax * R * np.exp(0.5)                     # u_theta = G r / R^2 exp(-r^2 / 2R^2)
    e = np.exp(-(dx * dx + dy * dy) / (2 * R * R))
    u = np.stack([U - G / R**2 * dy * e, G / R**2 * dx * e])
    dp = G**2 / (2 * R**2)                          # pressure dip at the centre (rho = 1)
    s.set_fields(1.0 - 3 * dp * e * e, u)
    out, done = [], 0
    for t in times:
        s.run(t - done)
        done = t
        out.append((s.velocity()[:, :380].copy(), s.density()[:380] / 3))
    return out, umax, dp


def vortex_error(kind, ref):
    """Largest difference from the long-domain reference over the sample times."""
    run, umax, dp = vortex(kind)
    eu = max(np.abs(a[0] - b[0]).max() for a, b in zip(run, ref)) / umax
    ep = max(np.abs((a[1] - a[1].mean()) - (b[1] - b[1].mean())).max()
             for a, b in zip(run, ref)) / dp
    return eu, ep


print("1. acoustic pulse: reflected / incident amplitude")
for lattice in ("D2Q9", "D3Q19", "D3Q27"):
    r = {k: pulse(lattice, k) for k in ("pressure", "outflow")}
    print(f"  {lattice}: pressure {r['pressure']:.4f}, outflow {r['outflow']:.4f}")
    for k, v in r.items():
        rows.append(dict(case="pulse", lattice=lattice, outlet=k, measure="R", value=v))

print("2. vortex leaving: largest difference from a 1600-cell long domain while it crosses the outlet")
ref, _, _ = vortex("pressure", nx=1600)             # its outlet is too far away to matter by t = 2700
for k in ("pressure", "outflow"):
    eu, ep = vortex_error(k, ref)
    print(f"  {k:9s}: max|u - u_ref| / u_vortex {eu:.4f}, max|p - p_ref| / dp_vortex {ep:.4f}")
    rows.append(dict(case="vortex", lattice="D2Q9", outlet=k, measure="error_u", value=eu))
    rows.append(dict(case="vortex", lattice="D2Q9", outlet=k, measure="error_p", value=ep))

path = pathlib.Path(__file__).with_suffix(".csv")
with open(path, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["case", "lattice", "outlet", "measure", "value"])
    w.writeheader()
    for r in rows:
        w.writerow({**r, "value": f"{r['value']:.6g}"})
print("wrote", path)

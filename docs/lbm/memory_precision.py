"""Memory and precision (docs/lbm-guide.md §8).

    python docs/lbm/memory_precision.py            # GPU if available; about 20 s
    python docs/lbm/memory_precision.py --device cpu

1. Memory: Solver.memory_bytes against 2 * cells * Q * bytes + cells for
   every lattice and precision, and what a 4096^2 (2D) or 256^3 (3D) grid needs.
2. Precision: the Taylor-Green vortex of taylor_green.py (N = 64, tau = 0.8,
   one e-folding time) at U = 1e-2 ... 1e-5, in double and single
   precision. The discretisation error is relative, so it does not depend on
   U; the single-precision round-off error grows like 1/U, because f_i ~ w_i
   is stored with 7 digits while the flow lives in f_i - w_i ~ w_i U.
"""
import argparse

import lattiflow
from taylor_green import run

p = argparse.ArgumentParser()
p.add_argument("--device", default="auto")
args = p.parse_args()

print("1. Memory (bytes): Solver.memory_bytes vs 2 * cells * Q * bytes + cells")
for lattice, shape, Q in (("D2Q9", (64, 32), 9), ("D3Q19", (16, 8, 4), 19), ("D3Q27", (16, 8, 4), 27)):
    for prec, b in (("double", 8), ("single", 4)):
        sim = lattiflow.Solver(shape, lattice=lattice, precision=prec, device=args.device)
        cells = sim.num_cells
        formula = 2 * cells * Q * b + cells
        big_cells, big_name = (4096 ** 2, "4096^2") if lattice == "D2Q9" else (256 ** 3, "256^3")
        big = 2 * big_cells * Q * b + big_cells
        print(f"   {lattice:6s} {prec:6s} memory_bytes = {sim.memory_bytes:8d}  formula = {formula:8d}  "
              f"{'ok' if formula == sim.memory_bytes else 'DIFFERENT'}   {big_name} needs {big / 2 ** 30:5.2f} GiB")

print("\n2. Taylor-Green, N = 64, tau = 0.8: relative L2 error of u after one e-folding time")
print(f"   {'U':>8s} {'double':>10s} {'single':>10s}")
for U in (1e-2, 1e-3, 1e-4, 1e-5):
    e = {prec: run(64, 0.8, U, "D2Q9", args.device, prec, samples=2)[2] for prec in ("double", "single")}
    print(f"   {U:8.0e} {e['double']:10.2e} {e['single']:10.2e}")

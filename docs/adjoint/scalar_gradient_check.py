"""Worst relative error, adjoint vs fourth-order central differences, of the
steady gradients with scalars and buoyancy tested in
python/tests/test_scalar_adjoint.py: dJ/dalpha and dJ/dD at two cells, dJ/dT
of the heated wall and (forced convection) dJ/du_inlet, for the objectives
Nusselt number, mean temperature, heat flux through a plane, temperature at
points and a mixed flow + scalar objective.

    PYTHONPATH=build/release/python python docs/adjoint/scalar_gradient_check.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python", "tests"))
import test_scalar_adjoint as t  # noqa: E402

cases = [("forced 2D D2Q9+D2Q5 BGK", lambda: t.run_case("forced", (24, 12), "bgk", None)),
         ("forced 2D D2Q9+D2Q5 TRT", lambda: t.run_case("forced", (24, 12), "trt", None)),
         ("forced 3D D3Q19+D3Q7 TRT", lambda: t.run_case("forced", (12, 8, 6), "trt", None)),
         ("natural 2D buoyant BGK", lambda: t.run_case("natural", (14, 14), "bgk", None)),
         ("natural 2D buoyant TRT", lambda: t.run_case("natural", (14, 14), "trt", None))]
for name, fn in cases:
    errs = fn()
    e, what = max(errs)
    by = {}
    for err, w in errs:
        key = w.split(" ", 1)[0]
        by[key] = max(by.get(key, 0.0), err)
    print(f"{name:26s} {len(errs):3d} derivatives, worst rel. error {e:.1e} ({what})")
    print("    per objective: " + ", ".join(f"{k} {v:.1e}" for k, v in by.items()))

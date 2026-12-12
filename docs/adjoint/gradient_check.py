"""Worst relative error, adjoint vs fourth-order central differences, of the
steady gradients tested in python/tests/test_adjoint.py (dJ/dalpha at two
cells, dJ/du_inlet, dJ/drho_outlet), per case.

    PYTHONPATH=build/release/python python docs/adjoint/gradient_check.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python", "tests"))
import test_adjoint as t  # noqa: E402

errs = []
orig = t.check
t.check = lambda fd, ad, what: errs.append((orig(fd, ad, what), what))
cases = [("2D D2Q9 BGK", lambda: t.run_case((24, 12), "bgk", t.ALL)),
         ("2D D2Q9 TRT", lambda: t.run_case((24, 12), "trt", t.ALL)),
         ("3D D3Q19 TRT", lambda: t.run_case((14, 8, 8), "trt", ["dissipation", "pressure_drop", "drag", "profile"])),
         ("2D periodic (mass mode)", lambda: t.run_case((24, 12), "bgk", ["dissipation", "flow_rate", "drag"], periodic=True))]
for name, fn in cases:
    errs.clear()
    fn()
    e, what = max(errs)
    print(f"{name:24s} {len(errs):3d} derivatives, worst rel. error {e:.1e} ({what})")

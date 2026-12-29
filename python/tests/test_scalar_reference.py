"""The reference value of a scalar: a large constant part (300 K) does not change a run."""
import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])


def convection(device, shift, refine=None, dim=2, rebuild=False, source=False, reference=True,
               first=0):
    """A layer heated from below, all temperatures shifted by ``shift``. Returns T - shift and u."""
    shape = (32, 16) if dim == 2 else (16, 16, 16)
    s = (lf.Solver if refine is None else lf.RefinedSolver)(shape, tau=0.6, device=device)
    s.add_scalar(0.04, expansion=1.0, reference=shift + 0.5 if reference else 0.0)
    s.add_scalar(0.02, reference=shift if reference else 0.0)      # passive
    s.gravity = (0.0, -2e-4, 0.0)[:dim]
    hot = s.add_boundary("wall", scalar=(shift + 1.0, shift + 1.0))
    cold = s.add_boundary("wall", scalar=(shift, shift))
    ny = shape[1]
    ids = lambda x, y, *_: np.where(y < 1, hot, np.where(y > ny - 1, cold, 0))
    T = lambda x, y, *_: shift + 1 - y / ny + 0.1 * np.sin(2 * np.pi * x / shape[0]) * np.sin(np.pi * y / ny)
    if refine is None:
        X = np.meshgrid(*[np.arange(n) + 0.5 for n in shape], indexing="ij")
        s.geometry = ids(*X).astype(np.uint8)
        start = T(*X)
    else:
        s.build(refine=refine, geometry=ids)
        start = T
    for i in (first, 1 - first):  # the values of one scalar are set while the other is still 0
        s.set_scalar(start, i)
    if source:
        s.set_scalar_source(0, rate=1e-4)
    s.run(150)
    if rebuild:
        s._c.rebuild([((8, 4, 0), (24, 12, 1), 1)])
    s.run(150)
    return s.scalar(0) - shift, s.scalar(1) - shift, s.velocity()


def same(a, b, tol=2e-10):  # the round-off of 300 in 300 steps
    wall = a[0].shape[1] // 16  # rows of cells of the finest level in each of the two walls
    fluid = np.s_[:, wall:-wall]
    assert np.abs(a[0] - b[0])[fluid].max() < tol
    assert np.abs(a[1] - b[1])[fluid].max() < tol
    assert np.abs(a[2] - b[2]).max() < tol
    assert np.abs(a[2]).max() > 1e-4


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", [{}, {"dim": 3}, {"source": True}, {"refine": []},
                                  {"refine": [((0, 0), (16, 8), 1)]},
                                  {"refine": [((0, 0), (16, 8), 1)], "source": True},
                                  {"refine": [], "rebuild": True}, {"first": 1},
                                  {"refine": [((0, 0), (16, 8), 1)], "first": 1}])
def test_a_constant_part_changes_nothing(device, case):
    same(convection(device, 0.0, **case), convection(device, 300.0, **case))


def test_without_the_reference_it_does():
    a, b = convection("cpu", 0.0), convection("cpu", 300.0, reference=False)
    assert not np.abs(a[1] - b[1])[:, 1:-1].max() < 1e-3  # the run without it fails (NaN)


def test_check_asks_for_the_reference():
    for reference, found in ((0.0, True), (300.0, False)):
        s = lf.Solver((16, 16), tau=0.8, device="cpu")
        s.add_scalar(0.1, reference=reference)
        s.set_scalar(300 + 0.1 * np.random.default_rng(1).random((16, 16)))
        report = lf.check(s, show=False)
        assert any("reference value" in str(i) for i in report) == found

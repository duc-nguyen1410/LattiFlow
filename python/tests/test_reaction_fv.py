"""Reactions of finite-volume scalars (set_reaction), and the warning for a reaction that is too fast."""
import math
import warnings

import numpy as np
import pytest

import lattiflow as lf
from test_follow import solver as vortex_solver

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
GRIDS = ["regular", "two levels"]


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


def solver(device, grid="regular", shape=(32, 32), schemes=("weno5",), velocity=(0.02, -0.01), D=0.01):
    """A uniform flow with scalars; "two levels": the middle of the box is refined once."""
    refine = None if grid == "regular" else [(tuple(n // 4 for n in shape), tuple(3 * n // 4 for n in shape), 1)]
    s = lf.Solver(shape, tau=0.8, device=device, refine=refine)
    s.set_uniform(1.0, velocity + (0.0,) * (len(shape) - 2))
    for scheme in schemes:
        s.add_scalar(D, scheme=scheme)
    return s


def values(s, i=0):
    return s.scalar(i, level=0) if hasattr(s, "level_map") else s.scalar(i)


def logistic(c0, rt):
    return c0 * np.exp(rt) / (1 - c0 + c0 * np.exp(rt))


@pytest.mark.parametrize("scheme", ["weno5", "fv"])
@pytest.mark.parametrize("grid", GRIDS)
def test_logistic_growth(device, grid, scheme):
    """The exact solution, with windows of more than one step where the reaction allows them."""
    errors = []
    for steps in (100, 200, 400):
        r = 4.0 / steps
        s = solver(device, grid, schemes=(scheme,))
        s.set_scalar(0.1)
        s.set_reaction(0, lambda c0: r * c0 * (1 - c0))
        s.run(steps)
        c = values(s)
        assert np.ptp(c) < 1e-12
        errors.append(abs(c.flat[0] - logistic(0.1, 4.0)))
    assert errors[2] < 1e-4
    assert grid != "regular" or s.fv_adaptive_window() > 1


@pytest.mark.parametrize("shape", [(32, 8), (32, 8, 8)])
def test_decay_of_a_wave(device, shape):
    """A wave that moves, spreads and decays: exp(-(k + D q^2) t). Second order in the window; that of 1 step has the
    error of the grid alone."""
    k, D, u, q, steps = 0.004, 0.01, 0.05, 2 * np.pi / 32, 192
    x = (np.arange(32) + 0.5).reshape((32,) + (1,) * (len(shape) - 1))
    exact = math.exp(-k * steps) * (1.0 + 0.5 * math.exp(-D * q**2 * steps) * np.sin(q * (x - u * steps)))
    out = {}
    for window in (1, 4, 8):
        s = solver(device, shape=shape, velocity=(u, 0.0), D=D)
        s.set_scalar(1.0 + 0.5 * np.sin(q * x) * np.ones(shape))
        s.set_reaction(0, lambda c0: -k * c0)
        s.fv_window = window
        s.run(steps)
        out[window] = s.scalar()
    np.testing.assert_allclose(out[1], exact * np.ones(shape), rtol=0, atol=1e-4)       # measured 4.4e-5
    far, near = (abs(out[window] - out[1]).max() for window in (8, 4))
    assert far < 5e-4
    assert far / near == pytest.approx(63 / 15, rel=0.1)


@pytest.mark.parametrize("grid", GRIDS)
def test_the_total_of_a_reaction_is_kept(device, grid):
    """a + b -> p in a flow: a + p and b + p stay, to round-off."""
    s = solver(device, grid, schemes=("weno5",) * 3)
    x, y = np.meshgrid(np.arange(32) + 0.5, np.arange(32) + 0.5, indexing="ij")
    start = [1.0 + 0.5 * np.sin(2 * np.pi * x / 32), 1.0 + 0.4 * np.cos(2 * np.pi * y / 32), np.zeros((32, 32))]
    for i, c in enumerate(start):
        s.set_scalar(c, i)
    k = 0.01
    s.set_reaction(0, lambda c0, c1: -k * c0 * c1)
    s.set_reaction(1, lambda c0, c1: -k * c0 * c1)
    s.set_reaction(2, lambda c0, c1: k * c0 * c1)
    before = [s.total_scalar(i) for i in range(3)]
    s.run(150)
    after = [s.total_scalar(i) for i in range(3)]
    assert after[2] > 0.3 * before[0]  # it has reacted
    for i in (0, 1):
        assert after[i] + after[2] == pytest.approx(before[i] + before[2], rel=1e-12)


@pytest.mark.parametrize("grid", GRIDS)
def test_as_the_lattice_scheme(device, grid):
    """A front that grows and spreads: the same field as with lattice scalars, within their errors."""
    x, y = np.meshgrid(np.arange(32) + 0.5, np.arange(32) + 0.5, indexing="ij")
    start = np.exp(-((x - 16)**2 + (y - 16)**2) / 30)
    out = []
    for scheme in ("lattice", "weno5"):
        s = solver(device, grid, schemes=(scheme,), D=0.05)
        s.set_scalar(start)
        s.set_reaction(0, lambda c0: 0.01 * c0 * (1 - c0))
        s.run(200)
        out.append(values(s))
    assert out[1].max() > 0.5
    np.testing.assert_allclose(out[1], out[0], rtol=0, atol=4e-3)


def test_position_source_and_change(device):
    """A reaction of the position beside a source, second order in the window; without the reaction only the source is
    left."""
    exact, errors = math.exp(-0.96) + 0.1 * (1 - math.exp(-0.96)), []
    for window in (8, 4, 2):
        s = solver(device, velocity=(0.0, 0.0), D=1e-6)
        s.set_scalar(1.0)
        s.set_scalar_source(0, 1e-3)
        s.set_reaction(0, lambda c0, x: np.where(x < 16, -0.01 * c0, 0.0))
        s.fv_window = window
        s.run(96)
        c = s.scalar()
        errors.append(abs(c[4:12] - exact).max())
        np.testing.assert_allclose(c[20:28], 1.096, rtol=0, atol=1e-10)
    assert errors[2] < 1e-5                                                             # measured 7.6e-6
    assert errors[0] / errors[1] == pytest.approx(4, rel=0.1) and errors[1] / errors[2] == pytest.approx(4, rel=0.1)
    s.set_reaction(0, None)
    s.run(100)
    np.testing.assert_allclose(s.scalar()[4:12], c[4:12] + 0.1, rtol=0, atol=1e-6)


def test_adaptive_blocks():
    """The blocks that a grid makes during the run react too."""
    s = vortex_solver()  # a vortex that the flow carries along x
    s.add_scalar(0.01, scheme="weno5")
    x, y = np.meshgrid(np.arange(96) + 0.5, np.arange(64) + 0.5, indexing="ij")
    s.set_scalar(1.0 + 0.1 * np.exp(-((x - 24)**2 + (y - 32)**2) / 20))
    before = s.total_scalar(0)
    s.set_reaction(0, lambda c0: -0.005 * c0)
    s.run(200)
    assert s._c.adaptive_report()["changes"] > 0
    assert s.total_scalar(0) == pytest.approx(before * math.exp(-1.0), rel=1e-4)


def test_one_kind_of_scheme():
    """A reaction and what it reads: all lattice or all finite-volume scalars."""
    for grid in GRIDS:
        s = solver("cpu", grid, schemes=("weno5", "lattice", "fv"))
        lf.check(s)  # a refined grid makes its blocks now; before, a call waits for them
        with pytest.raises(RuntimeError, match="scalar 1 has ScalarScheme::Lattice"):
            s.set_reaction(1, lambda c1: -0.1 * c1)
        with pytest.raises(RuntimeError, match="reads scalar 1"):
            s.set_reaction(0, lambda c0, c1: -0.1 * c0 * c1)
        s.set_reaction(0, lambda c0, c2: -0.1 * c0 * c2)
        s.set_scalar(1.0, 1)
        s.run(4)
        np.testing.assert_allclose(values(s, 1), 1.0, rtol=0, atol=1e-13)  # the lattice scalar goes on


@pytest.mark.parametrize("scheme", ["lattice", "weno5"])
@pytest.mark.parametrize("grid", GRIDS)
def test_warning_for_a_fast_reaction(grid, scheme):
    """Above 1 per time step of the coarse grid a warning, once, and none below."""
    for k, warned in ((0.9, False), (1.2, True)):
        s = solver("cpu", grid, schemes=(scheme,))
        s.set_scalar(1.0)
        s.set_reaction(0, lambda c0: -k * c0)
        assert ("reaction" in [m.check for m in lf.check(s)]) == warned
        assert s._c.reaction_speed() == pytest.approx(k, rel=1e-6)
        for again in (False, True):
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                s.run(2)
            assert any("too fast for the time step" in str(w.message) for w in seen) == (warned and not again)


def test_speed_of_two_reactants():
    """The largest sum of |dR_s / dC_j|: for -k a b with a = 2 and b = 1 it is k (a + b)."""
    s = solver("cpu", schemes=("lattice", "lattice"))
    s.set_scalar(2.0, 0)
    s.set_scalar(1.0, 1)
    for i in (0, 1):
        s.set_reaction(i, lambda c0, c1: -0.1 * c0 * c1)
    assert s._c.reaction_speed() == pytest.approx(0.3, rel=1e-6)
    s.set_reaction(0, None)
    s.set_reaction(1, None)
    assert s._c.reaction_speed() == 0.0

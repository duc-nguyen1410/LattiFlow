"""Formulas (lattiflow.formula) on refined grids: the same as on a uniform grid."""
import math
import os
import subprocess
import sys

import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
BOX = [((16, 16), (48, 48), 1)]


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


def pair(device, refine=(), **kw):
    """A uniform solver and a refined one on 64 x 64 cells; without boxes they have the same cells."""
    r = lf.RefinedSolver((64, 64), device=device, **kw)
    r.build(refine=list(refine))
    return lf.Solver((64, 64), device=device, **kw), r


def rebuild(s, boxes, **kw):
    return s._c.rebuild([((*lo, 0), (*hi, 0), level) for lo, hi, level in boxes], **kw)


def corner(n, device, tau=0.8):
    """n x n cells, a quarter of the domain on level 1."""
    r = lf.RefinedSolver((n, n), tau=tau, device=device)
    r.build(refine=[((0, 0), (n // 2, n // 2), 1)])
    return r


def second_order(runs):
    """runs: per number of cells and steps (doubled together) the relative error of a uniform field, on the
    finest grid. In single cells at a level interface the order is 1.5: the halo is interpolated linearly in
    time, an error of dt^2 in each of the steps that diffusion lets add up there, about sqrt(steps)."""
    parts = [[abs(e.mean()), abs(e[:len(e) // 2, :len(e) // 2].mean()), np.abs(e).max()] for e in runs]
    assert max(parts[2]) < 1e-3
    for e, order in zip(zip(*parts), (1.8, 1.8, 1.45)):  # the domain, the finer blocks, the largest of a cell
        assert math.log2(e[0] / e[1]) > order and math.log2(e[1] / e[2]) > order


def coarse(f):
    """Means over the cells of level 0: a coarse cell repeats its value on the finest grid."""
    return 0.25 * (f[..., ::2, ::2] + f[..., 1::2, ::2] + f[..., ::2, 1::2] + f[..., 1::2, 1::2])


K = 2 * np.pi / 64


def start(s):
    X, Y = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    u = np.stack([0.02 * np.sin(K * Y), 0.01 * np.cos(K * X)])
    if isinstance(s, lf.Solver):
        s.set_fields(np.ones((64, 64)), u)
    else:
        s.set_fields(1.0, lambda x, y: (0.02 * np.sin(K * (y - 0.5)), 0.01 * np.cos(K * (x - 0.5))))


def test_without_finer_blocks_it_is_the_uniform_solver(device):
    """Force of position, time, velocity and a scalar, a source and a buoyancy field: to round-off."""
    out = []
    s, r = pair(device, tau=0.7)
    for solver in (s, r):
        fine = solver is r
        half = 0.5 if fine else 0.0
        solver.add_scalar(0.05)
        start(solver)
        c = lambda x, y: 0.3 + 0.1 * np.sin(K * (x - half))
        X, Y = np.meshgrid(np.arange(64.0), np.arange(64.0), indexing="ij")
        solver.set_scalar(c if fine else c(X, Y))
        solver.set_body_force_field(lf.formula(lambda x, y, t, u, v, c0: (
            1e-5 * np.sin(K * (y - half) - 0.1 * t) - 0.01 * u * c0, 1e-7 * (x - half) - 0.01 * v)))
        solver._set_source_formula(0, *lf.reactions.record(
            lambda x, t: 1e-4 * np.cos(K * (x - half) - 0.05 * t), None, None, [],
            {a: (0.0, 1.0) for a in "xy"}, 1.0, "source", {"t": ("Time", 1.0)}))
        b = lambda x, y: (1e-5 * np.cos(K * (y - half)), 2e-5 * np.sin(K * (x - half)))
        solver._set_buoyancy_field(0, b if fine else np.stack(b(X, Y)), 0.25)
        solver.run(50)
        out.append((solver.velocity(), solver.scalar()))
    assert np.abs(out[0][0]).max() > 1e-3 and np.ptp(out[0][1]) > 1e-3
    np.testing.assert_allclose(out[1][0], out[0][0], rtol=0, atol=1e-14)
    np.testing.assert_allclose(out[1][1], out[0][1], rtol=0, atol=1e-13)


def test_drag_on_two_levels_is_second_order_in_time(device):
    """du/dt = -a u on every level: uniform fields, so an ODE."""
    runs = []
    for n, steps in ((32, 20), (64, 40), (128, 80)):
        a = 1.0 / steps
        r = corner(n, device)
        r.set_uniform(1.0, (0.02, -0.01))
        r.set_body_force_field(lf.formula(lambda u, v: (-a * u, -a * v)))
        np.testing.assert_allclose(r.velocity()[0], 0.02, rtol=1e-12)  # the start stays
        r.run(steps)
        runs.append(r.velocity()[0] / 0.02 - math.exp(-1.0))
    second_order(runs)


def test_each_level_has_its_own_time(device):
    """du/dt = A cos(w t) and dC/dt = B cos(w t): every level ends at the integral, second order."""
    runs = []
    for n, steps in ((32, 20), (64, 40), (128, 80)):
        om = 2.0 / steps
        r = corner(n, device)
        r.add_scalar(0.05)
        r.set_uniform(1.0, (0.0, 0.0))
        r.set_scalar(1.0)
        r.set_body_force_field(lf.formula(lambda t: (0.02 * om * np.cos(om * t), 0.0 * t)))
        r._set_source_formula(0, *lf.reactions.record(
            lambda t: 0.5 * om * np.cos(om * t), None, None, [], {}, 1.0, "source", {"t": ("Time", 1.0)}))
        np.testing.assert_allclose(r.scalar(), 1.0, rtol=1e-13)
        r.run(steps)
        runs.append((r.velocity()[0] / 0.02 - math.sin(2.0), r.scalar() - 1.0 - 0.5 * math.sin(2.0)))
    for field in zip(*runs):
        second_order(field)


def test_order_of_the_calls(device):
    out = []
    for first in (True, False):
        r = lf.RefinedSolver((64, 64), tau=0.8, device=device)
        r.build(refine=BOX)
        r.add_scalar(0.05)
        force = lf.formula(lambda x, u, v, c0: (1e-5 * x - 0.1 * u * c0, -0.1 * v))
        if first:
            r.set_body_force_field(force)
        r.set_uniform(1.0, (0.02, -0.01))
        r.set_scalar(0.5)
        if not first:
            r.set_body_force_field(force)
        np.testing.assert_allclose(r.velocity()[0], 0.02, rtol=1e-12)
        r.run(20)
        out.append(r.velocity())
    np.testing.assert_allclose(out[0], out[1], rtol=0, atol=1e-13)


def full(device, blocks=BOX, scheme="lattice"):
    r = lf.RefinedSolver((64, 64), tau=0.7, device=device)
    r.build(refine=blocks)
    r.add_scalar(0.05, scheme=scheme)
    r.set_scalar(lambda x, y: 0.3 + 0.1 * np.sin(K * x))
    r.set_body_force_field(lf.formula(
        lambda x, y, t, u, v, c0: (1e-5 * np.sin(K * y - 0.1 * t) - 0.02 * u * c0, 1e-7 * x - 0.01 * v)))
    r._set_buoyancy_field(0, lambda x, y: (1e-5 * np.cos(K * y), 2e-5 * np.sin(K * x)), 0.25)
    if scheme == "lattice":
        r._set_source_formula(0, *lf.reactions.record(
            lambda x, t: 1e-4 * np.cos(K * x - 0.05 * t), None, None, [],
            {a: (0.0, 1.0) for a in "xy"}, 1.0, "source", {"t": ("Time", 1.0)}))
    start(r)
    return r


SCHEMES = pytest.mark.parametrize("scheme", ["lattice", "weno5"])


@SCHEMES
def test_restart_is_exact(device, tmp_path, scheme):
    r = full(device, scheme=scheme)
    r.run(20)
    r.save_checkpoint(tmp_path / "a.lf")
    u, c = r.velocity(), r.scalar()
    r.run(20)
    t = full(device, scheme=scheme)
    t.load_checkpoint(tmp_path / "a.lf")
    np.testing.assert_array_equal(t.velocity(), u)
    np.testing.assert_array_equal(t.scalar(), c)
    t.run(20)
    np.testing.assert_array_equal(t.velocity(), r.velocity())
    np.testing.assert_array_equal(t.scalar(), r.scalar())


@SCHEMES
def test_blocks_that_stay_change_nothing(device, scheme):
    """rebuild() with the same blocks, always=True, in the middle of a run."""
    out = []
    for change in (False, True):
        r = full(device, scheme=scheme)
        r.run(20)
        if change:
            u, c = r.velocity(), r.scalar()
            rebuild(r, BOX, always=True)
            np.testing.assert_allclose(r.velocity(), u, rtol=0, atol=1e-15)
            np.testing.assert_allclose(r.scalar(), c, rtol=0, atol=1e-15)
        r.run(20)
        out.append((r.velocity(), r.scalar()))
    np.testing.assert_allclose(out[1][0], out[0][0], rtol=0, atol=1e-14)
    np.testing.assert_allclose(out[1][1], out[0][1], rtol=0, atol=1e-13)


def test_new_blocks_keep_uniform_fields(device):
    """The ODE of the drag goes on through a change of the grid. The force of a new cell has no values of
    the steps before: an error of dt^2 in each of its first two steps."""
    errors = []
    for steps in (20, 40):
        a = 0.4 / steps
        r = lf.RefinedSolver((64, 64), tau=0.8, device=device)
        r.build(refine=BOX)
        r.set_uniform(1.0, (0.02, -0.01))
        r.set_body_force_field(lf.formula(lambda u, v: (-a * u, -a * v)))
        r.run(steps)
        before = r.velocity()
        assert rebuild(r, [((0, 0), (32, 32), 1)])["changed"]
        for k in range(2):  # a new cell gets a mean of cells there
            assert np.abs(r.velocity()[k] - before[k]).max() <= np.ptp(before[k])
        r.run(steps)
        errors.append(np.abs(r.velocity()[0] / (0.02 * math.exp(-0.8)) - 1).max())
    assert errors[1] < 1e-3 and math.log2(errors[0] / errors[1]) > 1.45  # single cells: see second_order()


def test_finite_volume_scalar_goes_on_through_new_blocks(device):
    """The oscillation of test_finite_volume_scalar_drives_the_flow() while the grid changes."""
    errors = []
    for steps in (160, 320):
        w = 2 * np.pi / steps
        r = lf.RefinedSolver((64, 64), tau=0.8, device=device)
        r.build(refine=BOX)
        r.add_scalar(1e-4, scheme="weno5")
        r.set_scalar_source(0, velocity=(0.0, -w))
        r.set_body_force_field(lf.formula(lambda c0: (0.0 * c0, w * c0)))
        r.set_uniform(1.0, (0.0, 0.01))
        r.set_scalar(0.0)
        r.run(steps // 2)
        assert rebuild(r, [((0, 0), (32, 32), 1)])["changed"]
        r.run(3 * steps // 4)
        errors.append(np.maximum(np.abs(r.velocity()).max(), np.abs(r.scalar() + 0.01).max()) / 0.01)
    assert errors[1] < 0.015 and math.log2(errors[0] / errors[1]) > 1.9  # 0.012; 0.011 on a grid that stays


def test_two_levels_against_the_fine_grid(device):
    """Force of position, time and velocity; the uniform grid has the cells of level 1."""
    def simulation(cells, **kw):
        sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=cells, ref_velocity=0.1, viscosity=2e-3,
                            periodic=(True, True), device=device, **kw)
        sim.add_scalar(2e-3, name="c", source=lf.formula(lambda x, t: 0.2 * np.cos(2 * np.pi * x) * np.sin(3 * t)))
        sim.set_body_force_field(acceleration=lf.formula(lambda x, y, t, u, v, c: (
            0.05 * np.sin(2 * np.pi * y) * np.cos(2 * t) - 0.2 * u, 0.05 * np.sin(2 * np.pi * x) - 0.2 * v + 0.05 * c)))
        sim.run(time=2.0)
        return sim
    a = simulation(128)
    b = simulation(64, refine=[((0.25, 0.25), (0.75, 0.75), 1)])
    u, w = coarse(a.velocity()), coarse(b.velocity())
    assert u.shape == w.shape
    assert np.abs(u).max() > 0.02
    assert np.abs(w - u).max() < 0.01 * np.abs(u).max()
    c = coarse(a.scalar("c"))
    assert np.abs(coarse(b.scalar("c")) - c).max() < 0.02 * np.abs(c).max()


def test_errors(device):
    r = lf.RefinedSolver((64, 64), tau=0.8, device=device)
    r.build(refine=BOX)
    with pytest.raises(ValueError, match="2 components"):
        r.set_body_force_field(lf.formula(lambda u: -u))
    with pytest.raises(ValueError, match="finite"):
        r.add_scalar(0.05)
        r._set_buoyancy_field(0, lambda x, y: (x / 0.0, y), 0.0)
    for refine in (None, []):  # at the call, not at the start of the run
        sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=16, ref_velocity=1.0, viscosity=0.05, periodic=(True, True),
                            device=device, refine=refine)
        with pytest.raises(RuntimeError, match="finite-volume scalar"):
            sim.add_scalar(0.01, scheme="weno5", source=lf.formula(lambda x, t: x * t))


# ---- reactions -------------------------------------------------------------------------------

def logistic(c, rt):
    return c * np.exp(rt) / (1 - c + c * np.exp(rt))


@pytest.mark.parametrize("model", [dict(), dict(collision="hrr"), dict(collision="mrt"), dict(smagorinsky=0.1)])
def test_reactions_without_finer_blocks(device, model):
    """Two reactions that read both scalars and the position, with a source: the uniform solver to round-off."""
    out = []
    s, r = pair(device, tau=0.7, **model)
    X, Y = np.meshgrid(np.arange(64.0), np.arange(64.0), indexing="ij")
    for solver in (s, r):
        half = 0.5 if solver is r else 0.0
        pr = dict(turbulent_prandtl=0.7) if "smagorinsky" in model else {}
        for i in range(2):
            solver.add_scalar(0.05, **pr)
        start(solver)
        for i, c in enumerate((lambda x, y: 0.3 + 0.1 * np.sin(K * (x - half)),
                               lambda x, y: 0.6 + 0.1 * np.cos(K * (y - half)))):
            solver.set_scalar(c if solver is r else c(X, Y), i)
        solver.set_scalar_source(0, rate=1e-4)
        solver.set_reaction(0, lambda c0, c1, x: 0.01 * c0 * (1 - c0) - 0.02 * c0 * c1 + 1e-5 * (x - half))
        solver.set_reaction(1, lambda c0, c1: 0.02 * c0 * c1 - 0.01 * c1)
        solver.run(50)
        out.append([solver.velocity(), solver.scalar(0), solver.scalar(1)])
    assert np.abs(out[0][1] - 0.3).max() > 0.02
    for a, b in zip(*out):
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-13)


def test_reaction_on_two_levels_is_second_order(device):
    """The logistic law, uniform in space, against its exact solution, with one rate and with two."""
    for read_other in (False, True):
        errors = []
        for steps in (20, 40, 80):
            k = 4.0 / steps
            r = lf.RefinedSolver((64, 64), tau=0.8, device=device)
            r.build(refine=BOX)
            r.add_scalar(0.05)
            r.add_scalar(0.05)
            r.set_uniform(1.0, (0.02, -0.01))
            r.set_scalar(0.1, 0)
            r.set_scalar(1.0, 1)
            r.set_reaction(0, (lambda c0, c1: k * c0 * (c1 - c0)) if read_other else lf.reactions.logistic(k, 1.0))
            np.testing.assert_allclose(r.scalar(), 0.1, rtol=0, atol=1e-14)  # no jump
            r.run(steps)
            c = r.scalar()
            errors.append(np.abs(c - logistic(0.1, 4.0)).max())
        assert errors[2] < 1e-4
        assert math.log2(errors[0] / errors[1]) > 1.8 and math.log2(errors[1] / errors[2]) > 1.8


def reacting(device, first=True):
    r = lf.RefinedSolver((64, 64), tau=0.7, device=device)
    r.build(refine=BOX)
    r.add_scalar(0.05)
    r.add_scalar(0.05)
    reaction = lambda c0, c1, y: 0.02 * c0 * (1 - c0) - 0.01 * c0 * c1 + 1e-6 * y
    if first:
        r.set_reaction(0, reaction)
    start(r)
    r.set_scalar(lambda x, y: 0.3 + 0.1 * np.sin(K * x), 0)
    r.set_scalar(lambda x, y: 0.6 + 0.1 * np.cos(K * y), 1)
    if not first:
        r.set_reaction(0, reaction)
    return r


def test_order_of_the_calls_with_a_reaction(device):
    out = [reacting(device, first).run(40).scalar(0) for first in (True, False)]
    np.testing.assert_allclose(out[0], out[1], rtol=0, atol=1e-13)


def test_restart_with_a_reaction(device, tmp_path):
    a, b, c = (reacting(device) for _ in range(3))
    a.run(30)
    b.run(13)
    b.save_checkpoint(tmp_path / "a.lf")
    c.load_checkpoint(tmp_path / "a.lf")
    np.testing.assert_array_equal(c.scalar(0), b.scalar(0))
    c.run(17)
    np.testing.assert_array_equal(c.scalar(0), a.scalar(0))


def test_reaction_goes_on_through_new_blocks(device):
    r = lf.RefinedSolver((64, 64), tau=0.8, device=device)
    r.build(refine=BOX)
    r.add_scalar(0.05)
    r.set_uniform(1.0, (0.02, -0.01))
    r.set_scalar(0.1)
    r.set_reaction(0, lf.reactions.logistic(0.05, 1.0))
    r.run(20)
    before = r.scalar()
    assert rebuild(r, [((0, 0), (32, 32), 1)])["changed"]
    assert np.abs(r.scalar() - before).max() <= np.ptp(before)  # a new cell gets a mean of cells there
    r.run(20)
    np.testing.assert_allclose(r.scalar(), logistic(0.1, 2.0), rtol=0, atol=1e-4)


def test_reaction_of_a_simulation_against_the_fine_grid(device):
    """Names and seconds: a front of the logistic law on two levels and on the fine grid."""
    def simulation(cells, **kw):
        sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=cells, ref_velocity=0.1, viscosity=2e-3,
                            periodic=(True, True), device=device, **kw)
        sim.add_scalar(2e-3, name="c")
        sim.set_scalar(lambda x, y: 0.5 + 0.4 * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y), "c")
        sim.set_velocity(lambda x, y: (0.05 * np.sin(2 * np.pi * y), 0.05 * np.sin(2 * np.pi * x)))
        sim.set_reaction("c", lambda c, x: 1.5 * c * (1 - c) - 0.2 * x * c)
        sim.run(time=2.0)
        return coarse(sim.scalar("c"))
    a, b = simulation(128), simulation(64, refine=[((0.25, 0.25), (0.75, 0.75), 1)])
    assert np.ptp(a) > 0.05
    assert np.abs(b - a).max() < 0.02 * np.ptp(a)


# ---- viscosity -------------------------------------------------------------------------------

def carreau(shear_rate, c0=0.0, x=0.0):
    return 0.01 + 0.08 / np.sqrt(1 + (300 * shear_rate) ** 2) + 0.02 * c0 + 0.0002 * x


@pytest.mark.parametrize("collision", ["bgk", "trt", "mrt"])
def test_viscosity_without_finer_blocks(device, collision):
    """Shear rate, a scalar and the position, with a force that reads the velocity: the uniform solver."""
    out = []
    s, r = pair(device, tau=0.7, collision=collision)
    X, Y = np.meshgrid(np.arange(64.0), np.arange(64.0), indexing="ij")
    for solver in (s, r):
        half = 0.5 if solver is r else 0.0
        solver.add_scalar(0.05)
        start(solver)
        c = lambda x, y: 0.3 + 0.1 * np.sin(K * (x - half))
        solver.set_scalar(c if solver is r else c(X, Y))
        solver.set_viscosity(lambda shear_rate, c0, x: carreau(shear_rate, c0, x - half))
        solver.set_body_force_field(lf.formula(lambda y, u, v: (1e-5 * np.sin(K * (y - half)) - 0.001 * u, -0.001 * v)))
        first = solver.viscosity_field()
        solver.run(50)
        out.append([first, solver.velocity(), solver.scalar(), solver.viscosity_field(),
                    solver.dissipation()])
    assert np.ptp(out[0][3]) > 0.01
    for a, b in zip(*out):
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-13)


@pytest.mark.parametrize("collision", ["bgk", "trt", "mrt"])
def test_one_viscosity_is_the_viscosity_of_tau(device, collision):
    """On two levels, with a change of the grid: the formula with one value everywhere is the plain run."""
    out = []
    for given in (False, True):
        r = lf.RefinedSolver((64, 64), tau=0.7, device=device, collision=collision)
        r.build(refine=BOX)
        r.add_scalar(0.05, expansion=1e-2)
        r.gravity = (0.0, -1e-3)
        start(r)
        r.set_scalar(lambda x, y: 0.3 + 0.1 * np.sin(K * x))
        r.body_force = (1e-6, 0.0)
        r.run(7)
        if given:
            r.set_viscosity(lambda x, shear_rate: 0.2 / 3 + 0.0 * x * shear_rate)
        r.run(20)
        rebuild(r, [((0, 0), (32, 32), 1)])
        r.run(20)
        out.append((r.velocity(), r.scalar(), r.viscosity_field()))
    for a, b in zip(*out):
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-13)


def thinning(device):
    r = lf.RefinedSolver((64, 64), tau=0.7, device=device)
    r.build(refine=BOX)
    r.add_scalar(0.05)
    start(r)
    r.set_scalar(lambda x, y: 0.3 + 0.1 * np.sin(K * x))
    r.set_viscosity(lambda shear_rate, c0: carreau(shear_rate, c0))
    return r


def test_viscosity_set_during_a_run(device):
    """It reads the scalar of now, not that of the start."""
    r = lf.RefinedSolver((64, 64), tau=0.7, device=device)
    r.build(refine=BOX)
    r.add_scalar(0.05)
    start(r)
    r.set_scalar(lambda x, y: 0.3 + 0.1 * np.sin(K * x))
    r.run(300)
    r.set_viscosity(lambda c0: 0.01 + 0.1 * c0)
    np.testing.assert_allclose(r.viscosity_field(), 0.01 + 0.1 * r.scalar(), rtol=0, atol=1e-14)


def test_restart_with_a_viscosity(device, tmp_path):
    a, b, c = (thinning(device) for _ in range(3))
    a.run(30)
    b.run(13)
    b.save_checkpoint(tmp_path / "a.lf")
    c.load_checkpoint(tmp_path / "a.lf")
    np.testing.assert_array_equal(c.viscosity_field(), b.viscosity_field())
    c.run(17)
    np.testing.assert_array_equal(c.velocity(), a.velocity())
    plain = lf.RefinedSolver((64, 64), tau=0.7, device=device)
    plain.build(refine=BOX)
    plain.add_scalar(0.05)
    with pytest.raises(RuntimeError):
        plain.load_checkpoint(tmp_path / "a.lf")


def test_blocks_that_stay_with_a_viscosity(device):
    out = []
    for change in (False, True):
        r = thinning(device)
        r.run(20)
        if change:
            nu = r.viscosity_field()
            rebuild(r, BOX, always=True)
            np.testing.assert_allclose(r.viscosity_field(), nu, rtol=0, atol=1e-15)
        r.run(20)
        out.append(r.velocity())
    np.testing.assert_allclose(out[1], out[0], rtol=0, atol=1e-14)


def test_viscosity_goes_on_through_new_blocks(device):
    """The grid changes under the flow: the run stays close to the one with fixed blocks."""
    out = []
    for change in (False, True):
        r = thinning(device)
        r.run(20)
        before = r.viscosity_field()
        if change:
            assert rebuild(r, [((0, 0), (32, 32), 1)])["changed"]
            assert np.abs(r.viscosity_field() - before).max() < 0.1 * np.ptp(before)
        r.run(40)
        out.append(coarse(r.velocity()))
    assert np.abs(out[1] - out[0]).max() < 0.01 * np.abs(out[0]).max()


@pytest.mark.parametrize("law", ["shear", "place"])
def test_viscosity_against_the_fine_grid(device, law):
    """A shear-thinning fluid, and a viscosity that changes by a factor of 10 across the level interfaces."""
    def simulation(cells, **kw):
        sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=cells, ref_velocity=0.1, viscosity=2e-3,
                            periodic=(True, True), device=device, **kw)
        sim.set_velocity(lambda x, y: (0.05 * np.sin(2 * np.pi * y), 0.05 * np.sin(2 * np.pi * x)))
        sim.set_viscosity((lambda shear_rate: 5e-4 + 4e-3 / (1 + 10 * shear_rate)) if law == "shear" else
                          (lambda x, y: 7e-4 * 10 ** (0.5 + 0.5 * np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y))))
        nu = sim.viscosity_field()
        sim.run(time=2.0)
        return sim.velocity(), nu, sim.viscosity_field()
    a, b = ([coarse(f) for f in run] for run in (
        simulation(128), simulation(64, refine=[((0.25, 0.25), (0.75, 0.75), 1)])))
    c = simulation(64)
    assert np.abs(a[0]).max() < 0.048 and np.ptp(a[2]) > 5e-4
    assert np.abs(b[0] - a[0]).max() < 0.01 * np.abs(a[0]).max()
    fine = (slice(16, 48),) * 2  # the finer blocks
    for k in (1, 2):  # as coarse cells on average (they miss the peak at a shear rate of 0) ...
        assert np.abs(b[k] - a[k]).mean() < 1.05 * np.abs(c[k] - a[k]).mean()
    assert np.abs(b[2] - a[2])[fine].max() < 0.5 * np.abs(c[2] - a[2])[fine].max()  # ... and better here


def test_viscosity_errors_and_limits(device):
    r = lf.RefinedSolver((64, 64), tau=0.8, device=device)
    r.build(refine=BOX)
    np.testing.assert_allclose(r.viscosity_field(), 0.1, rtol=1e-12)
    r.set_uniform(1.0, (0.0, 0.0))
    r.set_viscosity(lambda x: 0.01 * x)  # the finest level allows 1/4
    with pytest.warns(UserWarning, match="outside the limits"):
        r.run(1)
    assert r.viscosity_field().max() == pytest.approx(0.25)
    r.set_viscosity(None)
    r.run(1)
    np.testing.assert_allclose(r.viscosity_field(), 0.1, rtol=1e-12)
    les = lf.RefinedSolver((64, 64), tau=0.8, device=device, smagorinsky=0.1)
    les.build(refine=BOX)
    with pytest.raises(RuntimeError, match="Smagorinsky"):
        les.set_viscosity(lambda x: 0.1 + 0.0 * x)
    r.add_scalar(1e-4, scheme="weno5")
    with pytest.raises(RuntimeError, match="finite-volume"):
        r.set_viscosity(lambda x: 0.1 + 0.0 * x)


# ---- 3D, and a grid that follows the flow ----------------------------------------------------

def in_3d(solver, half):
    k = 2 * np.pi / 32
    solver.add_scalar(0.05)
    u = lambda x, y, z: (0.02 * np.sin(k * (z - half)), 0.01 * np.cos(k * (x - half)), 0.01 * np.sin(k * (y - half)))
    c = lambda x, y, z: 0.3 + 0.1 * np.sin(k * (x - half))
    if half:
        solver.set_fields(1.0, u)
        solver.set_scalar(c)
    else:
        X = np.meshgrid(*[np.arange(32.0)] * 3, indexing="ij")
        solver.set_fields(np.ones((32, 32, 32)), np.stack(u(*X)))
        solver.set_scalar(c(*X))


@pytest.mark.parametrize("lattice", ["D3Q19", "D3Q27"])
def test_3d_without_finer_blocks(device, lattice):
    """Viscosity, force and reaction together: the uniform solver to round-off."""
    out = []
    for refined in (False, True):
        half = 0.5 if refined else 0.0
        s = (lf.RefinedSolver if refined else lf.Solver)((32, 32, 32), tau=0.7, lattice=lattice, device=device)
        if refined:
            s.build(refine=[])
        in_3d(s, half)
        s.set_viscosity(lambda shear_rate, c0, z: carreau(shear_rate, c0, z - half))
        s.set_body_force_field(lf.formula(lambda y, t, u, v, w: (
            1e-5 * np.sin(0.2 * (y - half) - 0.1 * t) - 0.01 * u, -0.01 * v, -0.01 * w)))
        s.set_reaction(0, lambda c0, z: 0.02 * c0 * (1 - c0) + 1e-5 * (z - half))
        s.run(20)
        out.append((s.velocity(), s.scalar(), s.viscosity_field()))
    for a, b in zip(*out):
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-13)


@pytest.mark.parametrize("lattice", ["D3Q19", "D3Q27"])
def test_3d_one_viscosity_is_the_viscosity_of_tau(device, lattice):
    out = []
    for given in (False, True):
        r = lf.RefinedSolver((32, 32, 32), tau=0.7, lattice=lattice, device=device)
        r.build(refine=[((0, 0, 0), (16, 16, 32), 1)])
        in_3d(r, 0.5)
        if given:
            r.set_viscosity(lambda x, shear_rate: 0.2 / 3 + 0.0 * x * shear_rate)
        r.run(6)
        r._c.rebuild([((0, 0, 0), (16, 32, 16), 1)])
        r.run(6)
        out.append((r.velocity(), r.scalar()))
    for a, b in zip(*out):
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-13)


UNSET = """
import hashlib, warnings
import numpy as np, lattiflow as lf
warnings.simplefilter("ignore")
sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=128, ref_velocity=0.1, viscosity=1e-3, periodic=(True, True),
                    device="cpu", refine=[])
sim.set_adaptive_refinement(vorticity=0.05, max_level=1, every=10 * sim.units.dt)
sim.set_velocity(lambda x, y: (0.05 * np.where(y < 0.5, np.tanh((y - 0.3125) / 0.04), np.tanh((0.6875 - y) / 0.04)),
                               0.005 * np.sin(2 * np.pi * x)))
sim.set_viscosity(lambda shear_rate: 1e-3 / (1 + shear_rate))
sim.run(steps=30)
print(sim.num_cells, hashlib.md5(np.asarray(sim.velocity()).tobytes()).hexdigest())
"""


def test_no_memory_is_read_before_it_is_written():
    """A viscosity and blocks that follow the flow: glibc fills new memory with a byte, the result must not
    depend on it. The records of the interface had a column without values after a change of the grid."""
    out = [subprocess.run([sys.executable, "-c", UNSET], env={**os.environ, "MALLOC_PERTURB_": fill}, check=True,
                          capture_output=True, text=True).stdout for fill in ("128", "255")]
    assert out[0] and out[0] == out[1]


def test_formulas_with_adaptive_refinement(device):
    """Two shear layers with all formulas; the blocks follow them. Against the fine grid."""
    def simulation(cells, **kw):
        sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=cells, ref_velocity=0.1, viscosity=1e-3,
                            periodic=(True, True), device=device, **kw)
        sim.add_scalar(1e-3, name="c")
        if kw:
            sim.set_adaptive_refinement(vorticity=0.05, max_level=1, every=10 * sim.units.dt)
        sim.set_velocity(lambda x, y: (
            0.05 * np.where(y < 0.5, np.tanh((y - 0.3125) / 0.04), np.tanh((0.6875 - y) / 0.04)), 0.005 * np.sin(2 * np.pi * x)))
        sim.set_scalar(lambda x, y: 0.5 + 0.4 * np.sin(2 * np.pi * y), "c")
        sim.set_viscosity(lambda shear_rate, c: 5e-4 + 1e-3 * c / (1 + shear_rate))
        sim.set_body_force_field(acceleration=lf.formula(lambda x, t, u, v: (-0.05 * u, 0.002 * np.sin(6.28 * x) * np.cos(t) - 0.05 * v)))
        sim.set_reaction("c", lambda c: 0.5 * c * (1 - c))
        sim.run(time=2.0)
        return sim
    a, b = simulation(256), simulation(128, refine=[])
    assert 128 * 128 < b.num_cells < 256 * 256
    u, w = coarse(a.velocity()), coarse(b.velocity())
    c, d = coarse(a.scalar("c")), coarse(b.scalar("c"))
    assert np.abs(w - u).max() < 0.02 * np.abs(u).max()
    assert np.abs(d - c).max() < 0.02 * np.ptp(c)

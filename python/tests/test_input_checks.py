"""Inputs that were dropped or changed without a message (scan of 2026-12-26): each gives an error, a
warning or the right result."""
import warnings

import numpy as np
import pytest

import lattiflow as lf
from lattiflow import runner

SPRING = dict(mass=400.0, stiffness=1e-3)
GRIDS = [None, []]      # regular solver, refined solver without refinement


def solver(refine=None, shape=(64, 64), **kw):
    if refine is not None:
        kw["refine"] = refine
    return lf.Solver(shape, tau=0.8, device="cpu", precision="double", **kw)


def adaptive():
    s = solver([])
    s.set_adaptive_refinement(vorticity=50.0, velocity=0.05, max_level=1, every=8)
    return s


def simulation(dim=2, lattice_velocity=0.05, periodic=True, **kw):
    return lf.Simulation((1.0,) * dim, ref_length=1.0, cells=32 if dim == 2 else 12, ref_velocity=1.0,
                         viscosity=0.02, density=1.0, lattice_velocity=lattice_velocity, device="cpu",
                         precision="double", periodic=(True,) * (dim - 1) + (periodic,), **kw)


@pytest.mark.parametrize("refine", GRIDS)
@pytest.mark.parametrize("change, message", [
    ({"mass": 0.0}, "mass"), ({"mass": -2.0}, "mass"), ({"mass": np.nan}, "mass"),
    ({"stiffness": -1.0}, "stiffness"), ({"stiffness": np.nan}, "stiffness"),
    ({"damping": np.nan}, "damping"), ({"dof": "z"}, "dof")])
def test_a_spring_that_is_none_is_refused(refine, change, message):
    s = solver(refine)
    with pytest.raises(ValueError, match=message):
        s.add_geometry(lf.circle((0.0, 0.0), 6.0), offset=(32.0, 32.0), spring={**SPRING, **change})


@pytest.mark.parametrize("refine", GRIDS)
def test_third_component_in_2d(refine):
    s = solver(refine)
    with pytest.raises(ValueError, match="2D"):
        s.body_force = (0.0, 0.0, -1e-5)
    with pytest.raises(ValueError, match="2D"):
        s.set_uniform(1.0, (0.0, 0.0, 0.01))
        s.run(1)     # a refined grid checks an initial value when it makes the blocks
    s.body_force = (1e-5, 0.0, 0.0)      # a zero is not an input
    with pytest.raises(ValueError, match="2D"):
        simulation().set_body_force(acceleration=(0.0, 0.0, -9.81))


def test_set_velocity_checks_the_shape():
    s, n = simulation(), (32, 32)
    for wrong in (1.0, np.full(n, 0.3), np.full((1, *n), 0.3), (0.1, 0.0, 0.0)):
        with pytest.raises(ValueError):
            s.set_velocity(wrong)
    u = np.random.default_rng(1).uniform(-0.1, 0.1, (2, *n))
    s.set_velocity(u)
    np.testing.assert_allclose(s.velocity(), u, atol=1e-14)
    s.set_velocity((0.1, 0.2))
    np.testing.assert_allclose(s.velocity().mean(axis=(1, 2)), (0.1, 0.2), atol=1e-14)


@pytest.mark.parametrize("order", ["bfs", "fbs", "sbf", "bfrs"])
def test_scalar_starts_with_the_velocity_of_a_brinkman_field(order):
    """b: set_brinkman, f: set_fields, s: set_scalar, r: 5 steps. The scalar is in equilibrium
    with velocity(), as on the refined solver."""
    n = 32
    x = (np.arange(n) + 0.5) / n * 2 * np.pi
    X, Y = np.meshgrid(x, x, indexing="ij")

    def start(refine):
        s = solver(refine, (n, n))
        s.add_scalar(0.05)
        for step in order:
            if step == "b":
                s.set_brinkman(0.025 * (1 + np.sin(X)))
            elif step == "f":
                s.set_fields(1.0, 0.05 * np.array([np.sin(Y), np.sin(X)]))
            elif step == "s":
                s.set_scalar(1 + 0.5 * np.cos(X))
            else:
                s.run(5)
        s.run(1)
        return s.scalar()

    np.testing.assert_allclose(start(None), start([]), atol=1e-13)


@pytest.mark.parametrize("refine", GRIDS)
def test_checkpoint_of_another_time_step_warns(tmp_path, refine):
    kw = {} if refine is None else {"refine": refine}
    a = simulation(**kw)
    a.set_velocity((1.0, 0.0))
    a.run(steps=2)
    a.solver.save_checkpoint(tmp_path / "a.chk")
    with pytest.warns(UserWarning, match="viscosity"):
        simulation(lattice_velocity=0.025, **kw).solver.load_checkpoint(tmp_path / "a.chk")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        simulation(**kw).solver.load_checkpoint(tmp_path / "a.chk")
    # a file without the viscosity (written before 0.4.0) loads as before
    data = (tmp_path / "a.chk").read_bytes()
    (tmp_path / "old.chk").write_bytes(data[:-33] + data[-8:])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        b = simulation(lattice_velocity=0.025, **kw)
        b.solver.load_checkpoint(tmp_path / "old.chk")
    assert b.solver.time_step == 2


def test_adaptive_refinement_keeps_a_loaded_state_of_step_0(tmp_path):
    a = adaptive()
    a.set_uniform(1.0, (0.05, 0.0))
    a.save_checkpoint(tmp_path / "a.chk")
    b = adaptive()
    b.set_uniform(1.0, (0.01, 0.0))
    b.load_checkpoint(tmp_path / "a.chk")
    b.body_force = (1e-9, 0.0)
    b.run(1)
    assert b.velocity()[0].mean() == pytest.approx(0.05, abs=1e-6)


@pytest.mark.parametrize("refine", GRIDS)
@pytest.mark.parametrize("value", [-1.0, np.nan])
def test_negative_forchheimer(refine, value):
    s = solver(refine)
    with pytest.raises(ValueError, match="forchheimer"):
        s.add_porous(0.5, 3.0, value)
    zone = s.add_porous(0.5, 3.0)
    with pytest.raises(ValueError, match="forchheimer"):
        s.update_porous(zone, 0.5, 3.0, value)


@pytest.mark.parametrize("refine", GRIDS)
def test_runner_says_at_the_start_that_there_can_be_no_checkpoint(tmp_path, refine):
    s = solver(refine)
    s.add_geometry(lf.circle((0.0, 0.0), 6.0), offset=(32.0, 32.0), porosity=0.5, permeability=3.0,
                   velocity=(0.01, 0.0))
    r = runner.Runner(s, stop_step=20)
    r.add_checkpointer(tmp_path / "state", runner.EverySteps(10))
    with pytest.raises(RuntimeError, match="porous shape"):
        r.run()
    assert s.time_step == 0


def test_runner_checkpoint_with_a_finite_volume_scalar(tmp_path):
    s = solver()
    s.add_scalar(0.05, scheme="weno5")
    r = runner.Runner(s, stop_step=20)
    r.add_checkpointer(tmp_path / "state", runner.EverySteps(10))
    with pytest.raises(RuntimeError, match="checkpoints"):
        r.run()
    assert s.time_step == 0


def test_new_start_with_a_body_that_has_moved_warns():
    s = simulation()
    s.add_geometry(lf.circle((0.0, 0.0), 0.15), offset=(0.5, 0.5), velocity=(0.0, 0.5))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s.set_velocity((0.1, 0.0))
    s.run(steps=3)
    with pytest.warns(UserWarning, match="stays where it is"):
        s.set_velocity((0.1, 0.0))


@pytest.mark.parametrize("refine", GRIDS)
def test_body_that_is_too_fast_warns(refine):
    s = solver(refine)
    with pytest.warns(UserWarning, match="body"):
        id = s.add_geometry(lf.circle((0.0, 0.0), 6.0), offset=(32.0, 32.0), velocity=(1.0, 0.0))
    with pytest.warns(UserWarning, match="body"):
        s.set_body_motion(id, (0.0, 0.5))


def test_refused_shape_leaves_the_boundaries_free():
    s = simulation(periodic=False)
    with pytest.raises(RuntimeError):
        s.add_geometry("no_such_file.stl")
    s.set_boundary("y-", "wall")


def test_moving_porous_shape_after_the_start():
    out = []
    for refine in GRIDS:
        s = solver(refine)
        s.set_uniform(1.0, (0.0, 0.0))
        s.run(3)
        s.add_geometry(lf.circle((0.0, 0.0), 5.0), offset=(30.0, 30.0), porosity=0.5, permeability=3.0,
                       velocity=(0.02, 0.0))
        s.run(5)
        out.append(s.velocity())
    assert np.abs(out[0]).max() > 1e-3
    np.testing.assert_allclose(out[0], out[1], atol=1e-13)
    with pytest.raises(RuntimeError, match="after the run has started"):     # at rest: marks cells
        s.add_geometry(lf.circle((0.0, 0.0), 5.0), offset=(10.0, 10.0), porosity=0.5, permeability=3.0)


def test_populations_as_the_start_of_an_adaptive_run():
    f = solver([])
    f.set_uniform(1.0, (0.05, 0.0))
    s = adaptive()
    with pytest.raises(RuntimeError, match="set_fields"):
        s.set_populations(f.populations())
    s.set_uniform(1.0, (0.05, 0.0))      # the refused call is not kept
    s.run(1)
    assert s.velocity()[0].mean() == pytest.approx(0.05, abs=1e-6)


def test_the_two_solvers_take_the_arguments_of_a_shape_in_one_order():
    import inspect
    names = [list(inspect.signature(c.add_geometry).parameters) for c in (lf.Solver, lf.RefinedSolver)]
    assert names[0] == names[1]


BAD = [np.nan, np.inf]


@pytest.mark.parametrize("bad", BAD)
@pytest.mark.parametrize("refine", GRIDS)
@pytest.mark.parametrize("call", [
    lambda s, v: s.set_uniform(v, (0.0, 0.0)), lambda s, v: s.set_uniform(1.0, (0.0, v)),
    lambda s, v: s.set_scalar(v), lambda s, v: s.set_buoyancy(0, v), lambda s, v: s.set_buoyancy(0, 1.0, v),
    lambda s, v: s.set_scalar_source(0, rate=v), lambda s, v: s.set_scalar_source(0, velocity=(v, 0.0)),
    lambda s, v: setattr(s, "body_force", (v, 0.0)), lambda s, v: setattr(s, "gravity", (0.0, v)),
    lambda s, v: s.add_boundary("velocity", velocity=(v, 0.0))])
def test_numbers_that_are_not_finite(refine, call, bad):
    s = solver(refine)
    s.add_scalar(0.1)
    with pytest.raises(ValueError, match="finite"):
        call(s, bad)
        s.run(1)  # refined: the blocks are made now, and the initial values are set


@pytest.mark.parametrize("bad", BAD)
def test_fields_that_are_not_finite(bad):
    """An error in a fluid cell; in a wall the value is not used and may be anything."""
    s = solver()
    s.add_scalar(0.1)
    wall = s.add_boundary("wall")
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = wall
    s.geometry = ids

    def field(j):
        a = np.ones(s.shape)
        a[5, j] = bad
        return a
    calls = [lambda a: s.set_fields(a, (0.0, 0.0)), lambda a: s.set_fields(1.0, np.stack([0 * s.density(), a / 20])),
             lambda a: s.set_scalar(a), lambda a: s.set_scalar_source(0, field=a)]
    for call in calls:
        with pytest.raises(ValueError, match=r"fluid cells, the first is \(5, 3\)"):
            call(field(3))
        call(field(0))
    s.run(3)
    assert np.isfinite(s.velocity()[:, :, 1:]).all() and np.isfinite(s.scalar()[:, 1:]).all()


@pytest.mark.parametrize("bad", BAD)
def test_simulation_inputs_that_are_not_finite(bad):
    sim = simulation()
    sim.add_scalar(0.01, name="T")
    for call in (lambda: sim.set_velocity((bad, 0.0)), lambda: sim.set_scalar(bad, "T"),
                 lambda: sim.set_scalar(np.full(sim.shape, bad), "T"), lambda: sim.set_scalar_source("T", rate=bad),
                 lambda: sim.set_body_force((bad, 0.0)), lambda: sim.set_gravity((0.0, bad))):
        with pytest.raises(ValueError, match="finite|NaN"):
            call()


@pytest.mark.parametrize("refine", GRIDS)
def test_an_unstable_body_stops_the_run(refine):
    """A body much lighter than the fluid it displaces: the run ends with a message, not with NaN."""
    s = lf.Solver((64, 48), tau=0.55, device="cpu", **({} if refine is None else {"refine": refine}))
    s.add_geometry(lf.circle((20.0, 24.0), 5.0, 40), method="ibm", spring=dict(mass=0.1, stiffness=50.0, dof="xy"))
    s.set_uniform(1.0, (0.05, 0.02))
    with pytest.raises(RuntimeError, match="is not finite any more"):
        s.run(200)


@pytest.mark.parametrize("refine", [None, [((0.25, 0.25), (0.75, 0.75), 1)]])
@pytest.mark.parametrize("field", [False, True])
def test_a_rate_that_changes_in_every_step(refine, field):
    """The rate alone is sent after the first step; the result is that of sending the whole source."""
    runs = []
    for whole in (False, True):
        sim = simulation(**({} if refine is None else {"refine": refine}))
        sim.add_scalar(0.01, name="T")
        sim.set_velocity((0.3, 0.1))
        sim.set_scalar(lambda x, y: np.sin(2 * np.pi * x), "T")
        q = (lambda x, y: np.cos(2 * np.pi * y)) if field else None
        sim.set_scalar_source("T", rate=lambda t: 0.5 * np.sin(40.0 * t), field=q)
        sent, last = [], {}
        alone, source = sim.solver._set_source_rate, sim.solver.set_scalar_source
        sim.solver.set_scalar_source = lambda i, **kw: last.update(kw) or source(i, **kw)
        sim.solver._set_source_rate = lambda i, r: sent.append(r) or (
            source(i, **{**last, "rate": r}) if whole else alone(i, r))
        sim.run(steps=30)
        assert len(sent) == 29
        runs.append(sim.scalar("T"))
    np.testing.assert_allclose(runs[0], runs[1], rtol=0, atol=1e-13)

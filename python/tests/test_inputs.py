"""Inputs that once gave a wrong flow, a lost call or an unclear error: what a
``refine=`` solver keeps of its inputs, profiles of an inlet, regions, states,
bodies that start from rest, boundaries that are set anew, times of a run."""
import time

import numpy as np
import pytest

import lattiflow as lf
from lattiflow import post

BOX = [((16, 8), (32, 24), 1)]


def refined(**kw):
    return lf.Solver((48, 32), tau=0.8, refine=BOX, **kw)


# ---- refine= in the constructor: the inputs wait for the blocks -------------------
def test_failed_input_does_not_lose_the_later_ones():
    s = refined()
    s.set_uniform(1.0, (0.02, 0.0))
    s.set_fields(1.0, np.zeros((2, 5, 5)))                 # wrong shape, noticed with the blocks
    t = s.add_scalar(0.1)
    s.set_scalar(0.5, t)
    with pytest.raises(ValueError):
        s.run(1)
    s.run(1)
    assert s.velocity()[0].max() > 0.015
    np.testing.assert_allclose(s.scalar(t), 0.5, atol=1e-12)


def test_inputs_are_copied():
    s = refined()
    u = np.zeros((2, 48, 32))
    u[0] = 0.03
    s.set_fields(1.0, u)
    u[:] = 0.0                                             # the caller uses the array again
    np.testing.assert_allclose(s.velocity()[0], 0.03, atol=1e-12)


def test_refused_call_is_not_repeated():
    s = refined()
    with pytest.raises(ValueError):
        s.add_boundary("velocity", velocity=np.zeros((3, 3)))
    s.num_levels                                           # the blocks exist
    s.geometry = np.zeros(s.shape, dtype=np.uint8)         # starts again from the inputs
    s.run(1)


def test_no_new_blocks_after_a_run():
    """set_uniform() puts the time back to 0; the inputs of before the run are gone."""
    s = refined()
    wall = s.add_boundary("wall")
    ids = np.zeros(s.shape, dtype=np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    s.geometry = ids
    s.run(2)
    s.set_uniform(1.0, (0.0, 0.0))
    with pytest.raises(RuntimeError, match="after the run has started"):
        s.geometry = ids


def test_arguments_of_build_are_kept():
    s = refined()
    wall = s.add_boundary("wall")
    s.build(geometry=lambda x, y: np.where((y < 1) | (y > 31), wall, 0),
            refine=[((36, 8), (44, 24), 1)])
    cells, fluid = s.num_cells, s.num_fluid_cells
    s.add_geometry(lf.circle((24, 16), 3), method="staircase")  # the blocks are created again
    assert s.num_cells == cells
    assert s.num_fluid_cells < fluid < cells


def test_error_in_a_geometry_function_is_reported():
    s = refined()
    s.geometry = lambda x, y: x.no_such_name
    with pytest.raises(RuntimeError, match="creating the blocks failed.*no_such_name"):
        s.num_levels


# ---- a boundary changed between two runs --------------------------------------------------
@pytest.mark.parametrize("refine", [None, [((8, 4), (16, 12), 1)]])
@pytest.mark.parametrize("kind, first, then", [
    ("pressure", {"density": 1.001}, {"density": 0.995}),
    ("partial_slip", {"slip_length": 0.5}, {"slip_length": 3.0}),
    ("pressure", {"density": 0.995}, {}),            # what is not given goes back to its default
    ("partial_slip", {"slip_length": 3.0}, {})])
def test_update_boundary_equals_a_new_solver(refine, kind, first, then):
    def make(values):
        s = lf.Solver((32, 16), tau=0.8, refine=refine)
        side, wall = s.add_boundary(kind, **values), s.add_boundary("wall")
        ids = np.zeros(s.shape, np.uint8)
        ids[:, 0] = wall
        ids[(-1, slice(1, None)) if kind == "pressure" else (slice(None), -1)] = side
        if kind == "pressure":
            ids[:, -1] = wall
        s.geometry = ids
        s.set_uniform(1.0, (0.0, 0.0))
        s.body_force = (1e-5, 0.0)
        return s, side

    (a, side), (old, _), (new, _) = make(first), make(first), make(then)
    a.run(20)
    a.update_boundary(side, kind, **then)
    f = a.populations()
    for s in (a, old, new):                          # also a: on a refined grid this starts the level edges anew
        s.set_populations(f)
    for s in (a, old, new):
        s.run(50)
    np.testing.assert_allclose(a.velocity(), new.velocity(), rtol=0, atol=1e-13)
    assert abs(a.velocity() - old.velocity()).max() > 1e-5


# ---- profiles of an inlet ------------------------------------------------------------
@pytest.mark.parametrize("refine", [None, [((8, 4), (16, 12), 1)]])
def test_profile_layout(refine):
    s = lf.Solver((32, 16), tau=0.8, refine=refine)
    with pytest.raises(ValueError, match="shape"):         # (nx, ny, 2): the components last
        s.add_boundary("velocity", velocity=np.zeros((32, 16, 2)))


@pytest.mark.parametrize("profile", [lambda x, y: (0.1 * y / 16, 0.0), lambda x, y: (0.05, 0.0)])
def test_profile_component_may_be_a_number(profile):
    s = lf.Solver((32, 16), tau=0.8)
    inlet = s.add_boundary("velocity", velocity=profile)
    s.geometry = np.where(np.indices(s.shape)[0] == 0, inlet, 0)
    s.run(1)
    u = s.velocity()
    exact = profile(0.5, np.arange(16) + 0.5)[0]
    np.testing.assert_allclose(u[0, 0], exact, rtol=1e-12)
    np.testing.assert_allclose(u[0, 1, 1:-1], np.broadcast_to(exact, 16)[1:-1], rtol=0.1)  # measured 0.92 to 0.99 of it
    assert (u[1, 0] == 0).all()


def test_profile_needs_every_component():
    s = lf.Solver((32, 16), tau=0.8)
    with pytest.raises(ValueError, match="2 components"):  # once used for both components
        s.add_boundary("velocity", velocity=lambda x, y: 0.1 * y / 16)


# ---- regions and states ----------------------------------------------------------------
def test_negative_bounds_of_a_box():
    s = lf.Solver((16, 12), tau=0.8)
    f = np.arange(16 * 12, dtype=float).reshape(16, 12)
    for lo, hi in [((2, 3), (-2, -3)), ((-5, 0), (None, None)), ((0, 0), (40, 12))]:
        box = f[tuple(slice(a, b) for a, b in zip(lo, hi))]
        assert s.integrate(f, region=(lo, hi)) == pytest.approx(box.sum(), rel=1e-12)


@pytest.mark.parametrize("refine", [None, [((8, 4), (16, 12), 1)]])
def test_populations_need_their_shape(refine):
    s = lf.Solver((32, 16), tau=0.8, refine=refine)
    f = s.populations()
    with pytest.raises(ValueError, match="shape"):
        s.set_populations(np.moveaxis(f, -1, 0))
        s.run(1)
    s.set_populations(f)


def test_read_only_arrays():
    s = lf.Solver((16, 12), tau=0.8)
    f = np.ones((16, 12))
    f.flags.writeable = False
    assert s.integrate(f) == pytest.approx(16 * 12)
    assert s.integrate(np.broadcast_to(1.0, (16, 12))) == pytest.approx(16 * 12)


def test_level_out_of_range():
    s = refined()
    with pytest.raises(ValueError, match="level must be 0 or more"):
        s.density(-1)
    fine = s.density(1)                        # finer than the finest level: cells repeated
    np.testing.assert_array_equal(s.density(2), fine.repeat(2, 0).repeat(2, 1))


@pytest.mark.parametrize("method", ["staircase", "interpolated"])
def test_body_outside_the_refined_domain(method):
    s = lf.Solver((48, 32), tau=0.8, refine=BOX)
    with pytest.raises(ValueError, match="covers no cell centre"):
        s.add_geometry(lf.circle((200, 200), 4), method=method)
        s.run(1)


# ---- the time a run takes ----------------------------------------------------------------
def test_run_seconds_with_a_term_that_depends_on_time():
    sim = lf.Simulation((1.0, 1.0), cells=64, ref_length=1.0, ref_velocity=1.0, viscosity=0.01)
    s, before = sim.solver, {}

    def force(t):  # called before each step: the solver time of the step before
        before[t] = s._c.last_run_seconds
        return 0.1 * np.sin(t), 0.0

    sim.set_body_force(acceleration=force)
    s.run(5)
    before.clear()
    start = time.perf_counter()
    s.run(200)
    wall = time.perf_counter() - start
    assert len(before) == 200
    assert s.run_seconds == pytest.approx(sum(list(before.values())[1:]) + s._c.last_run_seconds)
    assert 0 < s.run_seconds < wall
    assert s.mlups == pytest.approx(200 * s.num_cells / s.run_seconds / 1e6, rel=0.05)


# ---- Simulation ----------------------------------------------------------------------------
def channel(refine=None, cells=16):
    return lf.Simulation((4.0, 2.0), cells=cells, ref_length=1.0, ref_velocity=1.0, viscosity=0.05,
                         periodic=(False, False), refine=refine)


REFINE = [None, [((1.0, 0.5), (3.0, 1.5), 1)]]


@pytest.mark.parametrize("refine", [None, [((0.5, 0.0), (3.5, 2.0), 1)]])
@pytest.mark.parametrize("start", ["sine", "zero"])
def test_body_that_starts_from_rest(refine, start):
    sim = channel(refine)
    body = sim.add_geometry(lf.circle((2, 1), 0.4), velocity=(0.0, 0.0) if start == "zero"
                            else lambda t: (0.0, 0.2 * np.sin(20 * t)))
    if start == "zero":
        sim.set_body_motion(body, velocity=(0.0, 0.1))
    sim.solver.run(20)
    assert sim.body_position(body)[1] > 1.0005


@pytest.mark.parametrize("refine", REFINE)
def test_uniform_inlet_after_a_profile(refine):
    sim, fresh = channel(refine), channel(refine)
    sim.set_boundary("x-", "velocity", velocity=lambda x, y: (y * (2 - y), 0 * y))
    for s in (sim, fresh):
        s.set_boundary("x-", "velocity", velocity=(0.5, 0.0))
        s.set_boundary("x+", "pressure")
        s.solver.run(60)
    np.testing.assert_allclose(sim.velocity(), fresh.velocity(), atol=1e-12)


@pytest.mark.parametrize("refine", REFINE)
def test_wall_after_a_profile(refine):
    sim = channel(refine)
    sim.set_boundary("x-", "velocity", velocity=lambda x, y: (y * (2 - y), 0 * y))
    sim.set_boundary("x-", "wall")
    sim.set_boundary("x+", "pressure")
    sim.solver.run(60)
    assert abs(sim.velocity()).max() < 1e-10


def test_solver_forgets_the_profile_of_a_wall():
    s = lf.Solver((32, 16), tau=0.8)
    inlet = s.add_boundary("velocity", velocity=lambda x, y: (0.1 + 0 * y, 0 * y))
    ids = np.where(np.indices(s.shape)[0] == 0, inlet, 0)
    s.geometry = ids
    s.update_boundary(inlet, "wall")
    s.geometry = ids
    s.run(20)
    assert abs(s.velocity()).max() < 1e-12


def test_boundary_changed_between_runs_on_a_refined_grid():
    sim = channel(REFINE[1])
    sim.set_boundary("x-", "velocity", velocity=(0.5, 0.0))
    sim.set_boundary("x+", "pressure")
    sim.solver.run(5)
    sim.set_boundary("x-", "velocity", velocity=(0.25, 0.0))
    sim.solver.run(500)
    assert sim.velocity()[0][0].mean() == pytest.approx(0.25, abs=0.01)  # measured 0.244; 0.485 with the first inlet


def test_print_names_the_sources_on_a_refined_grid():
    sim = channel(REFINE[1])
    sim.add_scalar(0.01, name="T", background_gradient=(0.0, 1.0))
    assert "gradient" in repr(sim)


def test_body_history_after_the_state_is_set_anew():
    sim = channel()
    body = sim.add_geometry(lf.circle((2, 1), 0.4), spring=dict(mass=2000.0, stiffness=1000.0))
    sim.solver.run(10)
    sim.set_velocity((0.1, 0.0))
    sim.solver.run(5)
    h = sim.body_history(body)
    np.testing.assert_allclose(h["time"], np.arange(1, 6) * sim.units.dt)
    assert len(h["force"]) == 5


# ---- helpers -------------------------------------------------------------------------------------
def test_time_series_of_a_simulation():
    sim = channel()
    series = post.TimeSeries(sim, energy=sim.solver.kinetic_energy)
    series.run(20, every=5)
    assert list(series.time_step) == [5, 10, 15, 20]


def test_animation_leaves_masked_cells_blank():
    pytest.importorskip("matplotlib").use("Agg")
    from lattiflow import viz
    f = np.ma.array(np.arange(64.0).reshape(8, 8), mask=np.eye(8, dtype=bool))
    f.data[f.mask] = 99.0
    f[0, 1] = 5.0
    animation = viz.animate([f, f + 1.0])
    image = animation._fig.axes[0].images[0]
    assert np.ma.count_masked(image.get_array()) == 8
    assert image.get_clim()[1] < 99
    animation._draw_was_started = True


def test_ecs_refuses_the_convective_outlet():
    pytest.importorskip("scipy")
    from lattiflow.ecs import FlowMap
    sim = channel()
    sim.set_boundary("x-", "velocity", velocity=(0.5, 0.0))
    sim.set_boundary("x+", "outflow")
    with pytest.raises(NotImplementedError, match="outflow"):
        FlowMap(sim.solver)

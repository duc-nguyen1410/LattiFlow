"""Calls that must be refused, or must work again, after what was set before."""
import numpy as np
import pytest

import lattiflow as lf
from lattiflow import combinations as co
from lattiflow import ecs, shape

GRIDS = [pytest.param({}, id="regular"), pytest.param(dict(refine=[]), id="refined")]
CIRCLE = lf.circle(centre=(32.0, 32.0), radius=6.0)


def solver(**kw):
    return lf.Solver((64, 64), tau=0.8, device="cpu", **kw)


def simulation(**kw):
    return lf.Simulation(size=(1.0, 1.0), ref_length=1.0, cells=64, ref_velocity=1.0, viscosity=0.05, device="cpu", **kw)


@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("body", [dict(velocity=(0.01, 0.0)), dict(angular_velocity=1e-3),
                                  dict(spring=dict(mass_ratio=2.0, stiffness=1e-4)),
                                  dict(velocity=(0.01, 0.0), porosity=0.5, permeability=10.0)])
def test_ecs_refuses_a_body_that_moves(grid, body):
    s = solver(**grid)
    s.add_geometry(CIRCLE, **body)
    with pytest.raises(co.NotTogether, match="ecs: its state does not hold the place"):
        ecs.FlowMap(s)


@pytest.mark.parametrize("grid", GRIDS)
def test_ecs_accepts_a_body_that_stopped(grid):
    s = solver(**grid)
    body = s.add_geometry(CIRCLE, velocity=(0.01, 0.0))
    s.set_body_motion(body, velocity=(0.0, 0.0))
    f = ecs.FlowMap(s)
    x = f.state()
    assert np.array_equal(f(x, 3), f(x, 3))


@pytest.mark.parametrize("grid", GRIDS)
def test_ecs_refuses_a_source_of_the_time_and_takes_one_of_the_position(grid):
    for formula, timed in ((lambda t: t, True), (lambda x, t: x * t, True), (lambda x: x, False)):
        sim = simulation(**grid)
        sim.add_scalar(0.05)
        sim.set_scalar_source(0, field=lf.formula(formula))
        if timed:
            with pytest.raises(co.NotTogether, match="depends on time"):
                ecs.FlowMap(sim)
            sim.set_scalar_source(0)  # without the formula
        f = ecs.FlowMap(sim)
        x = f.state()
        assert np.array_equal(f(x, 3), f(x, 3))


@pytest.mark.parametrize("grid", GRIDS)
def test_set_geometry_would_remove_a_porous_shape(grid):
    sim = simulation(**grid)
    sim.add_geometry(lf.circle(centre=(0.5, 0.5), radius=0.2), porosity=0.5, permeability=1e-3)
    with pytest.raises(RuntimeError, match="before add_geometry"):
        sim.set_geometry(np.zeros(sim.shape, dtype=int))


@pytest.mark.parametrize("refine", [[], [((0.2, 0.2), (0.8, 0.8), 1)], "adaptive"])
def test_geometry_before_the_first_step(refine):
    """The shapes are in geometry() at once, as on the regular grid."""
    out = []
    for grid in ({}, dict(refine=refine)):
        sim = simulation(**grid)
        sim.add_geometry(lf.circle(centre=(0.5, 0.5), radius=0.2), porosity=0.5, permeability=1e-3)
        sim.add_geometry(lf.circle(centre=(0.15, 0.15), radius=0.1), method="staircase")
        out.append(sim.geometry())
        sim.set_velocity((0.1, 0.0))
        sim.run(steps=1)
        assert np.array_equal(sim.geometry(), out[-1]) and np.abs(sim.velocity()).max() > 0.05
    assert (out[0] > 0).sum() > 100 and np.array_equal(*out)


def test_motion_of_a_porous_shape_after_a_refused_call():
    s = solver()
    zone = s.add_geometry(CIRCLE, porosity=0.5, permeability=10.0)
    with pytest.raises(ValueError, match="components"):
        s.set_body_motion(zone, velocity=(0.01, 0.0, 1.0))
    s.set_body_motion(zone, velocity=(0.01, 0.0))
    s.set_uniform()
    s.run(10)
    np.testing.assert_allclose(s.body_displacement(zone), (0.1, 0.0), atol=1e-12)


def test_motion_of_a_porous_shape_at_rest_on_a_refined_grid():
    s = solver(refine=[])
    zone = s.add_geometry(CIRCLE, porosity=0.5, permeability=10.0)
    with pytest.raises(NotImplementedError, match="velocity= in add_geometry"):
        s.set_body_motion(zone, velocity=(0.01, 0.0))


def test_what_was_removed_no_longer_refuses():
    layer = np.full((64, 64), 0.01)
    s = solver(refine=[])
    assert s.num_levels == 1  # the blocks are there: the calls below do not wait for them
    s.set_brinkman(layer)
    with pytest.raises(co.NotTogether):
        s.set_sponge(layer)
    s.set_brinkman(0 * layer)
    s.set_sponge(layer)
    for kw in (dict(velocity=(0.01, 0.0)), dict(velocity=(0.01, 0.0), porosity=0.5, permeability=10.0)):
        s = solver()
        s.add_geometry(CIRCLE, **kw)
        with pytest.raises(co.NotTogether):
            s.set_sponge(layer)
        s.geometry = np.zeros((64, 64), dtype=np.uint8)
        s.set_sponge(layer)
        s.set_uniform()
        s.run(1)
    s = solver()
    zone = s.add_porous(0.5, 10.0)
    s.geometry = np.full((64, 64), zone, dtype=np.uint8)  # a zone of add_porous stays one
    with pytest.raises(co.NotTogether):
        s.set_rotation(0.01)


@pytest.mark.parametrize("change", ["diffusivity", "source", "force field", "viscosity", "sponge", "buoyancy"])
def test_the_reference_is_run_again_after_a_change_of_the_equations(change):
    """set_reference keeps the steps of the reference state: another equation needs new ones."""
    n, y = 32, np.arange(32) + 0.5
    s = lf.Solver((n, n), tau=0.8, device="cpu", precision="double")
    s.add_scalar(0.05)
    s.set_uniform(1.0, (0.0, 0.0))
    s.set_scalar(np.tile(1 + 0.5 * np.sin(2 * np.pi * y / n), (n, 1)))
    f = {k: s.populations(k) for k in (-1, 0)}
    for k in f:
        s.set_reference(f[k], k, tolerance=1.0)  # not steady: allowed here, it shows the equations
    for k in f:
        s.set_populations(0 * f[k], k)
    s.run(5)
    assert np.abs(s.populations(0)).max() < 1e-14
    {"diffusivity": lambda: s.set_scalar_diffusivity(0, 0.1), "source": lambda: s.set_scalar_source(0, rate=1e-3),
     "force field": lambda: s.set_body_force_field(np.full((2, n, n), 1e-5)), "buoyancy": lambda: s.set_buoyancy(0, 0.1),
     "viscosity": lambda: s.set_viscosity(lambda y: 0.05 + 0.001 * y),
     "sponge": lambda: s.set_sponge(np.full((n, n), 0.01), velocity=(0.01, 0.0))}[change]()
    if change == "buoyancy":
        s.gravity = (0.0, -1e-3)
        s.set_buoyancy(0, 0.2)
    for k in f:
        s.set_populations(0 * f[k], k)
    s.run(5)
    assert max(np.abs(s.populations(k)).max() for k in f) < 1e-14


def test_arguments_of_nusselt():
    s = lf.Solver((24, 14), tau=0.8, device="cpu", precision="double")
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0], ids[:, -1] = s.add_boundary("wall", scalar=[1.0]), s.add_boundary("wall", scalar=[0.0])
    s.geometry = ids
    s.add_scalar(0.1)
    s.set_scalar(np.tile(np.clip(1 - (np.arange(14) - 0.5) / 12, 0, 1), (24, 1)))
    s.run(1)
    assert s.nusselt()["wall"] == pytest.approx(1.0, abs=1e-6)
    assert s.nusselt(delta=-2.0)["wall"] == pytest.approx(-0.5, abs=1e-6)  # used as given
    with pytest.raises(ValueError, match="delta"):
        s.nusselt(delta=0.0)
    for height in (0.0, -3.0):
        with pytest.raises(ValueError, match="height"):
            s.nusselt(height=height)


def test_a_wall_under_shape_links_that_starts_to_move():
    """The shape step holds for walls at rest: update_boundary() asks that again."""
    s = lf.Solver((16, 16), tau=0.8, device="cpu", precision="double")
    wall = s.add_boundary("wall")
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    s.geometry = ids
    x = np.arange(16)
    shape.set_links(s, np.c_[x, np.ones(16, int)], np.full(16, 4), np.full(16, 0.3))
    s.body_force = (1e-5, 0.0)
    s.set_uniform()
    s.run(2)
    s.update_boundary(wall, "wall", velocity=(0.01, 0.0))
    with pytest.raises(ValueError, match="static wall"):
        s.run(1)


@pytest.mark.parametrize("first", ["brinkman", "planes"])
def test_the_compiled_solver_refuses_a_brinkman_field_with_a_rotation_per_plane(first):
    """The C++ interface has no table of combinations: the solver itself refuses the pair, in both orders."""
    s = lf.Solver((16, 16, 16), tau=0.8, device="cpu", refine=[])
    assert s.num_levels == 1
    calls = {"brinkman": lambda: s._c.set_brinkman(s._field(np.full(s.shape, 0.01), "alpha")),
             "planes": lambda: s._c.set_rotation_profile(s._plane_fn(np.full((16, 3), 1e-3)))}
    calls.pop(first)()
    with pytest.raises(RuntimeError, match="combined with"):
        calls.popitem()[1]()

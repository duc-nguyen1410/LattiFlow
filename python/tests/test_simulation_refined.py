"""A refined grid from the inputs of a uniform one: ``Solver(..., refine=...)``
and ``Simulation(..., refine=...)`` (docs/user-guide/grid-refinement.md).

The form tests: the same script without refinement boxes gives the result of
the uniform grid, and with boxes the result of the same case written by hand
on ``RefinedSolver`` with ``build()`` in lattice units. The differences are
measured in double precision on the CPU and are zero: the front ends convert
units and pass the inputs on. The values in the comments are those measured
when the tests were written."""
import warnings

import numpy as np
import pytest

import lattiflow
from lattiflow import runner
from lattiflow.units import UnitsWarning

BOXES = [((8, 8), (40, 24), 1), ((16, 10), (26, 22), 2)]    # level-0 cells of a 64 x 32 grid


# ---- Solver(..., refine=...) ---------------------------------------------------
def channel(refine, late_geometry=False):
    """A channel with an inlet, an outlet and a square body, written as for
    a uniform grid; ``refine`` is the only difference."""
    s = lattiflow.Solver((64, 32), tau=0.7, device="cpu", refine=refine)
    wall = s.add_boundary("wall")
    inlet = s.add_boundary("velocity", velocity=(0.05, 0.0))
    outlet = s.add_boundary("pressure")
    body = s.add_boundary("wall")
    ids = np.zeros((64, 32), np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    ids[0], ids[-1] = inlet, outlet
    ids[18:22, 14:18] = body
    if late_geometry:                       # read a result first, then give the geometry
        s.set_uniform(1.0, (0.05, 0.0))
        assert s.velocity().shape[0] == 2
    s.geometry = ids
    s.set_uniform(1.0, (0.05, 0.01))
    s.body_force = (1e-6, 0.0)
    return s, body, ids


def test_solver_without_boxes_is_the_uniform_solver():
    (u, bu, _), (r, br, _) = channel(None), channel([])
    assert type(u) is lattiflow.Solver and type(r) is lattiflow.RefinedSolver
    assert not isinstance(r, lattiflow.Solver)
    u.run(300), r.run(300)
    assert r.num_levels == 1 and r.velocity().shape == u.velocity().shape
    assert np.array_equal(r.geometry, u.geometry)
    assert np.abs(r.velocity() - u.velocity()).max() == 0.0       # measured 0
    assert np.abs(r.density() - u.density()).max() == 0.0         # measured 0
    # the force is a sum over the wall links, taken block by block: round-off
    print("force: uniform", u.boundary_force(bu)[0], "difference",
          r.boundary_force(br)[0] - u.boundary_force(bu)[0])
    assert np.allclose(r.boundary_force(br)[0], u.boundary_force(bu)[0], rtol=1e-12, atol=0)
    assert r.time_step == u.time_step == 300


def test_solver_with_boxes_is_the_refined_solver_built_by_hand():
    s, body, ids = channel(BOXES)
    assert "blocks not created yet" in repr(s)
    h = lattiflow.RefinedSolver((64, 32), tau=0.7, device="cpu")
    for kind, velocity in (("wall", (0, 0)), ("velocity", (0.05, 0.0)), ("pressure", (0, 0)),
                           ("wall", (0, 0))):
        h.add_boundary(kind, velocity=velocity)
    h.build(geometry=lambda x, y: ids[np.floor(x).astype(int), np.floor(y).astype(int)],
            refine=BOXES)
    h.set_uniform(1.0, (0.05, 0.01))
    h.body_force = (1e-6, 0.0)
    s.run(100), h.run(100)
    assert s.num_levels == h.num_levels == 3 and s.blocks == h.blocks
    assert "levels=3" in repr(s)
    for level in (None, 0, 1, 2):
        assert np.array_equal(s.velocity(level), h.velocity(level))
        assert np.array_equal(s.density(level), h.density(level))
    assert s.velocity().shape == (2, 256, 128)             # the uniform grid of the finest level
    assert np.array_equal(s.boundary_force(body)[0], h.boundary_force(body)[0])
    assert np.abs(s.boundary_force(body)[0]).max() > 1e-4


def test_solver_inputs_in_any_order_before_the_first_step():
    (a, ba, _), (b, bb, _) = channel(BOXES), channel(BOXES, late_geometry=True)
    a.run(50), b.run(50)
    assert np.array_equal(a.velocity(), b.velocity())
    assert np.array_equal(a.boundary_force(ba)[0], b.boundary_force(bb)[0])
    with pytest.raises(RuntimeError, match="setting the geometry is not available on a refined "
                                           "grid after the run has started"):
        b.geometry = np.zeros((64, 32), np.uint8)
    b.body_force = (0.0, 0.0)
    b.set_uniform(1.0, (0.0, 0.0))                          # the state may still be set
    assert np.abs(b.velocity(0)[:, 1:-1, 1:-1]).max() == 0.0


def test_solver_geometry_function_and_staircase_body():
    """The function form of the geometry, and a body as on Solver
    (add_geometry with method='staircase'): the cells of every level whose
    centre is inside."""
    def make(refine):
        s = lattiflow.Solver((64, 32), tau=0.7, device="cpu", refine=refine)
        wall = s.add_boundary("wall")
        if refine is None:
            ids = np.zeros((64, 32), np.uint8)
            ids[:, 0] = ids[:, -1] = wall
            s.geometry = ids
        else:
            s.geometry = lambda x, y: np.where((y < 1) | (y > 31), wall, 0)
        body = s.add_geometry(lattiflow.circle((22.3, 16.2), 3.5), method="staircase")
        s.body_force = (1e-5, 0.0)
        s.run(400)
        return s, body
    (u, bu), (r, br), (f, bf) = make(None), make([]), make(BOXES)
    assert np.array_equal(r.geometry, u.geometry) and (r.geometry == br).sum() > 30
    assert np.abs(r.velocity() - u.velocity()).max() == 0.0       # measured 0
    assert np.allclose(r.boundary_force(br)[0], u.boundary_force(bu)[0], rtol=1e-12, atol=1e-15)
    # refined: the same flow to the accuracy of the grids (drag within a few per cent)
    drag_u, drag_f = u.boundary_force(bu)[0][0], f.boundary_force(bf)[0][0]
    assert drag_f == pytest.approx(drag_u, rel=0.1)               # measured 3.5 % lower
    print("drag: uniform", drag_u, "refined", drag_f)
    with pytest.raises(ValueError, match="does not move"):
        lattiflow.Solver((32, 32), device="cpu", refine=[]).add_geometry(
            lattiflow.circle((16, 16), 4.0), method="staircase", velocity=(0.01, 0.0))


def channel_with_cylinder(refine, centre=(22.3, 16.2), radius=3.5, scale=1, **options):
    """A cylinder with the default method in a channel with walls one level-0
    cell thick, driven by a body force. scale: cells per level-0 cell."""
    n = scale
    s = lattiflow.Solver((64 * n, 32 * n), tau=0.5 + 0.2 * n, device="cpu", refine=refine)
    wall = s.add_boundary("wall")
    ids = np.zeros((64 * n, 32 * n), np.uint8)
    ids[:, :n] = ids[:, -n:] = wall
    s.geometry = ids
    body = s.add_geometry(lattiflow.circle(centre, radius), scale=n, **options)
    s.body_force = (1e-5 / n, 0.0)
    return s, body


def test_solver_interpolated_body():
    """add_geometry of a body at rest is the interpolated wall of Solver, with
    the same call: equal without boxes, and close to the uniform grid of the
    finest cell size with level 1 around the body."""
    for centre in ((22.3, 16.2), (22.3, 2.4)):      # the second one cuts the bottom wall
        (u, bu), (r, br) = channel_with_cylinder(None, centre), channel_with_cylinder([], centre)
        assert type(r) is lattiflow.RefinedSolver and br == bu
        u.run(400), r.run(400)
        assert np.array_equal(r.geometry, u.geometry) and (r.geometry == br).sum() > 20
        assert np.abs(r.velocity() - u.velocity()).max() == 0.0
        assert np.allclose(r.boundary_force(br, centre)[0], u.boundary_force(bu, centre)[0],
                           rtol=1e-12, atol=1e-15)
        assert r.boundary_force(br, centre)[1] == pytest.approx(u.boundary_force(bu, centre)[1],
                                                                rel=1e-10)
    named, b = channel_with_cylinder([], method="interpolated")       # the name of the default
    auto, _ = channel_with_cylinder([])
    stairs, _ = channel_with_cylinder([], method="staircase")
    for s in (named, auto, stairs):
        s.run(200)
    assert np.array_equal(named.velocity(), auto.velocity())
    assert np.abs(stairs.velocity() - auto.velocity()).max() > 1e-6

    (f, bf), (u, bu) = channel_with_cylinder(BOXES), channel_with_cylinder(None, scale=4)
    f.run(1000), u.run(4000)
    drag_f, drag_u = f.boundary_force(bf)[0][0], u.boundary_force(bu)[0][0] / 4
    print("drag, level-0 units: refined", drag_f, "uniform, fine", drag_u)
    assert f.num_levels == 3 and drag_f == pytest.approx(drag_u, rel=2e-2)
    assert (f._cell_ids() == bf).sum() == (u.geometry == bu).sum()


def test_solver_interpolated_body_errors():
    refine = [((8, 8), (40, 24), 1)]
    s = lattiflow.Solver((64, 32), tau=0.7, device="cpu", refine=refine)
    s.add_geometry(lattiflow.circle((48, 16), 4.0))               # across the edge of level 1
    with pytest.raises(RuntimeError, match=r"refinement interface near level-0 point \((4|3)"):
        s.run(1)
    s = lattiflow.Solver((64, 32), tau=0.7, device="cpu", refine=refine)
    s.add_geometry(lattiflow.circle((53.0, 16), 4.4))             # beside it, on level 0
    with pytest.raises(RuntimeError, match="interpolated wall of body 1 touches a refinement "
                                           "interface"):
        s.run(1)
    s = lattiflow.Solver((64, 32), tau=0.7, device="cpu", refine=refine)
    with pytest.raises(ValueError, match="a moving body needs"):
        s.add_geometry(lattiflow.circle((24, 16), 4.0), method="interpolated", velocity=(0.01, 0))
    assert not s._wall_shapes                                      # nothing kept of the failed call
    s.add_geometry(lattiflow.circle((24, 16), 4.0))
    s.run(1)
    with pytest.raises(RuntimeError, match="after the run has started"):
        s.add_geometry(lattiflow.circle((48, 16), 2.0))
    s = lattiflow.RefinedSolver((64, 32), tau=0.7, device="cpu")
    s.build()
    with pytest.raises(ValueError, match=r"must be added before build\(\)"):
        s.add_geometry(lattiflow.circle((24, 16), 4.0))
    s = lattiflow.Solver((64, 32), tau=0.7, device="cpu", refine=[])
    s.add_geometry(lattiflow.circle((24, 16), 4.0), offset=(100, 0))
    with pytest.raises(ValueError, match="covers no cell centre"):
        s.run(1)


def test_solver_interpolated_sphere():
    """The same call in 3D: equal to Solver without boxes; no force in a
    fluid at rest with level 1 around the sphere and level 0 elsewhere."""
    def make(refine):
        s = lattiflow.Solver((48,) * 3, tau=0.6, device="cpu", refine=refine)
        return s, s.add_geometry(lattiflow.sphere(), scale=4.3, offset=(24.2, 23.7, 24.1))
    (u, bu), (r, br), (f, bf) = make(None), make([]), make([((16, 16, 16), (32, 32, 32), 1)])
    assert f.num_levels == 2 and len(f.blocks) == 26 + 8
    f.run(5)
    assert np.abs(f.boundary_force(bf)[0]).max() < 1e-12
    for s in (u, r):
        s.body_force = (1e-5, 0, 0)
        s.run(40)
    assert np.array_equal(u.velocity(), r.velocity()) and np.array_equal(u.geometry, r.geometry)
    assert np.allclose(r.boundary_force(br)[0], u.boundary_force(bu)[0], rtol=0, atol=1e-12)


def test_solver_calls_missing_on_a_refined_grid_say_so():
    s = lattiflow.Solver((32, 32), tau=0.8, device="cpu", refine=[((8, 8), (24, 24), 1)])
    for call in ("set_fields", "set_tau", "populations", "set_populations", "vorticity",
                 "derived", "add_phase_field", "set_brinkman", "start_averaging",
                 "energy_spectrum", "set_scalar_diffusivity", "body_history", "hrr_sigma"):
        with pytest.raises(NotImplementedError,
                           match=f"Solver.{call} is not available on a refined grid yet"):
            getattr(s, call)
        assert not hasattr(s, call)
    with pytest.raises(AttributeError, match="has no attribute 'no_such_call'"):
        s.no_such_call
    with pytest.raises(NotImplementedError, match="spring.* is not available on a refined grid "
                                                  "yet"):
        s.add_geometry(lattiflow.circle((16, 16), 4.0), spring={"mass_ratio": 2.0})
    with pytest.raises(ValueError, match="HRR collision is not available"):
        lattiflow.Solver((32, 32), device="cpu", collision="hrr", refine=[])
    with pytest.raises(ValueError, match=r"shape \(40, 32\) must be a multiple of 16 on every "
                                         r"axis \(nearest: \(32, 32\)\)"):
        lattiflow.Solver((40, 32), device="cpu", refine=[])
    with pytest.raises(ValueError, match="refine must be a list of boxes"):
        lattiflow.Solver((32, 32), device="cpu", refine=[1])
    with pytest.raises(ValueError, match="level of a refine box"):
        lattiflow.Solver((32, 32), device="cpu", refine=[((0, 0), (8, 8), 0)])
    with pytest.raises(TypeError, match="block_size belongs to a refined grid"):
        lattiflow.Solver((32, 32), device="cpu", block_size=32)
    assert lattiflow.Solver((64, 64), device="cpu", refine=[], block_size=32).block_size == 32


def test_refined_solver_keeps_build_and_takes_an_id_array():
    """The existing calls are unchanged; build() also takes the id array of
    Solver.geometry, and `geometry = ...` before build() is used by it."""
    ids = np.zeros((32, 32), np.uint8)
    ids[:, 0] = ids[:, -1] = 1
    out = []
    for form in ("function", "array", "setter"):
        s = lattiflow.RefinedSolver((32, 32), tau=0.8, device="cpu")
        assert s.add_boundary("wall") == 1
        if form == "function":
            s.build(geometry=lambda x, y: ids[np.floor(x).astype(int), np.floor(y).astype(int)],
                    refine=[((0, 0), (32, 8), 1)])
        elif form == "array":
            s.build(geometry=ids, refine=[((0, 0), (32, 8), 1)])
        else:
            s.geometry = ids
            s.build(refine=[((0, 0), (32, 8), 1)])
        s.body_force = (1e-5, 0.0)
        s.run(100)
        out.append(s.velocity())
        assert np.array_equal(s.geometry, ids)
    assert np.array_equal(out[0], out[1]) and np.array_equal(out[0], out[2])
    assert np.abs(out[0]).max() > 1e-4
    with pytest.raises(RuntimeError, match="the refinement is static"):
        s.geometry = ids
    with pytest.raises(ValueError, match=r"geometry must have shape \(32, 32\)"):
        lattiflow.RefinedSolver((32, 32), device="cpu").build(geometry=np.zeros((4, 4), np.uint8))
    with pytest.raises(TypeError, match="not a boolean mask"):
        lattiflow.RefinedSolver((32, 32), device="cpu").build(geometry=ids > 0)


def test_solver_scalar_with_buoyancy_given_before_the_blocks_exist():
    def make(by_hand):
        if by_hand:
            s = lattiflow.RefinedSolver((32, 32), tau=0.8, device="cpu")
        else:
            s = lattiflow.Solver((32, 32), tau=0.8, device="cpu", refine=[((0, 0), (32, 8), 1)])
        hot = s.add_boundary("wall", scalar=1.0)
        cold = s.add_boundary("wall", scalar=0.0)
        ids = np.zeros((32, 32), np.uint8)
        ids[:, 0], ids[:, -1] = hot, cold
        if by_hand:
            s.build(geometry=ids, refine=[((0, 0), (32, 8), 1)])
        else:
            s.geometry = ids
        t = s.add_scalar(0.05, expansion=1.0, reference=0.5)
        s.gravity = (0.0, -1e-4)
        y = (np.indices((32, 32))[1] + 0.5) / 32
        s.set_scalar(1.0 - y + 0.05 * np.sin(np.arange(32) * np.pi / 16)[:, None], t)
        s.set_uniform(1.0, (0.0, 0.0))
        s.run(100)
        return s.scalar(t), s.velocity()
    (ta, ua), (tb, ub) = make(False), make(True)
    assert np.array_equal(ta, tb) and np.array_equal(ua, ub)
    assert np.abs(ua).max() > 1e-5 and ta.shape == (64, 64)


# ---- Simulation(..., refine=...) -----------------------------------------------
RE = 20.0
SI_BOXES = [((-1.0, -0.8), (2.0, 0.8), 1), ((-0.7, -0.7), (0.7, 0.7), 2)]
SQUARE = 0.515 * np.array([(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)])   # side 1.03 m


def cylinder(refine, cells=8, method="auto", **options):
    """The script of the first simulation (readme), with a square body."""
    sim = lattiflow.Simulation(x=(-2, 6), y=(-2, 2), length=1.0, cells=cells, velocity=1.0,
                               viscosity=1.0 / RE, density=1.2, periodic=(False, False),
                               device="cpu", refine=refine, **options)
    sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0))
    sim.set_boundary("x+", "pressure", pressure=0.0)
    sim.set_velocity((1.0, 0.05))
    body = sim.add_geometry(SQUARE, method=method)
    return sim, body


def test_simulation_without_boxes_is_the_uniform_simulation():
    """(a) refine=[] against no refine: the grid is filled up to whole blocks
    with boundary layers outside the domain, and nothing else differs."""
    (u, bu), (r, br) = cylinder(None), cylinder([])
    assert type(r.solver) is lattiflow.RefinedSolver and r.levels == u.levels == 1
    assert r.shape == u.shape == (64, 32)
    assert r.solver.shape == (80, 48) and r.origin == (8, 8) and u.origin == (1, 1)
    u.run(time=1.5), r.run(time=1.5)
    assert r.time == u.time == pytest.approx(1.5)
    assert np.abs(r.velocity() - u.velocity()).max() == 0.0        # measured 0
    assert np.abs(r.pressure() - u.pressure()).max() == 0.0        # measured 0
    assert np.abs(r.density() - u.density()).max() == 0.0
    # the force is a sum over the wall links, taken block by block: round-off
    print("force: uniform", u.force(bu), "difference", r.force(br) - u.force(bu))
    assert np.allclose(r.force(br), u.force(bu), rtol=1e-12, atol=0)     # measured 1.4e-14
    assert abs(u.force(bu)[0]) > 0.1
    assert all(np.array_equal(a, b) for a, b in zip(r.coordinates(), u.coordinates()))
    assert u.blocks == [] and len(r.blocks) == 15 and u.cell_size() == r.cell_size() == 0.125


def by_hand(steps):
    """The refined case of `cylinder` on RefinedSolver in lattice units, with
    the numbers worked out here: dx = 1/8 m, dt = 0.05 dx / U, grid 64 x 32
    plus boundary layers up to 80 x 48 (8 on each side)."""
    dx = 1.0 / 8
    nu = (1.0 / RE) * (0.05 * dx / 1.0) / dx**2
    h = lattiflow.RefinedSolver((80, 48), tau=0.5 + 3.0 * nu, device="cpu")
    wall = h.add_boundary("wall")
    inlet = h.add_boundary("velocity", velocity=(0.05, 0.0))
    outlet = h.add_boundary("pressure", density=1.0)
    body = h.add_boundary("wall")
    cx, cy, half = 8 + 2.0 / dx, 8 + 2.0 / dx, 0.515 / dx    # the origin of the domain: cell 8

    def geometry(x, y):
        ids = np.zeros(x.shape, np.uint8)
        ids[x < 8], ids[x > 72] = inlet, outlet
        ids[(y < 8) | (y > 40)] = wall
        ids[(abs(x - cx) < half) & (abs(y - cy) < half)] = body
        return ids

    h.build(geometry, refine=[((8 + 1.0 / dx, 8 + 1.2 / dx), (8 + 4.0 / dx, 8 + 2.8 / dx), 1),
                              ((8 + 1.3 / dx, 8 + 1.3 / dx), (8 + 2.7 / dx, 8 + 2.7 / dx), 2)])
    h.set_uniform(1.0, (0.05, 0.05 * 0.05))
    h.run(steps)
    return h, body


def test_simulation_with_boxes_is_the_refined_solver_in_lattice_units():
    """(b) and (c): the wrapper only converts units."""
    sim, body = cylinder(SI_BOXES, method="staircase")     # by_hand marks the cells
    sim.run(time=1.0)
    steps = sim.solver.time_step
    assert steps == 160 and sim.time == pytest.approx(1.0)
    h, hand_body = by_hand(steps)
    assert sim.solver.blocks == h.blocks and sim.solver.num_levels == h.num_levels == 3
    for level in (None, 0, 1, 2):          # bit for bit in lattice units
        assert np.array_equal(sim.solver.velocity(level), h.velocity(level))
        assert np.array_equal(sim.solver.density(level), h.density(level))
    f_lattice = h.boundary_force(hand_body)[0]
    assert np.array_equal(sim.solver.boundary_force(body)[0], f_lattice)

    # (c) results in the units of the inputs: the lattice values times the factors
    dx, dt, rho = 1.0 / 8, 0.05 / 8, 1.2
    assert sim.units.dx == dx and sim.units.dt == pytest.approx(dt, rel=1e-15)
    for level in (None, 0, 1, 2):
        lv = 2 if level is None else level
        cut = (slice(8 << lv, 72 << lv), slice(8 << lv, 40 << lv))
        u = sim.velocity() if level is None else sim.velocity(level=level)
        assert u.shape == (2, 64 << lv, 32 << lv)
        assert np.allclose(u, h.velocity(lv)[(slice(None),) + cut] * dx / dt, rtol=1e-14, atol=0)
        assert np.allclose(sim.density(level), h.density(lv)[cut] * rho, rtol=1e-14, atol=0)
        assert np.allclose(sim.pressure(level), (h.density(lv)[cut] - 1.0) / 3 * rho * dx**2 / dt**2,
                           rtol=1e-12, atol=1e-13)
        x, y = sim.coordinates(level)
        assert len(x) == 64 << lv and x[0] == pytest.approx(-2 + dx / 2**lv / 2)
        assert y[-1] == pytest.approx(2 - dx / 2**lv / 2)
        assert sim.cell_size(level) == dx / 2**lv
    # 2D: force per metre of depth, lattice force times rho dx^3 / dt^2
    assert np.allclose(sim.force(body), f_lattice * rho * dx**3 / dt**2, rtol=1e-14, atol=0)
    assert sim.force(body)[0] > 0.5                                 # a drag, N/m
    assert sim.tau(0) == sim.units.tau == h.tau(0) and sim.tau(2) == pytest.approx(h.tau(2))
    # the blocks in metres: level 2 covers the body, inside the box rounded outwards to blocks
    fine = [(lo, size) for level, lo, size in sim.blocks if level == 2]
    assert all(size == 0.5 for _, size in fine)
    assert min(lo[0] for lo, _ in fine) == -1.0 and max(lo[0] for lo, _ in fine) + 0.5 == 1.0


def test_simulation_interpolated_cylinder_on_the_fine_level():
    """The default body on a refined grid against the uniform grid of the
    finest cell size: the set-up of examples/cylinder_refined_si.py at
    Re = 100, mean drag from 3 to 15 D / U (the mean takes out the sound
    waves of the start)."""
    def run(cells, refine, method="auto"):
        sim = lattiflow.Simulation(x=(-5, 15), y=(-2.5, 2.5), length=1.0, cells=cells, velocity=1.0,
                                   viscosity=0.01, density=1.0, periodic=(False, False),
                                   device="cpu", refine=refine)
        sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0))
        sim.set_boundary("x+", "pressure", pressure=0.0)
        sim.set_velocity((1.0, 0.05))
        body = sim.add_geometry(lattiflow.circle((0.0, 0.0), 0.5), method=method)
        sim.run(time=3.0)
        drag = []
        for _ in range(120):
            sim.run(time=0.1)
            drag.append(2 * sim.force(body)[0])
        return np.mean(drag)
    boxes = [((-1.5, -1.5), (12.0, 1.5), 1)]
    uniform, refined, stairs = run(20, None), run(10, boxes), run(10, boxes, "staircase")
    print("mean Cd: uniform", uniform, "refined", refined, "refined, staircase", stairs)
    assert refined == pytest.approx(uniform, rel=1e-2)
    assert abs(refined - uniform) < 0.5 * abs(stairs - uniform)


def test_simulation_inputs_in_any_order_and_print():
    """print(sim) creates the blocks; bodies and boundaries given after it
    create them anew until the first step."""
    sim, body = cylinder(SI_BOXES)
    text = str(sim)
    assert "3 level(s)" in text and "on level 0, levels=3" in text
    assert "level 0: cell size 0.125 m (8 cells across length), time step 0.00625 s" in text
    assert "level 2: cell size 0.03125 m (32 cells across length), time step 0.0015625 s" in text
    assert "tau 0.56" in text and "within x=(-1, 1), y=(-1, 1) m" in text
    assert "boundary layers added outside the domain to fill whole blocks" in text
    assert "x: 7 below, 7 above; y: 7 below, 7 above" in text
    cells = sim.solver.num_cells
    other = lattiflow.Simulation(x=(-2, 6), y=(-2, 2), length=1.0, cells=8, velocity=1.0,
                                 viscosity=1.0 / RE, density=1.2, periodic=(False, False),
                                 device="cpu", refine=SI_BOXES)
    print(other)                                   # before anything else
    other.set_velocity((1.0, 0.05))
    other.velocity()
    other.set_boundary("x+", "pressure", pressure=0.0)
    other.set_boundary("x-", "velocity", velocity=(1.0, 0.0))
    other_body = other.add_geometry(SQUARE)
    sim.run(steps=40), other.run(steps=40)
    assert other.solver.num_cells == cells
    assert np.array_equal(sim.velocity(), other.velocity())
    assert np.allclose(sim.force(body), other.force(other_body), rtol=0, atol=0)
    assert str(cylinder(None)[0]) == repr(cylinder(None)[0])       # uniform: as before
    with pytest.raises(RuntimeError, match="not available on a refined grid after the run has "
                                           "started"):
        sim.add_geometry(SQUARE, offset=(3.0, 0.0))


def test_simulation_calls_missing_on_a_refined_grid_say_so():
    """(d) every call that a refined grid lacks names itself."""
    sim, _ = cylinder(SI_BOXES)
    t = sim.add_scalar(0.01)
    missing = "is not available on a refined grid yet"
    sim.set_sponge(np.zeros(sim.shape))   # sources and sponge layers exist on a refined grid
    sim.set_scalar_source(t, rate=1.0)
    with pytest.raises(NotImplementedError,
                       match=rf"Simulation.set_velocity with an array .* {missing}"):
        sim.set_velocity(np.zeros((2,) + sim.shape))
    for call in ("set_fields", "vorticity", "add_phase_field", "set_tau"):
        with pytest.raises(NotImplementedError, match=f"Solver.{call} {missing}"):
            getattr(sim.solver, call)
    with pytest.raises(ValueError, match="level must be an integer from 0 to 2"):
        sim.velocity(level=3)
    with pytest.raises(ValueError, match="level must be an integer from 0 to 0"):
        cylinder(None)[0].velocity(level=1)
    with pytest.raises(ValueError, match="lies outside the domain"):
        cylinder([((7.0, 0.0), (9.0, 1.0), 1)])
    with pytest.raises(ValueError, match=r"the periodic axis x has 20 cells of 0.1 m, not a "
                                         r"multiple of 16. Nearest size: 1.6 m \(16 cells\)"):
        lattiflow.Simulation(x=(0, 2), y=(0, 1), length=1.0, cells=10, velocity=1.0,
                             viscosity=0.1, density=1.0, periodic=(True, False), device="cpu",
                             refine=[])
    with pytest.raises(RuntimeError, match="set the boundaries before adding bodies"):
        sim.set_boundary("y-", "free_slip")


def test_simulation_checks_name_the_coarsest_and_the_finest_level():
    """(e) the warning of the constructor and lattiflow.check."""
    def make(viscosity, refine, **options):
        return lattiflow.Simulation(x=(0, 4), y=(0, 2), length=1.0, cells=16, velocity=1.0,
                                    viscosity=viscosity, density=1.0, periodic=(False, False),
                                    device="cpu", refine=refine, **options)
    fine = [((1.0, 0.5), (2.0, 1.5), 2)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        make(0.1, None), make(0.1, [])           # tau = 0.74: no warning
        assert make(0.1, fine).tau(2) == pytest.approx(1.46)    # below 2: no warning either
        with pytest.raises(UnitsWarning, match=r"tau = 2.42 on the finest level \(2; 0.98 on the "
                                               r"coarsest\) is above 2"):
            make(0.2, fine)
        with pytest.raises(UnitsWarning, match="closer to 0.5 than 0.51"):   # the coarsest level
            make(0.001, fine)
    with pytest.warns(UnitsWarning, match="on the finest level"):
        sim = make(0.2, fine)
    report = lattiflow.check(sim, steps=10)
    taus = [f for f in report if f.check == "tau"]
    assert len(taus) == 1 and taus[0].level == "warning" and taus[0].value == pytest.approx(2.42)
    updates = [f for f in report if f.check == "updates"]
    assert updates and updates[0].value == 10 * 16**2 * sum(2**b[0] for b in sim.solver.blocks)


def test_simulation_scalar_and_runner_on_a_refined_grid():
    """A buoyant scalar with a wall value, set from an array on the cells of
    level 0, against the uniform Simulation without boxes; the run manager
    with NumPy output on a refined grid."""
    def make(refine):
        sim = lattiflow.Simulation(x=(0, 2), y=(0, 1), length=1.0, cells=30, velocity=1.0,
                                   viscosity=0.02, density=1.0, periodic=(False, False),
                                   device="cpu", refine=refine)
        t = sim.add_scalar(0.02, buoyancy=(0.0, 1.0))
        sim.set_boundary("y-", "wall", scalar=1.0)
        sim.set_boundary("y+", "wall", scalar=0.0)
        x, y = np.meshgrid(*sim.coordinates(level=0), indexing="ij")
        sim.set_scalar(1.0 - y + 0.1 * np.sin(np.pi * x) * np.sin(np.pi * y), t)
        return sim, t
    (u, tu), (r, tr), (f, tf) = make(None), make([]), make([((0.0, 0.0), (2.0, 0.3), 1)])
    u.run(steps=100), r.run(steps=100)
    ds, dv = np.abs(r.scalar(tr) - u.scalar(tu)).max(), np.abs(r.velocity() - u.velocity()).max()
    print("no boxes against uniform: scalar", ds, "velocity", dv)
    assert ds < 1e-13 and dv < 1e-13                # round-off: measured 1.8e-15 and 1.0e-14
    assert np.abs(u.velocity()).max() > 1e-3
    run = runner.Runner(f, stop_time=100 * f.units.dt, progress=None)
    seen = []
    run.add_callback(lambda run: seen.append(f.time), runner.EveryTime(50 * f.units.dt))
    run.run()
    assert f.solver.time_step == 100 and len(seen) == 2
    assert f.scalar(tf).shape == (120, 60) and f.scalar(tf, level=0).shape == (60, 30)
    # level_map: which level covers each cell of the arrays (here the band y < 0.3, in whole blocks)
    owner = f.level_map()
    assert owner.shape == (120, 60) and set(np.unique(owner)) == {0, 1}
    y_fine = f.coordinates()[1]
    assert (owner[:, y_fine < 0.3] == 1).all() and (owner[:, y_fine > 0.6] == 0).all()
    assert f.level_map(level=0).shape == (60, 30)
    assert u.level_map().shape == (60, 30) and not u.level_map().any()
    # the same flow as the uniform grid, to the accuracy of the grids
    dt, du = np.abs(f.scalar(tf, level=0) - u.scalar(tu)).max(), \
        np.abs(f.velocity(level=0) - u.velocity()).max() / np.abs(u.velocity()).max()
    print("refined against uniform: scalar", dt, "velocity / max", du)
    assert dt < 0.01 and du < 0.15                  # measured 2.6e-4 and 0.069 (a weak start-up flow)

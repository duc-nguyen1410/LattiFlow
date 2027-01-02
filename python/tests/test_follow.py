"""Adaptive refinement, the levels follow the flow: ``RefinedSolver.set_adaptive_refinement`` and
``Simulation.set_adaptive_refinement`` (2D; 3D: test_follow_3d.py)."""
import numpy as np
import pytest

import lattiflow as lf
from lattiflow import runner

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
NX, NY = 96, 64
U = 0.05


def vortex(x, y, centre=(24.0, 32.0), radius=3.0, carried=U):
    """A vortex of the radius ``radius`` (level-0 cells), carried along x, in a periodic box."""
    dx, dy = x - centre[0], y - centre[1]
    dx, dy = (dx - NX * np.round(dx / NX)) / radius, (dy - NY * np.round(dy / NY)) / radius
    speed = U * np.exp((1 - dx**2 - dy**2) / 2)
    return carried - dy * speed, dx * speed


def solver(follow=(0.05, 2, 16), boxes=(), device="cpu", velocity=vortex, **kw):
    """``follow``: vorticity, max_level, every."""
    s = lf.Solver((NX, NY), tau=0.52, device=device, refine=list(boxes), **kw)
    if follow:
        s.set_adaptive_refinement(vorticity=follow[0], velocity=U, max_level=follow[1], every=follow[2])
    s.set_fields(1.0, velocity)
    return s


def wanted_level(s, limit, max_level):
    """The level that the rule wants in every cell of the finest grid, from the velocity there."""
    h = 0.5 ** max_level
    u = s.velocity(max_level)
    d = [(np.roll(u[1 - a], -1, a) - np.roll(u[1 - a], 1, a)) / (2 * h) for a in (0, 1)]
    size = np.abs(d[0] - d[1]) / U
    return sum((size * 2.0 ** -m > limit).astype(int) for m in range(max_level))


def channel(device="cpu", follow=(0.05, 2, 20), outlet="pressure", end=NX - 1, boxes=()):
    """Inlet, outlet (from x = ``end`` on) and free-slip sides; the solver and their ids."""
    s = lf.Solver((NX, NY), tau=0.52, device=device, refine=list(boxes))
    side, inlet = s.add_boundary("free_slip"), s.add_boundary("velocity", velocity=(U, 0.0))
    outlet = s.add_boundary(outlet)
    s.geometry = lambda x, y: np.where(x < 1, inlet, np.where(x > end, outlet,
                                                              np.where((y < 1) | (y > NY - 1), side, 0)))
    s.set_adaptive_refinement(vorticity=follow[0], velocity=U, max_level=follow[1], every=follow[2])
    return s, (side, inlet, outlet)


def spread(level, n):
    """The largest level up to ``n`` cells away along both axes."""
    for axis in (0, 1):
        level = np.max([np.roll(level, k, axis) for k in range(-n, n + 1)], axis=0)
    return level


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("every, carried", [(16, U), (160, 2 * U)])
def test_the_levels_are_where_the_vorticity_is(device, every, carried):
    """The vortex leaves the periodic box in a corner and comes in at the others; with the second
    pair it goes 16 cells between two checks."""
    s = solver((0.05, 2, every), device=device,
               velocity=lambda x, y: vortex(x, y, centre=(88.0, 61.0), carried=carried))
    for steps in (0, every, every - 1, 1, every - 1):  # after a check and just before the next
        s.run(steps)
        level, wanted = s.level_map(2), wanted_level(s, 0.055, 2)  # a little above the limit
        assert wanted.max() == 2
        assert (level >= wanted).all()
        if s.time_step % every == 0:  # one level-0 cell around it
            assert (level >= spread(wanted, 4)).all()
        x = (np.arange(4 * NX) + 0.5) / 4 - (88 + carried * s.time_step)  # from the vortex
        x -= NX * np.round(x / NX)
        assert (level[np.abs(x) > 36 + carried * every] == 0).all() and (level == 2).mean() < 0.4
    assert s._c.adaptive_report()["changes"] > 0


@pytest.mark.parametrize("device", DEVICES)
def test_no_level_without_vorticity(device):
    """A velocity with a large gradient but no curl, and a uniform flow through a channel with
    boundary cells at rest around it."""
    k = 2 * np.pi / 16
    s = solver(device=device, velocity=lambda x, y: (U * np.sin(k * x) * np.cos(k * y),
                                                     U * np.cos(k * x) * np.sin(k * y)))
    assert s.level_map().max() == 0
    s = channel(device)[0]
    s.set_uniform(1.0, (U, 0.0))
    s.run(40)
    assert s.level_map().max() == 0 and s._c.adaptive_report()["checks"] == 3


@pytest.mark.parametrize("outlet, end", [("pressure_extrapolated", NX - 1), ("outflow", NX - 1),
                                         ("zero_gradient", NX - 1), ("pressure_extrapolated", NX - 8)])
@pytest.mark.parametrize("fine", [0, 2])
def test_an_outlet_keeps_its_level(outlet, end, fine):
    """These outlets are not at the same place on every level (or keep values of their own): a
    change of the level there would be heard in the whole flow. So beside them the blocks are those
    of the start, on level 0 or as fine as a box of the user, while a vortex comes; it gets the
    level that can be beside them. The last case has several cells of the outlet, as Simulation,
    and the fluid ends at the face of a block."""
    s = channel(outlet=outlet, end=end, boxes=[((end - 4, 0), (end, NY), 2)] if fine else [])[0]
    s.set_fields(1.0, lambda x, y: vortex(x, y, centre=(75.0, 32.0)))
    for _ in range(3):
        level = s.level_map(2)
        assert (level[4 * end - 4:4 * end] == fine).all() and level[4 * 75, 4 * 32] == (2 if fine else 1)
        s.run(20)


def test_a_boundary_that_becomes_an_outlet_keeps_its_level():
    """As above, but the boundary gets its kind after the blocks were made."""
    s, (_, _, outlet) = channel(outlet="pressure")
    s.set_fields(1.0, lambda x, y: vortex(x, y, centre=(60.0, 32.0)))
    s.run(1)
    s.update_boundary(outlet, "pressure_extrapolated")
    for _ in range(12):
        s.run(40)
        assert (s.level_map(2)[4 * (NX - 1) - 4:4 * (NX - 1)] == 0).all()


@pytest.mark.parametrize("device", DEVICES)
def test_the_vorticity_beside_a_side(device):
    """A flow only in the first row of fluid cells: its velocity changes by U to the next row, the
    only neighbour in the fluid. In that row the change over both neighbours is half of it."""
    for limit, level in ((0.7, 1), (1.1, 0)):
        s = channel(device, (limit, 1, 20))[0]
        s.set_fields(1.0, lambda x, y: (np.where(y < 2, U, 0.0), 0 * x))
        assert s.level_map().max() == level


@pytest.mark.parametrize("device", DEVICES)
def test_a_vortex_that_leaves_at_one_end_comes_in_at_the_other(device):
    s = solver(device=device, velocity=lambda x, y: vortex(x, y, centre=(94.0, 62.0)))
    s.run(16)
    level = s.level_map(2)
    assert all(level[x, y] == 2 for x in (0, -1) for y in (0, -1))
    closed = lf.Solver((NX, NY), tau=0.52, device=device, refine=[])  # the same between walls
    wall = closed.add_boundary("free_slip")
    closed.geometry = lambda x, y: np.where((x < 1) | (x > NX - 1) | (y < 1) | (y > NY - 1), wall, 0)
    closed.set_adaptive_refinement(vorticity=0.05, velocity=U, max_level=2, every=16)
    closed.set_fields(1.0, lambda x, y: vortex(x, y, centre=(90.0, 58.0), carried=0.0))
    closed.run(16)
    level = closed.level_map(2)
    assert level[-1, -1] == 2 and max(level[0, 0], level[-1, 0], level[0, -1]) < 2


MODELS = {"bgk": {}, "trt": dict(collision="trt"), "mrt": dict(collision="mrt"), "hrr": dict(collision="hrr"),
          "les": dict(smagorinsky=0.1)}


@pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("model", MODELS)
def test_a_smaller_limit_gives_a_smaller_error(device, model):
    """The vortex goes through an eighth of the box: the error against the uniform fine grid. The
    density of the start balances the vortex, else the error would be that of its sound on level 0."""
    def density(x, y):
        dx, dy = x - 24.0, y - 32.0
        return 1 - 1.5 * U**2 * np.exp(1 - (dx**2 + dy**2) / 9.0)

    steps = int(NX / 8 / U)
    fine = lf.Solver((4 * NX, 4 * NY), tau=0.58, device=device, **MODELS[model])
    x, y = np.meshgrid((np.arange(4 * NX) + 0.5) / 4, (np.arange(4 * NY) + 0.5) / 4, indexing="ij")
    fine.set_fields(density(x, y), np.array(vortex(x, y)))
    fine.run(4 * steps)
    reference = fine.velocity().reshape(2, NX, 4, NY, 4).mean((2, 4))
    errors = []
    for limit in (None, 0.2, 0.05):
        s = solver(limit and (limit, 2, 16), device=device, **MODELS[model])
        s.set_fields(density, vortex)
        s.run(steps)
        errors.append(np.abs(s.velocity(0) - reference).max() / U)
        updates = s.mlups * 1e6 * s.run_seconds / steps
        print(f"limit {limit}: error {errors[-1]:.1e}, cell updates per step {updates:.0f}")
        assert updates < 0.3 * 16 * NX * NY * 4
    assert errors[2] < 0.1 * errors[1] < 0.01 * errors[0]  # measured 2.2e-2, 1.0e-3, 5.4e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision, block_size", [("single", 16), ("double", 32)])
def test_single_precision_and_larger_blocks(device, precision, block_size):
    """The flow is that of double precision with blocks of 16 cells."""
    if precision == "single" and not lf._core.single_precision_available():
        pytest.skip("single precision (configured without -DLATTIFLOW_SINGLE_PRECISION=ON)")
    if block_size not in lf._core.refined_block_sizes():
        pytest.skip(f"blocks of {block_size} cells (configured without them)")
    runs = [solver(device=device, **kw) for kw in ({}, dict(precision=precision, block_size=block_size))]
    for s in runs:
        s.run(400)
        assert s.num_levels == 3 and s._c.adaptive_report()["changes"] > 0
    difference = np.abs(runs[0].velocity(0) - runs[1].velocity(0)).max() / U
    print(f"largest difference of the velocity over U: {difference:.1e}")
    assert difference < 1e-3


@pytest.mark.parametrize("device", DEVICES)
def test_a_level_stays_below_the_limit(device):
    """A shear wave with the vorticity between half of the limit and the limit: level 1 is not
    made, but stays where it is."""
    k = 2 * np.pi / NY

    def wave(x, y):
        return U * np.sin(k * y), 0 * x

    top = k  # the largest |curl u| h / U on level 0
    assert solver((1.1 * top, 1, 8), device=device, velocity=wave).run(8).level_map(1).max() == 0
    s = solver((0.9 * top, 1, 8), device=device, velocity=wave).run(8)
    assert s.level_map(1).max() == 1
    s._c.set_adaptive_refinement(1.6 * top, U, 8, 1)
    s.run(8)
    assert s.level_map(1).max() == 1
    s._c.set_adaptive_refinement(2.2 * top, U, 8, 1)
    s.run(8)
    assert s.level_map(1).max() == 0


@pytest.mark.parametrize("device", DEVICES)
def test_pieces_of_a_run(device):
    """run() in pieces, run_probes and a restart from a file give the same numbers bit for bit."""
    at_once = solver(device=device)
    at_once.run(100)
    pieces = solver(device=device)
    for n in (10, 6, 1, 15, 40, 28):
        pieces.run(n)
    assert at_once.blocks == pieces.blocks
    assert np.array_equal(at_once.populations(), pieces.populations())
    points = [(120, 130), (200, 100)]  # cells of level 2
    probes = solver(device=device).run_probes(100, points, level=2, every=5)
    one, updates, done = solver(device=device), 0, 0.0
    for k in range(100):
        updates += sum(one.block_size**2 * 2**level for level, _, _ in one.blocks)
        one.run(1)
        done += one.mlups * 1e6 * one.run_seconds
        if k % 5 == 4:
            for name, value in one.probe(points, level=2).items():
                assert np.array_equal(probes[name][k // 5], value), name
    assert done == pytest.approx(updates, rel=1e-9)
    assert at_once.mlups * 1e6 * at_once.run_seconds == pytest.approx(updates, rel=1e-9)


def test_restart_from_a_file(tmp_path):
    a = solver()
    a.run(50)
    a.save_checkpoint(tmp_path / "flow")
    a.run(100)
    b = solver()
    b.load_checkpoint(tmp_path / "flow")
    assert b.time_step == 50
    b.run(100)
    assert a.blocks == b.blocks
    assert np.array_equal(a.populations(), b.populations())
    with pytest.raises(RuntimeError, match="follow the flow"):
        solver(follow=None).load_checkpoint(tmp_path / "flow")


def test_output_during_a_run(tmp_path):
    """Snapshots of the run manager while the blocks change: arrays on one grid, a VTK file per level."""
    s, blocks = solver(), []
    run = runner.Runner(s, stop_step=480)
    run.add_callback(lambda r: blocks.append(s.blocks), runner.EverySteps(160))
    run.add_output(runner.NpzSeries(tmp_path / "flow"), runner.EverySteps(160))
    run.add_output(lf.VtkSeries(tmp_path / "flow"), runner.EverySteps(160))
    run.run()
    assert blocks[0] != blocks[1] != blocks[2]
    data = runner.load_npz(tmp_path / "flow")
    assert data["velocity"].shape == (3, 2, 4 * NX, 4 * NY) and data["x"].shape == (4 * NX,)
    assert np.array_equal(data["velocity"][-1], s.velocity())
    for step, now in zip((160, 320, 480), blocks):
        assert len(list(tmp_path.glob(f"flow_*{step}/*.vti"))) == len({level for level, _, _ in now})


def test_hdf5_while_the_levels_come_and_go(tmp_path):
    """The snapshots of one file lie on one grid, also those without blocks on the finest level."""
    pytest.importorskip("h5py")
    s = solver()
    series = runner.H5Series(tmp_path / "flow")
    present = []
    for steps, velocity in ((40, vortex), (60, lambda x, y: (U + 0 * x, 0 * x)), (80, vortex)):
        s.set_fields(1.0, velocity)  # from step 0 again
        s.run(steps)
        series.write(s)
        present.append(s.level_map().max())
    assert present == [2, 0, 2]
    data = runner.load_h5(series.path)
    assert data["velocity"].shape == (3, 2, 4 * NX, 4 * NY)
    assert np.array_equal(data["velocity"][-1], s.velocity())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["staircase", "interpolated"])
def test_a_body_and_its_wake(device, method, tmp_path):
    """A cylinder in a channel: the finest level is around it all the time and follows its wake. New
    blocks change neither the mass nor the force on the body: the same step with and without them."""
    def make():
        s, _ = channel(device)
        body = s.add_geometry(lf.circle(centre=(24, 32), radius=4), method=method)
        s.set_uniform(1.0, (U, 0.0))
        return s, body

    s, body = make()
    at_body = (slice(4 * 18, 4 * 30), slice(4 * 26, 4 * 38))
    assert (s.level_map(2)[at_body] == 2).all()
    cells, changed = [s.num_cells], 0
    for _ in range(5):
        s.run(79)
        s.save_checkpoint(tmp_path / "flow")
        before = s.blocks
        s.run(1)  # the last one before a check
        assert (s.level_map(2)[at_body] == 2).all()
        cells.append(s.num_cells)
        if s.blocks != before:
            changed += 1
            same = make()[0]
            same.load_checkpoint(tmp_path / "flow")
            assert same.blocks == before
            same._c.set_adaptive_refinement(0.05, U, 10**6, 2)  # no check in this step
            same.run(1)
            assert same.blocks == before
            assert s.mass() == pytest.approx(same.mass(), rel=1e-14)
            assert np.allclose(s.boundary_force(body)[0], same.boundary_force(body)[0], rtol=0, atol=1e-14)
    assert changed > 0 and cells[-1] > cells[0]  # the wake
    assert np.isfinite(s.velocity()).all()


def test_initial_values_after_the_blocks_were_read():
    """The blocks of the start are those of the last initial values."""
    a, b = solver(), solver(velocity=lambda x, y: vortex(x, y, centre=(70.0, 20.0)))
    assert a.level_map().max() == 2 and a.blocks != b.blocks
    a.set_fields(1.0, lambda x, y: vortex(x, y, centre=(70.0, 20.0)))
    assert a.blocks == b.blocks and np.array_equal(a.populations(), b.populations())
    a.set_uniform(1.0, (U, 0.0))
    assert a.level_map().max() == 0
    assert a.num_levels == 3 and a.velocity().shape == (2, 4 * NX, 4 * NY)  # the grid stays


@pytest.mark.parametrize("device", DEVICES)
def test_an_inlet_profile_beside_new_blocks(device):
    """A channel that starts from rest: the blocks beside the inlet become finer during the run, and their
    boundary cells get the velocity from the function."""
    def profile(x, y):
        return 4 * U * (y - 1) * (NY - 1 - y) / (NY - 2)**2, 0 * y

    s = lf.Solver((NX, NY), tau=0.52, device=device, refine=[])
    wall, inlet = s.add_boundary("wall"), s.add_boundary("velocity", velocity=profile)
    outlet = s.add_boundary("pressure")
    s.geometry = lambda x, y: np.where(x < 1, inlet, np.where(x > NX - 1, outlet,
                                                              np.where((y < 1) | (y > NY - 1), wall, 0)))
    s.set_adaptive_refinement(vorticity=0.05, velocity=U, max_level=2, every=20)
    assert s.level_map().max() == 0
    s.run(1000)
    level = s.level_map(2)[4]                               # the first fluid cells of level 2
    y = (np.arange(4 * NY) + 0.5) / 4
    error = np.abs(s.velocity(2)[0, 4] - profile(0, y)[0])[4:-4].max() / U
    print("levels beside the inlet", np.bincount(level), "largest difference from the profile", error)
    assert level.max() == 2 and error < 0.05


@pytest.mark.parametrize("device", DEVICES)
def test_simulation(device):
    """The call in SI units is that of the solver in lattice units."""
    def channel(**options):
        sim = lf.Simulation(x=(-1.0, 3.0), y=(-1.0, 1.0), ref_length=0.5, cells=8, ref_velocity=2.0,
                            viscosity=0.01, density=1.0, periodic=(False, False), device=device, **options)
        sim.set_boundary("x-", "velocity", velocity=(2.0, 0.0))
        sim.set_boundary("x+", "pressure_extrapolated", pressure=0.0)
        for side in ("y-", "y+"):
            sim.set_boundary(side, "free_slip")
        sim.set_velocity((2.0, 0.1))
        return sim, sim.add_geometry(lf.circle(centre=(0.0, 0.0), radius=0.25))

    sim, body = channel(refine=[((2.9, -1.0), (3.0, 1.0), 2)])  # an outlet as fine as in the other run
    u = sim.units.lattice_velocity
    sim.set_adaptive_refinement(vorticity=0.1, max_level=2, every=20 * sim.units.dt)
    assert sim.levels == 3 and sim.solver._follow[:4] == (0.1, u, 20, 2)
    sim.run(steps=200)
    stay, stays = channel(refine=[((-1.0, -1.0), (3.0, 1.0), 2)])
    stay.run(steps=200)
    assert sim.velocity().shape == stay.velocity().shape
    assert sim.solver.num_cells < stay.solver.num_cells
    force, reference = np.array(sim.force(body)), np.array(stay.force(stays))
    print("drag and lift", force, "with level 2 everywhere", reference)
    assert np.abs(force - reference).max() < 0.05 * reference[0]  # measured 2.5 %, 1.25 D / U after the start
    assert "3 level(s)" in str(sim)

    default = channel(refine=[])[0]
    default.set_adaptive_refinement()
    assert default.solver._follow[:4] == (0.1, u, round(2 / u), 2)
    with pytest.raises(RuntimeError, match=r"refine=\[\]"):
        channel()[0].set_adaptive_refinement()

    short = channel(refine="adaptive")[0]                    # no boxes, and the call with its defaults
    assert short.levels == 3 and short.solver._follow == default.solver._follow
    for run in (short, default):
        run.run(steps=40)
    np.testing.assert_array_equal(short.velocity(), default.velocity())
    again = channel(refine="adaptive")[0]
    again.set_adaptive_refinement(max_level=1)               # a second call replaces the first
    assert again.levels == 2 and again.solver._follow[:4] == (0.1, u, round(2 / u), 1)
    with pytest.raises(ValueError, match='or "adaptive"'):
        channel(refine="auto")


def test_ecs_refuses():
    from lattiflow import ecs
    s = solver()
    with pytest.raises(NotImplementedError, match="adaptive refinement"):
        ecs.FlowMap(s)


REFUSED = [
    ("time averages", lambda s: s.start_averaging()),
]


@pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")
@pytest.mark.parametrize("order", ["before", "after"])
@pytest.mark.parametrize("name, add", REFUSED, ids=[r[0] for r in REFUSED])
def test_what_is_not_possible_yet(name, add, order):
    """The run stops at its start, whichever call came first."""
    s = lf.Solver((32, 32), device="cpu", refine=[])
    with pytest.raises(RuntimeError, match=f"{name}.*cannot be combined with adaptive refinement"):
        if order == "before":
            add(s)
        s.set_adaptive_refinement(vorticity=0.05, velocity=U)
        if order == "after":
            add(s)
        s.run(1)


def test_wrong_input():
    with pytest.raises(RuntimeError, match="refine="):
        lf.RefinedSolver((32, 32), device="cpu").set_adaptive_refinement(vorticity=0.05, velocity=U)
    with pytest.raises(ValueError, match="input of lattiflow.Simulation"):  # it knows the reference velocity
        lf.Solver((32, 32), device="cpu", refine="adaptive")
    for bad in (dict(vorticity=0.0), dict(velocity=-1.0), dict(every=0), dict(max_level=0), dict(max_level=8)):
        s = lf.Solver((32, 32), device="cpu", refine=[])
        with pytest.raises(ValueError):
            s.set_adaptive_refinement(**{"vorticity": 0.05, "velocity": U, **bad})
            s.run(1)
    s = solver()
    s.run(1)
    with pytest.raises(RuntimeError, match="after the run has started"):
        s.set_adaptive_refinement(vorticity=0.1, velocity=U)


def salt_layer(device, scheme="weno5", dim=2, length=4.0, **options):
    """A layer of salt with thin sides that a uniform flow carries along x, through the periodic ends."""
    sim = lf.Simulation((length,) + (1.0,) * (dim - 1), ref_length=1.0, cells=options.pop("cells", 16), ref_velocity=1.0, viscosity=0.01,
                        lattice_velocity=0.05, periodic=(True,) * dim, device=device, **options)
    S = sim.add_scalar(0.001, name="S", scheme=scheme)
    sim.set_velocity((1.0,) + (0.0,) * (dim - 1))
    sim.set_scalar(lambda *p: 0.5 * (np.tanh((p[0] - 1.0) / 0.05) - np.tanh((p[0] - 2.0) / 0.05)), S)
    return sim


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scheme, dim", [("weno5", 2), ("lattice", 2), ("weno5", 3)])
def test_the_levels_follow_a_scalar(scheme, dim, device):
    """No vorticity: only the change of the salt makes fine cells, at both sides of the layer and not between them."""
    sim = salt_layer(device, scheme, dim, length=8.0, refine=[])  # 8 blocks along x
    sim.set_adaptive_refinement(max_level=2, scalars={"S": 0.1})
    line = (slice(None),) + (0,) * (dim - 1)
    for time in (0.01, 0.7, 1.7):
        sim.run(time=time)
        S, level = sim.scalar("S")[line], sim.solver.level_map()[line]
        change = np.abs(np.roll(S, -4) - S)  # across one cell of level 0
        x = (np.arange(512) + 0.5) / 64
        away = np.min([np.abs((x - side - sim.time + 4) % 8 - 4) for side in (1.0, 2.0)], axis=0)
        assert (level[np.maximum(change, np.roll(change, 4)) > 0.12] >= 1).all()
        assert level.max() == 2 and (level[away < 0.03] == 2).all()
        assert (level[away > 0.45] == 0).any() and (level == 2).mean() < 0.6


@pytest.mark.parametrize("device", DEVICES)
def test_a_scalar_that_is_followed_is_as_with_fine_cells(device):
    def error(**options):
        follow = "refine" in options
        sim = salt_layer(device, **options)
        if follow:
            sim.set_adaptive_refinement(max_level=2, scalars={"S": 0.05})
        salt = sim.solver.total_scalar(0)
        sim.run(time=1.0)
        S = sim.scalar("S")[:, 0]
        if S.size < 256:
            S = S.repeat(4)
        assert sim.solver.total_scalar(0) == pytest.approx(salt, rel=1e-11)
        return S, (sim.solver.level_map() == 2).mean() if follow else 1
    (fine, _), (coarse, _), (found, share) = error(cells=64), error(cells=16), error(refine=[])
    print("rms difference to fine cells: followed", np.sqrt(((found - fine)**2).mean()), "coarse", np.sqrt(((coarse - fine)**2).mean()), "share of fine cells", share)
    assert np.sqrt(((found - fine)**2).mean()) < 0.1 * np.sqrt(((coarse - fine)**2).mean())
    assert share < 0.7


def test_errors_of_the_scalars_to_follow():
    sim = salt_layer("cpu", refine=[])
    with pytest.raises(KeyError, match="no field"):
        sim.set_adaptive_refinement(scalars={"T": 0.1})
    sim.set_adaptive_refinement(scalars={"S": 0.0})
    with pytest.raises(ValueError, match="must be > 0"):
        sim.run(steps=1)

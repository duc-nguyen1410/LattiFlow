"""Adaptive refinement with the shapes of ``add_geometry``: the blocks around a shape are on its level
(``max_level`` of ``add_geometry``; default: that of ``set_adaptive_refinement``) from the first step on, and
those around an immersed body that moves go with it (2D; 3D: test_follow_bodies_3d.py)."""
import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
NX, NY = 96, 64
U = 0.05
pytestmark = pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")


def box(device="cpu", follow=(1.0, 2, 16), boxes=(), **kw):
    """Fluid at rest between periodic sides. ``follow``: vorticity, max_level, every (None: fixed blocks)."""
    s = lf.Solver((NX, NY), tau=0.52, device=device, refine=list(boxes), **kw)
    if follow:
        s.set_adaptive_refinement(vorticity=follow[0], velocity=U, max_level=follow[1], every=follow[2])
    return s


def channel(device="cpu", follow=(0.05, 2, 20), boxes=(), outlet="pressure"):
    """Inlet, outlet and free-slip sides, as in test_follow.py."""
    s = lf.Solver((NX, NY), tau=0.52, device=device, refine=list(boxes))
    side, inlet = s.add_boundary("free_slip"), s.add_boundary("velocity", velocity=(U, 0.0))
    outlet = s.add_boundary(outlet)
    s.geometry = lambda x, y: np.where(x < 1, inlet, np.where(x > NX - 1, outlet,
                                                              np.where((y < 1) | (y > NY - 1), side, 0)))
    if follow:
        s.set_adaptive_refinement(vorticity=follow[0], velocity=U, max_level=follow[1], every=follow[2])
    return s


def levels_at(s, centre, half):
    """The levels of the blocks in the square of half width ``half`` (level-0 cells) around ``centre``, which
    may lie beyond an end of a periodic axis."""
    n = 2 ** (s.num_levels - 1)
    x, y = (np.arange(int(np.floor((c - half) * n)), int(np.ceil((c + half) * n))) for c in centre)
    return np.unique(s.level_map().take(x, 0, mode="wrap").take(y, 1, mode="wrap")).tolist()


def same_blocks(s):
    """The blocks of ``s`` as boxes of ``refine``: a solver with fixed blocks at the same places."""
    return [(lo, tuple(x + size for x in lo), level) for level, lo, size in s.blocks if level]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("x", [20.0, 80.0], ids=["inside", "across the periodic end"])
def test_the_blocks_go_with_a_body(device, x):
    """A cylinder goes 5 diameters through fluid at rest. Nothing but the body is given: the finest level is
    around it from the start and at every later time, and the blocks behind it become coarse again."""
    s = box(device)
    start, radius = (x, 30.0), 3.0
    body = s.add_geometry(lf.circle(start, radius), method="ibm", velocity=(U, 0.0))
    assert levels_at(s, start, radius + 1) == [2] and s.body_level(body) == 2
    assert s.level_map().min() == 0  # and only there
    mass, cells = s.mass(), [s.num_cells]
    for k in range(1, 9):
        s.run(80)  # 4 level-0 cells
        centre = s.body_position(body)
        assert centre == pytest.approx((start[0] + 4 * k, start[1]), abs=1e-9)
        assert levels_at(s, centre, radius + 1) == [2] and s.body_level(body) == 2
        cells.append(s.num_cells)
    print("cells", cells, "mass", s.mass() / mass - 1, s._c.adaptive_report())
    assert max(levels_at(s, start, radius)) < 2  # coarse again where it started
    assert max(cells) < 1.5 * cells[0]  # no trail of fine blocks
    # New blocks do not change the mass (the next test); what flows across the edges of the levels does, a
    # little, with fixed blocks too: measured -3.4e-6 here, and -1.4e-6 against -3.5e-7 with a fixed box over
    # 10 diameters.
    assert s.mass() == pytest.approx(mass, rel=1e-5)
    assert np.isfinite(s.velocity()).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("direction", [1.0, -1.0], ids=["forward", "backward"])
def test_a_body_may_go_round_a_periodic_axis_many_times(device, direction):
    """The centre of a body counts on beyond the ends of a periodic axis; its blocks are at its place in the
    box after three rounds too. The vorticity limit is so high that only the body asks for fine blocks."""
    s = lf.Solver((64, 32), tau=0.6, device=device, refine=[])
    s.set_adaptive_refinement(vorticity=50.0, velocity=0.1, max_level=1, every=32)
    start = (20.0, 16.0)
    body = s.add_geometry(lf.circle(start, 3.0), method="ibm", velocity=(0.1 * direction, 0.0))
    s.run(1)
    cells = s.num_cells
    for _ in range(8):
        s.run(250)
        assert levels_at(s, s.body_position(body), 4.0) == [1]
        assert s.num_cells <= 1.5 * cells
    assert s.body_position(body)[0] == pytest.approx(start[0] + direction * 200.1, abs=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("velocity", [None, (0.0, 0.02)], ids=["at rest", "moving"])
def test_new_blocks_change_neither_the_mass_nor_the_force(device, velocity, tmp_path):
    """A cylinder (IBM) in a channel, with the wake that the rule follows: the same step with and without
    the new blocks gives the same mass and the same force on the body, and so does the step after it,
    because every block that the markers of the body force is one that stays."""
    def make():
        s = channel(device)
        body = s.add_geometry(lf.circle((24, 32), 4), method="ibm", velocity=velocity)
        s.set_uniform(1.0, (U, 0.0))
        return s, body

    s, body = make()
    assert levels_at(s, (24, 32), 5) == [2]
    changed, worst = 0, 0.0
    for cycle in range(5):
        s.run(79 if cycle == 0 else 78)
        s.save_checkpoint(tmp_path / "flow")
        before = s.blocks
        s.run(1)  # the last one before a look
        new = s.blocks != before
        if new:
            changed += 1
            same, twin = make()
            same.load_checkpoint(tmp_path / "flow")
            assert same.blocks == before
            same._c.set_adaptive_refinement(0.05, U, 10**6, 2)  # no look in this step
            same.run(1)
            assert same.blocks == before
            assert s.mass() == pytest.approx(same.mass(), rel=1e-14)
            for a, b in zip(s.boundary_force(body), same.boundary_force(twin)):
                assert np.allclose(a, b, rtol=0, atol=1e-14)  # the sums of the step
        s.run(1)
        if new:
            same.run(1)
            assert np.array_equal(s.body_position(body), same.body_position(twin))
            a, b = s.boundary_force(body)[0], same.boundary_force(twin)[0]
            worst = max(worst, np.abs(a - b).max() / np.abs(b).max())
        assert levels_at(s, s.body_position(body), 5) == [2]
    print("changes", changed, "largest difference of the force one step later", worst)
    assert changed > 0 and worst < 1e-12


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["prescribed", "on springs"])
def test_pieces_of_a_run_and_a_restart(device, kind, tmp_path):
    """run() in pieces and a restart from a file in the middle give the same run, with a body that moves
    and turns, and with one on springs: the looks at the same steps, the same blocks, and the numbers to
    round-off (bit for bit with one thread: the forces of the markers on a cell are summed by the threads in
    the order in which they come, with fixed blocks too)."""
    def make():
        s = box(device, follow=(0.2, 2, 16))
        motion = dict(angular_velocity=0.002) if kind == "prescribed" else dict(
            spring=dict(mass_ratio=3.0, reduced_velocity=5.0, U=0.03, D=6.0, damping=0.02, dof="xy"))
        return s, s.add_geometry(lf.circle((30.3, 33.6), 3.0), method="ibm", velocity=(0.04, 0.02), **motion)

    def state(s, body):
        return [s.populations(), s.body_position(body), *s.boundary_force(body, (30, 30))]

    def same(one, other):
        assert one[0].blocks == other[0].blocks
        assert one[0]._c.adaptive_report()["checks"] == other[0]._c.adaptive_report()["checks"]
        for x, y in zip(state(*one), state(*other)):
            assert np.allclose(x, y, rtol=0, atol=1e-12)

    (once, a), (pieces, b) = make(), make()
    once.run(100)
    for n in (10, 6, 1, 15, 40, 28):
        pieces.run(n)
    same((once, a), (pieces, b))
    once.save_checkpoint(tmp_path / "flow")
    again, c = make()
    again.load_checkpoint(tmp_path / "flow")
    assert again.time_step == 100 and again.blocks == pieces.blocks
    assert np.allclose(again.body_position(c), pieces.body_position(b), rtol=0, atol=1e-12)
    looks = once._c.adaptive_report()["checks"], again._c.adaptive_report()["checks"]
    once.run(200)
    again.run(200)
    if kind == "prescribed":  # the blocks behind the body became coarse after the file was written
        assert once.blocks != pieces.blocks
    assert once.blocks == again.blocks
    assert once._c.adaptive_report()["checks"] - looks[0] == again._c.adaptive_report()["checks"] - looks[1]
    for x, y in zip(state(once, a), state(again, c)):
        assert np.allclose(x, y, rtol=0, atol=1e-12)
    if kind == "on springs":
        for key, value in once.body_history(a).items():
            assert np.allclose(value, again.body_history(c)[key], rtol=0, atol=1e-12), key


@pytest.mark.parametrize("method", ["ibm", "staircase", "interpolated"])
def test_each_shape_has_its_level(method):
    """No refined area is given. Two cylinders have the levels 1 and 3 where the rule has 2: right after the
    start the blocks around each are on its level, and the run is that of fixed blocks at the same places."""
    def bodies(s, **levels):
        a = s.add_geometry(lf.circle((24, 20), 3), method=method, **({"max_level": 1} if levels else {}))
        b = s.add_geometry(lf.circle((44, 44), 3), method=method, **({"max_level": 3} if levels else {}))
        s.set_uniform(1.0, (U, 0.0))
        return a, b

    s = channel(follow=(1e3, 2, 20))  # a limit that asks for nothing: the blocks are those of the shapes
    a, b = bodies(s, levels=True)
    assert s.num_levels == 4
    assert levels_at(s, (24, 20), 4) == [1] and levels_at(s, (44, 44), 4) == [3]
    assert levels_at(s, (80, 12), 4) == [0]
    if method == "ibm":
        assert (s.body_level(a), s.body_level(b)) == (1, 3)
    fixed = channel(follow=None, boxes=same_blocks(s))
    fa, fb = bodies(fixed)
    assert fixed.blocks == s.blocks
    worst = 0.0
    for _ in range(50):
        s.run(1)
        fixed.run(1)
        for mine, other in ((a, fa), (b, fb)):
            worst = max(worst, np.abs(s.boundary_force(mine)[0] - fixed.boundary_force(other)[0]).max())
    print("largest difference of a force to that with fixed blocks", worst)
    assert fixed.blocks == s.blocks and worst < 1e-13

    lower = channel(follow=(0.02, 2, 20))  # the rule would refine at the first body: its blocks stay on level 1
    a, b = bodies(lower, levels=True)
    lower.run(200)
    assert levels_at(lower, (24, 20), 4) == [1] and levels_at(lower, (44, 44), 4) == [3]
    assert 2 in lower.level_map()


@pytest.mark.parametrize("method", ["ibm", "staircase"])
def test_a_box_of_refine_at_a_shape(method):
    """A box that is coarser than the level of the shape is refined around the shape; a finer one gives a
    shape without ``max_level`` its level; a finer one and a ``max_level`` are an error that names both."""
    def make(level, **given):
        s = box(boxes=[((16, 16), (32, 48), level)])
        return s, s.add_geometry(lf.circle((30, 32), 3), method=method, **given)  # the box ends inside it

    s, body = make(1)
    assert levels_at(s, (30, 32), 4) == [2] and levels_at(s, (18, 18), 1) == [1]
    s.run(40)
    assert levels_at(s, (30, 32), 4) == [2] and levels_at(s, (18, 18), 1) == [1]
    s, body = make(3)
    assert s.num_levels == 4 and levels_at(s, (30, 32), 4) == [3]
    if method == "ibm":
        assert s.body_level(body) == 3
    s.run(40)
    assert levels_at(s, (30, 32), 4) == [3]
    s, body = make(3, max_level=3)
    assert levels_at(s, (30, 32), 4) == [3]
    s, body = make(3, max_level=2)
    with pytest.raises(ValueError, match="max_level=2, but it lies in a box of refine with level 3"):
        s.run(1)


def test_a_look_comes_earlier_for_a_faster_body():
    """The blocks are made for the velocity that the body has at a look. If it is faster afterwards, the next
    look comes before the body leaves them."""
    def run(first):
        s = box(follow=(1.0, 2, 128))
        body = s.add_geometry(lf.circle((20, 32), 3), method="ibm", velocity=(first, 0.0))
        s.run(1)
        s.set_body_motion(body, velocity=(0.1, 0.0))
        for _ in range(6):
            s.run(50)
            assert levels_at(s, s.body_position(body), 4) == [2]
        return s._c.adaptive_report()["checks"], s.body_position(body)[0]

    slow, x = run(0.0)  # 12.8 cells from one look to the next, and none were foreseen: a look at step 82
    assert x == pytest.approx(20 + 30, abs=1e-9)
    assert slow == run(0.1)[0] + 1


def test_an_oscillating_cylinder_as_in_a_fixed_box():
    """A cylinder that goes up and down across a stream: the force is that of a run with the finest level
    in a fixed box around its path."""
    period, amplitude = 200, 3.0
    w = 2 * np.pi / period

    def make(adaptive):
        s = channel(follow=(0.1, 2, 20) if adaptive else None, boxes=[] if adaptive else [((8, 8), (56, 56), 2)])
        body = s.add_geometry(lf.circle((24, 32), 4), method="ibm")
        s.set_uniform(1.0, (U, 0.0))
        return s, body

    (s, a), (fixed, b) = make(True), make(False)
    forces = []
    for k in range(2 * period):
        for run, body in ((s, a), (fixed, b)):
            run.set_body_motion(body, velocity=(0.0, amplitude * w * np.cos(w * (k + 0.5))))
            run.run(1)
        forces.append([s.boundary_force(a)[0], fixed.boundary_force(b)[0]])
        if k % 50 == 49:
            assert levels_at(s, s.body_position(a), 5) == [2]
    assert s.body_position(a) == pytest.approx(fixed.body_position(b), abs=1e-12)
    mine, other = np.array(forces)[period:].transpose(1, 0, 2)
    error = np.abs(mine - other).max(axis=0) / np.abs(other).max(axis=0)
    print("drag and lift: largest difference to the fixed box over a period", error,
          "cells", s.num_cells, "of", fixed.num_cells)
    assert s.num_cells < fixed.num_cells and error.max() < 0.05


def test_a_cylinder_on_springs_as_with_fixed_blocks():
    """A cylinder on a spring in a stream: its motion is that of a run with the finest level in a fixed box."""
    def make(adaptive):
        s = channel(follow=(0.1, 2, 20) if adaptive else None, boxes=[] if adaptive else [((8, 8), (56, 56), 2)])
        body = s.add_geometry(lf.circle((24, 32), 4), velocity=(0.0, 0.01),
                              spring=dict(mass_ratio=3.0, reduced_velocity=5.0, U=U, D=8.0, dof="xy"))
        s.set_uniform(1.0, (U, 0.0))
        return s, body

    (s, a), (fixed, b) = make(True), make(False)
    assert s.body_level(a) == fixed.body_level(b) == 2
    s.run(600)
    fixed.run(600)
    mine, other = s.body_history(a)["displacement"], fixed.body_history(b)["displacement"]
    assert mine.shape == other.shape == (600, 2)
    error = np.abs(mine - other).max(axis=0) / np.abs(other).max(axis=0)
    print("displacement along and across: largest", np.abs(other).max(axis=0), "difference to the fixed box",
          error, "looks", s._c.adaptive_report()["checks"])
    assert levels_at(s, s.body_position(a), 5) == [2]
    assert s.num_cells < fixed.num_cells and error.max() < 0.05


@pytest.mark.parametrize("device", DEVICES)
def test_simulation(device):
    """The call in SI units and without units: a body that moves as a function of time, with a level of its
    own, and nothing else given."""
    def make(length, speed, **options):
        sim = lf.Simulation(x=(-1.0 * length, 3.0 * length), y=(-1.0 * length, 1.0 * length),
                            ref_length=0.5 * length, cells=8, ref_velocity=speed,
                            viscosity=0.005 * speed * length, density=1.0, periodic=(False, False),
                            device=device, **options)
        sim.set_boundary("x-", "velocity", velocity=(speed, 0.0))
        sim.set_boundary("x+", "pressure", pressure=0.0)
        for side in ("y-", "y+"):
            sim.set_boundary(side, "free_slip")
        sim.set_velocity((speed, 0.0))
        return sim

    def moving(length, speed, **level):
        sim = make(length, speed, refine="adaptive")
        w = 2 * np.pi * speed / (4.0 * length)
        body = sim.add_geometry(lf.circle((0.03 * length, 0.02 * length), 0.25 * length), **level,
                                velocity=lambda t: (0.0, 0.2 * length * w * np.cos(w * t)))
        return sim, body

    def coefficients(sim, body, length, speed):  # force over rho U^2 D / 2
        return np.array(sim.force(body)) / (0.5 * 1.0 * speed**2 * 0.5 * length)

    sim, body = moving(1.0, 1.0, max_level=3)
    assert sim.levels == 4 and sim.solver.body_level(body) == 3
    assert sim.velocity().shape == (2, 8 * 64, 8 * 32)
    assert levels_at(sim.solver, sim.solver.body_position(body), 5) == [3]
    sim.run(steps=120)
    assert levels_at(sim.solver, sim.solver.body_position(body), 5) == [3]
    si, other = moving(0.02, 0.5, max_level=3)  # metres, metres per second
    si.run(steps=120)
    assert si.time == pytest.approx(sim.time * 0.02 / 0.5) and si.solver.blocks == sim.solver.blocks
    mine, reference = coefficients(si, other, 0.02, 0.5), coefficients(sim, body, 1.0, 1.0)
    print("drag and lift coefficient", reference, "in SI units", mine)
    assert np.abs(mine - reference).max() < 1e-6 * np.abs(reference).max()
    default, body = moving(1.0, 1.0)
    assert default.levels == 3 and default.solver.body_level(body) == 2

    with pytest.raises(ValueError, match='refine="adaptive"'):  # a regular grid
        make(1.0, 1.0).add_geometry(lf.circle((0.0, 0.0), 0.25), max_level=1)
    fixed = make(1.0, 1.0, refine=[((-0.5, -0.5), (0.5, 0.5), 1)])
    fixed.add_geometry(lf.circle((0.0, 0.0), 0.25), max_level=1)
    with pytest.raises(ValueError, match="set_adaptive_refinement"):  # fixed blocks: at the start of the run
        fixed.run(steps=1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision, block_size", [("single", 16), ("double", 32)])
def test_single_precision_and_larger_blocks(device, precision, block_size):
    """A cylinder that moves and one on springs. Single precision: the motion and the flow are those of double
    precision. Blocks of 32 cells are other blocks, so another discretisation: the motion is that of blocks of 16
    cells, and the flow is no farther from the run with the finest level everywhere (measured at 240 steps:
    9.6e-3 U against 2.7e-2 U for blocks of 16; the two differ by 2.0e-2 U, sound of the sudden start that
    crosses other level edges)."""
    if precision == "single" and not lf._core.single_precision_available():
        pytest.skip("single precision (configured without -DLATTIFLOW_SINGLE_PRECISION=ON)")
    if block_size not in lf._core.refined_block_sizes():
        pytest.skip(f"blocks of {block_size} cells (configured without them)")
    everywhere = dict(follow=None, boxes=[((0, 0), (NX, NY), 2)])
    runs = []
    for kw in ({}, dict(precision=precision, block_size=block_size)) + ((everywhere,) if block_size != 16 else ()):
        s = box(device, **{"follow": (0.2, 2, 16), **kw})
        a = s.add_geometry(lf.circle((24, 20), 3), method="ibm", velocity=(U, 0.01))
        b = s.add_geometry(lf.circle((60, 44), 3), velocity=(-0.02, 0.0),
                           spring=dict(mass_ratio=3.0, reduced_velocity=5.0, U=U, D=6.0, dof="xy"))
        s.run(240)
        assert levels_at(s, s.body_position(a), 4) == [2] and levels_at(s, s.body_position(b), 4) == [2]
        assert kw is everywhere or s._c.adaptive_report()["changes"] > 0
        runs.append((s.velocity(0), s.body_position(b), s.boundary_force(a)[0]))
    velocity, position, force = (np.abs(x - y).max() for x, y in zip(*runs[:2]))
    print(f"largest difference: velocity over U {velocity / U:.1e}, position of the body on springs "
          f"{position:.1e} cells, force {force / np.abs(runs[0][2]).max():.1e} of the largest")
    assert position < 1e-3
    if block_size == 16:
        assert velocity / U < 1e-2
    else:
        coarse, large = (np.abs(r[0] - runs[2][0]).max() / U for r in runs[:2])
        print(f"from the finest level everywhere: blocks of 16 cells {coarse:.1e} U, of {block_size} cells {large:.1e} U")
        assert large <= coarse


def test_a_porous_shape_is_refined_like_a_body():
    """On fixed blocks ``refine_near`` with the id of a porous zone gives the blocks of the same shape as a
    staircase body. With adaptive refinement a porous shape has its level like every shape."""
    square = np.array([(26.0, 30.0), (35.0, 30.0), (35.0, 39.0), (26.0, 39.0)])

    def blocks(add):
        s = lf.RefinedSolver((NX, NY), tau=0.6, device="cpu")
        id, geometry = add(s)
        s.build(geometry, refine_near={id: 2})
        return s.blocks

    def cells(s):
        zone = s.add_porous(0.5, 10.0)
        return zone, lambda x, y: np.where((x > 26) & (x < 35) & (y > 30) & (y < 39), zone, 0)

    wall = blocks(lambda s: (s.add_geometry(square, method="staircase"), None))
    assert max(level for level, _, _ in wall) == 2
    assert wall == blocks(lambda s: (s.add_geometry(square, porosity=0.5, permeability=10.0), None))
    assert wall == blocks(cells)
    with pytest.raises(ValueError, match="unregistered"):  # neither a boundary nor a porous zone
        blocks(lambda s: (200, None))

    s = box()
    zone = s.add_geometry(square, porosity=0.5, permeability=10.0, max_level=1)
    assert s._levels[zone][0] == 1 and s._levels[zone][3]
    # new blocks with porous zones are another task: this line goes when they work
    with pytest.raises(RuntimeError, match="set_adaptive_refinement.*not possible with porous zones"):
        s.run(1)


def test_wrong_input(tmp_path):
    circle = lf.circle((24, 32), 3)
    for bad in (-1, 8, 1.5, "2", True):
        with pytest.raises(ValueError, match="max_level is the level of the blocks around the shape"):
            box().add_geometry(circle, method="ibm", max_level=bad)
    s = box(follow=None)  # fixed blocks: at the start of the run
    s.add_geometry(circle, method="ibm", max_level=1)
    with pytest.raises(ValueError, match="set_adaptive_refinement"):
        s.run(1)
    with pytest.raises(ValueError, match="set_adaptive_refinement"):  # blocks of build(): at once
        lf.RefinedSolver((NX, NY), tau=0.52, device="cpu").add_geometry(circle, max_level=1)

    with pytest.raises(ValueError, match="regular grid.*set_adaptive_refinement"):  # the same input, named
        lf.Solver((NX, NY), tau=0.52, device="cpu").add_geometry(circle, max_level=1)

    s = box()  # two bodies with other levels, too close for the blocks between them
    s.add_geometry(lf.circle((24, 32), 3), method="ibm", max_level=1)
    s.add_geometry(lf.circle((34, 32), 3), method="ibm", max_level=3)
    with pytest.raises(ValueError, match="immersed body .* cannot all be on its level"):
        s.run(1)
    s = box()  # refine_near and max_level
    body = s.add_geometry(circle, method="staircase", max_level=1)
    with pytest.raises(ValueError, match="max_level=1, but refine_near gives it the level 2"):
        s.build(refine_near={body: 2})

    s = channel(outlet="outflow", follow=(1.0, 2, 16))  # the blocks beside this outlet stay on level 0
    body = s.add_geometry(lf.circle((56, 32), 3), method="ibm", velocity=(U, 0.0))
    s.set_uniform(1.0, (U, 0.0))
    s.run(100)
    assert levels_at(s, s.body_position(body), 4) == [2]
    with pytest.raises(RuntimeError, match=r"immersed body .*level-0 point \(.*beside an outlet"):
        s.run(400)
    assert s.body_position(body)[0] + 3 + 1 < 80  # stopped before the body was across two levels

    s = box()  # a body after the first step: the blocks of the start are made
    s.run(1)
    with pytest.raises(RuntimeError, match="after the run has started"):
        s.add_geometry(circle, method="ibm")
    s = box()  # another max_level than in the run that wrote the file
    s.add_geometry(circle, method="ibm", velocity=(U, 0.0))
    s.run(20)
    s.save_checkpoint(tmp_path / "flow")
    s = box()
    s.add_geometry(circle, method="ibm", velocity=(U, 0.0), max_level=1)
    with pytest.raises(RuntimeError):
        s.load_checkpoint(tmp_path / "flow")

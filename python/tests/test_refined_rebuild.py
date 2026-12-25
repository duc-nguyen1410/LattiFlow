"""New blocks during a run (prototype: 2D, flow only), here in a periodic box; with walls, inlets,
outlets and bodies in test_refined_rebuild_walls.py. There is no public call yet: the tests use
the compiled class, ``solver._c.rebuild(boxes)``."""
import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
N = 64  # level-0 cells per side: 4 x 4 blocks
CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])


def waves(x, y):
    """A mean flow with waves, free of divergence."""
    k = 2 * np.pi / N
    return 0.04 + 0.02 * np.sin(k * y) + 0.01 * np.sin(2 * k * y + 1), 0.03 + 0.02 * np.sin(k * x + 2)


def boxes_at(x, y, levels, size=20):
    """Level 1 in a square with the lower corner (x, y), level 2 inside it."""
    boxes = [((x, y), (x + size, y + size), 1)]
    if levels == 3:
        boxes.append(((x + 6, y + 6), (x + size - 6, y + size - 6), 2))
    return boxes


def solver(boxes, device="cpu", velocity=waves, **kw):
    s = lf.Solver((N, N), tau=0.6, device=device, refine=boxes, **kw)
    s.set_fields(1.0, velocity)
    return s


def rebuild(s, boxes, **kw):
    return s._c.rebuild([((*lo, 0.0), (*hi, 0.0), level) for lo, hi, level in boxes], **kw)


def sums(s):
    """Mass and momentum in level-0 cell volumes, from the stored populations."""
    f = s.populations().astype(np.longdouble).sum(axis=(0, 1)) / 4 ** (s.num_levels - 1)
    return np.array([f.sum(), (f * CX).sum(), (f * CY).sum()])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("levels", [2, 3])
@pytest.mark.parametrize("always", [False, True])
def test_the_same_boxes_change_nothing(device, levels, always):
    """Bit for bit the run without a rebuild. ``always``: every block goes to new arrays."""
    runs = []
    for again in (False, True):
        s = solver(boxes_at(16, 24, levels), device)
        for _ in range(5):
            s.run(3)
            if again:
                assert not rebuild(s, boxes_at(16, 24, levels), always=always)["changed"]
        s.run(3)
        runs.append([s.populations()] + [s.interface_records(L) for L in range(levels)])
    assert len(runs[0]) == levels + 1
    assert all(np.array_equal(a, b) for a, b in zip(*runs))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("levels", [2, 3])
def test_mass_and_momentum_are_kept(device, levels):
    """100 rebuilds with other blocks each time, in the middle of the flow."""
    s = solver(boxes_at(16, 24, levels), device)
    place = np.random.default_rng(1)
    changed, worst = 0, np.zeros(3)
    while changed < 100:
        s.run(1)
        before = sums(s)
        changed += rebuild(s, boxes_at(*place.uniform(0, N - 20, 2), levels))["changed"]
        worst = np.maximum(worst, np.abs(sums(s) - before) / before[0])
    print(f"largest change in one rebuild, over the mass: {worst}")
    assert worst.max() < 1e-14


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("levels", [2, 3])
def test_a_uniform_flow_stays_uniform(device, levels):
    s = solver(boxes_at(16, 24, levels), device, velocity=(0.05, 0.03))
    place = np.random.default_rng(2)
    for _ in range(50):
        s.run(2)
        rebuild(s, boxes_at(*place.uniform(0, N - 20, 2), levels))
    s.run(2)
    du = np.abs(s.velocity() - np.array([0.05, 0.03])[:, None, None]).max()
    drho = np.abs(s.density() - 1.0).max()
    print(f"velocity {du:.1e}, density {drho:.1e}")
    assert du < 1e-14 and drho < 1e-14


def vortices(x, y, t=0.0):
    """Decaying vortex array carried by (0.02, 0.01): exact solution at tau = 0.6."""
    k = 2 * np.pi / N
    d = 0.02 * np.exp(-(0.6 - 0.5) / 3 * k * k * t)
    return 0.02 + d * np.sin(k * (y - 0.01 * t) + 1), 0.01 + d * np.sin(k * (x - 0.02 * t) + 2)


def uniform(m, steps, device):
    """Velocity after ``steps`` level-0 steps on a uniform grid with m x m cells per level-0
    cell, as means over the level-0 cells."""
    s = lf.Solver((N * m, N * m), tau=0.5 + 0.1 * m, device=device)
    x = (np.arange(N * m) + 0.5) / m
    s.set_fields(1.0, np.array(vortices(*np.meshgrid(x, x, indexing="ij"))))
    s.run(steps * m)
    return s.velocity().reshape(2, N, m, N, m).mean(axis=(2, 4))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("levels", [2, 3])
def test_the_flow_goes_on(device, levels):
    """New blocks every 4 steps, measured against the uniform grid of cell size 1/4. Everywhere
    and nowhere in turn: not worse than the uniform level-0 grid. At random places: not worse
    than levels that stay in one place. A wrong cell, slope or stress in the transfer fails."""
    steps = 400
    fine = uniform(4, steps, device)
    place = np.random.default_rng(3)
    everywhere = [((0, 0), (N, N), levels - 1)]
    fixed = boxes_at(16, 24, levels)

    def difference(boxes):
        s = solver(boxes(0), device, velocity=vortices)
        s.run(4)
        for k in range(1, steps // 4):
            rebuild(s, boxes(k))
            s.run(4)
        return np.abs(s.velocity(0) - fine).max() / 0.02

    level0 = np.abs(uniform(1, steps, device) - fine).max() / 0.02
    in_turn = difference(lambda k: [] if k % 2 else everywhere)
    static = difference(lambda k: fixed)
    moving = difference(lambda k: boxes_at(*place.uniform(0, N - 20, 2), levels))
    print(f"level 0 {level0:.2e}, in turn {in_turn:.2e}, static {static:.2e}, moving {moving:.2e}")
    assert in_turn < level0
    assert moving < static


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("levels", [2, 3])
def test_a_rebuilt_grid_steps_like_a_new_one(device, levels):
    """Rebuilds leave the blocks in another order than build(). The same flow on a new grid with
    the same boxes gives the same numbers, bit for bit."""
    s = solver(boxes_at(16, 24, levels), device)
    place = np.random.default_rng(4)
    for size in (20, 40, 16, 50, 30, 18, 24):  # more and fewer blocks
        s.run(2)
        boxes = boxes_at(*place.uniform(0, N - size, 2), levels, size)
        rebuild(s, boxes)
    s.run(1)
    new = solver(boxes, device)
    assert sorted(s.blocks) == sorted(new.blocks)
    state = s.populations()
    for grid in (s, new):
        grid.set_populations(state)
        grid.run(5)
    assert np.array_equal(s.populations(), new.populations())
    for L in range(levels):
        records = [sorted(zip(map(tuple, g.interface_cells(L)), map(tuple, g.interface_records(L))))
                   for g in (s, new)]
        assert records[0] == records[1]


def test_the_arrays_are_kept():
    """Room for more blocks is made in the first two rebuilds (two sets of tables are used in
    turn); later ones with as many blocks use it."""
    s = solver(boxes_at(18, 18, 3))
    places = [(x, y) for x in (2, 18, 34) for y in (2, 18, 34)]
    grown = []
    for x, y in 3 * places:
        s.run(1)
        grown.append(rebuild(s, boxes_at(x, y, 3))["grown"])
    assert grown[0] and not any(grown[2:])


def test_tau_set_after_the_last_step():
    """The new blocks continue the last step: a tau for the steps to come changes nothing in them,
    and those steps use it."""
    states, runs = [], []
    for before in (True, False):
        s = solver(boxes_at(16, 24, 3))
        s.run(3)
        if before:
            s.set_tau(0.9)
        rebuild(s, boxes_at(40, 24, 3))
        states.append([s.populations()] + [s.interface_records(L) for L in range(3)])
        if not before:
            s.set_tau(0.9)
        s.run(3)
        runs.append(s.populations())
    assert all(np.array_equal(a, b) for a, b in zip(*states))
    assert np.array_equal(*runs)


def finer(a):
    """Values on cells half the size: with the slopes between the neighbours on both sides."""
    slopes = [(np.roll(a, -1, axis) - np.roll(a, 1, axis)) / 2 for axis in (0, 1)]
    out = a.repeat(2, 0).repeat(2, 1)
    side = np.array([-0.25, 0.25])
    out += np.tile(side, a.shape[0])[:, None] * slopes[0].repeat(2, 0).repeat(2, 1)
    return out + np.tile(side, a.shape[1]) * slopes[1].repeat(2, 0).repeat(2, 1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("jump", [1, 2])
def test_values_of_new_blocks(device, jump):
    """Finer blocks take density and momentum from the slopes of the coarser cells, also over two
    levels at once; coarser ones take the mean."""
    s = solver([], device)
    s.run(3)
    flow = [s.density(), *(s.density() * s.velocity())]
    rebuild(s, [((16, 16), (48, 48), jump)])
    n = 2 ** jump
    inside = (slice(16 * n, 48 * n),) * 2
    for a, b in zip(flow, [s.density(), *(s.density() * s.velocity())]):
        for _ in range(jump):
            a = finer(a)
        assert np.abs(a - b)[inside].max() < 1e-15
    s.run(1)
    flow = [s.density(), *(s.density() * s.velocity())]
    rebuild(s, [])
    for a, b in zip(flow, [s.density(), *(s.density() * s.velocity())]):
        assert np.abs(a.reshape(N, n, N, n).mean(axis=(1, 3)) - b).max() < 1e-15


CIRCLE = lf.circle(centre=(8, 8), radius=3)
REFUSED = [
    ("collision model", dict(collision="trt"), None),
    ("Smagorinsky", dict(smagorinsky=0.1), None),
    ("immersed bodies", {}, lambda s: s.add_geometry(CIRCLE, method="ibm")),
    ("porous zones", {}, lambda s: s.add_porous(0.5, 10.0)),
    ("scalars", {}, lambda s: s.add_scalar(0.01)),
    ("Brinkman", {}, lambda s: s.set_brinkman(np.full((32, 32), 0.01))),
    ("sponge", {}, lambda s: s.set_sponge(np.full((32, 32), 0.01))),
    ("force per cell", {}, lambda s: s.set_body_force_field(np.full((2, 32, 32), 1e-6))),
    ("a body force", {}, lambda s: setattr(s, "body_force", (1e-6, 0.0))),
    ("time averages", {}, lambda s: s.start_averaging()),
]


@pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")
@pytest.mark.parametrize("name, options, add", REFUSED, ids=[r[0] for r in REFUSED])
def test_what_is_not_possible_yet(name, options, add):
    boxes = [((16, 16), (32, 32), 1)]
    s = lf.Solver((32, 32), device="cpu", refine=boxes, **options)
    if add:
        add(s)
    s.run(2)
    with pytest.raises(RuntimeError, match=name):
        rebuild(s, boxes)


def test_not_in_3d():
    s = lf.Solver((32, 32, 32), device="cpu", refine=[((16, 16, 16), (32, 32, 32), 1)])
    s.run(1)
    with pytest.raises(RuntimeError, match="3D"):
        s._c.rebuild([])


def test_one_step_after_the_state_was_set(tmp_path):
    """New blocks get the state from the populations of the step before."""
    s = solver(boxes_at(16, 24, 2))
    other = boxes_at(40, 24, 2)

    def refused():
        with pytest.raises(RuntimeError, match="at least one step"):
            rebuild(s, other)

    assert s.num_levels == 2  # creates the blocks
    refused()
    s.run(3)
    s.save_checkpoint(tmp_path / "state")
    s.set_populations(s.populations())
    refused()
    s.run(1)
    s.load_checkpoint(tmp_path / "state")
    refused()
    s.set_fields(1.0, waves)
    refused()
    s.run(1)
    assert rebuild(s, [])["changed"] and s.num_levels == 1
    refused()
    s.run(1)
    assert rebuild(s, other)["changed"] and s.num_levels == 2

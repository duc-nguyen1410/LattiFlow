"""New blocks during a run in 3D, as test_refined_rebuild.py (periodic box) and
test_refined_rebuild_walls.py (walls, inlets, outlets, bodies at rest) check them in 2D, with the
compiled class, ``solver._c.rebuild(boxes)``."""
import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
LATTICES = ["D3Q19", "D3Q27"]
N = 32  # level-0 cells per side: 2 x 2 x 2 blocks
U = 0.05


def waves(x, y, z, t=0.0):
    """Sine waves in all directions (a flow with curl u = k u) carried by a mean flow: exact at tau = 0.6."""
    k = 2 * np.pi / N
    d = 0.015 * np.exp(-(0.6 - 0.5) / 3 * k * k * t)
    x, y, z = k * (x - 0.02 * t), k * (y - 0.01 * t), k * (z + 0.015 * t)
    return (0.02 + d * (np.sin(z) + np.cos(y)), 0.01 + d * (np.sin(x) + np.cos(z)),
            -0.015 + d * (np.sin(y) + np.cos(x)))


def boxes_at(corner, levels, size=14):
    """Level 1 in a cube with the lower corner ``corner``, level 2 inside it."""
    lo = np.asarray(corner, float)
    boxes = [(tuple(lo), tuple(lo + size), 1)]
    if levels == 3:
        boxes.append((tuple(lo + 5), tuple(lo + size - 5), 2))
    return boxes


def solver(boxes, device="cpu", velocity=waves, lattice="D3Q19", **kw):
    s = lf.Solver((N, N, N), lattice=lattice, tau=0.6, device=device, refine=boxes, **kw)
    s.set_fields(1.0, velocity)
    return s


def rebuild(s, boxes, **kw):
    return s._c.rebuild(boxes, **kw)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lattice", LATTICES)
@pytest.mark.parametrize("levels", [2, 3])
def test_the_same_boxes_change_nothing(device, lattice, levels):
    """Every block goes to new arrays: bit for bit the run without that."""
    runs = []
    for again in (False, True):
        s = solver(boxes_at((9, 9, 9), levels), device, lattice=lattice)
        for _ in range(3):
            s.run(2)
            if again:
                assert not rebuild(s, boxes_at((9, 9, 9), levels), always=True)["changed"]
        s.run(2)
        runs.append([s.populations()] + [s.interface_records(L) for L in range(levels)])
    assert all(np.array_equal(a, b) for a, b in zip(*runs))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lattice", LATTICES)
@pytest.mark.parametrize("levels, rebuilds", [(2, 30), (3, 5)])
def test_mass_and_momentum_are_kept(device, lattice, levels, rebuilds):
    """Other blocks each time, in the middle of the flow."""
    s = solver(boxes_at((9, 9, 9), levels), device, lattice=lattice)

    def sums():  # in cells of the finest level, over 8^(levels - 1) for level-0 cells
        rho, u = s.density(), s.velocity()
        both = np.array([rho.sum(dtype=np.longdouble), *(rho * u).sum(axis=(1, 2, 3), dtype=np.longdouble)])
        return both / 8 ** (s.num_levels - 1)

    place = np.random.default_rng(1)
    changed, worst = 0, np.zeros(4)
    while changed < rebuilds:
        s.run(1)
        before = sums()
        changed += rebuild(s, boxes_at(place.uniform(0, N - 14, 3), levels))["changed"]
        worst = np.maximum(worst, np.abs(sums() - before) / before[0])
    print(f"largest change in one rebuild, over the mass: {worst}")
    assert worst.max() < 1e-14


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lattice", LATTICES)
@pytest.mark.parametrize("levels, rebuilds", [(2, 30), (3, 10)])
def test_a_uniform_flow_stays_uniform(device, lattice, levels, rebuilds):
    flow = (0.05, 0.03, -0.02)
    s = solver(boxes_at((9, 9, 9), levels), device, flow, lattice)
    place = np.random.default_rng(2)
    for _ in range(rebuilds):
        s.run(1)
        rebuild(s, boxes_at(place.uniform(0, N - 14, 3), levels))
    s.run(1)
    du = np.abs(s.velocity() - np.array(flow)[:, None, None, None]).max()
    drho = np.abs(s.density() - 1.0).max()
    print(f"velocity {du:.1e}, density {drho:.1e}")
    assert du < 1e-14 and drho < 1e-14


def uniform(m, steps, device):
    """Velocity after ``steps`` level-0 steps on a uniform grid with m^3 cells per level-0 cell, as
    means over the level-0 cells."""
    s = lf.Solver((N * m,) * 3, tau=0.5 + 0.1 * m, device=device)
    x = (np.arange(N * m) + 0.5) / m
    s.set_fields(1.0, np.array(waves(*np.meshgrid(x, x, x, indexing="ij"))))
    s.run(steps * m)
    return s.velocity().reshape(3, N, m, N, m, N, m).mean(axis=(2, 4, 6))


@pytest.mark.parametrize("device", DEVICES)
def test_the_flow_goes_on(device):
    """New blocks every 4 steps, measured against the uniform grid of cell size 1/2: everywhere and
    nowhere in turn, and at random places. A wrong cell, slope or stress in the transfer fails."""
    steps = 120
    fine = uniform(2, steps, device)
    place = np.random.default_rng(3)
    everywhere = [((0, 0, 0), (N, N, N), 1)]

    def difference(boxes):
        s = solver(boxes(0), device)
        s.run(4)
        for k in range(1, steps // 4):
            rebuild(s, boxes(k))
            s.run(4)
        return rms(s.velocity(0) - fine)

    def rms(difference):
        return np.sqrt((difference**2).mean()) / 0.015

    level0 = rms(uniform(1, steps, device) - fine)
    in_turn = difference(lambda k: [] if k % 2 else everywhere)
    moving = difference(lambda k: boxes_at(place.uniform(0, N - 6, 3), 2, 6))
    print(f"level 0 {level0:.2e}, in turn {in_turn:.2e}, moving {moving:.2e}")
    assert in_turn < 0.4 * level0  # measured 0.34 and 0.90
    assert moving < level0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lattice", LATTICES)
@pytest.mark.parametrize("levels", [2, 3])
def test_a_rebuilt_grid_steps_like_a_new_one(device, lattice, levels):
    """The same flow on a new grid with the same boxes gives the same numbers, bit for bit."""
    s = solver(boxes_at((9, 9, 9), levels), device, lattice=lattice)
    place = np.random.default_rng(4)
    for size in (14, 24, 12, 18):  # more and fewer blocks
        s.run(1)
        boxes = boxes_at(place.uniform(0, N - size, 3), levels, size)
        rebuild(s, boxes)
    s.run(1)
    new = solver(boxes, device, lattice=lattice)
    assert sorted(s.blocks) == sorted(new.blocks)
    state = s.populations()
    for grid in (s, new):
        grid.set_populations(state)
        grid.run(3)
    assert np.array_equal(s.populations(), new.populations())
    for L in range(levels):
        records = [sorted(zip(map(tuple, g.interface_cells(L)), map(tuple, g.interface_records(L))))
                   for g in (s, new)]
        assert records[0] == records[1]


def finer(a):
    """Values on cells half the size: with the slopes between the neighbours on both sides."""
    out = a.repeat(2, 0).repeat(2, 1).repeat(2, 2)
    for axis in range(3):
        slope = (np.roll(a, -1, axis) - np.roll(a, 1, axis)) / 2
        side = np.tile([-0.25, 0.25], a.shape[axis]).reshape([-1 if k == axis else 1 for k in range(3)])
        out += side * slope.repeat(2, 0).repeat(2, 1).repeat(2, 2)
    return out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lattice", LATTICES)
@pytest.mark.parametrize("jump", [1, 2])
def test_values_of_new_blocks(device, lattice, jump):
    """Finer blocks take density and momentum from the slopes of the coarser cells, also over two
    levels at once; coarser ones take the mean."""
    s = solver([], device, lattice=lattice)
    s.run(3)
    flow = [s.density(), *(s.density() * s.velocity())]
    rebuild(s, [((16, 0, 16), (32, 16, 32), jump)])
    n = 2 ** jump
    inside = (slice(16 * n, 32 * n), slice(0, 16 * n), slice(16 * n, 32 * n))
    for a, b in zip(flow, [s.density(), *(s.density() * s.velocity())]):
        for _ in range(jump):
            a = finer(a)
        assert np.abs(a - b)[inside].max() < 1e-14
    s.run(1)
    flow = [s.density(), *(s.density() * s.velocity())]
    rebuild(s, [])
    for a, b in zip(flow, [s.density(), *(s.density() * s.velocity())]):
        assert np.abs(a.reshape(N, n, N, n, N, n).mean(axis=(1, 3, 5)) - b).max() < 1e-14


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_every_direction_is_treated_alike(axis):
    """The flow and the boxes with their axes in another order: the same flow in that order."""
    order = np.roll([0, 1, 2], axis)  # new axis k is the old axis order[k]
    back = np.argsort(order)
    place = np.random.default_rng(5)
    corners = place.uniform(0, N - 14, (6, 3))

    def turned(*x):
        u = waves(*[x[back[k]] for k in range(3)])
        return tuple(u[order[k]] for k in range(3))

    fields = []
    for velocity, turn in ((waves, [0, 1, 2]), (turned, order)):
        s = solver(boxes_at(corners[0][turn], 2), velocity=velocity)
        for corner in corners[1:]:
            s.run(2)
            rebuild(s, boxes_at(corner[turn], 2))
        s.run(2)
        fields.append(s.velocity())
    same = fields[1][back].transpose(0, *(1 + back))
    assert np.abs(same - fields[0]).max() < 1e-15


# Walls, inlets, outlets and bodies

NX, D = 64, 8
CX, C = 22.0, 16.3
BODY = [((12, 6, 6), (32, 26, 26), 1)]  # the finest level around the sphere, always there


def inflow(y, z):
    return 2.25 * U * (1 - ((y - N / 2) / (N / 2 - 1)) ** 2) * (1 - ((z - N / 2) / (N / 2 - 1)) ** 2)


def channel(boxes, device="cpu", body="staircase", walls="wall", outlet="pressure_extrapolated", profile=False,
            lattice="D3Q19"):
    """A sphere in a square channel, from the inlet at x = 1 to the outlet at x = NX - 1."""
    s = lf.RefinedSolver((NX, N, N), lattice=lattice, tau=0.55, device=device)
    side = s.add_boundary(walls)
    inlet = s.add_boundary("velocity", velocity=(lambda x, y, z: (inflow(y, z), 0 * y, 0 * y)) if profile
                           else (U, 0.0, 0.0))
    out = s.add_boundary(outlet)
    sphere = None
    if body == "staircase":
        sphere = s.add_boundary("wall")
    elif body is not None:
        sphere = s.add_geometry(lf.sphere(centre=(CX, C, C), radius=D / 2), method=body)

    def ids(x, y, z):
        g = np.zeros(x.shape, np.uint8)
        g[x < 1] = inlet
        g[x > NX - 1] = out
        g[(np.minimum(y, z) < 1) | (np.maximum(y, z) > N - 1)] = side
        if body == "staircase":
            g[(x - CX) ** 2 + (y - C) ** 2 + (z - C) ** 2 < (D / 2) ** 2] = sphere
        return g

    s.build(geometry=ids, refine=boxes)
    s.set_fields(1.0, lambda x, y, z: (inflow(y, z) if profile else U + 0 * x, 0 * x, 0 * x))
    return s, sphere


def somewhere(place):
    """The blocks at the sphere, and a box anywhere, every third time each over the inlet and over
    the outlet."""
    size = place.uniform(4, 24, 3)
    corner = np.array([place.choice([-4.0, NX - 8.0, place.uniform(-4, NX - 4)]), *place.uniform(-4, N - 4, 2)])
    return BODY + [(tuple(corner), tuple(corner + size), 1)]


CASES = [("staircase", "wall", "pressure_extrapolated", False, "D3Q19"),
         ("interpolated", "wall", "pressure_extrapolated", True, "D3Q19"),
         ("interpolated", "free_slip", "pressure", False, "D3Q27"),
         (None, "wall", "pressure", True, "D3Q19"), (None, "free_slip", "zero_gradient", False, "D3Q19")]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("body, walls, outlet, profile, lattice", CASES)
def test_a_rebuilt_channel_steps_like_a_new_one(device, body, walls, outlet, profile, lattice):
    """The ids, wall fractions and inlet velocities of the new blocks: the same flow on a grid built
    with the same boxes gives the same numbers, bit for bit."""
    s, sphere = channel(BODY, device, body, walls, outlet, profile, lattice)
    place = np.random.default_rng(1)
    for _ in range(9):
        s.run(2)
        boxes = somewhere(place)
        rebuild(s, boxes)
    s.run(1)
    new, _ = channel(boxes, device, body, walls, outlet, profile, lattice)
    assert s.blocks == new.blocks
    state = s.populations()
    solid = state[s._cell_ids() > 0]  # the start values, or the fluid at rest in new blocks
    assert np.abs(solid.sum(axis=-1) - 1).max() < 1e-14
    for grid in (s, new):
        grid.set_populations(state)
        grid.run(3)
    assert np.array_equal(s.populations(), new.populations())
    if sphere is not None:
        assert np.array_equal(np.hstack(s.boundary_force(sphere)), np.hstack(new.boundary_force(sphere)))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("walls", ["wall", "free_slip"])
def test_mass_is_kept_beside_walls(device, walls):
    """A vortex in a closed box: the mass changes by round-off (of the sum over all cells) in every rebuild."""
    s = lf.RefinedSolver((N, N, N), tau=0.55, device=device)
    side = s.add_boundary(walls)
    k = np.pi / (N - 2)
    s.build(geometry=lambda x, y, z: np.where((np.minimum(np.minimum(x, y), z) < 1)
                                              | (np.maximum(np.maximum(x, y), z) > N - 1), side, 0))
    s.set_fields(1.0, lambda x, y, z: (0.05 * np.sin(k * (x - 1)) * np.cos(k * (y - 1)) * np.sin(k * (z - 1)),
                                       -0.05 * np.cos(k * (x - 1)) * np.sin(k * (y - 1)) * np.sin(k * (z - 1)), 0 * x))
    place = np.random.default_rng(2)
    worst = changed = 0
    while changed < 20:
        s.run(1)
        before = s._c.total_mass()
        corner = place.uniform(-4, N - 8, 3)
        changed += rebuild(s, [(tuple(corner), tuple(corner + 10), int(place.integers(1, 3)))])["changed"]
        worst = np.maximum(worst, abs(s._c.total_mass() - before) / before)
    print(f"largest change in one rebuild, over the mass: {worst:.1e}")
    assert worst < 1e-13


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("faces", ["pressure_extrapolated", "outflow", "pressure", "zero_gradient", "free_slip"])
def test_a_uniform_flow_stays_uniform_at_boundaries(device, faces):
    """New blocks over an inlet and an outlet, or over free-slip sides, where the uniform flow is an
    exact solution (periodic along the other axes)."""
    s = lf.RefinedSolver((NX, N, N), tau=0.55, device=device)
    ends = [s.add_boundary("free_slip")] * 2 if faces == "free_slip" else \
        [s.add_boundary("velocity", velocity=(U, 0.0, 0.0)), s.add_boundary(faces)]

    def ids(x, y, z):
        a, n = (z, N) if faces == "free_slip" else (x, NX)
        return np.where(a < 1, ends[0], np.where(a > n - 1, ends[1], 0))

    s.build(geometry=ids)
    s.set_uniform(1.0, (U, 0.0, 0.0))
    place = np.random.default_rng(3)
    for _ in range(20):
        s.run(2)
        rebuild(s, somewhere(place)[1:])
    s.run(2)
    fluid = s._cell_ids() == 0
    u, rho = s.velocity()[:, fluid], s.density()[fluid]
    worst = np.max([np.abs(u[0] - U).max(), np.abs(u[1:]).max(), np.abs(rho - 1).max()])
    print(f"velocity {np.abs(u[0] - U).max():.1e} {np.abs(u[1:]).max():.1e}, density {np.abs(rho - 1).max():.1e}")
    assert worst < 1e-13


@pytest.mark.parametrize("beside", [(1, 17, 17), (33, 17, 17), (17, 1, 17), (17, 33, 17), (17, 17, 1), (17, 17, 33)])
def test_the_blocks_beside_an_interpolated_body_stay(beside):
    """A sphere inside one block, which stays: its last fluid cells before the next block have links
    to the sphere, and their neighbours in that block would change their level."""
    s = lf.RefinedSolver((48,) * 3, lattice="D3Q19", tau=0.53, device="cpu")
    s.add_geometry(lf.sphere(centre=(24.0,) * 3, radius=7.2), method="interpolated")
    s.build()
    s.set_uniform(1.0, (U, 0.0, 0.0))
    s.run(1)
    with pytest.raises(RuntimeError, match="interpolated wall"):
        rebuild(s, [(beside, tuple(a + 14 for a in beside), 1)])


@pytest.mark.parametrize("body", ["staircase", "interpolated"])
def test_the_blocks_at_a_body_stay(body):
    """Other levels at the sphere are refused, and the run goes on as if nothing was asked."""
    runs = []
    for again in (False, True):
        s, _ = channel(BODY, body=body)
        s.run(5)
        if again:
            with pytest.raises(RuntimeError, match=r"level-0 point \(\d+, \d+, \d+\)"):
                rebuild(s, [])
        s.run(5)
        runs.append(s.populations())
    assert np.array_equal(*runs)

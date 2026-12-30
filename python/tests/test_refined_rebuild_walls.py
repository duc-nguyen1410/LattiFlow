"""New blocks during a run beside walls, inlets, outlets and bodies at rest (2D), with
the compiled class, ``solver._c.rebuild(boxes)``, as in test_refined_rebuild.py."""
import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
NX, NY, D, U = 96, 48, 8, 0.06
CX, CY = 28.0, 24.5
BODY = [((16, 16), (40, 32), 2)]  # both levels around the cylinder, always there
WALLS = ["wall", "free_slip"]
OUTLETS = ["pressure_extrapolated", "outflow", "pressure", "zero_gradient"]


def channel(boxes, device="cpu", body="staircase", walls="wall", outlet="pressure_extrapolated",
            profile=False):
    """A cylinder between two walls, from the inlet at x = 1 to the outlet at x = NX - 1."""
    s = lf.RefinedSolver((NX, NY), tau=0.53, device=device)
    side = s.add_boundary(walls)
    inlet = s.add_boundary("velocity", velocity=(lambda x, y: (inflow(y), 0 * y)) if profile
                           else (U, 0.0))
    out = s.add_boundary(outlet)
    cylinder = None
    if body == "staircase":
        cylinder = s.add_boundary("wall")
    elif body is not None:
        cylinder = s.add_geometry(lf.circle(centre=(CX, CY), radius=D / 2), method=body)

    def ids(x, y):
        g = np.zeros(x.shape, np.uint8)
        g[x < 1] = inlet
        g[x > NX - 1] = out
        g[(y < 1) | (y > NY - 1)] = side
        if body == "staircase":
            g[(x - CX) ** 2 + (y - CY) ** 2 < (D / 2) ** 2] = cylinder
        return g

    s.build(geometry=ids, refine=boxes)
    s.set_fields(1.0, lambda x, y: (inflow(y) if profile else U + 0 * x, 0 * x))
    return s, cylinder


def inflow(y):
    return 1.5 * U * (1 - ((y - NY / 2) / (NY / 2 - 1)) ** 2)


def rebuild(s, boxes, **kw):
    return s._c.rebuild([((*lo, 0.0), (*hi, 0.0), level) for lo, hi, level in boxes], **kw)


def somewhere(place):
    """The blocks at the cylinder, and a box anywhere, every third time each over the inlet and
    over the outlet."""
    w, h = place.uniform(4, 40, 2)
    x, y = place.choice([-4.0, NX - 8.0, place.uniform(-4, NX - 4)]), place.uniform(-4, NY - 4)
    return BODY + [((x, y), (x + w, y + h), int(place.integers(1, 3)))]


CASES = [("staircase", "wall", "pressure_extrapolated", False),
         ("interpolated", "wall", "pressure_extrapolated", True),
         ("interpolated", "free_slip", "outflow", False),
         ("staircase", "free_slip", "outflow", True),
         (None, "wall", "pressure", True), (None, "free_slip", "zero_gradient", False)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("body, walls, outlet, profile", CASES)
def test_the_same_boxes_change_nothing(device, body, walls, outlet, profile):
    """Every block goes to new arrays: bit for bit the run without that, and the same force."""
    runs = []
    for again in (False, True):
        s, cylinder = channel(BODY + [((60, -1), (97, 20), 1)], device, body, walls, outlet, profile)
        for _ in range(4):
            s.run(5)
            if again:
                assert not rebuild(s, BODY + [((60, -1), (97, 20), 1)], always=True)["changed"]
        s.run(5)
        runs.append([s.populations()] + [s.interface_records(L) for L in range(3)])
        if cylinder is not None:
            runs[-1].append(np.hstack(s.boundary_force(cylinder)))
    assert all(np.array_equal(a, b) for a, b in zip(*runs))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("body, walls, outlet, profile", [c for c in CASES if c[2] != "outflow"])
def test_a_rebuilt_grid_steps_like_a_new_one(device, body, walls, outlet, profile):
    """The ids, wall fractions and inlet velocities of the new blocks: the same flow on a grid
    built with the same boxes gives the same numbers, bit for bit. (An outlet of kind "outflow"
    has values of its own that ``set_populations`` does not set on every level.)"""
    s, cylinder = channel(BODY, device, body, walls, outlet, profile)
    place = np.random.default_rng(1)
    for _ in range(12):
        s.run(3)
        boxes = somewhere(place)
        rebuild(s, boxes)
    s.run(1)
    new, _ = channel(boxes, device, body, walls, outlet, profile)
    assert s.blocks == new.blocks
    state = s.populations()
    solid = state[s._cell_ids() > 0]  # the start values, or the fluid at rest in new blocks
    assert solid.size == 0 or np.abs(solid.sum(axis=-1) - 1).max() < 1e-14
    for grid in (s, new):
        grid.set_populations(state)
        grid.run(5)
    assert np.array_equal(s.populations(), new.populations())
    if cylinder is not None:
        assert np.array_equal(np.hstack(s.boundary_force(cylinder)), np.hstack(new.boundary_force(cylinder)))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("walls", WALLS)
def test_mass_is_kept_beside_walls(device, walls):
    """A vortex in a closed box: the mass changes by round-off in every rebuild."""
    s = lf.RefinedSolver((48, 48), tau=0.55, device=device)
    side = s.add_boundary(walls)
    k = np.pi / 46
    s.build(geometry=lambda x, y: np.where((np.minimum(x, y) < 1) | (np.maximum(x, y) > 47), side, 0))
    s.set_fields(1.0, lambda x, y: (0.05 * np.sin(k * (x - 1)) * np.cos(k * (y - 1)),
                                    -0.05 * np.cos(k * (x - 1)) * np.sin(k * (y - 1))))
    place = np.random.default_rng(2)
    worst = changed = 0
    while changed < 40:
        s.run(1)
        before = s._c.total_mass()
        x, y = place.uniform(-4, 40, 2)
        changed += rebuild(s, [((x, y), (x + 16, y + 16), int(place.integers(1, 3)))])["changed"]
        worst = np.maximum(worst, abs(s._c.total_mass() - before) / before)
    print(f"largest change in one rebuild, over the mass: {worst:.1e}")
    assert worst < 1e-14


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("faces", OUTLETS + ["free_slip"])
def test_a_uniform_flow_stays_uniform(device, faces):
    """New blocks over an inlet and an outlet (periodic along y), or over free-slip sides
    (periodic along x), where the uniform flow is an exact solution."""
    s = lf.RefinedSolver((NX, NY), tau=0.55, device=device)
    ends = [s.add_boundary("free_slip")] * 2 if faces == "free_slip" else \
        [s.add_boundary("velocity", velocity=(U, 0.0)), s.add_boundary(faces)]

    def ids(x, y):
        a, n = (y, NY) if faces == "free_slip" else (x, NX)
        return np.where(a < 1, ends[0], np.where(a > n - 1, ends[1], 0))

    s.build(geometry=ids)
    s.set_uniform(1.0, (U, 0.0))
    place = np.random.default_rng(3)
    for _ in range(60):
        s.run(3)
        rebuild(s, somewhere(place)[1:])
    s.run(3)
    fluid = s._cell_ids() == 0
    u, rho = s.velocity()[:, fluid], s.density()[fluid]
    worst = np.max([np.abs(u[0] - U).max(), np.abs(u[1]).max(), np.abs(rho - 1).max()])
    print(f"velocity {np.abs(u[0] - U).max():.1e} {np.abs(u[1]).max():.1e}, density {np.abs(rho - 1).max():.1e}")
    assert worst < 1e-13


@pytest.mark.parametrize("body", ["staircase", "interpolated"])
def test_the_blocks_at_a_body_stay(body):
    """Boxes that would change the level at the cylinder are refused, and the run goes on."""
    runs = []
    for again in (False, True):
        s, cylinder = channel(BODY, body=body)
        s.run(10)
        for boxes in ([], [((16, 16), (40, 32), 1)], [((16, 16), (28, 32), 2)]):
            if again:
                with pytest.raises(RuntimeError, match="body|boundary|wall"):
                    rebuild(s, boxes)
        s.run(10)
        runs.append(s.populations())
    assert np.array_equal(*runs)


def test_the_blocks_beside_an_interpolated_body_stay():
    """A square that fills one block: only the blocks beside it, all fluid, read its walls."""
    a, b = 16.2, 31.8
    s = lf.RefinedSolver((NX, NY), tau=0.53, device="cpu")
    s.add_geometry(np.array([(a, a), (b, a), (b, b), (a, b)]), method="interpolated")
    s.build()
    s.set_uniform(1.0, (U, 0.0))
    s.run(1)
    with pytest.raises(RuntimeError, match="interpolated wall"):
        rebuild(s, [((33, 17), (47, 31), 1)])
    assert rebuild(s, [((49, 17), (63, 31), 1)])["changed"]


def test_a_wall_that_only_the_coarse_blocks_have():
    """Beside the new blocks of level 2 a wall is lower than on levels 0 and 1: the interpolation
    for their halo cells leaves out the wall cells of the new level-1 blocks."""
    s = lf.RefinedSolver((NX, NY), tau=0.55, device="cpu")
    wall = s.add_boundary("wall")
    s.build(geometry=lambda x, y: np.where((y < 0.8) & (x > 24), wall, 0))
    s.set_uniform(1.0, (0.0, 0.0))
    s.run(1)
    rebuild(s, [((17, 1), (23, 7), 2)])
    assert s.num_levels == 3
    s.run(5)
    assert np.abs(s.velocity()).max() < 1e-14

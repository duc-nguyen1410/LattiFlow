"""Adaptive refinement, the levels follow the flow, in 3D: ``RefinedSolver.set_adaptive_refinement`` and
``Simulation.set_adaptive_refinement``. What does not depend on the dimension (output, refused inputs)
is in test_follow.py."""
import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
SHAPE = (48, 32, 32)
U = 0.05


def distance(x, centre, n):
    """From ``centre``, in a periodic box of the length ``n``."""
    d = x - centre
    return d - n * np.round(d / n)


def column(axis, centre=(24.0, 16.0, 16.0), radius=3.0, carried=(U, 0.0, 0.0)):
    """A vortex with a straight axis along x, y or z, carried along, in the periodic box."""
    a, b = (axis + 1) % 3, (axis + 2) % 3

    def velocity(*x):
        da, db = (distance(x[k], centre[k], SHAPE[k]) / radius for k in (a, b))
        speed = U * np.exp((1 - da**2 - db**2) / 2)
        u = [c + 0 * x[0] for c in carried]
        u[a], u[b] = u[a] - db * speed, u[b] + da * speed
        return tuple(u)

    return velocity


def ring(x, y, z, centre=(24.0, 8.0, 8.0), radius=4.0):
    """A vortex ring that moves along x: u = curl A with A = U r exp(-(r^2 + x^2) / (2 radius^2)) around the x axis."""
    x, y, z = (distance(v, c, n) / radius for v, c, n in zip((x, y, z), centre, SHAPE))
    r2 = y**2 + z**2
    a = 1.2 * U * np.exp(-(r2 + x**2) / 2)
    return a * (2 - r2), a * x * y, a * x * z


def solver(follow=(0.05, 1, 16), boxes=(), device="cpu", velocity=ring, **kw):
    """``follow``: vorticity, max_level, every."""
    s = lf.Solver(SHAPE, tau=0.52, device=device, refine=list(boxes), **kw)
    if follow:
        s.set_adaptive_refinement(vorticity=follow[0], velocity=U, max_level=follow[1], every=follow[2])
    s.set_fields(1.0, velocity)
    return s


def wanted_level(s, limit, max_level):
    """The level that the rule wants in every cell of the finest grid, from the velocity there."""
    h = 0.5 ** max_level
    u = s.velocity(max_level)

    def slope(c, axis):
        return (np.roll(u[c], -1, axis) - np.roll(u[c], 1, axis)) / (2 * h)

    curl = [slope((a + 2) % 3, (a + 1) % 3) - slope((a + 1) % 3, (a + 2) % 3) for a in range(3)]
    size = np.sqrt(sum(w**2 for w in curl)) / U
    return sum((size * 2.0 ** -m > limit).astype(int) for m in range(max_level))


def spread(level, n):
    """The largest level up to ``n`` cells away along all axes."""
    for axis in range(3):
        level = np.max([np.roll(level, k, axis) for k in range(-n, n + 1)], axis=0)
    return level


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_the_levels_are_where_the_vorticity_is(device, axis):
    """A vortex along each axis, that leaves the periodic box at an edge and comes in at the others."""
    s = solver(device=device, velocity=column(axis, (45.0, 30.0, 30.0), carried=(U, 0.6 * U, 0.4 * U)))
    for steps in (0, 16, 15, 1, 15):  # after a check and just before the next
        s.run(steps)
        level, wanted = s.level_map(1), wanted_level(s, 0.055, 1)  # a little above the limit
        assert wanted.max() == 1 and (level >= wanted).all()
        if s.time_step % 16 == 0:  # one level-0 cell around it
            assert (level >= spread(wanted, 2)).all()
        assert axis == 0 or level.mean() < 0.8  # along x it touches all four rows of blocks
    assert s._c.adaptive_report()["changes"] > 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lattice", ["D3Q19", "D3Q27"])
def test_a_vortex_ring(device, lattice):
    """All components of the vorticity, two finer levels."""
    s = solver((0.2, 2, 16), device=device, lattice=lattice)
    for steps in (0, 16, 16):
        s.run(steps)
        level, wanted = s.level_map(2), wanted_level(s, 0.22, 2)
        assert wanted.max() == 2 and (level >= spread(wanted, 4)).all()
        assert (level == 2).mean() < 0.3
    assert s._c.adaptive_report()["changes"] > 0


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("wall", [False, True])
def test_the_margin_goes_on_at_the_other_end(axis, wall):
    """A vortex beside one end of the box: the cells around it that get its level too are beyond
    that end, so at the other one, but not with a wall between them."""
    s = lf.Solver(SHAPE, tau=0.52, device="cpu", refine=[])
    if wall:
        side = s.add_boundary("wall")
        s.geometry = lambda *x: np.where(x[axis] > SHAPE[axis] - 1, side, 0)
    s.set_adaptive_refinement(vorticity=0.05, velocity=U, max_level=1, every=16)
    centre = [16.0] * 3
    centre[axis] = 6.2
    s.set_fields(1.0, column((axis + 1) % 3, centre=centre, radius=2.0))
    level, wanted = (np.moveaxis(a, axis, 0) for a in (s.level_map(1), wanted_level(s, 0.05, 1)))
    assert level[0].max() == 1 and wanted[2 * 14:-4].max() == 0
    assert level[-1].max() == (0 if wall else 1)


def test_every_direction_is_treated_alike():
    """Vortices along x, y and z in a cube: the same blocks and velocities with the axes in another order."""
    n, fields, levels = 32, [], []
    for axis in range(3):
        def velocity(*x):
            a, b = (axis + 1) % 3, (axis + 2) % 3
            da, db = distance(x[a], 13.0, n) / 3, distance(x[b], 18.0, n) / 3
            speed = U * np.exp((1 - da**2 - db**2) / 2)
            u = [0 * x[0] for _ in range(3)]
            u[a], u[b] = U - db * speed, da * speed
            return tuple(u)

        s = lf.Solver((n, n, n), tau=0.52, device="cpu", refine=[])
        s.set_adaptive_refinement(vorticity=0.05, velocity=U, max_level=1, every=8)
        s.set_fields(1.0, velocity)
        s.run(40)
        order = [axis, (axis + 1) % 3, (axis + 2) % 3]
        fields.append(s.velocity()[order].transpose(0, *(1 + k for k in order)))
        levels.append(s.level_map().transpose(order))
    assert np.array_equal(levels[0], levels[1]) and np.array_equal(levels[0], levels[2])
    assert np.max([np.abs(fields[0] - f).max() for f in fields[1:]]) < 1e-14


@pytest.mark.parametrize("device", DEVICES)
def test_no_level_without_vorticity(device):
    """A velocity with large gradients but no curl."""
    k = 2 * np.pi / 16
    s = solver(device=device, velocity=lambda x, y, z: (
        U * np.sin(k * x) * np.cos(k * y) * np.cos(k * z), U * np.cos(k * x) * np.sin(k * y) * np.cos(k * z),
        U * np.cos(k * x) * np.cos(k * y) * np.sin(k * z)))
    assert s.level_map().max() == 0


@pytest.mark.parametrize("device", DEVICES)
def test_a_smaller_limit_gives_a_smaller_error(device):
    """The ring moves by about its own radius: the error against the uniform fine grid. With the limit
    0.5 only the block that holds the ring is refined."""
    steps = 120
    n = [2 * k for k in SHAPE]
    fine = lf.Solver(n, tau=0.54, device=device)
    fine.set_fields(1.0, np.array(ring(*np.meshgrid(*[(np.arange(k) + 0.5) / 2 for k in n], indexing="ij"))))
    fine.run(2 * steps)
    reference = fine.velocity().reshape(3, SHAPE[0], 2, SHAPE[1], 2, SHAPE[2], 2).mean((2, 4, 6))
    errors = []
    for limit in (None, 0.5, 0.05):
        s = solver(limit and (limit, 1, 16), device=device)
        s.run(steps)
        errors.append(np.abs(s.velocity(0) - reference).max() / U)
        print(f"limit {limit}: error {errors[-1]:.1e}, cells {s.num_cells} of {np.prod(n)}")
    assert errors[2] < 0.5 * errors[1] < 0.25 * errors[0]


@pytest.mark.parametrize("device", DEVICES)
def test_pieces_of_a_run(device, tmp_path):
    """run() in pieces and a restart from a file give the same numbers bit for bit."""
    at_once = solver(device=device)
    at_once.run(48)
    pieces = solver(device=device)
    for n in (10, 6, 9):
        pieces.run(n)
    pieces.save_checkpoint(tmp_path / "flow")
    again = solver(device=device)
    again.load_checkpoint(tmp_path / "flow")
    for s in (pieces, again):
        s.run(23)
        assert at_once.blocks == s.blocks
        assert np.array_equal(at_once.populations(), s.populations())


def channel(device="cpu", outlet="pressure", body=None, limit=0.1, boxes=()):
    """Inlet, outlet and free-slip sides, with a sphere."""
    s = lf.Solver((64, 32, 32), tau=0.53, device=device, refine=list(boxes))
    side, inlet = s.add_boundary("free_slip"), s.add_boundary("velocity", velocity=(U, 0.0, 0.0))
    outlet = s.add_boundary(outlet)
    s.geometry = lambda x, y, z: np.where(x < 1, inlet, np.where(x > 63, outlet, np.where(
        (np.minimum(y, z) < 1) | (np.maximum(y, z) > 31), side, 0)))
    s.set_adaptive_refinement(vorticity=limit, velocity=U, max_level=1, every=20)
    if body:  # its blocks end 5 cells behind it
        body = s.add_geometry(lf.sphere(centre=(23, 16, 16), radius=4), method=body)
    s.set_uniform(1.0, (U, 0.0, 0.0))
    return s, body


@pytest.mark.parametrize("outlet", ["pressure_extrapolated", "outflow", "zero_gradient"])
@pytest.mark.parametrize("fine", [0, 1])
def test_an_outlet_keeps_its_level(outlet, fine):
    """The blocks there are those of the start, on level 0 or as fine as a box of the user, while a
    vortex is on both sides of their face."""
    s = channel(outlet=outlet, boxes=[((60, 0, 0), (63, 32, 32), 1)] if fine else [])[0]
    s.set_fields(1.0, column(2, centre=(47.0, 16.0, 16.0)))
    for _ in range(3):
        level = s.level_map(1)
        assert (level[2 * 48:] == fine).all() and (level[2 * 32:2 * 48, 32] == 1).all()
        s.run(20)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["staircase", "interpolated"])
def test_a_body_and_its_wake(device, method, tmp_path):
    """A sphere in a channel: the finest level is around it all the time and follows its wake. New
    blocks change neither the mass nor the force on the body: the same step with and without them."""
    s, body = channel(device, body=method, limit=0.05)
    at_body = (slice(2 * 17, 2 * 29),) + 2 * (slice(2 * 10, 2 * 22),)
    cells, changed = [s.num_cells], 0
    for _ in range(4):
        s.run(19)
        s.save_checkpoint(tmp_path / "flow")
        before = s.blocks
        s.run(1)  # the last one before a check
        assert (s.level_map(1)[at_body] == 1).all()
        cells.append(s.num_cells)
        if s.blocks != before:
            changed += 1
            same = channel(device, body=method, limit=0.05)[0]
            same.load_checkpoint(tmp_path / "flow")
            assert same.blocks == before
            same._c.set_adaptive_refinement(0.05, U, 10**6, 1)  # no check in this step
            same.run(1)
            assert same.blocks == before
            assert s.mass() == pytest.approx(same.mass(), rel=1e-13)
            assert np.allclose(s.boundary_force(body)[0], same.boundary_force(body)[0], rtol=0, atol=1e-13)
    assert changed > 0 and cells[-1] > cells[0]  # the wake
    assert np.isfinite(s.velocity()).all()


@pytest.mark.parametrize("device", DEVICES)
def test_simulation(device):
    """The call in SI units is that of the solver in lattice units."""
    sim = lf.Simulation(x=(-1.0, 3.0), y=(-1.0, 1.0), z=(-1.0, 1.0), ref_length=0.5, cells=8, ref_velocity=2.0,
                        viscosity=0.02, density=1.0, periodic=(False, True, True), device=device, refine=[])
    sim.set_boundary("x-", "velocity", velocity=(2.0, 0.0, 0.0))
    sim.set_boundary("x+", "pressure", pressure=0.0)
    sim.set_velocity((2.0, 0.0, 0.0))
    body = sim.add_geometry(lf.sphere(centre=(0.0, 0.0, 0.0), radius=0.25))
    sim.set_adaptive_refinement(max_level=1)
    u = sim.units.lattice_velocity
    assert sim.levels == 2 and sim.solver._follow[:4] == (0.1, u, round(2 / u), 1)
    sim.run(steps=2 * round(2 / u))
    assert sim.solver._c.adaptive_report()["checks"] == 3
    assert sim.velocity().shape == (3, *(2 * n for n in sim.shape))
    assert sim.force(body)[0] > 0 and "2 level(s)" in str(sim)

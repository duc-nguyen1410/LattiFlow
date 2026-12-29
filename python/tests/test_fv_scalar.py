"""Finite-volume scalar with limited face values, add_scalar(..., scheme="fv"): MUSCL with the
van Albada limiter and two stages in time. What the method promises, on the regular grid and
across the level faces of a refined one, in 2D and 3D: a constant stays constant, sum(rho C) is
kept, second order for smooth waves, no value outside the bounds of the start, no hidden scale,
second order at walls with fixed values."""
import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
PRECISIONS = ["double"] + (["single"] if lf._core.single_precision_available() else [])
EPS = {"double": 2.0**-52, "single": 2.0**-23}      # spacing of the numbers beside 1

every_device = pytest.mark.parametrize("device", DEVICES)
every_precision = pytest.mark.parametrize("precision", PRECISIONS)
every_dim = pytest.mark.parametrize("dim", [2, 3])
every_grid = pytest.mark.parametrize("grid", ["regular", "refined"])


def _solver(grid, shape, box, **options):
    """The regular grid, or one with cells of half the size in the box (lo, hi)."""
    return lf.Solver(shape, refine=[(*box, 1)] if grid == "refined" else None, **options)


def _cells(shape):
    """Coordinates of the cell centres, in cells."""
    return np.meshgrid(*[np.arange(n) + 0.5 for n in shape], indexing="ij")


def _on(s, f):
    """The function f(x, y[, z]) in the form that the solver takes for a field."""
    return f if isinstance(s, lf.RefinedSolver) else f(*_cells(s.shape))


def _values(s, i):
    """Scalar i in the fluid cells of every level."""
    c, fluid = s.scalar(i), s.geometry == 0
    for a in range(c.ndim):
        fluid = fluid.repeat(c.shape[a] // fluid.shape[a], a)
    return c[fluid]


def _outside(s, i):
    """How far the values leave [0, 1]."""
    c = _values(s, i)
    return np.max([c.max() - 1, -c.min(), 0.0])      # NaN stays NaN: max(0.0, nan) is 0.0


def _waves(shape, seed, amplitude):
    """A smooth periodic field: four long waves in random directions."""
    rng = np.random.default_rng(seed)
    waves = [(rng.integers(-2, 3, len(shape)), rng.random()) for _ in range(4)]
    return lambda *x: amplitude / 4 * sum(
        np.sin(2 * np.pi * (sum(k * c / n for k, c, n in zip(ks, x, shape)) + phase)) for ks, phase in waves)


def _mixing_flow(grid, dim, device, precision, walls):
    """Unsteady flow with density waves; walls: insulated ones on two sides and a block. The
    refined cells fill an island, so that level faces of every direction and corners occur."""
    shape = {2: (48, 48), 3: (32, 32, 32)}[dim]
    s = _solver(grid, shape, ((16, 16, 0)[:dim], (32, 32, 16)[:dim]), tau=0.55, device=device,
                precision=precision)
    if walls:
        ids = np.zeros(shape, np.uint8)
        ids[:, 0] = ids[:, -1] = ids[6:12, 10:20] = s.add_boundary("wall")
        s.geometry = ids
    rho, u = _waves(shape, 1, 0.04), [_waves(shape, 2 + a, 0.1) for a in range(dim)]
    s.set_fields(_on(s, lambda *x: 1 + rho(*x)), _on(s, lambda *x: np.stack([f(*x) for f in u])))
    return s


@pytest.mark.parametrize("dim, walls", [(2, False), (2, True), (3, True)])
@every_precision
@every_device
@every_grid
def test_constant_stays_constant(grid, dim, walls, device, precision):
    s = _mixing_flow(grid, dim, device, precision, walls)
    i = s.add_scalar(1e-3, scheme="fv")
    s.set_scalar(0.7, i)
    s.run({2: 500, 3: 80}[dim])
    error = np.abs(_values(s, i) - 0.7).max()
    print(f"largest change {error / EPS[precision]:.1f} eps, speed {np.abs(s.velocity()).max():.3f}")
    assert np.abs(s.velocity()).max() > 0.005
    assert error < 100 * EPS[precision]


@pytest.mark.parametrize("walls", [False, True], ids=["periodic", "walls"])
@every_precision
@every_device
@every_dim
def test_total_is_kept(dim, device, precision, walls):
    """In single precision round-off changes the mass of the flow, by 1e-5 to 3e-5 here, and the total
    follows it: there the total per mass of fluid is compared, as in tests/test_weno.cpp."""
    s = _mixing_flow("regular", dim, device, precision, walls)
    i = s.add_scalar(1e-3, scheme="fv")
    s.set_scalar(np.random.default_rng(5).random(s.shape), i)
    before, mass, steps = s.total_scalar(i), s.mass(), {2: 1000, 3: 200}[dim]
    s.run(steps)
    total, mass = s.total_scalar(i) / before, s.mass() / mass
    drift = abs(total - 1 if precision == "double" else total / mass - 1)
    print(f"relative change in {steps} steps: {drift:.1e} (total {total - 1:.1e}, mass {mass - 1:.1e})")
    assert drift < {"double": 1e-12, "single": 1e-5}[precision]


@every_device
@every_dim
def test_total_is_kept_across_level_faces(dim, device):
    """The levels exchange exact amounts of rho C. In a uniform stream the mass of the flow is exact
    too; else it changes a little at a level face, and the total with it (test_refined_parity.py)."""
    shape = {2: (48, 48), 3: (32, 32, 32)}[dim]
    s = _solver("refined", shape, ((16, 16, 0)[:dim], (32, 32, 16)[:dim]), tau=0.8, device=device,
                precision="double")
    i = s.add_scalar(1e-3, scheme="fv")
    s.set_uniform(1.0, {2: (0.07, 0.05), 3: (0.05, 0.04, 0.03)}[dim])
    s.set_scalar(np.random.default_rng(5).random(shape), i)
    before, steps = s.total_scalar(i), {2: 1000, 3: 60}[dim]
    s.run(steps)
    drift = abs(s.total_scalar(i) / before - 1)
    print(f"relative change of sum(rho C) in {steps} steps: {drift:.1e}")
    assert drift < 1e-12


def _error_after_a_period(grid, shape, box, c0, u, steps, device):
    """Mean, root mean square and largest error of a wave that has come back to its start."""
    s = _solver(grid, shape, box, tau=1.0, device=device, precision="double")
    i = s.add_scalar(1e-12, scheme="fv")
    s.set_uniform(1.0, u)
    s.set_scalar(_on(s, c0), i)
    start = s.scalar(i) if grid == "regular" else s.scalar(i, level=0)
    s.run(steps)
    e = np.abs((s.scalar(i) if grid == "regular" else s.scalar(i, level=0)) - start)
    return np.array([e.mean(), np.sqrt((e**2).mean()), e.max()])


@every_device
@pytest.mark.parametrize("grid, dim, axis", [("regular", 2, 0), ("regular", 2, 1), ("regular", 3, 0),
                                             ("regular", 3, 1), ("regular", 3, 2),
                                             ("refined", 2, 0), ("refined", 2, 1)])
def test_order_of_a_smooth_wave(grid, dim, axis, device):
    """A smooth rise and fall between two levels: second order in every norm. The time step is
    refined with the grid (the window of the scalar has the same number of flow steps). On the
    refined grid the middle half has the smaller cells, and both fronts cross both level faces.
    3D there: test_refined_3d_equals_2d."""
    errors = []
    for n in (128, 256):
        shape, u = [4 if grid == "regular" else 16] * dim, [0.02] * dim
        shape[axis], u[axis] = n, 0.1
        lo, hi = [0] * dim, list(shape)
        lo[axis], hi[axis] = n // 4, 3 * n // 4

        def c0(*x):
            x = x[axis] / n
            return 0.5 * (np.tanh((x - 0.25) / 0.06) - np.tanh((x - 0.75) / 0.06))

        errors.append(_error_after_a_period(grid, tuple(shape), (lo, hi), c0, u, 10 * n, device))
    order = np.log2(errors[0] / errors[1])
    print(f"order: mean {order[0]:.2f}, root mean square {order[1]:.2f}, largest {order[2]:.2f}; {errors[1]}")
    assert order.min() > 1.9


@every_device
@every_grid
def test_order_of_a_sine_wave(grid, device):
    """A sine wave along the diagonal: back at its start after n / 2 cells along each axis. A limiter
    flattens the crests, so that the order is 2 in the mean of the error only."""
    errors = []
    for n in (64, 128):
        def c0(x, y):
            return np.sin(2 * np.pi * (x + y) / n)

        box = ((n // 4, n // 4), (3 * n // 4, 3 * n // 4))
        errors.append(_error_after_a_period(grid, (n, n), box, c0, (0.1, 0.1), 5 * n, device))
    order = np.log2(errors[0] / errors[1])
    print(f"order: mean {order[0]:.2f}, root mean square {order[1]:.2f}, largest {order[2]:.2f}; {errors[1]}")
    assert order[0] > 1.9


@every_device
@pytest.mark.parametrize("uniform", [0, 1, 2])
def test_refined_3d_equals_2d(uniform, device):
    """The same field, uniform along one axis: the same numbers across the level faces."""
    shape, u, box = (48, 32), (0.06, 0.04), ((16, 0), (32, 16))
    c0 = np.random.default_rng(6).random(shape)
    result = []
    for dim in (2, 3):
        extend = (lambda t, v: t) if dim == 2 else (lambda t, v: t[:uniform] + (v,) + t[uniform:])
        s = _solver("refined", extend(shape, 16), (extend(box[0], 0), extend(box[1], 16)), tau=0.8,
                    device=device, precision="double")
        i = s.add_scalar(1e-4, scheme="fv")
        s.set_uniform(1.0, extend(u, 0.0))
        s.set_scalar(c0 if dim == 2 else np.repeat(np.expand_dims(c0, uniform), 16, uniform), i)
        s.run(48)
        result.append(s.scalar(i))
    error = np.abs(result[1] - np.expand_dims(result[0], uniform)).max()
    print(f"largest difference {error:.1e}")
    assert error < 1e-13


@every_precision
@every_device
@pytest.mark.parametrize("diffusivity", [1e-9, 0.01, "largest"])
@every_dim
@every_grid
def test_square_wave_stays_in_bounds(grid, dim, diffusivity, device, precision):
    n = {2: 48, 3: 32}[dim]
    box = {2: ((16, 16), (32, 32)), 3: ((16, 0, 0), (32, 16, 16))}[dim]
    s = _solver(grid, (n,) * dim, box, tau=0.8, device=device, precision=precision)
    largest = 1 / (4 * dim * (2 if grid == "refined" else 1))
    i = s.add_scalar(largest if diffusivity == "largest" else diffusivity, scheme="fv")
    s.set_uniform(1.0, (0.07, 0.05, 0.03)[:dim])
    s.set_scalar(np.all([(x > n / 4) & (x < 3 * n / 4) for x in _cells(s.shape)], axis=0) * 1.0, i)
    worst = 0.0
    for _ in range({2: 25, 3: 2}[dim]):
        s.run(20)
        worst = np.maximum(worst, _outside(s, i))
    print(f"largest excursion {worst / EPS[precision]:.1f} eps")
    assert worst < 20 * EPS[precision]


@every_device
@pytest.mark.parametrize("diffusivity", [1e-9, 1e-4, 1e-3])
@every_dim
def test_random_squares_stay_in_bounds_across_levels(dim, diffusivity, device):
    """Squares (cubes) of 0 and 1 of several sizes, in streams of random directions: fronts of every
    direction beside the level faces. The refined region has an inner corner, in 2D also a third level."""
    shape = {2: (80, 80), 3: (48, 48, 32)}[dim]
    refine = {2: [((16, 16), (48, 64), 1), ((16, 16), (64, 48), 1), ((24, 24), (40, 40), 2)],
              3: [((16, 16, 0), (32, 48, 32), 1), ((16, 16, 0), (48, 32, 16), 1)]}[dim]
    fine, worst = {2: 4, 3: 2}[dim], 0.0                # cells of the finest level per cell
    for seed in range({2: 3, 3: 1}[dim]):
        rng = np.random.default_rng(seed)
        s = lf.Solver(shape, refine=refine, tau=0.8, device=device, precision="double")
        i = s.add_scalar(diffusivity, scheme="fv")
        u = rng.normal(size=dim)
        s.set_uniform(1.0, u * rng.uniform(0.03, 0.125) / np.abs(u).sum())
        for size in {2: (1, 2, 3, 5, 8), 3: (2, 5)}[dim]:
            table = rng.integers(0, 2, [n * fine // size + 1 for n in shape]) * 1.0
            s.set_scalar(lambda *x: table[tuple(np.floor(c * fine / size).astype(int) for c in x)], i)
            for _ in range({2: 8, 3: 3}[dim]):
                s.run(int(rng.integers(1, 6)))
                worst = np.maximum(worst, _outside(s, i))
    print(f"largest excursion {worst / EPS['double']:.1f} eps")
    assert worst < 20 * EPS["double"]


@every_device
@pytest.mark.parametrize("speed, diffusivity, beside, windows", [
    (0.03, 1e-9, None, 1),              # one window each: 4, 8 and 16 steps
    (0.06, 1e-9, None, 2),              # the flux allows 8 steps of the finest level
    (0.0, 1 / 129, None, 4),            # its diffusivity 4
    (0.03, 1e-9, "weno5", 4)])          # "weno5" 4 on every level, and "fv" beside it 1, 2 and 4
def test_windows_are_longer_on_finer_levels(speed, diffusivity, beside, windows, device):
    """4 steps of level 0 are 8 and 16 of the finer levels. A cell with dye spreads by one cell per stage
    to each side, and there are two stages per window: this counts the windows of a level."""
    s = lf.Solver((80, 16), refine=[((32, 0), (80, 16), 1), ((48, 0), (64, 16), 2)], tau=0.8, device=device,
                  precision="double")
    dye = {0: 16, 1: 40, 2: 56}          # x of a cell far from the faces of its level
    scalars = [s.add_scalar(diffusivity, scheme="fv") for _ in dye]
    if beside:
        s.add_scalar(diffusivity, scheme=beside)
    s.set_uniform(1.0, (speed, 0.0))
    for i, (level, x0) in zip(scalars, dye.items()):
        s.set_scalar(lambda x, y, x0=x0, h=0.5**level: ((x > x0) & (x < x0 + h) & (y > 8) & (y < 8 + h)) * 1.0, i)
    s.run(4)
    cells = [np.count_nonzero(s.scalar(i, level=level).max(axis=1)) for i, level in zip(scalars, dye)]
    assert cells == [4 * windows + 1] * 3


def _rotation(n, speed):
    """Density, velocity and time of one turn of a solid rotation about the middle of the first two
    axes, at rest near the sides. The density balances the centrifugal force, d(rho / 3)/dr = u^2 / r."""
    r = np.linspace(1e-6, n, 4001)
    u = speed * np.where(r < 0.4 * n, r / (0.4 * n), np.clip((0.5 * n - r) / (0.1 * n), 0, 1))
    density = 1 + np.cumsum(3 * u**2 / r) * r[1]

    def rho(x, y, *z):
        return np.interp(np.hypot(x - n / 2, y - n / 2), r, density)

    def velocity(x, y, *z):
        turning = np.interp(np.hypot(x - n / 2, y - n / 2), r, u / r)
        return np.stack([-turning * (y - n / 2), turning * (x - n / 2)] + [0 * x for _ in z])

    return rho, velocity, 0.8 * np.pi * n / speed


def _zalesak(shape):
    """Disc (sphere) with a slot, radius 0.15 n, at 0.25 n from the axis of the rotation."""
    n = shape[0]

    def c(x, y, *z):
        r2 = (x - 0.5 * n) ** 2 + (y - 0.75 * n) ** 2 + sum((c - m / 2) ** 2 for c, m in zip(z, shape[2:]))
        return ((r2 < (0.15 * n) ** 2) & ~((np.abs(x - 0.5 * n) < 0.03 * n) & (y < 0.82 * n))) * 1.0

    return c


@every_precision
@every_device
@pytest.mark.parametrize("diffusivity", [1e-9, 0.01])
@every_dim
@every_grid
def test_zalesak_disc_stays_in_bounds(grid, dim, diffusivity, device, precision):
    """One turn, in 3D the first eighth, in a flow that is set again every 20 steps (it would decay)."""
    shape = {2: (64, 64), 3: (32, 32, 16)}[dim]
    box = {2: ((16, 32), (32, 48)), 3: ((0, 16, 0), (16, 32, 16))}[dim]     # cuts the disc at the start
    s = _solver(grid, shape, box, tau=0.6, device=device, precision=precision)
    i = s.add_scalar(diffusivity, scheme="fv")
    rho, u, turn = _rotation(shape[0], 0.1)
    s.set_scalar(_on(s, _zalesak(shape)), i)
    start, worst = s.scalar(i), 0.0
    for _ in range(round(turn / {2: 20, 3: 160}[dim])):
        s.set_fields(_on(s, rho), _on(s, u))
        s.run(20)
        worst = np.maximum(worst, _outside(s, i))
    error = np.abs(s.scalar(i) - start).sum() / start.sum()
    print(f"largest excursion {worst / EPS[precision]:.1f} eps" +
          (f"; |C - C(0)| / C(0) after one turn {error:.3f}" if dim == 2 else ""))
    assert worst < 20 * EPS[precision]


@every_precision
@every_device
@every_dim
@every_grid
def test_bounds_beside_walls_with_fixed_values(grid, dim, device, precision):
    """Random cells of 0 and 1 in a sheared flow between walls at 0 and 1, and a block at 1."""
    shape = (48, 32, 16)[:dim]
    s = _solver(grid, shape, ((16, 0, 0)[:dim], (32, 16, 16)[:dim]), tau=0.6, device=device,
                precision=precision)
    ids = np.zeros(shape, np.uint8)
    ids[:, 0] = s.add_boundary("wall", scalar=0.0)
    ids[:, -1] = s.add_boundary("wall", velocity=(0.1, 0.0, 0.0)[:dim], scalar=1.0)
    ids[34:38, 8:12] = s.add_boundary("wall", scalar=1.0)
    s.geometry = ids
    i = s.add_scalar(0.03, scheme="fv")
    s.set_uniform(1.0, (0.08, 0.03, 0.02)[:dim])
    s.set_scalar(np.random.default_rng(3).integers(0, 2, shape) * 1.0, i)
    worst = 0.0
    for _ in range({2: 50, 3: 6}[dim]):
        s.run(10)
        worst = np.maximum(worst, _outside(s, i))
    print(f"largest excursion {worst / EPS[precision]:.1f} eps")
    assert worst < 20 * EPS[precision]


@every_device
@every_dim
@every_grid
def test_bounds_where_a_stream_hits_a_wall(grid, dim, device):
    """A stream normal to walls at 0 and 1 starts at once: it hits one wall and leaves the other, and the
    sound waves turn it round. Beside a level face the coarse cells move in their window with other fluxes than
    the finer level then finds, even of the other sign: what the fine cells take from a coarse cell must stay
    within what that cell had at the start."""
    shape, worst = {2: (48, 32), 3: (32, 16, 32)}[dim], 0.0
    fine = 2 if grid == "refined" else 1
    for seed in range({2: 40, 3: 6}[dim]):
        rng = np.random.default_rng(seed)
        s = _solver(grid, shape, ((16,) + (0,) * (dim - 1), (32,) + shape[1:]), tau=0.6, device=device,
                    precision="double")
        ids = np.zeros(shape, np.uint8)
        ids[..., 0], ids[..., -1] = s.add_boundary("wall", scalar=0.0), s.add_boundary("wall", scalar=1.0)
        s.geometry = ids
        i = s.add_scalar(1e-9, scheme="fv")
        s.set_uniform(1.0, (0.0,) * (dim - 1) + (0.124 * (-1) ** seed,))
        table = rng.integers(0, 2, [n * fine for n in shape]) * 1.0
        s.set_scalar(_on(s, lambda *x: table[tuple(np.floor(c * fine).astype(int) for c in x)]), i)
        for _ in range(3):
            s.run(4 // fine)
            worst = np.maximum(worst, _outside(s, i))
    print(f"largest excursion {worst / EPS['double']:.1f} eps")
    assert worst < 20 * EPS["double"]


@every_device
@pytest.mark.parametrize("what", ["inlet", "body"])
@every_dim
@every_grid
def test_bounds_in_a_flow_that_speeds_up(grid, dim, what, device):
    """The length of a window follows from the speeds at its start. An inlet that brings the value 1
    into fluid at rest, or a stream that meets a body, must not empty a cell within a window."""
    shape = (48, 32, 16)[:dim]
    s = _solver(grid, shape, ((16, 0, 0)[:dim], (32, 16, 16)[:dim]), tau=0.6, device=device,
                precision="double")
    ids = np.zeros(shape, np.uint8)
    ids[:, 0] = ids[:, -1] = s.add_boundary("free_slip")
    ids[0] = s.add_boundary("velocity", velocity=(0.12, 0.0, 0.0)[:dim], scalar=1.0)
    ids[-1] = s.add_boundary("outflow")
    if what == "body":
        ids[8:12, 8:24] = s.add_boundary("wall")
    s.geometry = ids
    i = s.add_scalar(1e-5, scheme="fv")
    if what == "body":
        s.set_uniform(1.0, (0.12, 0.0, 0.0)[:dim])
        s.set_scalar(np.random.default_rng(3).integers(0, 2, shape) * 1.0, i)
    worst = 0.0
    for _ in range({2: 25, 3: 6}[dim]):
        s.run(16)                          # the longest window, so that each one is seen
        worst = np.maximum(worst, _outside(s, i))
    print(f"largest excursion {worst / EPS['double']:.1f} eps")
    assert s.scalar(i)[2:6, 2:6].min() > 0.9    # the value 1 has come in
    assert worst < 20 * EPS["double"]


@every_precision
@every_device
@every_dim
@every_grid
def test_no_hidden_scale(grid, dim, device, precision):
    """a C + b at the start gives a C + b later: the limiter knows no small number of its own."""
    def result(a, b):
        s = _mixing_flow(grid, dim, device, precision, walls=True)
        i = s.add_scalar(1e-3, scheme="fv")
        c0 = np.zeros(s.shape)
        c0[4:28, 4:28] = np.random.default_rng(4).random(c0[4:28, 4:28].shape)
        s.set_scalar(a * c0 + b, i)
        s.run({2: 200, 3: 16}[dim])
        return _values(s, i)

    c = result(1.0, 0.0)
    for a, b in ((2.0**-30, 0.0), (-3e4, 0.0), (2.0, 5.0)):
        error = np.abs(result(a, b) - (a * c + b)).max() / (abs(a) + abs(b))
        print(f"a = {a:.3g}, b = {b:.3g}: {error / EPS[precision]:.1f} eps")
        assert error < 100 * EPS[precision]


@every_device
@pytest.mark.parametrize("grid, dim", [("regular", 2), ("regular", 3), ("refined", 2)])
def test_diffusion_between_walls(grid, dim, device):
    """Walls at 0 and 1: C = y / H + sin(pi y / H) exp(-D (pi / H)^2 t). Second order; the level
    face of the refined grid lies in the middle."""
    errors, D, heights = [], 0.05, (14, 30, 62) if grid == "regular" else (30, 62)
    for H in heights:
        shape = (4 if grid == "regular" else 16, H + 2, 4)[:dim]
        s = _solver(grid, shape, ((0, 0), (16, (H + 2) // 2)), tau=1.0, device=device, precision="double")
        ids = np.zeros(shape, np.uint8)
        ids[:, 0], ids[:, -1] = s.add_boundary("wall", scalar=0.0), s.add_boundary("wall", scalar=1.0)
        s.geometry = ids
        i = s.add_scalar(D, scheme="fv")
        s.set_scalar(_on(s, lambda x, y, *z: (y - 1) / H + np.sin(np.pi * (y - 1) / H)), i)
        steps = round(0.05 * H**2 / D)
        s.run(steps)
        c = s.scalar(i) if grid == "regular" else s.scalar(i, level=0)
        y = (_cells(shape)[1] - 1) / H
        exact = y + np.sin(np.pi * y) * np.exp(-D * (np.pi / H) ** 2 * steps)
        errors.append(np.abs(c - exact)[s.geometry == 0].max())
    order = np.log(np.array(errors[:-1]) / errors[1:]) / np.log(np.array(heights[1:]) / heights[:-1])
    print(f"errors {errors}, order {order}")
    assert order.min() > 1.9 and errors[-1] < 1e-3


@every_device
@every_dim
@pytest.mark.parametrize("speed", [0.0, 0.06], ids=["rest", "stream"])
def test_straight_line_stays_where_a_level_face_crosses_the_walls(speed, dim, device):
    """C = (y - 9) / 14 between walls that hold 0 and 1, or exchange with their surroundings, in a stream with the
    walls. The limits for the finer level must not cut the line beside a wall, whose value is half a cell away."""
    shape, D, h, slope = (32, 32, 16)[:dim], 0.04, 4.0, 1 / 14
    s = _solver("refined", shape, ((16, 0, 0)[:dim], (32, 32, 16)[:dim]), tau=0.8, device=device, precision="double")
    walls = [s.add_boundary("wall", velocity=(speed, 0.0, 0.0)[:dim], scalar=[v, v, v, v + side * D * slope / h],
                            scalar_bc=["value", "value", "value", "robin"], scalar_transfer=h)
             for v, side in ((0.0, -1), (1.0, 1))]
    y = _cells(shape)[1]
    s.geometry = np.select([y < 9, y > 23], walls, 0).astype(np.uint8)
    schemes = [dict(scheme="fv"), dict(scheme="fv-minmod"), dict(scheme="weno5", bounds=(0, 1)), dict(scheme="fv")]
    s.set_uniform(1.0, (speed, 0.0, 0.0)[:dim])
    for i, options in enumerate(schemes):
        s.add_scalar(D, **options)
        s.set_scalar(lambda x, y, *z: (y - 9) * slope, i)
    s.run({2: 200, 3: 40}[dim])
    fluid = (s.geometry == 0).repeat(2, 1)[0] if dim == 2 else (s.geometry == 0).repeat(2, 1)[0, :, 0]
    line = ((np.arange(64) + 0.5) / 2 - 9) * slope
    errors = []
    for i in range(4):                     # the finer cells: the largest difference to the line
        c = np.moveaxis(s.scalar(i, level=1), 1, -1)[np.moveaxis(s.level_map(1), 1, -1)[..., 32] == 1]
        errors.append(np.abs(c - line)[:, fluid].max())
    print("largest difference", errors)
    assert np.max(errors) < 1e-12

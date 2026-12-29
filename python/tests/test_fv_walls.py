"""Walls with a given flux (scalar_bc="flux") and walls that exchange with their surroundings
(scalar_bc="robin") for the finite-volume scalars. The rules are those of the lattice scalars: q into the
fluid, per area and time step, or q = h (C_inf - C_w) with the value C_w on the wall. Here: linear fields
that have to stay, the order of the error, the sum of rho C against the flux, the bounds, coefficients
from zero to very large, openings, and the state between two runs. The tests of the order run on the CPU only:
many steps of small grids, which are slow on a GPU, with the code that the other tests run there."""
import numpy as np
import pytest

import lattiflow as lf
from lattiflow import ecs

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
PRECISIONS = ["double"] + (["single"] if lf._core.single_precision_available() else [])
EPS = {"double": 2.0**-52, "single": 2.0**-23}      # spacing of the numbers beside 1
SCHEMES = {"weno5": "weno5", "fv": "fv", "minmod": lf.FiniteVolume(lf.MUSCL("minmod")),
           "upwind3": lf.FiniteVolume(lf.UpwindBiased()), "centered2": lf.FiniteVolume(lf.Centered())}

every_device = pytest.mark.parametrize("device", DEVICES)
every_precision = pytest.mark.parametrize("precision", PRECISIONS)
every_dim = pytest.mark.parametrize("dim", [2, 3])
every_grid = pytest.mark.parametrize("grid", ["regular", "refined"])
both_rules = pytest.mark.parametrize("rule", ["flux", "robin"])
two_schemes = pytest.mark.parametrize("scheme", ["weno5", "fv"])


def _cells(shape):
    """Coordinates of the cell centres, in cells."""
    return np.meshgrid(*[np.arange(n) + 0.5 for n in shape], indexing="ij")


def _solver(grid, shape, box, **options):
    """The regular grid, or one with cells of half the size in the box (lo, hi)."""
    box = [corner[:len(shape)] for corner in box]
    return lf.Solver(shape, refine=[(*box, 1)] if grid == "refined" else None, **options)


def _on(s, f):
    """The function f(x, y[, z]) in the form that the solver takes for a field."""
    return f if isinstance(s, lf.RefinedSolver) else f(*_cells(s.shape))


def _levels(s, i=0):
    """Per level: the coordinates and the values of the fluid cells that it holds."""
    refined = isinstance(s, lf.RefinedSolver)
    for level in range(s.num_levels if refined else 1):
        c, mine = s.scalar(i, level=level) if refined else s.scalar(i), s.geometry == 0
        for a in range(c.ndim):
            mine = mine.repeat(2**level, a)
        if refined:
            mine &= s.level_map(level) == level
        yield [(x[mine] + 0.5) / 2**level for x in np.indices(c.shape)], c[mine]


def _error(s, f, i=0):
    """Largest difference to the function f(x, y[, z])."""
    return np.max([np.abs(c - f(*x)).max() for x, c in _levels(s, i)])


def _stir(s, speed=0.08):
    """An unsteady start: density waves, and a flow towards the walls and along them."""
    k = [2 * np.pi / n for n in s.shape]
    s.set_fields(_on(s, lambda *x: 1 + 0.03 * np.cos(k[0] * x[0] + k[1] * x[1])),
                 _on(s, lambda *x: np.stack([speed * np.sin(k[a - 1] * x[a - 1] + k[0] * x[0])
                                             for a in range(len(x))])))


@every_device
@every_precision
@every_dim
@both_rules
@pytest.mark.parametrize("scheme", list(SCHEMES))
def test_linear_field_stays_in_any_flow(scheme, rule, dim, precision, device):
    """C = 0.3 + b . x in a box, with the source b . (rho u) and with walls that let the flux -D b
    through: nothing changes, however the flow moves, if the faces beside the walls and in the corners
    get the values of the linear field, that is, if the ghost values continue it. (For h > 2 D the schemes that
    keep the bounds do not follow the slope beyond C_inf.)"""
    shape, D, h = (20, 18, 16)[:dim], 0.02, 0.03
    b = {"flux": (0.02, 0.04, -0.03), "robin": (0.0, 0.04, 0.0)}[rule][:dim]
    s = lf.Solver(shape, tau=0.55, device=device, precision=precision)

    def field(*x):
        return 0.3 + sum(slope * (c - 1) for slope, c in zip(b, x))

    ids = np.zeros(shape, np.uint8)
    for a in range(dim):
        for side, row in ((-1, 0), (1, -1)):
            q, wall = side * D * b[a], dict(scalar_bc="flux")
            if rule == "robin" and a == 1:
                on_wall = field(0, 1 if side < 0 else shape[1] - 1)
                wall = dict(scalar_bc="robin", scalar_transfer=h)
                q = on_wall + q / h
            np.moveaxis(ids, a, 0)[row] = s.add_boundary("wall", scalar=q, **wall)
    s.geometry = ids
    s.add_scalar(D, scheme=SCHEMES[scheme])
    s.set_scalar_source(0, velocity=b)
    s.set_scalar(_on(s, field))
    _stir(s)
    s.run({2: 200, 3: 60}[dim])
    error, speed = _error(s, field), np.abs(s.velocity()).max()
    print(f"largest change {error:.1e} = {error / EPS[precision]:.0f} eps, speed {speed:.3f}")
    assert speed > 0.005
    assert error < 200 * EPS[precision]


LEVELS = {"across": ((16, 0, 0), (32, 32, 16)),     # a level face that crosses both walls
          "lower": ((0, 0, 0), (32, 16, 16)),       # one between the walls, the lower one on level 1
          "upper": ((0, 16, 0), (32, 32, 16)),
          "corner": ((16, 0, 0), (32, 16, 16))}


@every_device
@every_dim
@pytest.mark.parametrize("levels", list(LEVELS))
@two_schemes
def test_linear_field_stays_across_level_faces(scheme, levels, dim, device):
    """Fluid at rest between y = 9 and y = 23; one scalar per pair of rules at the two walls."""
    shape, D, h, slope = (32, 32, 16)[:dim], 0.04, 0.05, 0.04
    s = _solver("refined", shape, LEVELS[levels], tau=0.8, device=device, precision="double")

    def line(x, y, *z):
        return 0.3 + slope * (y - 9)

    pairs, walls = [("flux", "flux"), ("flux", "robin"), ("robin", "flux"), ("robin", "robin")], []
    for side, y in ((0, 9), (1, 23)):
        q, rules = (2 * side - 1) * D * slope, [p[side] for p in pairs]
        walls.append(s.add_boundary("wall", scalar=[q if r == "flux" else line(0, y) + q / h for r in rules],
                                    scalar_bc=rules, scalar_transfer=h))
    y = _cells(shape)[1]
    s.geometry = np.select([y < 9, y > 23], walls, 0).astype(np.uint8)
    for i in range(4):
        s.add_scalar(D, scheme=scheme)
        s.set_scalar(line, i)
    s.run({2: 60, 3: 20}[dim])
    errors = [_error(s, line, i) for i in range(4)]
    print("largest change", errors)
    assert np.max(errors) < 1e-12


@every_grid
@both_rules
@two_schemes
def test_order_of_a_decaying_wave(scheme, rule, grid):
    """flux: q comes in at one wall and leaves at the other, C = cos(pi y / H) exp(-D (pi / H)^2 t) - q y / D.
    robin: C = 1/2 + cos(1 - y / H) exp(-D t / H^2) between a wall with h = D tan(1) / H, C_inf = 1/2 and
    an insulated one. Second order; the level face of the refined grid lies in the middle."""
    D, errors, heights = 0.05, [], (14, 30, 62, 126) if grid == "regular" else (30, 62)
    for H in heights:
        shape = (4 if grid == "regular" else 16, H + 2)
        s = _solver(grid, shape, ((0, 0), (16, (H + 2) // 2)), tau=1.0, device="cpu", precision="double")
        q, k = 0.7 * D / H, np.pi if rule == "flux" else 1.0
        ids = np.zeros(shape, np.uint8)
        if rule == "flux":
            ids[:, 0] = s.add_boundary("wall", scalar=q, scalar_bc="flux")
            ids[:, -1] = s.add_boundary("wall", scalar=-q, scalar_bc="flux")
        else:
            ids[:, 0] = s.add_boundary("wall", scalar=0.5, scalar_bc="robin", scalar_transfer=np.tan(1) * D / H)
            ids[:, -1] = s.add_boundary("wall")
        s.geometry = ids
        s.add_scalar(D, scheme=scheme)

        def exact(x, y, t=0.0):
            y, decay = (y - 1) / H, np.exp(-D * (k / H) ** 2 * t)
            return np.cos(k * y) * decay - 0.7 * y if rule == "flux" else 0.5 + np.cos(1 - y) * decay

        s.set_scalar(_on(s, exact))
        steps = round(0.05 * H**2 / D)
        s.run(steps)
        errors.append(_error(s, lambda x, y: exact(x, y, steps)))
    order = np.log(np.array(errors[:-1]) / errors[1:]) / np.log(np.array(heights[1:]) / heights[:-1])
    print(f"errors {errors}, order {order}")
    assert order.min() > 1.9 and errors[-1] < 1e-3


@two_schemes
def test_channel_heated_at_both_walls(scheme):
    """Developed laminar flow between two plates that both give the flux q: 2 H q / (D (T_w - T_b)) = 140 / 17, with T_w at
    the walls and T_b the mean that the flow carries. T = G x + T', G = 2 q / (H U): the source -G u for T'."""
    D, q, U, errors = 0.05, 1e-3, 0.02, []
    for H in (8, 16):
        s = lf.Solver((4, H + 2), tau=0.8, device="cpu", precision="double")
        ids = np.zeros(s.shape, np.uint8)
        ids[:, ::H + 1] = s.add_boundary("wall", scalar=q, scalar_bc="flux")
        s.geometry = ids
        y = np.arange(H + 2) - 0.5
        s.set_fields(1.0, np.stack([np.tile(6 * U * y * (H - y) / H**2, (4, 1)), np.zeros(s.shape)]))
        s.body_force = (12 * s.viscosity * U / H**2, 0.0)
        s.add_scalar(D, scheme=scheme)
        s.set_scalar_source(0, velocity=(-2 * q / (H * U), 0.0))
        s.run(round(1.5 * H**2 / D))
        T, u = s.scalar()[0, 1:-1], s.velocity()[0][0, 1:-1]
        wall = (T[0] + T[-1]) / 2 + q / (2 * D)
        errors.append(abs(2 * H * q / (D * (wall - (u * T).sum() / u.sum())) / (140 / 17) - 1))
    print(f"errors {errors}")
    assert errors[0] < 1e-3 and errors[0] / errors[1] > 3.7


def _faces(ids, wall):
    """Number of faces between a fluid cell and a cell of this wall."""
    return sum(((ids == 0) & (np.roll(ids, step, axis) == wall)).sum()
               for axis in range(ids.ndim) for step in (1, -1))


@every_device
@every_dim
@pytest.mark.parametrize("scheme", list(SCHEMES))
def test_total_changes_by_the_given_flux(scheme, dim, device):
    """A box with a block in it, another flux at each wall: sum(rho C) changes by q per face and step.
    The levels of a refined grid exchange exact amounts; there the fluid is at rest, since the mass
    of a flow is not exact at a level face (test_refined_parity.py)."""
    shape, fluxes = (32, 32, 16)[:dim], (4e-3, -2e-3, 3e-3, 5e-4, -1e-3)
    for grid in ("regular", "refined"):
        s = _solver(grid, shape, LEVELS["corner"], tau=0.6, device=device, precision="double")
        ids = np.zeros(shape, np.uint8)
        walls = [s.add_boundary("wall", scalar=q, scalar_bc="flux") for q in fluxes]
        ids[0], ids[-1], ids[:, 0], ids[:, -1], ids[18:24, 6:12] = walls
        s.geometry = ids
        s.add_scalar(1e-3, scheme=SCHEMES[scheme])
        s.set_scalar(np.random.default_rng(2).random(shape))
        if grid == "regular":
            _stir(s)
        before, steps = s.total_scalar(), {2: 400, 3: 60}[dim]
        s.run(steps)
        change = s.total_scalar() - before
        given = steps * sum(q * _faces(ids, w) for q, w in zip(fluxes, walls))
        print(f"{grid}: change {change:.6f}, given {given:.6f}, difference {(change - given) / before:.1e} of the total")
        assert abs(given) > 0.01 * before
        assert abs(change - given) < 1e-12 * before


@every_device
@two_schemes
def test_one_cell_between_two_walls(scheme, device):
    """A fluid that is one cell wide: the flux raises C by 2 q per step. Between Robin walls C - C_inf
    falls per window of m steps by the polynomial of the Runge-Kutta scheme in z = -2 m K, with
    K = 2 D h / (2 D + h) (half a cell and the coefficient in a row), however large h is."""
    D, steps = 0.01, 24                                 # two windows of 12 steps, 1 / (4 dim D) = 12.5
    for q, h in ((0.3, None), (None, 1e-3), (None, 0.05), (None, 1e9)):
        s = lf.Solver((4, 3), tau=0.8, device=device, precision="double")
        ids = np.zeros(s.shape, np.uint8)
        ids[:, ::2] = (s.add_boundary("wall", scalar=q, scalar_bc="flux") if h is None else
                       s.add_boundary("wall", scalar=0.4, scalar_bc="robin", scalar_transfer=h))
        s.geometry = ids
        s.add_scalar(D, scheme=scheme)
        s.set_scalar(1.0)
        assert s.fv_adaptive_window() == 12             # as with insulated walls
        s.run(steps)
        if h is None:
            exact = 1 + 2 * q * steps
        else:
            z = -2 * 12 * 2 * D * h / (2 * D + h)
            exact = 0.4 + 0.6 * (1 + z + z**2 / 2 + (z**3 / 6 if scheme == "weno5" else 0)) ** 2
        assert np.abs(s.scalar()[:, 1] / exact - 1).max() < 1e-13


@every_device
@every_precision
@every_grid
@every_dim
@pytest.mark.parametrize("diffusivity", [1e-6, 0.03])
@pytest.mark.parametrize("scheme", ["fv", "minmod"])
def test_bounds(scheme, diffusivity, dim, grid, precision, device):
    """Random cells of 0 and 1 in a sheared flow between walls that exchange with 0 and with 1, one of
    them weakly: as beside walls with fixed values, no value leaves [0, 1]. A flux can take values out of
    the bounds, but only to its side: into the fluid never below 0, out of it never above 1."""
    shape = (48, 32, 16)[:dim]
    s = _solver(grid, shape, ((16, 0, 0), (32, 16, 16)), tau=0.6, device=device, precision=precision)
    rules = dict(scalar_bc=["robin", "flux", "flux"])
    ids = np.zeros(shape, np.uint8)
    ids[:, 0] = s.add_boundary("wall", scalar=[0.0, 2e-3, -2e-3], scalar_transfer=10.0, **rules)
    ids[:, -1] = s.add_boundary("wall", velocity=(0.1, 0.0, 0.0)[:dim], scalar=[1.0, 2e-2, -2e-2],
                                scalar_transfer=0.01, **rules)
    ids[34:38, 8:12] = s.add_boundary("wall", scalar=[1.0, 1e-4, -1e-4], scalar_transfer=1.0, **rules)
    s.geometry = ids
    s.set_uniform(1.0, (0.08, 0.03, 0.02)[:dim])
    for i in range(3):
        s.add_scalar(diffusivity, scheme=SCHEMES[scheme])
        s.set_scalar(np.random.default_rng(3).integers(0, 2, shape) * 1.0, i)
    low, high = [0.0] * 3, [1.0] * 3
    for _ in range({2: 30, 3: 3}[dim]):
        s.run(10)
        for i in range(3):
            c = [c for _, c in _levels(s, i)]
            low[i], high[i] = np.min([low[i], *map(np.min, c)]), np.max([high[i], *map(np.max, c)])
    print(f"robin {low[0]:.1e} and 1 + {high[0] - 1:.1e}, flux in {low[1]:.1e} to {high[1]:.2f}, "
          f"flux out {low[2]:.2f} to 1 + {high[2] - 1:.1e}")
    assert np.max([-low[0], -low[1], high[0] - 1, high[2] - 1]) < 20 * EPS[precision]
    assert high[1] > 1.01 and low[2] < -0.01            # the fluxes have acted


@every_device
@every_grid
@every_dim
@pytest.mark.parametrize("scheme", list(SCHEMES))
def test_robin_between_insulated_and_fixed_value(scheme, dim, grid, device):
    """No exchange (h = 0) is an insulated wall, bit for bit; a very large h holds the wall at C_inf. "weno5"
    reads two values beyond a wall, and the two rules continue the field to the second in different ways
    (a difference of second order): the last test does not hold for it."""
    shape = (32, 32, 16)[:dim]

    def result(value, **rule):
        s = _solver(grid, shape, LEVELS["across"], tau=0.6, device=device, precision="double")
        ids = np.zeros(shape, np.uint8)
        ids[:, 0] = s.add_boundary("wall", scalar=value, **rule)
        ids[:, -1] = s.add_boundary("wall", scalar=1 - value, **rule)
        s.geometry = ids
        s.add_scalar(5e-3, scheme=SCHEMES[scheme])
        s.set_scalar(np.random.default_rng(4).random(shape))
        _stir(s)
        s.run({2: 100, 3: 8}[dim])
        return np.concatenate([c for _, c in _levels(s)])

    robin = dict(scalar_bc="robin", scalar_transfer=0.0)
    assert np.array_equal(result(0.2, **robin), result(0.2, scalar_bc="zero_flux"))
    fixed, near = result(0.2, scalar_bc="value"), result(0.2, scalar_bc="robin", scalar_transfer=1e12)
    print(f"largest difference to a fixed value {np.abs(near - fixed).max():.1e}")
    assert scheme == "weno5" or np.abs(near - fixed).max() < 1e-11


@pytest.mark.parametrize("end", ["inlet", "outlet"])
@both_rules
@two_schemes
def test_order_at_an_opening(scheme, rule, end):
    """A uniform stream U through a boundary with a given flux or exchange, a fixed value at the other end. The
    whole flux, that of the stream and that of diffusion, is the given one: C = C* + B exp(U x / D),
    U C* the flux; q = U C_in is the inlet condition of Danckwerts. Second order."""
    U, peclet, h, inf, other, errors = 0.005, 3.0, 0.004, 1.5, 0.2, []
    grow = np.exp(peclet)
    if rule == "flux":
        star, value = 1.0, U if end == "inlet" else -U
    elif end == "inlet":
        star, value = h * (inf - other / grow) / (U + h * (1 - 1 / grow)), inf
    else:
        star, value = h * (other * grow - inf) / (h * (grow - 1) + U), inf
    for n in (16, 32):
        D = U * n / peclet
        s = lf.Solver((n + 2, 4), tau=0.8, device="cpu", precision="double")
        ends = [s.add_boundary("velocity", velocity=(U, 0.0), scalar=value, scalar_bc=rule, scalar_transfer=h),
                s.add_boundary("velocity", velocity=(U, 0.0), scalar=other)]
        ids = np.zeros(s.shape, np.uint8)
        ids[0], ids[-1] = ends if end == "inlet" else ends[::-1]
        s.geometry = ids
        s.set_uniform(1.0, (U, 0.0))
        s.add_scalar(D, scheme=scheme)

        def exact(x, y):
            x = (x - 1) / n - (1 if end == "inlet" else 0)
            return star + (other - star) * np.exp(peclet * x)

        s.set_scalar(_on(s, exact))
        s.run(round(0.5 * n**2 / D))                    # less than exp(-5) of the start is left
        errors.append(_error(s, exact))
    order = np.log2(errors[0] / errors[1])
    print(f"errors {errors}, order {order:.2f}")
    assert order > 1.75


@every_device
@every_grid
@pytest.mark.parametrize("scheme", list(SCHEMES))
def test_layer_thinner_than_a_cell(scheme, grid, device):
    """D so small that the slope q / D of the flux would be 1000 per cell, while the cells at the walls rise to about 1:
    the values beyond the wall must not follow that slope, or the scheme and the interpolation between the
    levels put values of 100 and more into the fluid."""
    s = _solver(grid, (48, 32), ((16, 0), (40, 16)), tau=0.6, device=device, precision="double")
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = s.add_boundary("wall", scalar=1e-3, scalar_bc="flux")
    ids[:, -1] = s.add_boundary("wall", velocity=(0.1, 0.0), scalar=1e-3, scalar_bc="flux")
    ids[24:30, 8:14] = s.add_boundary("wall", scalar=1e-3, scalar_bc="flux")
    s.geometry = ids
    s.set_uniform(1.0, (0.08, 0.03))
    s.add_scalar(1e-6, scheme=SCHEMES[scheme])
    s.run(400)
    c = np.concatenate([c for _, c in _levels(s)])
    print(f"{c.min():.3f} to {c.max():.3f}")
    assert c.min() > -0.5 and 0.3 < c.max() < 1.5


@every_device
def test_state_between_two_runs(device):
    """The walls add nothing to the state: populations, fv_state and fv_last_window restart a run bit for bit,
    and the flow map of lattiflow.ecs depends on its state only."""
    s = lf.Solver((24, 24), tau=0.8, device=device, precision="double")
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = s.add_boundary("wall", scalar=2e-3, scalar_bc="flux")
    ids[:, -1] = s.add_boundary("wall", scalar=0.1, scalar_bc="robin", scalar_transfer=0.02)
    s.geometry = ids
    s.add_scalar(0.01, expansion=1.0, scheme="weno5")
    s.gravity = (0.0, -1e-3)
    s.set_scalar(np.random.default_rng(2).random(s.shape))
    s.run(20)
    f, c, last = s.populations(), s.fv_state(), s.fv_last_window
    results = []
    for _ in range(2):
        s.set_populations(f)
        s.set_fv_state(c)
        s.fv_last_window = last
        s.run(30)
        results.append((s.populations(), s.fv_state()))
        s.run(7)                                        # anything in between
    assert np.array_equal(results[0][0], results[1][0]) and np.array_equal(results[0][1], results[1][1])
    flow = ecs.FlowMap(s)
    x = flow.state()
    once = flow(x, 30)
    s.run(7)
    assert np.array_equal(flow(x, 30), once)


@every_device
@two_schemes
def test_checkpoint_of_a_refined_grid(scheme, device, tmp_path):
    def solver():
        s = _solver("refined", (32, 32), LEVELS["across"], tau=0.6, device=device, precision="double")
        ids = np.zeros(s.shape, np.uint8)
        ids[:, 0] = s.add_boundary("wall", scalar=2e-3, scalar_bc="flux")
        ids[:, -1] = s.add_boundary("wall", scalar=0.1, scalar_bc="robin", scalar_transfer=0.02)
        s.geometry = ids
        s.add_scalar(0.01, expansion=1.0, scheme=scheme)
        s.gravity = (0.0, -1e-3)
        return s

    a, b = solver(), solver()
    _stir(a)
    a.set_scalar(0.5)
    a.run(20)
    a.save_checkpoint(str(tmp_path / "s.lfc"))
    a.run(20)
    b.load_checkpoint(str(tmp_path / "s.lfc"))
    b.run(20)
    for (_, one), (_, two) in zip(_levels(a), _levels(b)):
        assert np.array_equal(one, two)


@every_device
@pytest.mark.parametrize("refined", [False, True], ids=["regular", "refined"])
@pytest.mark.parametrize("scheme", ["lattice", "weno5", "fv"])
def test_simulation_in_si_units(scheme, refined, device):
    """One script, only scheme= changes: 0.04 K m/s into a slab whose other side loses heat to surroundings at
    280 K. The profile is linear from the start and stays. (The populations of the lattice scalar start
    without their flux, which moves it a little; test_units_scalar.py has its steady profile.)"""
    H, kappa, q, h = 1e-3, 4e-6, 0.04, 8e-3
    sim = lf.Simulation(x=(0, H), y=(0, H), cells=32, periodic=(True, False), ref_length=H, ref_velocity=0.4,
                        viscosity=4e-6, device=device, precision="double",
                        refine=[((0, 0), (H / 2, H / 2), 1)] if refined else None)
    i = sim.add_scalar(kappa, scheme=scheme)
    sim.set_boundary("y-", "wall", scalar=q, scalar_bc="flux")
    sim.set_boundary("y+", "wall", scalar=280.0, scalar_bc="robin", scalar_transfer=h)
    sim.set_scalar(lambda x, y: 280 + q / h + q / kappa * (H - y), i)
    before = sim.scalar(i)
    sim.run(steps=200)                                  # the flux alone would change a cell by 1 K
    assert np.ptp(before) > 9                           # q H / kappa = 10 K
    assert np.abs(sim.scalar(i) - before).max() < (0.02 if scheme == "lattice" else 1e-9)


@two_schemes
def test_flux_that_depends_on_time(scheme):
    """A flux q cos(w t) at one wall, the other insulated, periodic in time:
    C = Re[q exp(i w t) cosh(a (H - y)) / (D a sinh(a H))], a^2 = i w / D. Second order, with the flux set anew
    every 4 steps; the sum of C has changed by the fluxes that were set."""
    D, q, w, errors = 0.05, 0.1, 1.0, []
    a = np.sqrt(1j * w / D)
    for n in (16, 32):
        sim = lf.Simulation((4 / n, 1.0), cells=n, ref_length=1.0, ref_velocity=2.0, viscosity=0.05,
                            periodic=(True, False), device="cpu", precision="double")

        def exact(x, y, t=0.0):
            return (q * np.exp(1j * w * t) * np.cosh(a * (1 - y)) / (D * a * np.sinh(a))).real

        i, dt, steps = sim.add_scalar(D, scheme=scheme), sim.units.dt, 4 * round(np.pi / 4 / sim.units.dt)
        sim.set_boundary("y-", "wall", scalar=lambda t: q * np.cos(w * t), scalar_bc="flux", every=4 * dt)
        sim.set_boundary("y+", "wall")
        sim.set_scalar(exact, i)
        before = sim.scalar(i).sum()
        sim.run(steps=steps)
        errors.append(np.abs(sim.scalar(i) - exact(*np.meshgrid(*sim.coordinates(), indexing="ij"), steps * dt)).max())
        given = 4 * q * n * 4 * dt * np.cos(w * (np.arange(steps // 4) * 4 + 2) * dt).sum()
        assert abs(sim.scalar(i).sum() - before - given) < 1e-10
    print(f"errors {errors}, order {np.log2(errors[0] / errors[1]):.2f}")
    assert np.log2(errors[0] / errors[1]) > 1.9

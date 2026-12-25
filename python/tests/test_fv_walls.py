"""Walls with a given flux (scalar_bc="flux") and walls that exchange with their surroundings
(scalar_bc="robin") for the finite-volume scalars. The rules are those of the lattice scalars: q into the
fluid, per area and time step, or q = h (C_inf - C_w) with the value C_w on the wall. Here: linear fields
that have to stay, the order of the error, the sum of rho C against the flux, the bounds, coefficients
from zero to very large, openings, and the state between two runs."""
import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
SCHEMES = {"weno5": "weno5", "fv": "fv", "minmod": lf.FiniteVolume(lf.MUSCL("minmod")),
           "upwind3": lf.FiniteVolume(lf.UpwindBiased()), "centered2": lf.FiniteVolume(lf.Centered())}

every_device = pytest.mark.parametrize("device", DEVICES)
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


def _set(s, f, i=0):
    s.set_scalar(f if isinstance(s, lf.RefinedSolver) else f(*_cells(s.shape)), i)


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
    return max(np.abs(c - f(*x)).max() for x, c in _levels(s, i))


def _stir(s, speed=0.08):
    """An unsteady start: density waves, and a flow towards the walls and along them."""
    dim = len(s.shape)
    x = np.indices(s.shape) * 2 * np.pi / np.reshape(s.shape, (dim,) + (1,) * dim)
    s.set_fields(1 + 0.03 * np.cos(x[0] + x[1]), speed * np.sin(np.roll(x, 1, axis=0) + x[0]))


@every_device
@every_dim
@both_rules
@pytest.mark.parametrize("scheme", list(SCHEMES))
def test_linear_field_stays_in_any_flow(scheme, rule, dim, device):
    """C = 0.3 + b . x in a box, with the source b . (rho u) and with walls that let the flux -D b
    through: nothing changes, however the flow moves, if the faces beside the walls and in the corners
    get the values of the linear field, that is, if the ghost values continue it."""
    shape, D, h = (20, 18, 16)[:dim], 0.02, 0.05
    b = {"flux": (0.02, 0.04, -0.03), "robin": (0.0, 0.04, 0.0)}[rule][:dim]
    s = lf.Solver(shape, tau=0.55, device=device, precision="double")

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
    _set(s, field)
    _stir(s)
    s.run({2: 200, 3: 60}[dim])
    error, speed = _error(s, field), np.abs(s.velocity()).max()
    print(f"largest change {error:.1e}, speed {speed:.3f}")
    assert speed > 0.005
    assert error < 1e-12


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
        _set(s, line, i)
    s.run({2: 60, 3: 20}[dim])
    errors = [_error(s, line, i) for i in range(4)]
    print("largest change", errors)
    assert max(errors) < 1e-12


@every_device
@every_grid
@both_rules
@two_schemes
def test_order_of_a_decaying_wave(scheme, rule, grid, device):
    """flux: q comes in at one wall and leaves at the other, C = cos(pi y / H) exp(-D (pi / H)^2 t) - q y / D.
    robin: C = 1/2 + cos(1 - y / H) exp(-D t / H^2) between a wall with h = D tan(1) / H, C_inf = 1/2 and
    an insulated one. Second order; the level face of the refined grid lies in the middle."""
    D, errors, heights = 0.05, [], (14, 30, 62, 126) if grid == "regular" else (30, 62)
    for H in heights:
        shape = (4 if grid == "regular" else 16, H + 2)
        s = _solver(grid, shape, ((0, 0), (16, (H + 2) // 2)), tau=1.0, device=device, precision="double")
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

        _set(s, exact)
        steps = round({"flux": 0.05, "robin": 0.5}[rule] * H**2 / D)
        s.run(steps)
        errors.append(_error(s, lambda x, y: exact(x, y, steps)))
    order = np.log(np.array(errors[:-1]) / errors[1:]) / np.log(np.array(heights[1:]) / heights[:-1])
    print(f"errors {errors}, order {order}")
    assert order.min() > 1.9 and errors[-1] < 1e-3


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

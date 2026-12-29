"""New blocks during a run with scalars of the finite-volume schemes (``add_scalar(scheme="fv")``,
``"weno5"`` and the others of ``lf.FiniteVolume``): with bounds, an eddy diffusivity, buoyancy and
source terms, in 2D and 3D, with the compiled class (``solver._c.rebuild(boxes)``) and with the
levels that follow the flow (``set_adaptive_refinement``). Scalars of the lattice schemes:
test_refined_rebuild_scalars.py.

A finite-volume scalar keeps the sum of density times value. So that is what moves: a new coarser
cell takes the mean of rho C over its fine cells, new finer cells rho C of the coarse cell plus its
slopes, and C is that over the density of the new cell. The slopes are limited, so that no new
cell has a value beyond those around the cell it comes from."""
import numpy as np
import pytest

import lattiflow as lf
from test_refined_rebuild_force import DEVICES, FORCE, N, boxes_at, finer, rebuild, shown, somewhere
from test_refined_rebuild_scalars import START, layers, solver

SCHEMES = ["fv", "weno5", lf.FiniteVolume(lf.UpwindBiased()), lf.FiniteVolume(lf.Centered()),
           lf.FiniteVolume(lf.WENO(), bounds=(1.0, 2.0))]
NAMES = ["fv", "weno5", "upwind", "centered", "weno5-bounds"]


def sums(s):
    """Mass and momentum as shown(), then for every scalar the sum of density() * scalar() and
    total_scalar(), all in level-0 cell volumes."""
    fine = (2 ** s.dim) ** (s.num_levels - 1)
    values = [*shown(s)]
    for i in range(s.num_scalars):
        values += [(s.density().astype(np.longdouble) * s.scalar(i)).sum() / fine, s.total_scalar(i)]
    return np.array(values, dtype=np.longdouble)


def state(s):
    return [s.populations()] + [s.scalar(i) for i in range(s.num_scalars)] + [s.velocity()]


@pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scheme", SCHEMES, ids=NAMES)
@pytest.mark.parametrize("dim", [2, 3])
def test_the_same_boxes_change_nothing(device, scheme, dim):
    """The blocks that are there already: bit for bit the run without the call, also in the steps
    after it (the scalars keep the values of the step before, which their time step uses)."""
    if dim == 3 and scheme not in ("fv", "weno5"):
        pytest.skip("the other schemes in 2D only (time)")
    boxes = boxes_at(START[dim], 2)
    runs = []
    for again in (False, True):
        s = solver(dim, boxes, device, scalars=2, source=True, force=FORCE, scheme=scheme, diffusivity=0.004)
        for _ in range(3):
            s.run(4)
            if again:
                assert not rebuild(s, boxes, always=True)["changed"]
        s.run(4)
        runs.append(state(s))
    assert all(np.array_equal(a, b) for a, b in zip(*runs))


def largest_changes(s, levels, rebuilds, steps=4):
    """The largest change in one rebuild of the sums of density(), of density() * velocity() and of
    density() * scalar(), over the mass or the total of the scalar; that of total_scalar(); how far
    a rebuild takes a scalar below its smallest or above its largest value before it (0: not at
    all); and the smallest and the largest value in the run."""
    place = np.random.default_rng(2)
    changed, worst, beyond, low, high = 0, 0.0, 0.0, np.inf, -np.inf
    while changed < rebuilds:
        s.run(steps)
        before = sums(s)
        ends = [(s.scalar(i).min(), s.scalar(i).max()) for i in range(s.num_scalars)]
        changed += rebuild(s, boxes_at(somewhere(place, s.dim), levels))["changed"]
        scale = np.concatenate([np.full(1 + s.dim, before[0]), np.abs(before[1 + s.dim:])])
        worst = np.maximum(worst, np.abs(sums(s) - before) / scale)
        for i, (lo, hi) in enumerate(ends):
            beyond = np.max([beyond, lo - s.scalar(i).min(), s.scalar(i).max() - hi])
            low, high = min(low, lo), max(high, hi)
    flow, shown_, total = worst[:1 + s.dim], worst[1 + s.dim::2], worst[2 + s.dim::2]
    print(f"largest change in one rebuild: mass and momentum over the mass {flow}, sum of density() * scalar() "
          f"over itself {shown_}, total_scalar() {total}; a rebuild takes a scalar {beyond:.1e} beyond its values "
          f"before; they stay in [1 {low - 1:+.2e}, 2 {high - 2:+.2e}]")
    return np.maximum(flow.max(), shown_.max()), total.max(), beyond


@pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scheme", SCHEMES, ids=NAMES)
@pytest.mark.parametrize("dim, levels, rebuilds, options", [
    (2, 3, 20, dict(scalars=2)), (2, 3, 12, dict(scalars=2, source=True, force=FORCE)),
    (2, 2, 12, dict(closed=True, buoyant=False)), (2, 3, 12, dict(smagorinsky=0.1, prandtl=0.85)),
    (2, 3, 12, dict(collision="trt")), (3, 2, 5, dict(scalars=2))])
def test_mass_momentum_and_scalars_are_kept(device, scheme, dim, levels, rebuilds, options):
    """Other blocks each time, in the middle of the flow: the sums of density(), of density() *
    velocity() and of density() times every scalar stay."""
    if (dim == 3 or len(options) > 1 or "closed" in options) and scheme not in ("fv", "weno5"):
        pytest.skip("the other schemes with two buoyant scalars in 2D only (time)")
    s = solver(dim, boxes_at(START[dim], levels), device, scheme=scheme, diffusivity=0.004, **options)
    sums_, total, beyond = largest_changes(s, levels, rebuilds)
    assert sums_ < 1e-15 and total < 1e-13
    assert beyond == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_single_precision(device):
    """The same sums in single precision, to its round-off."""
    if not lf._core.single_precision_available():
        pytest.skip("single precision (configured without -DLATTIFLOW_SINGLE_PRECISION=ON)")
    s = solver(2, boxes_at(START[2], 3), device, scalars=2, scheme="weno5", diffusivity=0.004, precision="single")
    sums_, total, beyond = largest_changes(s, 3, 12)
    # one bit of single precision at a value between 1 and 2 (measured: 0 on a CPU, 1.2e-7 = 2^-23 on a GPU;
    # in double precision no bit on both)
    assert sums_ < 1e-6 and total < 1e-6 and beyond <= 2.0 ** -23


def step(*x, edge=0.3):
    """1 outside and 2 inside a square in the periodic box: a front from one cell to the next."""
    n = N[len(x)]
    return 1.0 + np.all([np.abs(c - n / 2) < edge * n for c in x], axis=0)


@pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scheme", ["fv", lf.FiniteVolume(lf.WENO(), bounds=(1.0, 2.0)), "weno5"],
                         ids=["fv", "weno5-bounds", "weno5"])
def test_a_front_stays_in_its_bounds(device, scheme):
    """A scalar that jumps from 1 to 2, with blocks that change across the front: no rebuild takes a
    cell beyond the values before it, by no bit, so bounds that the scheme keeps stay kept; the sum
    of density times scalar stays."""
    s = solver(2, boxes_at(START[2], 3), device, buoyant=False, scheme=scheme, diffusivity=1e-4)
    s.set_scalar(step)
    sums_, total, beyond = largest_changes(s, 3, 30, steps=2)
    assert sums_ < 1e-15 and total < 1e-13
    assert beyond == 0.0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("jump", [1, 2])
def test_values_of_new_blocks(device, jump):
    """Finer blocks take density times scalar from the slopes of the coarser cells, coarser ones the
    mean; a scalar that is the same everywhere stays so. The first scalar rises along x and y
    in the box of the new blocks, so that the limit of the slopes does not act."""
    s = solver(2, [], device, scalars=2, buoyant=False, scheme="weno5", diffusivity=0.004)
    s.set_scalar(lambda x, y: 1.2 + 0.01 * x + 0.005 * y, 0)
    s.set_scalar(1.25, 1)
    s.run(3)

    def fields():
        return [s.density(), *(s.density() * s.velocity()), s.density() * s.scalar(0)]

    before = fields()
    rebuild(s, [((16, 16), (48, 48), jump)])
    n = 2 ** jump
    inside = (slice(16 * n, 48 * n),) * 2
    worst = [0.0, 0.0, 0.0]
    for a, b in zip(before, fields()):
        for _ in range(jump):
            a = finer(a)
        worst[0] = np.maximum(worst[0], np.abs(a - b)[inside].max())
    worst[2] = np.abs(s.scalar(1) - 1.25).max()
    s.run(1)
    before = fields()
    rebuild(s, [])
    for a, b in zip(before, fields()):
        worst[1] = np.maximum(worst[1], np.abs(a.reshape(N[2], n, N[2], n).mean(axis=(1, 3)) - b).max())
    worst[2] = np.maximum(worst[2], np.abs(s.scalar(1) - 1.25).max())
    print(f"largest difference: finer blocks {worst[0]:.1e}, coarser blocks {worst[1]:.1e}; "
          f"a uniform scalar changes by {worst[2]:.1e}")
    assert np.max(worst) < 5e-15


@pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scheme, dim", [("fv", 2), ("weno5", 2), ("weno5", 3)])
@pytest.mark.parametrize("gradient", [0.0, 0.02])
def test_layers_at_rest_stay_at_rest(device, scheme, dim, gradient):
    """The closed box of test_refined_rebuild_scalars.py with a finite-volume scalar. Without a
    gradient the buoyancy is a uniform force that the pressure balances; with one the density of
    the state at rest is a parabola. Blocks that change must not make the velocity larger than it
    is with blocks that stay."""
    speed = []
    for moving in (False, True):
        s = layers(dim, boxes_at(START[dim], 3), device, gradient, scheme=scheme)
        place = np.random.default_rng(5)
        for _ in range(40 if dim == 2 else 8):
            s.run(4)
            if moving:
                rebuild(s, boxes_at(somewhere(place, dim), 3))
        s.run(4)
        speed.append(np.abs(s.velocity()).max())
    print(f"largest velocity, blocks that stay {speed[0]:.1e}, blocks that change {speed[1]:.1e}")
    # "fv" keeps the bounds of the scalar, so the limit of the slopes takes the values that are there at a
    # wall and new cells beside it get the value of the coarse cell: the profile is flat there for one cell.
    # Measured on a CPU with the gradient, 2D: 7.9e-8 with blocks that stay, 2.5e-7 with blocks that change
    # ("weno5", which continues the line at a wall, is within the factor 3).
    assert speed[1] < (5 if scheme == "fv" else 3) * speed[0] + 1e-14


def thermal(device, scheme, max_level=None, n=1, steps=800, **kw):
    """A warm spot in a closed box rises; ``n`` cells per level-0 cell on a uniform grid, or the
    levels that follow the flow."""
    size, tau, diffusivity = 64, 0.56, 0.002
    s = lf.Solver((n * size,) * 2, tau=0.5 + n * (tau - 0.5), device=device,
                  **({} if max_level is None else dict(refine=[])), **kw)
    ids = np.zeros(s.shape, dtype=np.uint8)
    ids[:n] = ids[-n:] = ids[:, :n] = ids[:, -n:] = s.add_boundary("wall")
    s.geometry = ids
    s.add_scalar(n * diffusivity, expansion=1.0, reference=0.0, scheme=scheme)
    s.gravity = (0.0, -2e-4 / n)
    if max_level:
        s.set_adaptive_refinement(vorticity=0.1, velocity=0.05, max_level=max_level, every=20)
    x, y = np.meshgrid(*[(np.arange(n * size) + 0.5) / n] * 2, indexing="ij")
    s.set_scalar(np.exp(-((x - 32) ** 2 + (y - 20) ** 2) / (2 * 5.0**2)))
    first = s.total_scalar(0)
    s.run(n * steps)
    return s, first


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scheme", ["fv", "weno5"])
def test_a_warm_spot_rises(device, scheme):
    """Buoyancy makes the flow, the levels come with its vortices: the scalar and the velocity
    against the uniform grid of the finest level at the same time, with those of the uniform
    level-0 grid for comparison; the total of the scalar stays."""
    fine, _ = thermal(device, scheme, n=2)
    mean = [a.reshape(a.shape[:-2] + (64, 2, 64, 2)).mean(axis=(-3, -1)) for a in (fine.scalar(), fine.velocity())]
    (coarse, _), (s, first) = thermal(device, scheme), thermal(device, scheme, max_level=1)
    report = s._c.adaptive_report()
    errors = [[np.abs(a - b).max() / np.abs(b).max() for a, b in zip(fields, mean)]
              for fields in ((coarse.scalar(), coarse.velocity()), (s.scalar(0, 0), s.velocity(0)))]
    drift = (s.total_scalar(0) - first) / first
    print(f"levels {np.bincount(s.level_map(1).ravel())}, changes {report['changes']}, largest velocity "
          f"{np.abs(mean[1]).max():.4f}; difference from the fine grid (scalar, velocity): level 0 "
          f"{errors[0][0]:.2e} {errors[0][1]:.2e}, levels that follow {errors[1][0]:.2e} {errors[1][1]:.2e}; "
          f"the total of the scalar changes by {drift:+.1e} of it")
    assert report["changes"] > 0 and s.level_map().max() == 1 and s.level_map().min() == 0
    assert errors[1][0] < errors[0][0] and errors[1][1] < errors[0][1]
    # The faces between two levels do not keep the mass of the flow to round-off, and the scalar keeps the
    # sum of density times value: measured on a CPU +1.4e-7 and -1.5e-7 here, -1.4e-8 with a fixed band of
    # level 1 (mass -1.8e-7), 8e-14 on a uniform grid; a change of blocks itself 3e-17.
    assert abs(drift) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("units", ["SI", "dimensionless"])
def test_simulation(device, units):
    """Salt in a square cavity with a warm wall on the left and a cold one on the right (Ra = 1e4,
    Pr = 0.71): heat on the lattice, salt with weno5 and bounds, a hundred times less diffusive,
    lighter fluid at the top. The calls of a fixed refined grid, in SI units with gravity and
    expansion coefficients and in free-fall units with buoyancy vectors. Level 1 comes with the flow
    along the walls; the fields against level 1 everywhere."""
    ra, pr = 1e4, 0.71
    if units == "SI":
        h, step, nu, t0, g = 0.05, 10.0, 1.5e-5, 300.0, 9.81
        kappa = nu / pr
        beta = ra * nu * kappa / (g * step * h**3)
        u = np.sqrt(g * beta * step * h)  # free fall
    else:
        h, step, t0, u = 1.0, 1.0, 0.0, 1.0
        nu, kappa = np.sqrt(pr / ra), 1 / np.sqrt(ra * pr)

    def cavity(refine):
        sim = lf.Simulation(x=(0.0, h), y=(0.0, h), ref_length=h, cells=32, ref_velocity=u, viscosity=nu,
                            density=1.2, periodic=(False, False), device=device, refine=refine)
        if units == "SI":
            sim.set_gravity((0.0, -g))
            sim.add_scalar(kappa, initial=t0, expansion=beta, reference=t0, name="T")
            sim.add_scalar(kappa / 100, expansion=-0.2 * beta * step, reference=0.5, name="S", scheme="weno5",
                           bounds=(0.0, 1.0))
        else:
            sim.add_scalar(kappa, buoyancy=(0.0, 1.0), name="T")
            sim.add_scalar(kappa / 100, buoyancy=(0.0, -0.2), reference=0.5, name="S", scheme="weno5", bounds=(0.0, 1.0))
        sim.set_boundary("x-", "wall", scalar={"T": t0 + step / 2})
        sim.set_boundary("x+", "wall", scalar={"T": t0 - step / 2})
        x, y = np.meshgrid(*sim.coordinates(level=0), indexing="ij")
        sim.set_scalar(0.5 - 0.5 * np.tanh((y / h - 0.5) / 0.1), "S")
        return sim

    sim, fixed = cavity([]), cavity([((0.0, 0.0), (h, h), 1)])
    sim.set_adaptive_refinement(vorticity=0.02, max_level=1, every=50 * sim.units.dt)
    assert sim.solver.level_map().max() == 0
    steps = round(10 * h / u / sim.units.dt)
    for run in (sim, fixed):
        run.run(steps=steps)
    report = sim.solver._c.adaptive_report()
    difference = [np.abs(sim.scalar(name) - fixed.scalar(name)).max() / scale for name, scale in (("T", step), ("S", 1.0))]
    difference.append(np.abs(sim.velocity() - fixed.velocity()).max() / np.abs(fixed.velocity()).max())
    salt = sim.scalar("S")
    print(f"{steps} steps, levels {np.bincount(sim.solver.level_map().ravel())}, changes {report['changes']}, "
          f"largest velocity {np.abs(fixed.velocity()).max() / u:.3f} u; largest difference from level 1 everywhere: "
          f"T {difference[0]:.2e} of the step, S {difference[1]:.2e}, velocity {difference[2]:.2e} of the largest; "
          f"S in [{salt.min():.3e}, 1 {salt.max() - 1:+.1e}]")
    assert report["changes"] > 0 and sim.solver.level_map().max() == 1
    assert salt.min() >= 0.0 and salt.max() <= 1.0
    assert np.max(difference) < 0.05

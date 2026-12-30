"""New blocks during a run with a uniform body force (``body_force``), in 2D and 3D: what
test_refined_rebuild.py checks for the flow alone, with the compiled class
(``solver._c.rebuild(boxes)``), and the levels that follow the flow (``set_adaptive_refinement``).

The populations hold half of the force of the last step, 2^-L F / 2 on level L, so their first
moment depends on the level. What moves is the momentum that ``velocity()`` shows."""
import numpy as np
import pytest

import lattiflow as lf
from lattiflow.ecs import _RECORD_POWERS, _VELOCITIES
from test_refined_rebuild import exact_sum

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
LATTICES = [("D2Q9", 2), ("D3Q19", 3), ("D3Q27", 3)]
N = {2: 64, 3: 32}  # level-0 cells per side: 4 x 4 blocks, 2 x 2 x 2 blocks
FORCE = (3e-5, -2e-5, 1e-5)
MODELS = {"bgk": {}, "trt": dict(collision="trt"), "mrt": dict(collision="mrt"), "hrr": dict(collision="hrr"),
          "les": dict(smagorinsky=0.1), "first order": dict(forcing="first_order"),
          "trt, first order": dict(collision="trt", forcing="first_order")}


def waves(*x):
    """A mean flow with a wave along every axis, free of divergence."""
    dim = len(x)
    k = 2 * np.pi / N[dim]
    return tuple(0.03 - 0.02 * a + 0.015 * np.sin(k * x[(a + 1) % dim] + a) for a in range(dim))


def boxes_at(corner, levels):
    """Level 1 in a square (cube) with the lower corner ``corner``, level 2 inside it."""
    lo = np.asarray(corner, float)
    size, edge = (20, 6) if len(lo) == 2 else (14, 5)
    boxes = [(tuple(lo), tuple(lo + size), 1)]
    if levels == 3:
        boxes.append((tuple(lo + edge), tuple(lo + size - edge), 2))
    return boxes


def somewhere(place, dim):
    return place.uniform(0, N[dim] - (20 if dim == 2 else 14), dim)


def solver(dim, boxes, device="cpu", force=FORCE, velocity=waves, closed=False, **kw):
    """``closed``: walls on all sides, on the faces of level-0 cells."""
    s = lf.Solver((N[dim],) * dim, tau=0.6, device=device, refine=boxes, **kw)
    if closed:
        wall = s.add_boundary("wall")
        s.geometry = lambda *x: np.where(np.any([(c < 1) | (c > N[dim] - 1) for c in x[:dim]], axis=0), wall, 0)
    s.body_force = force[:dim]
    if velocity is not None:
        s.set_fields(1.0, velocity)
    return s


def rebuild(s, boxes, **kw):
    pad = (0.0,) * (3 - s.dim)
    return s._c.rebuild([((*lo, *pad), (*hi, *pad), level) for lo, hi, level in boxes], **kw)


def shown(s):
    """Mass and momentum as density() and velocity() show them, in level-0 cell volumes."""
    rho, u = s.density(), s.velocity()
    axes = tuple(range(1, s.dim + 1))
    both = np.array([exact_sum(rho), *exact_sum(rho * u, axes)])
    return both / (2 ** s.dim) ** (s.num_levels - 1)


def stored(s):
    """Mass and first moment of the stored populations, in level-0 cell volumes."""
    f = exact_sum(s.populations(), tuple(range(s.dim)))
    c = _VELOCITIES[s.dim][:, :len(f)]
    return np.array([f.sum(), *(c * f).sum(axis=1)]) / (2 ** s.dim) ** (s.num_levels - 1)


def held(s, force=FORCE):
    """Half of the force of the last step in the populations of all cells, 2^-L F / 2 on level L."""
    part = (0.5 ** s.level_map()).sum() / (2 ** s.dim) ** (s.num_levels - 1)
    return np.array([0.0, *(0.5 * part * np.array(force[:s.dim]))])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lattice, dim", LATTICES)
def test_the_same_boxes_change_nothing(device, lattice, dim):
    """Every block goes to new arrays: bit for bit the run without that."""
    boxes = boxes_at((16, 24) if dim == 2 else (9, 9, 9), 3)
    runs = []
    for again in (False, True):
        s = solver(dim, boxes, device, lattice=lattice)
        for _ in range(3):
            s.run(2)
            if again:
                assert not rebuild(s, boxes, always=True)["changed"]
        s.run(2)
        runs.append([s.populations()] + [s.interface_records(L) for L in range(3)])
    assert all(np.array_equal(a, b) for a, b in zip(*runs))


@pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lattice, dim, levels, rebuilds, model, closed", [
    ("D2Q9", 2, 3, 60, "bgk", False), ("D2Q9", 2, 3, 30, "bgk", True), ("D2Q9", 2, 2, 30, "trt", False),
    ("D2Q9", 2, 3, 30, "mrt", False), ("D2Q9", 2, 3, 30, "hrr", False), ("D2Q9", 2, 3, 30, "les", False),
    ("D2Q9", 2, 3, 30, "first order", False), ("D2Q9", 2, 3, 30, "trt, first order", False),
    ("D3Q19", 3, 2, 20, "bgk", False), ("D3Q19", 3, 3, 5, "bgk", True), ("D3Q27", 3, 2, 10, "trt", False)])
def test_mass_and_momentum_are_kept(device, lattice, dim, levels, rebuilds, model, closed):
    """Other blocks each time, in the middle of the flow. The sums of density() and of density() *
    velocity() stay. The first moment of the stored populations changes with the levels, by half of
    the force of the cells that changed theirs, and by nothing else."""
    start = (16, 24) if dim == 2 else (9, 9, 9)
    s = solver(dim, boxes_at(start, levels), device, lattice=lattice, closed=closed, **MODELS[model])
    worst, moment = largest_changes(s, levels, rebuilds)
    assert worst.max() < 1e-14  # the limit of test_refined_rebuild.py; measured on a CPU: 3e-17 at most
    if not closed:  # the cells of a wall keep populations that are not part of the flow
        assert moment.max() < 1e-14  # measured on a CPU: 4e-17 at most


def largest_changes(s, levels, rebuilds):
    """The largest change of shown() and of stored() - held() in one rebuild, over the mass."""
    place = np.random.default_rng(1)
    changed, worst, moment = 0, np.zeros(1 + s.dim), np.zeros(1 + s.dim)
    while changed < rebuilds:
        s.run(1)
        before, first = shown(s), stored(s) - held(s)
        changed += rebuild(s, boxes_at(somewhere(place, s.dim), levels))["changed"]
        worst = np.maximum(worst, (np.abs(shown(s) - before) / before[0]).astype(float))
        moment = np.maximum(moment, (np.abs(stored(s) - held(s) - first) / before[0]).astype(float))
    print(f"largest change in one rebuild, over the mass: shown {worst}, stored less the half force {moment}")
    return worst, moment


@pytest.mark.parametrize("device", DEVICES)
def test_single_precision(device):
    """The same sums in single precision, to its round-off."""
    if not lf._core.single_precision_available():
        pytest.skip("single precision (configured without -DLATTIFLOW_SINGLE_PRECISION=ON)")
    s = solver(2, boxes_at((16, 24), 3), device, precision="single")
    worst, moment = largest_changes(s, 3, 30)
    assert worst.max() < 1e-7 and moment.max() < 1e-7  # measured on a CPU: 3.9e-9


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
    """As without a force: finer blocks take density and momentum from the slopes of the coarser
    cells, coarser ones the mean."""
    s = solver(2, [], device)
    s.run(3)
    flow = [s.density(), *(s.density() * s.velocity())]
    rebuild(s, [((16, 16), (48, 48), jump)])
    n = 2 ** jump
    inside = (slice(16 * n, 48 * n),) * 2
    worst = [0.0, 0.0]
    for a, b in zip(flow, [s.density(), *(s.density() * s.velocity())]):
        for _ in range(jump):
            a = finer(a)
        worst[0] = np.maximum(worst[0], np.abs(a - b)[inside].max())
    s.run(1)
    flow = [s.density(), *(s.density() * s.velocity())]
    rebuild(s, [])
    for a, b in zip(flow, [s.density(), *(s.density() * s.velocity())]):
        worst[1] = np.maximum(worst[1], np.abs(a.reshape(N[2], n, N[2], n).mean(axis=(1, 3)) - b).max())
    print(f"largest difference: finer blocks {worst[0]:.1e}, coarser blocks {worst[1]:.1e}")
    assert np.max(worst) < 1e-14  # 1.1e-15 in the wheel for Linux


def weights(dim, q):
    w = {(2, 9): (4 / 9, 1 / 9, 1 / 36), (3, 19): (1 / 3, 1 / 18, 1 / 36),
         (3, 27): (8 / 27, 2 / 27, 1 / 54, 1 / 216)}[dim, q]
    return np.array(w)[(_VELOCITIES[dim][:, :q] ** 2).sum(axis=0)]


def set_at_rest(s, force):
    """The fluid at rest under a uniform force that its pressure balances: rho = 1 + 3 F . (x - x0),
    which the lattice holds to round-off on every level. The populations after the collision are
    w_i (rho + 3/2 c_i . F_L), those before it w_i (rho - 3/2 c_i . F_L), with F_L = 2^-L F."""
    dim, top = s.dim, s.num_levels - 1
    q = s.populations().shape[-1]
    c, w, f = _VELOCITIES[dim][:, :q], weights(dim, q), np.array(force[:dim])

    def density(*x):
        return 1 + 3 * sum(f[a] * (x[a] - N[dim] / 2) for a in range(dim))

    level = s.level_map()
    fine = np.meshgrid(*[np.arange(N[dim] << top)] * dim, indexing="ij")
    centre = [(np.floor(x / 2.0 ** (top - level)) + 0.5) / 2.0 ** level for x in fine]  # of the cell that owns it
    s.set_populations(w * (density(*centre)[..., None] + 1.5 * (f @ c) * (0.5 ** level)[..., None]))
    for L in range(s.num_levels):
        x = (s.interface_cells(L).T + 0.5) / 2 ** L
        before = w * (density(*x)[:, None] - 1.5 * (f @ c) / 2 ** L)
        s.set_interface_records(np.array([(before * np.prod(c.T ** np.array(p), axis=1)).sum(axis=1)
                                          for p in _RECORD_POWERS[dim]]).T, L)


@pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lattice, dim, model", [("D2Q9", 2, m) for m in MODELS] +
                         [("D3Q19", 3, "bgk"), ("D3Q19", 3, "mrt"), ("D3Q27", 3, "trt")])
def test_rest_stays_rest(device, lattice, dim, model):
    """A closed box with a force that the pressure balances. Blocks that stay keep the fluid at
    rest to round-off; so do blocks that change 40 times (10 times in 3D), at random places."""
    force = (1e-3, -2e-3, 1.5e-3)
    start = (16, 24) if dim == 2 else (9, 9, 9)
    speed = []
    for moving in (False, True):
        s = solver(dim, boxes_at(start, 3), device, force, None, True, lattice=lattice, **MODELS[model])
        set_at_rest(s, force)
        place = np.random.default_rng(5)
        for _ in range(40 if dim == 2 else 10):
            s.run(2)
            if moving:
                rebuild(s, boxes_at(somewhere(place, dim), 3))
        s.run(2)
        speed.append(np.abs(s.velocity()).max())
    print(f"largest velocity, blocks that stay {speed[0]:.1e}, blocks that change {speed[1]:.1e}")
    assert speed[0] < 1e-14 and speed[1] < 1e-14  # measured on a CPU: 3e-15 and 1e-15 at most


@pytest.mark.parametrize("first, then", [(FORCE, (-1e-5, 4e-5, 0.0)), ((0.0, 0.0, 0.0), FORCE),
                                         (FORCE, (0.0, 0.0, 0.0))])
def test_a_force_set_after_the_last_step(first, then):
    """The new blocks continue the last step, with its force: another one for the steps to come
    changes nothing in them, and those steps use it."""
    states, runs = [], []
    for before in (True, False):
        s = solver(2, boxes_at((16, 24), 3), force=first)
        s.run(3)
        if before:
            s.body_force = then[:2]
        rebuild(s, boxes_at((40, 24), 3))
        states.append([s.populations()] + [s.interface_records(L) for L in range(3)])
        if not before:
            s.body_force = then[:2]
        s.run(3)
        runs.append(s.populations())
    assert all(np.array_equal(a, b) for a, b in zip(*states))
    assert np.array_equal(*runs)


def channel(dim, device, ny, tau, force, max_level=None, n=1, **kw):
    """A fluid at rest between two walls, y = 1 and y = ny - 1, pushed along x; ``n`` cells per
    level-0 cell on a uniform grid, or the levels that follow the flow."""
    shape = (32, ny) if dim == 2 else (16, ny, 16)
    s = lf.Solver(tuple(n * m for m in shape), tau=0.5 + n * (tau - 0.5), device=device,
                  **({} if max_level is None else dict(refine=[])), **kw)
    ids = np.zeros(s.shape, dtype=np.uint8)
    ids[:, :n] = ids[:, n * (ny - 1):] = s.add_boundary("wall")
    s.geometry = ids
    s.body_force = (force / n,) + (0.0,) * (dim - 1)
    if max_level:
        s.set_adaptive_refinement(vorticity=0.01, velocity=0.05, max_level=max_level, every=50)
    return s


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim, max_level", [(2, 2), (3, 1)])
def test_a_channel_driven_by_a_force(device, dim, max_level):
    """The flow starts from rest and the levels come with the shear at the walls. The velocity
    against the uniform grid of the finest level at the same time, with that of the uniform level-0
    grid for comparison."""
    ny, tau, steps = (64, 0.8, 3000) if dim == 2 else (32, 0.8, 1500)
    top = 0.05                                    # the largest velocity of the steady flow
    force = 8 * (tau - 0.5) / 3 * top / (ny - 2) ** 2
    n = 2 ** max_level
    fine = channel(dim, device, ny, tau, force, n=n)
    fine.run(n * steps)
    mean = fine.velocity()[0].reshape((fine.shape[0] // n, n, ny, n) + ((fine.shape[2] // n, n) if dim == 3 else ()))
    mean = mean.mean(axis=(1, 3) + ((5,) if dim == 3 else ()))
    coarse = channel(dim, device, ny, tau, force)
    coarse.run(steps)
    s = channel(dim, device, ny, tau, force, max_level)
    assert s.level_map().max() == 0
    s.run(steps)
    report = s._c.adaptive_report()
    errors = [np.abs(u[0] - mean).max() / mean.max() for u in (coarse.velocity(), s.velocity(0))]
    print(f"levels {np.bincount(s.level_map(max_level).ravel())}, changes {report['changes']}, "
          f"largest velocity {mean.max():.4f}; difference from the fine grid over it: level 0 {errors[0]:.2e}, "
          f"levels that follow {errors[1]:.2e}")
    assert report["changes"] > 0 and s.level_map().max() == max_level
    assert errors[1] < 0.5 * errors[0]  # measured on a CPU: 3.1e-4 and 8.1e-5 in 2D, 6.8e-4 and 6.9e-5 in 3D


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("units, timed", [("SI", False), ("dimensionless", True)])
def test_simulation(device, units, timed):
    """A channel between two walls that a pressure gradient drives from rest, with the calls of a
    fixed refined grid: in SI units, and with the equations made dimensionless (Re = 20) and a
    gradient that swings in time. Level 1 comes at the walls; against level 1 everywhere."""
    h, u, nu, rho = (0.02, 0.1, 1e-4, 1000.0) if units == "SI" else (1.0, 1.0, 1 / 20, 1.0)
    drop = 8 * rho * nu * u / h**2  # that of the steady flow with the largest velocity u

    def channel(refine):
        sim = lf.Simulation(x=(0.0, 2 * h), y=(0.0, h), ref_length=h, cells=32, ref_velocity=u, viscosity=nu,
                            density=rho, periodic=(True, False), device=device, refine=refine)
        if timed:
            period = 400 * sim.units.dt
            sim.set_body_force(pressure_gradient=lambda t: (drop * (1 + 0.5 * np.sin(2 * np.pi * t / period)), 0.0),
                               every=10 * sim.units.dt)
        else:
            sim.set_body_force(pressure_gradient=(drop, 0.0))
        return sim

    sim, fixed = channel([]), channel([((0.0, 0.0), (2 * h, h), 1)])
    sim.set_adaptive_refinement(vorticity=0.05, max_level=1, every=50 * sim.units.dt)
    assert sim.solver.level_map().max() == 0
    for run in (sim, fixed):
        run.run(steps=1500)
    assert sim.solver.body_force == fixed.solver.body_force
    report = sim.solver._c.adaptive_report()
    difference = np.abs(sim.velocity() - fixed.velocity()).max() / u
    print(f"levels {np.bincount(sim.solver.level_map().ravel())}, changes {report['changes']}, largest velocity "
          f"{fixed.velocity().max() / u:.3f} u; largest difference from level 1 everywhere {difference:.2e} u")
    assert report["changes"] > 0 and sim.solver.level_map().max() == 1
    assert difference < 5e-5  # measured on a CPU: 1.5e-5 and 1.1e-5

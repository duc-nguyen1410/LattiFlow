"""New blocks during a run with scalars of the lattice schemes (``add_scalar``): buoyancy and
gravity, source terms and the boundary rules of scalars, in 2D and 3D, with the compiled class
(``solver._c.rebuild(boxes)``) and with the levels that follow the flow
(``set_adaptive_refinement``). The flow alone: test_refined_rebuild.py; with a uniform force:
test_refined_rebuild_force.py.

A scalar moves as the flow does: a new coarser cell takes the mean of its fine cells, new finer
cells the value of the coarse cell plus its slopes, so the total of the scalar stays. With
buoyancy the force of a cell depends on its scalar; what moves is the momentum that
``velocity()`` shows."""
import numpy as np
import pytest

import lattiflow as lf
from lattiflow.ecs import _RECORD_POWERS, _VELOCITIES
from test_refined_rebuild import exact_sum
from test_refined_rebuild_force import DEVICES, FORCE, LATTICES, MODELS, N, boxes_at, finer, rebuild, shown, somewhere, waves, weights

G = 1e-4  # gravity, along -y
START = {2: (16, 24), 3: (9, 9, 9)}
SCALAR_WEIGHTS = {2: (1 / 3, (1 / 3, 1 / 6)), 3: (1 / 4, (1 / 4, 1 / 8))}  # c_s^2 and the weights of D2Q5, D3Q7


def hill(*x, at=0.4, width=5.0):
    """A smooth hill on the value 1, in the periodic box."""
    n = N[len(x)]
    d2 = sum((c - at * n - n * np.round((c - at * n) / n)) ** 2 for c in x)
    return 1 + np.exp(-d2 / (2 * width**2))


def solver(dim, boxes, device="cpu", scalars=1, buoyant=True, source=False, closed=False, force=(0.0, 0.0, 0.0),
           prandtl=None, scheme="lattice", diffusivity=0.02, **kw):
    """``scalars`` scalars with a hill each in the flow ``waves``. ``buoyant``: gravity, and the
    scalars expand the fluid (the second one makes it denser). ``source``: every kind of source
    term on the first scalar. ``closed``: walls on all sides, on the faces of level-0 cells.
    ``prandtl``: the turbulent Prandtl number of an eddy diffusivity (with ``smagorinsky``).
    ``scheme``, ``diffusivity``: of the scalars (the second one has twice the diffusivity)."""
    s = lf.Solver((N[dim],) * dim, tau=0.6, device=device, refine=boxes, **kw)
    if closed:
        wall = s.add_boundary("wall")
        s.geometry = lambda *x: np.where(np.any([(c < 1) | (c > N[dim] - 1) for c in x[:dim]], axis=0), wall, 0)
    for i in range(scalars):
        s.add_scalar(diffusivity * (1 + i), expansion=(0.5 - i if buoyant else 0.0), reference=1.0,
                     turbulent_prandtl=prandtl, scheme=scheme)
    if buoyant:
        s.gravity = (0.0, -G, 0.0)[:dim]
    s.body_force = force[:dim]
    s.set_fields(1.0, waves)
    for i in range(scalars):
        s.set_scalar(lambda *x, i=i: hill(*x, at=0.4 + 0.25 * i), i)
    if source:
        s.set_scalar_source(0, rate=2e-5, velocity=(3e-3, -2e-3, 1e-3)[:dim],
                            field=lambda *x: 1e-4 * np.sin(2 * np.pi * x[0] / N[dim]))
    return s


def sums(s):
    """Mass and momentum as shown(), then for every scalar the sum of scalar() and total_scalar(), all
    in level-0 cell volumes."""
    fine = (2 ** s.dim) ** (s.num_levels - 1)
    values = [*shown(s)]
    for i in range(s.num_scalars):
        values += [exact_sum(s.scalar(i)) / fine, s.total_scalar(i)]
    return np.array(values, dtype=object)


def state(s):
    return ([s.populations()] + [s.populations(i) for i in range(s.num_scalars)] +
            [s.scalar(i) for i in range(s.num_scalars)] + [s.interface_records(L) for L in range(s._c.num_levels)])


@pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lattice, dim", LATTICES)
@pytest.mark.parametrize("source", [False, True])
def test_the_same_boxes_change_nothing(device, lattice, dim, source):
    """Every block goes to new arrays: bit for bit the run without that."""
    boxes = boxes_at(START[dim], 3)
    runs = []
    for again in (False, True):
        s = solver(dim, boxes, device, scalars=2, source=source, force=FORCE, lattice=lattice)
        for _ in range(3):
            s.run(2)
            if again:
                assert not rebuild(s, boxes, always=True)["changed"]
        s.run(2)
        runs.append(state(s))
    assert all(np.array_equal(a, b) for a, b in zip(*runs))


def largest_changes(s, levels, rebuilds):
    """The largest change in one rebuild of the sums of density(), of density() * velocity() and of
    every scalar(), over the mass or the total of the scalar; that of total_scalar(); and how far
    total_scalar(), which adds the cells in the precision of the solver and block by block, is from
    the sum of scalar() in one and the same state."""
    place = np.random.default_rng(2)
    changed, worst, apart = 0, 0.0, 0.0
    while changed < rebuilds:
        s.run(1)
        before = sums(s)
        changed += rebuild(s, boxes_at(somewhere(place, s.dim), levels))["changed"]
        scale = np.concatenate([np.full(1 + s.dim, before[0]), np.abs(before[1 + s.dim:])])
        worst = np.maximum(worst, (np.abs(sums(s) - before) / scale).astype(float))
        apart = max(apart, np.abs((before[2 + s.dim::2] - before[1 + s.dim::2]) / before[1 + s.dim::2]).max())
    flow, shown, total = worst[:1 + s.dim], worst[1 + s.dim::2], worst[2 + s.dim::2]
    print(f"largest change in one rebuild: mass and momentum over the mass {flow}, sum of scalar() over itself "
          f"{shown}, total_scalar() {total} (it is {apart:.1e} from the sum of scalar() in one state)")
    return np.maximum(flow.max(), shown.max()), total.max()


@pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lattice, dim, levels, rebuilds, options", [
    ("D2Q9", 2, 3, 40, dict(scalars=2)),
    ("D2Q9", 2, 3, 30, dict(buoyant=False)),
    ("D2Q9", 2, 3, 30, dict(scalars=2, source=True, force=FORCE)),
    ("D2Q9", 2, 2, 30, dict(closed=True, source=True)),
    ("D2Q9", 2, 3, 20, dict(collision="trt")), ("D2Q9", 2, 3, 20, dict(collision="mrt", source=True)),
    ("D2Q9", 2, 3, 20, dict(collision="hrr")), ("D2Q9", 2, 3, 20, dict(smagorinsky=0.1)),
    ("D2Q9", 2, 3, 20, dict(smagorinsky=0.1, prandtl=0.85, source=True)),
    ("D2Q9", 2, 3, 20, dict(forcing="first_order", force=FORCE)),
    ("D3Q19", 3, 2, 12, dict(scalars=2)), ("D3Q19", 3, 3, 4, dict(closed=True, source=True)),
    ("D3Q27", 3, 2, 8, dict(collision="trt", source=True, force=FORCE))])
def test_mass_momentum_and_scalars_are_kept(device, lattice, dim, levels, rebuilds, options):
    """Other blocks each time, in the middle of the flow: the sums of density(), of density() *
    velocity() and of every scalar stay."""
    s = solver(dim, boxes_at(START[dim], levels), device, lattice=lattice, **options)
    sums_, total = largest_changes(s, levels, rebuilds)
    # measured on a CPU: 4.3e-17 at most. total_scalar(): 2.6e-15 in 2D and 2.3e-14 in 3D, the round-off of
    # its own sum over the cells: it is as far from the sum of scalar() in one state (1.8e-14 in 3D)
    assert sums_ < 1e-16 and total < 1e-13


@pytest.mark.parametrize("device", DEVICES)
def test_single_precision(device):
    """The same sums in single precision, to its round-off."""
    if not lf._core.single_precision_available():
        pytest.skip("single precision (configured without -DLATTIFLOW_SINGLE_PRECISION=ON)")
    s = solver(2, boxes_at(START[2], 3), device, scalars=2, source=True, precision="single")
    sums_, total = largest_changes(s, 3, 30)
    assert sums_ < 1e-7 and total < 1e-7  # measured on a CPU: 3.8e-9 (mass), 2.2e-8 (scalars)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("jump", [1, 2])
@pytest.mark.parametrize("source", [False, True])
def test_values_of_new_blocks(device, jump, source):
    """Finer blocks take the scalar from the slopes of the coarser cells, coarser ones the mean; so
    do the density and the momentum beside it."""
    s = solver(2, [], device, source=source)
    s.run(3)

    def fields():
        return [s.density(), *(s.density() * s.velocity()), s.scalar(0)]

    before = fields()
    rebuild(s, [((16, 16), (48, 48), jump)])
    n = 2 ** jump
    inside = (slice(16 * n, 48 * n),) * 2
    worst = [0.0, 0.0]
    for a, b in zip(before, fields()):
        for _ in range(jump):
            a = finer(a)
        worst[0] = np.maximum(worst[0], np.abs(a - b)[inside].max())
    s.run(1)
    before = fields()
    rebuild(s, [])
    for a, b in zip(before, fields()):
        worst[1] = np.maximum(worst[1], np.abs(a.reshape(N[2], n, N[2], n).mean(axis=(1, 3)) - b).max())
    print(f"largest difference: finer blocks {worst[0]:.1e}, coarser blocks {worst[1]:.1e}")
    assert np.max(worst) < 2e-15  # measured on a CPU: 1.1e-15 and 6.7e-16


def layers(dim, boxes, device, gradient, expansion=0.5, reference=0.0, scheme="lattice", **kw):
    """A closed box under gravity with a scalar that changes linearly from the bottom wall (value
    1) to the top wall (value 1 + gradient * (N - 2)), the side walls insulated; set to the state
    at rest that the lattice holds on every level: C linear, the density with
    c_s^2 d rho / dy = F(C), a parabola."""
    n, diffusivity = N[dim], 0.02
    s = lf.Solver((n,) * dim, tau=0.6, device=device, refine=boxes, **kw)
    side = s.add_boundary("wall")
    bottom, top = s.add_boundary("wall", scalar=1.0), s.add_boundary("wall", scalar=1.0 + gradient * (n - 2))
    s.geometry = lambda *x: np.where(x[1] < 1, bottom, np.where(x[1] > n - 1, top, np.where(
        np.any([(c < 1) | (c > n - 1) for c in x[:dim]], axis=0), side, 0)))
    s.add_scalar(diffusivity, expansion=expansion, reference=reference, scheme=scheme)
    s.gravity = (0.0, -G, 0.0)[:dim]
    b = G * expansion  # F_y = b (C - reference)
    if scheme != "lattice":  # a finite-volume scalar: its values, before the populations of the flow
        s.set_scalar(lambda *x: 1.0 + gradient * (x[1] - 1))

    def value(y):
        return 1.0 + gradient * (y - 1)

    def density(y):  # c_s^2 (rho - 1) = integral of F from the middle
        return 1 + 3 * b * ((1.0 - reference) * (y - n / 2) + gradient * ((y - 1) ** 2 - (n / 2 - 1) ** 2) / 2)

    level = s.level_map()
    top_level = s.num_levels - 1
    y = np.meshgrid(*[np.arange(n << top_level)] * dim, indexing="ij")[1]
    y = (np.floor(y / 2.0 ** (top_level - level)) + 0.5) / 2.0 ** level  # of the cell that owns it
    q = s.populations().shape[-1]
    c, w = _VELOCITIES[dim][:, :q], weights(dim, q)
    force = (b * (value(y) - reference) * 0.5 ** level)[..., None]  # F_L
    s.set_populations(w * (density(y)[..., None] + 1.5 * c[1] * force))
    cs2, (w0, w1) = SCALAR_WEIGHTS[dim]
    cy = _VELOCITIES[dim][1, :1 + 2 * dim]
    ws = np.array([w0] + [w1] * (2 * dim))
    tau = (2.0 ** level * diffusivity / cs2 + 0.5)[..., None]
    if scheme == "lattice":
        s.set_populations(ws * (value(y)[..., None] - (tau - 1) * cy * (gradient * 0.5 ** level)[..., None]), 0)
    for L in range(s.num_levels):
        y = (s.interface_cells(L)[:, 1] + 0.5) / 2 ** L
        before = w * (density(y)[:, None] - 1.5 * c[1] * (b * (value(y) - reference) / 2 ** L)[:, None])
        flow = np.array([(before * np.prod(c.T ** np.array(p), axis=1)).sum(axis=1) for p in _RECORD_POWERS[dim]]).T
        flux = np.zeros((len(y), dim))
        flux[:, 1] = -(2.0 ** L * diffusivity / cs2 + 0.5) * cs2 * gradient / 2 ** L
        s.set_interface_records(np.column_stack([flow, value(y), flux]), L)
    return s


@pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lattice, dim, options", [("D2Q9", 2, {}), ("D2Q9", 2, dict(collision="trt")),
                                                   ("D2Q9", 2, dict(forcing="first_order")), ("D3Q19", 3, {})])
@pytest.mark.parametrize("gradient", [0.0, 0.02])
def test_layers_at_rest_stay_at_rest(device, lattice, dim, options, gradient):
    """Without a gradient the force is uniform (the buoyancy of the value 1) and the fluid stays at rest to round-off. With one
    the density of the state at rest is a parabola, which the slopes between the levels do not hold
    exactly: a small velocity comes at the edges of the levels, also when the blocks stay. Blocks
    that change must not make it larger."""
    speed = []
    for moving in (False, True):
        s = layers(dim, boxes_at(START[dim], 3), device, gradient, lattice=lattice, **options)
        place = np.random.default_rng(5)
        for _ in range(40 if dim == 2 else 8):
            s.run(2)
            if moving:
                rebuild(s, boxes_at(somewhere(place, dim), 3))
        s.run(2)
        speed.append(np.abs(s.velocity()).max())
    print(f"largest velocity, blocks that stay {speed[0]:.1e}, blocks that change {speed[1]:.1e}")
    if gradient == 0.0:
        assert np.max(speed) < 1e-14  # measured on a CPU: 1.9e-15 at most
    else:  # measured on a CPU: 3.9e-8 and 6.4e-8 to 7.0e-8 in 2D, 3.2e-9 and 8.7e-9 in 3D
        assert speed[1] < 3 * speed[0]


def box_of_rules(device, boxes):
    """A channel with every boundary rule of a scalar: the inlet gives its value, the outlet lets it
    out, the lower wall heats with a flux, the upper wall exchanges with the surroundings (Robin),
    and a block in the stream is insulated."""
    n = N[2]
    s = lf.Solver((n, n), tau=0.6, device=device, refine=boxes)
    inlet = s.add_boundary("velocity", velocity=(0.04, 0.0), scalar=1.0)
    outlet = s.add_boundary("pressure", scalar_bc="outflow")
    lower = s.add_boundary("wall", scalar=2e-3, scalar_bc="flux")
    upper = s.add_boundary("wall", scalar=2.0, scalar_bc="robin", scalar_transfer=0.05)
    block = s.add_boundary("wall", scalar_bc="zero_flux")
    s.geometry = lambda x, y: np.where(x < 1, inlet, np.where(x > n - 1, outlet, np.where(
        y < 1, lower, np.where(y > n - 1, upper, np.where((np.abs(x - 24) < 4) & (np.abs(y - 32) < 4), block, 0)))))
    s.add_scalar(0.02, expansion=0.5, reference=1.0)
    s.gravity = (0.0, -G)
    s.set_fields(1.0, lambda x, y: (0.04 + 0 * x, 0 * x))
    s.set_scalar(1.0)
    return s


@pytest.mark.parametrize("device", DEVICES)
def test_every_boundary_rule_of_a_scalar(device):
    """Value, zero flux, flux, Robin and outflow, with blocks that change beside each of them: the
    same blocks again change no bit, other blocks keep the sums, and the run is close to the one
    with blocks that stay."""
    boxes = boxes_at(START[2], 3)
    runs = []
    for again in (False, True):
        s = box_of_rules(device, boxes)
        for _ in range(3):
            s.run(20)
            if again:
                assert not rebuild(s, boxes, always=True)["changed"]
        runs.append(state(s))
    assert all(np.array_equal(a, b) for a, b in zip(*runs))

    fine, stays, moves = (box_of_rules(device, b) for b in ([((0, 0), (64, 64), 2)], boxes, boxes))
    place, worst = np.random.default_rng(4), 0.0
    for _ in range(30):
        fine.run(20)
        stays.run(20)
        moves.run(20)
        before = sums(moves)
        rebuild(moves, boxes_at(somewhere(place, 2), 3))
        scale = np.concatenate([np.full(3, before[0]), np.abs(before[3:])])
        worst = np.maximum(worst, (np.abs(sums(moves) - before) / scale).astype(float))
    reference = fine.scalar(0, 0)
    apart = [np.abs(run.scalar(0, 0) - reference) / np.ptp(reference) for run in (stays, moves)]
    print(f"largest change of the sums in one rebuild {worst}; scalar against level 2 everywhere on the cells of "
          f"level 0, over its range: blocks that stay {apart[0].max():.2e} (mean {apart[0].mean():.2e}), blocks "
          f"that change {apart[1].max():.2e} (mean {apart[1].mean():.2e})")
    assert worst[:4].max() < 1e-16 and worst[4] < 1e-13  # measured on a CPU: 3.5e-17 and 2.2e-15
    # measured on a CPU: largest 3.56e-2 and 3.54e-2 (at the edges of the block), mean 1.19e-3 and 5.4e-4
    assert apart[1].max() < 1.5 * apart[0].max() and apart[1].mean() < 2 * apart[0].mean()


def thermal(device, max_level=None, n=1, steps=800):
    """A warm spot in a closed box rises; ``n`` cells per level-0 cell on a uniform grid, or the
    levels that follow the flow."""
    size, tau, diffusivity = 64, 0.56, 0.005
    s = lf.Solver((n * size,) * 2, tau=0.5 + n * (tau - 0.5), device=device,
                  **({} if max_level is None else dict(refine=[])))
    ids = np.zeros(s.shape, dtype=np.uint8)
    ids[:n] = ids[-n:] = ids[:, :n] = ids[:, -n:] = s.add_boundary("wall")
    s.geometry = ids
    s.add_scalar(n * diffusivity, expansion=1.0, reference=0.0)
    s.gravity = (0.0, -2e-4 / n)
    if max_level:
        s.set_adaptive_refinement(vorticity=0.1, velocity=0.05, max_level=max_level, every=20)
    x, y = np.meshgrid(*[(np.arange(n * size) + 0.5) / n] * 2, indexing="ij")
    s.set_scalar(np.exp(-((x - 32) ** 2 + (y - 20) ** 2) / (2 * 5.0**2)))
    s.run(n * steps)
    return s


@pytest.mark.parametrize("device", DEVICES)
def test_a_warm_spot_rises(device):
    """Buoyancy makes the flow, the levels come with its vortices: the scalar and the velocity
    against the uniform grid of the finest level at the same time, with those of the uniform
    level-0 grid for comparison."""
    fine = thermal(device, n=2)
    mean = [a.reshape(a.shape[:-2] + (64, 2, 64, 2)).mean(axis=(-3, -1)) for a in (fine.scalar(), fine.velocity())]
    coarse, s = thermal(device), thermal(device, max_level=1)
    report = s._c.adaptive_report()
    errors = [[np.abs(a - b).max() / np.abs(b).max() for a, b in zip(fields, mean)]
              for fields in ((coarse.scalar(), coarse.velocity()), (s.scalar(0, 0), s.velocity(0)))]
    print(f"levels {np.bincount(s.level_map(1).ravel())}, changes {report['changes']}, largest velocity "
          f"{np.abs(mean[1]).max():.4f}; difference from the fine grid (scalar, velocity): level 0 "
          f"{errors[0][0]:.2e} {errors[0][1]:.2e}, levels that follow {errors[1][0]:.2e} {errors[1][1]:.2e}")
    assert report["changes"] > 0 and s.level_map().max() == 1 and s.level_map().min() == 0
    # measured on a CPU: level 0 3.50e-2 and 1.22e-2, levels that follow (3 changes, 3/8 of the box) 1.65e-2 and 6.2e-3
    assert errors[1][0] < 0.6 * errors[0][0] and errors[1][1] < 0.6 * errors[0][1]
    total = [fine.total_scalar(0) / 4, coarse.total_scalar(0), s.total_scalar(0)]
    print(f"total of the scalar: fine grid {total[0]:.9f}, level 0 {total[1]:.9f}, levels that follow {total[2]:.9f}")
    # The faces between two levels do not keep the total of a lattice scalar to round-off, on blocks that
    # stay either: measured on a CPU +2.8e-4 of it here, and +1.5e-4 with a fixed band of level 1.
    assert total[2] == pytest.approx(total[1], rel=1e-3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("units", ["SI", "dimensionless"])
def test_simulation(device, units):
    """A square cavity with a warm wall on the left and a cold one on the right (Ra = 1e4, Pr = 0.71), with
    the calls of a fixed refined grid: in SI units with gravity and an expansion coefficient, and in
    free-fall units with the buoyancy vector and a heat source that is a function of position. Level 1
    comes with the flow along the walls; the Nusselt number and the fields against level 1 everywhere."""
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
        else:
            sim.add_scalar(kappa, buoyancy=(0.0, 1.0), name="T",
                           source=lambda x, y: 0.2 * np.sin(np.pi * x) * np.cos(np.pi * y))
        sim.set_boundary("x-", "wall", scalar=t0 + step / 2)
        sim.set_boundary("x+", "wall", scalar=t0 - step / 2)
        return sim

    def nusselt(sim):  # the heat that the flow carries from wall to wall, over that of conduction
        return 1 + np.mean(sim.velocity()[0] * (sim.scalar("T") - t0)) * h / (kappa * step)

    sim, fixed = cavity([]), cavity([((0.0, 0.0), (h, h), 1)])
    sim.set_adaptive_refinement(vorticity=0.02, max_level=1, every=50 * sim.units.dt)
    assert sim.solver.level_map().max() == 0
    steps = round(10 * h / u / sim.units.dt)
    for run in (sim, fixed):
        run.run(steps=steps)
    report = sim.solver._c.adaptive_report()
    numbers = nusselt(sim), nusselt(fixed)
    difference = (np.abs(sim.scalar("T") - fixed.scalar("T")).max() / step,
                  np.abs(sim.velocity() - fixed.velocity()).max() / np.abs(fixed.velocity()).max())
    print(f"{steps} steps, levels {np.bincount(sim.solver.level_map().ravel())}, changes {report['changes']}, "
          f"largest velocity {np.abs(fixed.velocity()).max() / u:.3f} u; Nusselt number {numbers[0]:.5f}, with level 1 "
          f"everywhere {numbers[1]:.5f}; largest difference of T {difference[0]:.2e} of the step, of the velocity "
          f"{difference[1]:.2e} of the largest")
    assert report["changes"] > 0 and sim.solver.level_map().max() == 1
    # measured on a CPU: Nusselt numbers 2.20742 and 2.20741 (SI), 1.23849 and 1.23834; T 3.6e-5, velocity 8.0e-5
    assert abs(numbers[0] - numbers[1]) < 1e-3 * numbers[1] and np.max(difference) < 5e-4


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scheme", ["lattice", "weno5"])
def test_first_blocks_from_the_initial_flow_with_buoyancy(scheme, device):
    """The blocks that the initial flow asks for are made before the first step. With buoyancy the state
    after it is the one that the same blocks, given as boxes, start with."""
    r2 = lambda x, y: (x - 40) ** 2 + (y - 32) ** 2
    U = 0.05

    def make(boxes, adaptive):
        s = lf.Solver((96, 64), tau=0.52, refine=boxes, device=device)
        s.add_scalar(0.01, expansion=0.5, reference=1.0, scheme=scheme)
        s.gravity = (0.0, -1e-4)
        if adaptive:
            s.set_adaptive_refinement(vorticity=0.05, velocity=U, max_level=2, every=16)
        s.set_fields(lambda x, y: 1.0 + 0 * x, lambda x, y: (-U * (y - 32) / 6 * np.exp(-r2(x, y) / 72),
                                                             U * (x - 40) / 6 * np.exp(-r2(x, y) / 72)))
        s.set_scalar(lambda x, y: 1.0 + 0.2 * np.exp(-r2(x, y) / 50.0))
        s.build()
        return s

    a = make([], True)
    assert max(lv for lv, _, _ in a.blocks) == 2
    b = make([(lo, tuple(x + size for x in lo), lv) for lv, lo, size in a.blocks if lv > 0], False)
    assert sorted(a.blocks) == sorted(b.blocks)
    worst = []
    for _ in range(2):
        pairs = [(a.populations(), b.populations()), (a.scalar(0, 2), b.scalar(0, 2)), (a.velocity(2), b.velocity(2))]
        assert all(np.isfinite(x).all() for x, _ in pairs)
        worst.append(max(np.abs(x - y).max() for x, y in pairs))
        a.run(8), b.run(8)
    print(f"largest difference from the same blocks given as boxes: at the start {worst[0]:.1e}, after 8 steps {worst[1]:.1e}")
    assert worst[0] == 0.0

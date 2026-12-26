"""Blocks that change during a run in which a force per cell, a sponge layer, a drag, a rotation or
a Brinkman field acts (set_body_force_field, set_sponge, set_drag, set_rotation, set_brinkman).

What was given per cell is no part of the state of the flow: the blocks that stay keep it, and at
the cells of new blocks the function that was given is evaluated again (an array is interpolated,
as when the blocks were first built). The velocity is the one that velocity() shows, with half of
every force taken out of the populations; the new cells get the half of the force of their own
place, the sponge with their own rate and target."""

import numpy as np
import pytest

import lattiflow as lf
from test_follow import NX, NY, U, vortex
from test_refined_rebuild_force import DEVICES, N, boxes_at, rebuild, set_at_rest, somewhere
from test_refined_rebuild_force import solver as flow
from test_refined_rebuild_scalars import START, largest_changes, solver, sums


def layer(*x):
    """The rate of a sponge layer: none in the first half along x, then rising to 0.05."""
    return 0.05 * np.clip(2 * x[0] / N[len(x)] - 1, 0, 1) ** 2


def push(*x):
    """A force per cell, with a part that no pressure balances."""
    dim = len(x)
    k = 2 * np.pi / N[dim]
    return tuple(1e-5 * (1 + a) * np.sin(k * x[(a + 1) % dim] + 0.5 * a) + 2e-5 * np.cos(k * x[a])
                 for a in range(dim))


def stream(*x):
    """The velocity that a sponge layer pulls towards."""
    dim = len(x)
    k = 2 * np.pi / N[dim]
    return tuple(0.02 * np.cos(k * x[(a + 1) % dim]) - 0.01 * a for a in range(dim))


def warm(*x):
    """The values of a scalar that a sponge layer pulls towards."""
    return 1.5 + 0.3 * np.sin(2 * np.pi * x[1] / N[len(x)])


def state(s, scheme="lattice"):
    """Populations of the flow and of the scalars (a lattice scheme has them), the scalars, the
    velocity and the records at the faces between two levels."""
    lattice = [s.populations(i) for i in range(s.num_scalars)] if scheme == "lattice" else []
    return ([s.populations(), *lattice] + [s.scalar(i) for i in range(s.num_scalars)] + [s.velocity()] +
            [s.interface_records(L) for L in range(s._c.num_levels)])


def centres(dim):
    return np.meshgrid(*[np.arange(N[dim]) + 0.5] * dim, indexing="ij")


def give(s, what):
    """One of the inputs per cell; the scalars of the solver are pulled by a sponge layer."""
    dim, x = s.dim, centres(s.dim)
    turn = 0.02 if dim == 2 else (0.01, -0.005, 0.02)
    if what == "force, function":
        s.set_body_force_field(push)
    elif what == "force, array":
        s.set_body_force_field(np.array(push(*x)))
    elif what == "sponge":
        s.set_sponge(layer, velocity=(0.02, -0.01, 0.005)[:dim], scalars=[1.2] * s.num_scalars)
    elif what == "sponge, functions":
        s.set_sponge(layer, velocity=stream, scalars=[warm] * s.num_scalars)
    elif what == "sponge, arrays":
        s.set_sponge(layer(*x), velocity=np.array(stream(*x)), scalars=[warm(*x)] * s.num_scalars)
    elif what == "force and sponge":
        s.set_body_force_field(push)
        s.set_sponge(layer, velocity=stream, scalars=[warm] * s.num_scalars)
    elif what == "drag":
        s.set_drag((0.01, 0.03, 0.0)[:dim])
    elif what == "rotation":
        s.set_rotation(turn)
    elif what == "drag and rotation":
        s.set_drag(0.01)
        s.set_rotation(turn)
    elif what == "Brinkman":
        s.set_brinkman(lambda *x: 2 * layer(*x))
    else:
        raise ValueError(what)


INPUTS = ["force, function", "force, array", "sponge", "sponge, functions", "sponge, arrays", "force and sponge",
          "drag", "rotation", "drag and rotation", "Brinkman"]
CASES = ([(2, what, "lattice") for what in INPUTS] +
         [(2, "force, function", "weno5"), (2, "sponge, functions", "weno5"), (2, "force and sponge", "fv"),
          (3, "force, array", "lattice"), (3, "sponge, functions", "lattice"), (3, "rotation", "lattice"),
          (3, "force and sponge", "weno5")])


@pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim, what, scheme", CASES)
def test_the_same_boxes_change_nothing(device, dim, what, scheme):
    """Every block goes to new arrays, and so does what was given per cell: bit for bit the run
    without that."""
    boxes = boxes_at(START[dim], 3)
    runs = []
    for again in (False, True):
        s = solver(dim, boxes, device, scheme=scheme, diffusivity=0.02 if scheme == "lattice" else 0.004)
        give(s, what)
        for _ in range(3):
            s.run(2)
            if again:
                assert not rebuild(s, boxes, always=True)["changed"]
        s.run(2)
        runs.append(state(s, scheme))
    assert all(np.array_equal(a, b) for a, b in zip(*runs))


@pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim, what, scheme", CASES)
def test_mass_momentum_and_scalars_are_kept(device, dim, what, scheme):
    """Other blocks each time, in the middle of the flow: the sums of density(), of density() *
    velocity() and of every scalar stay, whatever acts on the fluid."""
    lattice = scheme == "lattice"
    s = solver(dim, boxes_at(START[dim], 3), device, scheme=scheme, diffusivity=0.02 if lattice else 0.004)
    give(s, what)
    if lattice:
        sums_, total = largest_changes(s, 3, 20 if dim == 2 else 4)
    else:  # density() * scalar() is what a finite-volume scalar keeps
        from test_refined_rebuild_fv import largest_changes as changes
        sums_, total, _ = changes(s, 3, 20 if dim == 2 else 4)
    assert sums_ < 1e-13 and total < 1e-13


@pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("what", ["force", "force and drag", "force and Brinkman"])
def test_rest_stays_rest(device, dim, what):
    """A closed box with a force, given cell by cell, that the pressure balances; a drag or a
    Brinkman field does nothing to a fluid at rest. Blocks that stay keep it at rest to round-off;
    so do blocks that change 40 times (10 times in 3D), at random places."""
    force = (1e-3, -2e-3, 1.5e-3)
    speed = []
    for moving in (False, True):
        s = flow(dim, boxes_at(START[dim], 3), device, (0.0, 0.0, 0.0), None, True)
        s.set_body_force_field(lambda *x: tuple(np.full(x[0].shape, f) for f in force[:dim]))
        if what == "force and drag":
            s.set_drag(0.02)
        elif what == "force and Brinkman":
            s.set_brinkman(lambda *x: 2 * layer(*x))
        set_at_rest(s, force)
        place = np.random.default_rng(5)
        for _ in range(40 if dim == 2 else 10):
            s.run(2)
            if moving:
                rebuild(s, boxes_at(somewhere(place, dim), 3))
        s.run(2)
        speed.append(np.abs(s.velocity()).max())
    print(f"largest velocity, blocks that stay {speed[0]:.1e}, blocks that change {speed[1]:.1e}")
    assert speed[0] < 1e-14 and speed[1] < 1e-14


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim", [2, 3])
def test_a_uniform_flow_in_a_sponge_layer_stays(device, dim):
    """The fluid moves with the velocity that the layer pulls towards, and its scalar has the value of
    the layer: nothing acts, and new blocks in the layer must not make a force of it."""
    u, value = (0.03, -0.02, 0.01)[:dim], 1.25
    off = []
    for moving in (False, True):
        s = lf.Solver((N[dim],) * dim, tau=0.6, device=device, refine=boxes_at(START[dim], 3))
        s.add_scalar(0.02)
        s.set_sponge(layer, velocity=u, scalars=[value])
        s.set_uniform(1.0, u)
        s.set_scalar(value)
        place = np.random.default_rng(7)
        for _ in range(30 if dim == 2 else 8):
            s.run(2)
            if moving:
                rebuild(s, boxes_at(somewhere(place, dim), 3))
        s.run(2)
        velocity = s.velocity() - np.reshape(u, (dim,) + (1,) * dim)
        off.append((np.abs(velocity).max(), np.abs(s.density() - 1).max(), np.abs(s.scalar() - value).max()))
    print(f"largest difference of velocity, density and scalar from the uniform state: blocks that stay "
          f"{off[0]}, blocks that change {off[1]}")
    # measured on a CPU, 2D: blocks that stay 1.8e-15, 9.3e-15 and 1.6e-14, blocks that change 1.3e-15,
    # 8.3e-15 and 1.1e-14
    assert max(off[0]) < 1e-13 and max(off[1]) < 1e-13


def test_a_force_per_cell_set_after_the_last_step():
    """Another force per cell for the steps to come, given before the blocks change or after it.
    Before: the state goes over to it at the change of blocks, as the start of the next run would
    do it, and the new blocks get the new force. The two orders differ by the error of moving that
    step with the blocks, not by more."""
    runs = []
    for before in (True, False):
        s = solver(2, boxes_at(START[2], 3))
        give(s, "force, function")
        s.run(3)
        if before:
            s.set_body_force_field(lambda x, y: tuple(-2 * f for f in push(x, y)))
        rebuild(s, boxes_at((40, 24), 3))
        if not before:
            s.set_body_force_field(lambda x, y: tuple(-2 * f for f in push(x, y)))
        s.run(3)
        runs.append(state(s))
    worst = max(np.abs(a - b).max() for a, b in zip(*runs))
    print(f"largest difference between a force per cell set before and after the rebuild: {worst:.1e} "
          f"(the force changes by up to {3 * 5e-5:.1e})")
    assert worst < 1e-5


def test_a_sponge_layer_set_after_the_last_step():
    """Another layer for the steps to come, given before the blocks change: the new blocks get it,
    and mass and scalar are what they were."""
    s = solver(2, boxes_at(START[2], 3))
    give(s, "sponge, functions")
    s.run(3)
    s.set_sponge(lambda x, y: 0.5 * layer(y, x), velocity=(0.01, 0.02), scalars=[1.1])
    before = sums(s)
    assert rebuild(s, boxes_at((40, 24), 3))["changed"]
    after = sums(s)
    change = np.abs((after - before) / before)[[0, 3, 4]]  # mass, sum of scalar(), total_scalar()
    print(f"change of the mass, of the sum of scalar() and of total_scalar() over themselves: {change}")
    assert change.max() < 1e-13
    s.run(3)
    assert all(np.isfinite(a).all() for a in state(s))


def channel(dim, device, ny, tau, force, plug, mode, max_level):
    """A fluid at rest between two walls, y = 1 and y = ny - 1, pushed along x by a force per cell
    that is larger in the middle; ``plug``: a Brinkman field across the channel. ``mode``: "fine",
    the finest level everywhere; "coarse", level 0 everywhere; "follow", the levels follow the flow."""
    shape = (32, ny) if dim == 2 else (16, ny, 16)
    boxes = [((0,) * dim, shape, max_level)] if mode == "fine" else []
    s = lf.Solver(shape, tau=tau, device=device, refine=boxes)
    ids = np.zeros(s.shape, dtype=np.uint8)
    ids[:, :1] = ids[:, ny - 1:] = s.add_boundary("wall")
    s.geometry = ids

    def pushed(*x):
        along = force * (1 + 0.5 * np.cos(2 * np.pi * (x[1] - ny / 2) / ny))
        return (along,) + (np.zeros_like(along),) * (dim - 1)

    s.set_body_force_field(pushed)
    if plug:
        s.set_brinkman(lambda *x: 0.02 * np.exp(-((x[0] - shape[0] / 2) / 3.0) ** 2))
    if mode == "follow":
        s.set_adaptive_refinement(vorticity=0.01, velocity=0.05, max_level=max_level, every=50)
    return s


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim, max_level, plug", [(2, 2, False), (2, 2, True), (3, 1, True)])
def test_a_channel_driven_by_a_force_per_cell(device, dim, max_level, plug):
    """The flow starts from rest and the levels come with the shear at the walls, through the force
    per cell and through the Brinkman field of a plug. The velocity against the finest level
    everywhere at the same time, with that of level 0 everywhere for comparison."""
    ny, tau, steps = (64, 0.8, 3000) if dim == 2 else (32, 0.8, 1500)
    force = 8 * (tau - 0.5) / 3 * 0.05 / (ny - 2) ** 2
    fine, coarse, s = (channel(dim, device, ny, tau, force, plug, mode, max_level)
                       for mode in ("fine", "coarse", "follow"))
    assert s.level_map().max() == 0
    for run in (fine, coarse, s):
        run.run(steps)
    report = s._c.adaptive_report()
    mean = fine.velocity(0)
    errors = [np.abs(run.velocity(0) - mean).max() / np.abs(mean).max() for run in (coarse, s)]
    print(f"levels {np.bincount(s.level_map(max_level).ravel())}, changes {report['changes']}, "
          f"largest velocity {np.abs(mean).max():.4f}; difference from the finest level everywhere over it: "
          f"level 0 {errors[0]:.2e}, levels that follow {errors[1]:.2e}")
    assert report["changes"] > 0 and s.level_map().max() == max_level
    assert errors[1] < errors[0]


def sponge_at_the_end(x, y):
    """The rate of a layer over the last third of the box."""
    return 0.05 * np.clip((x - 64.0) / 24.0, 0, 1) ** 2 * (x < NX - 2)


@pytest.mark.parametrize("device", DEVICES)
def test_a_vortex_enters_a_sponge_layer(device):
    """A vortex that the flow carries into a sponge layer: with the levels that follow it against the
    finest level everywhere, at the same time; and what is left of it against the run without a
    layer."""
    steps = 1100  # the vortex goes 55 cells, from x = 24 into the layer that begins at x = 64

    def box(refine, follow, sponge=True):
        s = lf.Solver((NX, NY), tau=0.52, device=device, refine=refine)
        if follow:
            s.set_adaptive_refinement(vorticity=0.05, velocity=U, max_level=2, every=16)
        if sponge:
            s.set_sponge(sponge_at_the_end, velocity=(U, 0.0))
        s.set_fields(1.0, vortex)
        return s

    fine, free, s = box([((0, 0), (NX, NY), 2)], False), box([], True, False), box([], True)
    for run in (fine, free, s):
        run.run(steps)
    report = s._c.adaptive_report()
    carried = np.array([U, 0.0])[:, None, None]
    left = [np.abs(run.velocity(2) - carried).max() / U for run in (free, fine, s)]
    difference = np.abs(s.velocity(2) - fine.velocity(2)).max() / U
    print(f"levels {np.bincount(s.level_map(2).ravel(), minlength=3)}, changes {report['changes']}; largest "
          f"velocity of the vortex over U: without a layer {left[0]:.3f}, finest level everywhere {left[1]:.3f}, "
          f"levels that follow {left[2]:.3f}; largest difference of the two {difference:.2e} U")
    assert report["changes"] > 0
    assert left[2] < 0.5 * left[0] and difference < 0.05


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("units", ["SI", "dimensionless"])
def test_simulation(device, units):
    """A channel between two walls with the calls of a fixed refined grid. In SI units: a pressure
    gradient per cell and a sponge layer over a stretch of the channel that pulls a scalar too. With
    the equations made dimensionless (Re = 20): an acceleration per cell (an array), a drag along x
    and a rotation. Level 1 comes at the walls; against level 1 everywhere."""
    h, u, nu, rho = (0.02, 0.1, 1e-4, 1000.0) if units == "SI" else (1.0, 1.0, 1 / 20, 1.0)
    drop = 8 * rho * nu * u / h**2  # that of the steady flow with the largest velocity u

    def channel(refine):
        sim = lf.Simulation(x=(0.0, 2 * h), y=(0.0, h), ref_length=h, cells=32, ref_velocity=u, viscosity=nu,
                            density=rho, periodic=(True, False), device=device, refine=refine)
        nx, ny = sim.shape
        x, y = np.meshgrid((np.arange(nx) + 0.5) * 2 * h / nx, (np.arange(ny) + 0.5) * h / ny, indexing="ij")
        if units == "SI":
            sim.add_scalar(nu, initial=1.0)
            sim.set_body_force_field(
                pressure_gradient=lambda x, y: (drop * (1 + 0.5 * np.cos(2 * np.pi * y / h)), 0 * x))
            sim.set_sponge(0.5 * u / h * np.exp(-((x - h) / (0.2 * h)) ** 2), velocity=(0.0, 0.0), scalars=[2.0])
        else:
            sim.set_body_force_field(
                acceleration=np.array([drop / rho * (1 + 0.5 * np.cos(2 * np.pi * y / h)), 0 * x]))
            sim.set_drag((0.2 * u / h, 0.0))
            sim.set_rotation(0.5 * u / h)
        return sim

    sim, fixed = channel([]), channel([((0.0, 0.0), (2 * h, h), 1)])
    sim.set_adaptive_refinement(vorticity=0.05, max_level=1, every=50 * sim.units.dt)
    assert sim.solver.level_map().max() == 0
    for run in (sim, fixed):
        run.run(steps=1500)
    report = sim.solver._c.adaptive_report()
    difference = np.abs(sim.velocity() - fixed.velocity()).max() / u
    text = f"levels {np.bincount(sim.solver.level_map().ravel())}, changes {report['changes']}, largest velocity " \
           f"{fixed.velocity().max() / u:.3f} u; largest difference from level 1 everywhere {difference:.2e} u"
    if units == "SI":
        scalar = np.abs(sim.scalar() - fixed.scalar()).max()
        text += f", of the scalar {scalar:.2e} (it goes from {fixed.scalar().min():.3f} to {fixed.scalar().max():.3f})"
        assert scalar < 1e-2
    print(text)
    assert report["changes"] > 0 and sim.solver.level_map().max() == 1
    assert difference < 1e-2

"""Eddy diffusivity of a scalar with the Smagorinsky model, add_scalar(..., turbulent_prandtl=Pr_t):
the scalar diffuses with D + nu_t / Pr_t, where nu_t = (Cs dx)^2 |S| is the eddy viscosity that the flow
has in the same cell. Three exact solutions test it:

- uniform shear S between moving walls: |S| = S, so nu_t is constant, and a wave of the scalar across
  the shear decays at the rate (D + nu_t / Pr_t) k^2;
- D = nu and Pr_t = 1: in a parallel flow u_x(y, z, t) the scalar and u_x obey the same equation, so a
  scalar that starts as u_x stays u_x, however nu_t changes in space and time;
- uniform shear on two levels: a diffusivity per level and one flux through both.

The grid is refined at a constant physical filter width and with time steps of the order dx^2: nu, D and
nu_t are the same in lattice units on every grid, and Cs is large."""
import numpy as np
import pytest

import lattiflow as lf
from lattiflow import ecs

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])

every_device = pytest.mark.parametrize("device", DEVICES)
every_scheme = pytest.mark.parametrize("scheme", ["lattice", "fv", "weno5"])
BOUNDED = {"fv": dict(scheme="fv"), "weno5": dict(scheme="weno5"), "bounds": dict(scheme="weno5", bounds=(0, 1))}


def _solver(shape, box, **options):
    """The regular grid (box None), or one with cells of half the size in the box (lo, hi)."""
    return lf.Solver(shape, refine=None if box is None else [(*box, 1)], precision="double", **options)


def _on(s, f):
    """The function f(x, y[, z]) of the cell centres in the form that the solver takes for a field."""
    if isinstance(s, lf.RefinedSolver):
        return f
    return f(*np.meshgrid(*[np.arange(n) + 0.5 for n in s.shape], indexing="ij"))


def _centres(s, field):
    """Coordinates of the cell centres of an output field, in cells of the coarsest level."""
    return np.meshgrid(*[(np.arange(m) + 0.5) * n / m for m, n in zip(field.shape, s.shape)], indexing="ij")


def _channel(s, speed, **scalar):
    """Walls at the two ends of the y axis that move along x with -speed and +speed."""
    ids = np.zeros(s.shape, np.uint8)
    for j, u in ((0, -speed), (-1, speed)):
        ids[:, j] = s.add_boundary("wall", velocity=(u, 0.0, 0.0)[:s.dim], **scalar)
    s.geometry = ids


@every_device
@pytest.mark.parametrize("grid, dim, scheme", [
    (grid, dim, scheme) for grid in ("regular", "fine") for dim in (2, 3) for scheme in ("lattice", "fv", "weno5")
    if (grid, dim, scheme) != ("fine", 3, "fv")])       # slow; "weno5" has the same diffusive flux
def test_wave_across_uniform_shear(grid, dim, scheme, device):
    """2D: cos(pi (y - 1) / H) between insulated walls; 3D: cos(2 pi z / n), periodic. "fine": every
    cell is one of level 1, half as large, and so is the filter width of the model."""
    nu, nu_t, D, prandtl = 0.02, 0.01, 0.005, 0.5
    errors, sizes = [], (16, 32, 64) if grid == "regular" else (16, 32)
    for n in sizes:
        shape = (4 if grid == "regular" else 16,) + ((n,) if dim == 2 else (16, n))
        H, shear, dx = shape[1] - 2, 0.0125 * (16 / n) ** 2, 1.0 if grid == "regular" else 0.5
        s = _solver(shape, None if grid == "regular" else ((0,) * dim, shape), tau=0.5 + 3 * nu,
                    smagorinsky=np.sqrt(nu_t / shear) / dx, device=device)
        _channel(s, shear * H / 2)
        i = s.add_scalar(D, scheme=scheme, turbulent_prandtl=prandtl)
        s.set_fields(_on(s, lambda x, *_: 1.0 + 0 * x),
                     _on(s, lambda x, y, *z: np.stack([shear * (y - 1 - H / 2)] + [0 * x] * (dim - 1))))
        s.run(int(H**2 / (8 * (nu + nu_t))) if dim == 2 else 200)    # until the stress is that of the shear
        k = np.pi / H if dim == 2 else 2 * np.pi / n

        def wave(*x):
            return np.cos(k * (x[1] - 1 if dim == 2 else x[2]))

        s.set_scalar(_on(s, lambda *x: 1 + wave(*x)), i)

        def amplitude():
            c = s.scalar(i)
            x = _centres(s, c)
            inside = (x[1] > 1) & (x[1] < H + 1)
            return 2 * ((c - 1) * wave(*x))[inside].mean()

        s.run(3 * n)
        start, steps = amplitude(), int((0.3 if grid == "regular" else 0.1) / ((D + nu_t / prandtl) * k**2))
        s.run(steps)
        errors.append(np.log(start / amplitude()) / (steps * k**2) / (D + nu_t / prandtl) - 1)
    h = np.array(sizes) - (2 if dim == 2 else 0)
    order = np.log(np.abs(errors[:-1]) / np.abs(errors[1:])) / np.log(h[1:] / h[:-1])
    print(f"relative error of the diffusivity {np.array(errors)}, order {order}")
    assert order.min() > 1.8
    assert abs(errors[-1]) < 0.005


@every_device
@every_scheme
@pytest.mark.parametrize("dim", [2, 3])
def test_scalar_with_the_diffusivity_of_the_flow_follows_the_velocity(dim, scheme, device):
    """D = nu and Pr_t = 1: u_x(y[, z], t) and C obey the same equation. A wave that decays in a periodic box:
    nu_t is up to six times nu, zero where the shear is, and falls with time. The lattice scalar in 2D takes the
    very steps of u_x. The others come closer with order 2 in the mean; at the crests, where |S| has a kink, the
    order is 1.6 to 1.8 on these grids."""
    nu, errors, sizes = 0.004, [], (16, 32, 64) if dim == 2 else (16, 32)
    for n in sizes:
        k, speed = 2 * np.pi / n, 0.1 * 16 / n
        s = _solver((4,) + (n,) * (dim - 1), None, tau=0.5 + 3 * nu, device=device,
                    smagorinsky=np.sqrt(6 * nu / (speed * k)))
        i = s.add_scalar(nu, scheme=scheme, turbulent_prandtl=1.0)

        def start(x, y, z=0.0):
            return speed * (np.sin(k * y) + (0.5 * np.cos(k * z) if dim == 3 else 0.0)) + 0 * x

        s.set_fields(1.0, _on(s, lambda *x: np.stack([start(*x)] + [0 * x[0]] * (dim - 1))))
        s.set_scalar(_on(s, start), i)
        first = np.abs(s.scalar(i)).max()
        s.run(int(0.1 / (nu * k**2)))
        c = s.scalar(i)
        assert np.abs(c).max() < 0.8 * first           # by the molecular diffusivity alone: 0.90
        errors.append(np.sqrt(((c - s.velocity()[0]) ** 2).mean()) / np.abs(c).max())
    order = np.log2(np.array(errors[:-1]) / errors[1:])
    print(f"r.m.s. difference of C and u_x {np.array(errors)}, order {order}")
    if scheme == "lattice" and dim == 2:
        assert max(errors) < 1e-11
    else:
        assert order.min() > 1.8
        assert errors[-1] < 0.01


@every_device
@pytest.mark.parametrize("grid, dim, scheme, walls", [
    ("refined", 2, "lattice", "value"), ("refined", 2, "fv", "value"), ("refined", 2, "weno5", "value"),
    ("refined", 3, "lattice", "value"), ("refined", 3, "fv", "value"),
    ("refined", 2, "lattice", "given"), ("refined", 2, "fv", "given"), ("refined", 2, "weno5", "given"),
    ("regular", 2, "lattice", "given"), ("regular", 2, "fv", "given"), ("regular", 2, "weno5", "given"),
    ("regular", 3, "fv", "given")])
def test_steady_flux(grid, dim, scheme, walls, device):
    """A flux through uniform shear between two walls. value: they hold the scalar at 0 and 1; given: the flux itself at
    the lower one and exchange with the surroundings at the upper one. refined: in the upper half nu_t = (Cs dx)^2 |S|
    is a quarter, the flux is the same on both sides of the level edge, so the gradient of the scalar jumps.
    A lattice scalar starts without the diffusive part of its populations, which leaves a small amount of it beside each
    wall. Walls with a value take that up at once, a wall with a given flux does not: there D + nu_t / Pr_t = 1/6, a
    relaxation time of 1, for which the part is zero.
    In 2D the run reaches the steady state (the error grows by 1 % more afterwards), in 3D it is shorter."""
    n, nu, nu_t, h = 32, 0.02, 0.008, 0.05
    D, prandtl, steps = (0.02, 0.1, 5000) if dim == 2 else (0.01, 0.2, 300)
    if scheme == "lattice" and walls == "given":
        D, prandtl = 1 / 6 - 0.16, 0.05
    shape, H, shear, upper = (16, n, 16)[:dim], n - 2, 1e-3, 0.25 if grid == "refined" else 1.0
    s = _solver(shape, ((0, n // 2, 0)[:dim], shape) if grid == "refined" else None, tau=0.5 + 3 * nu,
                smagorinsky=np.sqrt(nu_t / shear), device=device)
    _channel(s, shear * H / 2)
    i = s.add_scalar(D, scheme=scheme, turbulent_prandtl=prandtl)
    s.set_fields(1.0, _on(s, lambda x, y, *z: np.stack([shear * (y - 1 - H / 2)] + [0 * x] * (dim - 1))))
    s.run(300)
    diffusivity = np.array([D + nu_t / prandtl, D + upper * nu_t / prandtl])        # of the two halves
    flux = 1 / (H / 2 / diffusivity).sum()

    def steady(x, y, *z):
        return np.where(y < n / 2, flux * (y - 1) / diffusivity[0], 1 - flux * (n - 1 - y) / diffusivity[1])

    rules = [dict(scalar=0.0), dict(scalar=1.0)] if walls == "value" else [
        dict(scalar=-flux, scalar_bc="flux"), dict(scalar=1 + flux / h, scalar_bc="robin", scalar_transfer=h)]
    for wall, sign, rule in zip((1, 2), (-1, 1), rules):
        s.update_boundary(wall, "wall", velocity=(sign * shear * H / 2, 0.0, 0.0)[:dim], **rule)
    s.set_scalar(_on(s, steady), i)
    s.run(steps)
    c = s.scalar(i, level=0) if grid == "refined" else s.scalar(i)
    x = _centres(s, c)
    error = np.abs(c - steady(*x))[:, 1:-1].max()
    # Finite volumes: the face between the levels has the diffusivity of the coarse cell, also for the half fine cell
    # behind it, a quarter of a coarse one. So the profile jumps there, by 6/7 of this with "weno5".
    first_order = flux / 4 * (1 / diffusivity[1] - 1 / diffusivity[0])
    print(f"largest error {error:.2e}, first order at the edge {first_order:.2e}")
    assert error < (1e-4 if scheme == "lattice" or grid == "regular" else first_order)


def _mixed(grid, dim, scheme, device, prandtl, expansion=1.0, short=False, forcing="guo"):
    """Flow past a block between a cold and a hot wall, with a body force, buoyancy, a source, a sponge layer
    and a rotation where it is allowed; two scalars, the second one with the given scheme.
    short: every window of a finite-volume scalar has one step, by its diffusivity and by calls of run(1)."""
    shape = (48, 32) if dim == 2 else (32, 16, 16)
    box = None if grid == "regular" else (((16, 0), (32, 32)) if dim == 2 else ((16, 0, 0), (32, 16, 16)))
    s = _solver(shape, box, tau=0.51, collision="trt", smagorinsky=0.2, forcing=forcing, device=device)
    cold, hot = s.add_boundary("wall", scalar=[0.0, 0.0]), s.add_boundary("wall", scalar=[1.0, 1.0])
    ids = np.zeros(shape, np.uint8)
    ids[:, 0], ids[:, -1], ids[20:25, 5:9] = cold, hot, cold
    s.geometry = ids
    s.add_scalar(0.004, expansion=expansion, turbulent_prandtl=prandtl)
    s.add_scalar(0.04 if short else 0.002, scheme=scheme, turbulent_prandtl=prandtl)
    s.force, s.gravity = (1e-5, 0.0, 0.0)[:dim], (0.0, -1e-4, 0.0)[:dim]
    if dim == 3 and grid == "regular":          # elsewhere not beside a sponge layer
        s.set_rotation((0.0, 0.0, 1e-3))
    s.set_scalar_source(0, rate=1e-4)
    s.set_sponge(lf.sponge_ramp(shape, {"x+": 6}, rate=0.02), velocity=(0.05, 0.0, 0.0)[:dim], scalars=[0.5, 0.5])
    s.set_uniform(1.0, (0.05, 0.0, 0.0)[:dim])
    for steps in [1] * 100 if short else [100]:
        s.run(steps)
    return [s.velocity(), s.scalar(0), s.scalar(1)]


@every_device
@every_scheme
@pytest.mark.parametrize("grid, dim, forcing", [
    ("regular", 2, "guo"), ("regular", 2, "first_order"), ("regular", 3, "guo"),
    ("refined", 2, "guo"), ("refined", 2, "first_order"), ("refined", 3, "guo")])
def test_kernels_with_and_without_eddy_diffusivity_agree(grid, dim, forcing, scheme, device):
    # On a refined grid an eddy diffusivity shortens the windows of a finite-volume scalar, so make them short in both.
    plain, none = (_mixed(grid, dim, scheme, device, p, short=grid == "refined", forcing=forcing) for p in (None, 1e30))
    assert max(np.abs(a - b).max() for a, b in zip(plain, none)) < 1e-12
    # scalars without buoyancy leave the flow as it is
    plain, eddies = (_mixed(grid, dim, scheme, device, p, expansion=0.0, forcing=forcing) for p in (None, 0.5))
    assert np.abs(plain[0] - eddies[0]).max() < 1e-13
    assert min(np.abs(a - b).max() for a, b in zip(plain[1:], eddies[1:])) > 1e-3


@every_device
@pytest.mark.parametrize("dim, scheme, prandtl", [(2, "fv", 0.05), (2, "weno5", 0.05), (2, "bounds", 0.05),
                                                  (2, "fv", 1.0), (2, "bounds", 1.0), (3, "bounds", 1.0)])
@pytest.mark.parametrize("grid", ["regular", "refined"])
def test_constant_and_bounds_in_vortices(grid, dim, scheme, prandtl, device):
    """Random patches of 0 and 1; "bounds": weno5 with bounds=(0, 1). nu_t is up to 0.02 cells^2 per step. With
    Pr_t = 0.05 a step of the flow takes several of the scalar, and the limiter gives way to the limited scheme."""
    shape = (32, 32, 16)[:dim]
    s = _solver(shape, None if grid == "regular" else ((0,) * dim, (16, 32, 16)[:dim]), tau=0.51, smagorinsky=1.0,
                device=device)
    a, patches = 2 * np.pi / 32, np.random.default_rng(3).integers(0, 2, (8, 8, 4)[:dim]) * 1.0
    s.set_fields(1.0, _on(s, lambda x, y, *z: 0.1 * np.stack([np.sin(a * x) * np.cos(a * y),
                                                              -np.cos(a * x) * np.sin(a * y), 0 * x][:dim])))
    front, flat = (s.add_scalar(0.001, turbulent_prandtl=prandtl, **BOUNDED[scheme]) for _ in range(2))
    s.set_scalar(_on(s, lambda *x: patches[tuple((c / 4).astype(int) for c in x)]), front)
    s.set_scalar(0.7, flat)
    total, outside = s.total_scalar(front), 0.0
    for _ in range(20 if dim == 2 else 5):
        s.run(10)
        c = s.scalar(front)
        outside = max(outside, -c.min(), c.max() - 1)
    print(f"values from {c.min():.3f} to {c.max():.3f}, at most {outside:.1e} outside, std {c.std():.3f}")
    assert scheme == "weno5" or outside < 1e-13
    assert np.isfinite(c).all() and c.std() < 0.8 * patches.std()          # it was mixed
    assert np.abs(s.scalar(flat) - 0.7).max() < 1e-12
    if grid == "regular":                       # on two levels: test_total_across_a_level_edge
        assert abs(s.total_scalar(front) / total - 1) < 1e-11


@every_device
@pytest.mark.parametrize("grid", ["regular", "refined"])
def test_bounds_change_nothing_where_nothing_leaves_them(grid, device):
    """A smooth scalar with and without bounds, in the same windows: the same bits."""
    s = _solver((32, 32), None if grid == "regular" else ((0, 0), (16, 32)), tau=0.51, smagorinsky=0.5, device=device)
    free, held = (s.add_scalar(0.001, scheme="weno5", bounds=b, turbulent_prandtl=0.5) for b in (None, (0, 1)))
    a = 2 * np.pi / 32
    s.set_fields(1.0, _on(s, lambda x, y: 0.05 * np.stack([np.sin(a * y), np.sin(2 * a * x)])))
    for i in (free, held):
        s.set_scalar(_on(s, lambda x, y: 0.5 + 0.3 * np.sin(a * x) * np.cos(a * y)), i)
    start = s.scalar(free)
    s.run(50)
    c = s.scalar(free)
    assert np.array_equal(c, s.scalar(held)) and c.std() < 0.99 * start.std()


@every_device
@pytest.mark.parametrize("dim, scheme", [(2, "fv"), (2, "weno5"), (3, "weno5")])
def test_total_changes_by_the_flux_of_the_walls(dim, scheme, device):
    """An unsteady flow in a box with a block, a flux at every wall: the values at the faces near a wall follow the
    slope q / (D + nu_t / Pr_t) there, and it is the same for the two cells of a face."""
    shape, fluxes = (24, 20, 12)[:dim], (4e-3, -2e-3, 3e-3)
    s = _solver(shape, None, tau=0.51, smagorinsky=1.0, device=device)
    ids = np.zeros(shape, np.uint8)
    walls = [s.add_boundary("wall", scalar=q, scalar_bc="flux") for q in fluxes]
    ids[0], ids[-1], ids[:, 0], ids[:, -1], ids[12:16, 6:12] = walls[0], walls[0], walls[1], walls[1], walls[2]
    s.geometry = ids
    i = s.add_scalar(1e-3, scheme=scheme, turbulent_prandtl=0.1)
    noise = np.random.default_rng(4).random((dim + 1, *shape))
    s.set_fields(1.0, 0.1 * (noise[1:] - 0.5))
    s.set_scalar(noise[0], i)
    before, steps, given = s.total_scalar(i), 100, 0
    for a in range(dim):                                     # faces between the fluid and each wall
        for o in (-1, 1):
            beyond = np.roll(ids, -o, a)
            given += steps * sum(q * ((ids == 0) & (beyond == w)).sum() for q, w in zip(fluxes, walls))
    s.run(steps)
    assert abs(given) > 0.01 * before
    assert abs(s.total_scalar(i) - before - given) < 1e-12 * before


@every_device
@pytest.mark.parametrize("scheme", ["fv", "weno5", "bounds"])
def test_total_across_a_level_edge(scheme, device):
    """Random values in a uniform shear along the edge between two levels, insulated walls: what one level gives
    the other takes. (In a flow through the edge the total follows the mass of the flow, which changes a little.)"""
    n, shear = 32, 2e-3
    s = _solver((n, n), ((0, n // 2), (n, n)), tau=0.51, smagorinsky=3.0, device=device)     # nu_t = 0.018, 0.0045
    _channel(s, shear * (n - 2) / 2)
    i = s.add_scalar(0.001, turbulent_prandtl=0.3, **BOUNDED[scheme])
    s.set_fields(1.0, lambda x, y: np.stack([shear * (y - n / 2), 0 * x]))
    start = np.random.default_rng(2).random((n, n))
    s.set_scalar(lambda x, y: start[x.astype(int) % n, y.astype(int) % n], i)
    total = s.total_scalar(i)
    s.run(100)
    c = s.scalar(i, level=0)[:, 1:-1]
    assert c.std() < 0.5 * start.std()
    assert scheme == "weno5" or (c.min() > 0 and c.max() < 1)
    assert abs(s.total_scalar(i) / total - 1) < 1e-12


@every_device
@pytest.mark.parametrize("grid, scheme", [("regular", "lattice"), ("regular", "weno5"), ("refined", "lattice")])
def test_run_from_a_state_is_the_same_run(grid, scheme, device):
    """lattiflow.ecs: nu_t follows from the populations, so the flow map stays a function of the state."""
    n = 32
    s = _solver((n, n), None if grid == "regular" else ((0, 0), (16, 32)), tau=0.51, smagorinsky=0.3, device=device)
    s.add_scalar(0.004, expansion=1.0, turbulent_prandtl=0.5)
    s.add_scalar(0.002, scheme=scheme, turbulent_prandtl=0.1)
    s.gravity = (0.0, -1e-4)
    noise = np.random.default_rng(1).standard_normal((4, n, n))
    s.set_fields(1.0, 0.02 * noise[:2])
    s.set_scalar(0.1 * noise[2], 0)
    s.set_scalar(0.1 * noise[3], 1)
    s.run(40)
    flow_map = ecs.FlowMap(s)
    x = flow_map.state()
    a = flow_map(x, 50)
    s.run(17)
    assert np.array_equal(a, flow_map(x, 50))
    assert np.abs(a - x).max() > 1e-3


@every_device
@every_scheme
def test_checkpoint_on_two_levels(scheme, device, tmp_path):
    """The run from a checkpoint is the one that wrote it, bit for bit. (nu_t is not in the file; the slope at a
    wall with a given flux depends on it.)"""
    n = 32

    def solver():
        s = _solver((n, n), ((0, 0), (16, 32)), tau=0.51, smagorinsky=0.3, device=device)
        _channel(s, 0.02, scalar=1e-3, scalar_bc="flux")
        s.add_scalar(0.002, scheme=scheme, expansion=1.0, turbulent_prandtl=0.05)
        s.gravity = (0.0, -1e-4)
        s.build()
        return s

    s, again, a = solver(), solver(), 2 * np.pi / n
    s.set_fields(1.0, lambda x, y: 0.05 * np.stack([np.sin(a * x) * np.cos(a * y), -np.cos(a * x) * np.sin(a * y)]))
    s.set_scalar(lambda x, y: np.where(abs(x - 16) < 8, 1.0, 0.0))
    s.run(30)
    s.save_checkpoint(tmp_path / "state.lfc")
    again.load_checkpoint(tmp_path / "state.lfc")
    s.run(25)
    again.run(25)
    assert np.array_equal(s.velocity(), again.velocity())
    assert np.array_equal(s.scalar(), again.scalar())


def test_what_is_refused():
    for solver in (lf.Solver, lf.RefinedSolver):
        s = solver((32, 32), device="cpu")
        with pytest.raises(ValueError, match="smagorinsky > 0"):
            s.add_scalar(0.01, turbulent_prandtl=0.7)
        s = solver((32, 32), device="cpu", smagorinsky=0.1)
        for bad in (0, -1.0, float("nan")):
            with pytest.raises(ValueError, match="turbulent_prandtl must be > 0"):
                s.add_scalar(0.01, turbulent_prandtl=bad)
        s.add_scalar(0.01, turbulent_prandtl=0.7)
        if solver is lf.RefinedSolver:
            s.build()
            with pytest.raises(RuntimeError, match="nusselt.*turbulent_prandtl"):
                s.nusselt(0, 0, 1, 1.0)
        else:
            with pytest.raises(RuntimeError, match="nusselt.*turbulent_prandtl"):
                s.nusselt(0)
            with pytest.raises(RuntimeError, match="adjoint does not support the Smagorinsky model"):
                s.set_brinkman(np.zeros((32, 32)))


@pytest.mark.parametrize("refine", [None, [((0.0, 0.0), (0.5, 1.0), 1)]])
def test_simulation_passes_it_on(refine):
    """Shear between two moving walls: the scalar spreads with nu_t / Pr_t on top of its diffusivity."""
    spread = []
    for prandtl in (None, 0.5):
        sim = lf.Simulation(size=(1.0, 1.0), ref_length=1.0, cells=32, ref_velocity=1.0, viscosity=1e-3,
                            lattice_velocity=0.05, periodic=(True, False), refine=refine, smagorinsky=0.5,
                            device="cpu", precision="double")
        sim.add_scalar(1e-3, name="c", scheme="fv", turbulent_prandtl=prandtl)
        for face, u in (("y-", -0.5), ("y+", 0.5)):
            sim.set_boundary(face, "wall", velocity=(u, 0.0))
        sim.set_velocity(lambda x, y: (y - 0.5, 0 * x))
        sim.set_scalar(lambda x, y: np.exp(-((y - 0.5) / 0.1) ** 2 / 2), "c")
        sim.run(time=1.0)
        c = sim["c"]
        y = (np.arange(c.shape[1]) + 0.5) / c.shape[1]
        spread.append((c * (y - 0.5) ** 2).sum() / c.sum())
    # variance 2 (D + nu_t / Pr_t) t on top of 0.01; nu_t = (Cs dx)^2 |S|, dx half as large in the refined part
    nu_t = (0.5 / 32) ** 2 * (1 if refine is None else 5 / 8)
    print(f"variance {spread[0]:.5f} and {spread[1]:.5f}, difference / (2 nu_t t / Pr_t) = "
          f"{(spread[1] - spread[0]) / (4 * nu_t):.3f}")
    assert abs((spread[1] - spread[0]) / (4 * nu_t) - 1) < 0.1

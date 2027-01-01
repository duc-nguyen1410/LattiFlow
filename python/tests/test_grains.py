"""Particles with a weight (add_particles with diameter= and density=): against exact solutions and against the
equation of a grain solved with small steps; walls, refined grids, checkpoints, warnings."""
import warnings

import numpy as np
import pytest

import lattiflow as lf
from lattiflow import combinations
from test_particles import ALL, GRIDS, between, box, points

G = 9.81


def law(diameter, density, nu):
    """tau, beta and d / nu of the equation dV/dt = (U - V) phi / tau + (1 - beta) g + beta DU/Dt."""
    beta = 3 / (2 * density + 1)
    return diameter**2 / (12 * beta * nu), beta, diameter / nu


def size(tau, density, nu):
    """The diameter with the response time tau."""
    return np.sqrt(12 * law(1.0, density, nu)[1] * nu * tau)


def phi(slip, re):
    return 1 + 0.15 * (slip * re) ** 0.687


def end_speed(diameter, density, nu, g):
    """Of a grain in still fluid: V phi(V) = d² (density - 1) g / (18 nu)."""
    slow = v = diameter**2 * abs(density - 1) * g / (18 * nu)
    for _ in range(200):
        v = slow / phi(v, diameter / nu)
    return v


def path(field, x, steps, grain, g=(0.0, 0.0), parts=8):
    """The equation of the grains in the steady velocity field(x), by Runge-Kutta steps of fourth order."""
    (tau, beta, re), g, h, v = grain, np.asarray(g), 1 / parts, field(x)

    def rate(x, v):
        U = field(x)
        s = U - v
        slip = np.linalg.norm(s, axis=1)[:, None]
        acceleration = (field(x + 1e-3 * U) - field(x - 1e-3 * U)) / 2e-3       # (U . grad) U
        return v, s * phi(slip, re) / tau + (1 - beta) * g + beta * acceleration

    for _ in range(steps * parts):
        a, b = rate(x, v)
        c, d = rate(x + h / 2 * a, v + h / 2 * b)
        e, f = rate(x + h / 2 * c, v + h / 2 * d)
        i, j = rate(x + h * e, v + h * f)
        x, v = x + h / 6 * (a + 2 * c + 2 * e + i), v + h / 6 * (b + 2 * d + 2 * f + j)
    return x


def scheme(field, x, steps, grain, g=(0.0, 0.0)):
    """The time step of the solver (docs/algorithms/particles.md) in the steady velocity field(x)."""
    (tau0, beta, re), a, v, u = grain, (1 - grain[1]) * np.asarray(g), field(x), field(x)
    change = 0 * x

    def along(x, s, u):
        return (field(x + 1e-3 * s) - u) / 1e-3

    def response(slip):
        tau = tau0 / phi(slip, re)
        e = -np.expm1(-1 / tau)
        c = 1 - e * tau
        return tau, e, c, 0.5 - c * tau

    for _ in range(steps):
        slip = np.linalg.norm(u - v, axis=1)[:, None]
        tau, e, c, b = response(slip)

        def ends(new, last):
            f = a + beta * (new - u)
            return u + tau * (f + beta * change), new + tau * (f + beta * last)

        y = x + v + c * (u + tau * a - v)
        new = field(y)
        r0, r1 = ends(new, change)
        s = new - v - e * (r0 - v) - c * (r1 - r0)
        last = along(y, s, new)
        tau, e, c, b = response((slip + np.linalg.norm(s, axis=1)[:, None]) / 2)
        r0, r1 = ends(new, last)
        x = x + v + c * (r0 - v) + b * (r1 - r0)
        new = field(x)
        r0, r1 = ends(new, last)
        v = v + e * (r0 - v) + c * (r1 - r0)
        u, change = new, along(x, new - v, new)
    return x


def vortices(device, u0, n=32):
    """Steady vortices held by a force: the solver and its velocity."""
    k = 2 * np.pi / n
    x, y = np.indices((n, n)) + 0.5
    s = lf.Solver((n, n), tau=1.0, device=device)
    u = u0 * np.stack([np.sin(k * x) * np.cos(k * y), -np.cos(k * x) * np.sin(k * y)])
    s.set_body_force_field(2 * k**2 * s.viscosity * u)
    s.set_fields(1.0, u)
    s.run(3000)
    return s, s.velocity()


# ---- exact solutions ---------------------------------------------------------------------------------------
@ALL
@pytest.mark.parametrize("density", [2650.0, 2.65, 0.1])
@pytest.mark.parametrize("tau", [0.02, 1.0, 50.0])
@pytest.mark.parametrize("dim", [2, 3])
def test_a_slow_grain_reaches_its_speed(dim, tau, density, device):
    """Still fluid: V = V_end (1 - exp(-t / tau)), the law of Stokes; light grains rise. So slow that the drag for
    larger Reynolds numbers does not count."""
    s = lf.Solver((16,) * dim, tau=1.0, device=device)
    d, g = size(tau, density, s.viscosity), np.array([0.3e-9, -1e-9, 0.5e-9])[:dim]
    s.gravity = g
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        id = s.add_particles(np.full((1, dim), 8.0), diameter=d, density=density)
    end = d**2 * (density - 1) / (18 * s.viscosity) * g
    for steps in (1, 9, 90, 100):
        s.run(steps)
        t = s.time_step
        way = s.particle_positions(id)[0] - 8.0
        exact = end * (t - tau * -np.expm1(-t / tau))
        assert np.abs(way - exact).max() < 1e-3 * np.abs(exact).max() + 1e-14
    assert np.sign(way[1]) == np.sign(1 - density)


@ALL
@pytest.mark.parametrize("grid", ["regular", "refined"])
def test_a_flow_that_speeds_up(grid, device):
    """Uniform flow u = a t: V = a t - tau (1 - beta) a (1 - exp(-t / tau)), exact also in one long step."""
    for tau, density in ((0.05, 2.65), (20.0, 2.65), (20.0, 0.2)):
        s = lf.Solver((32, 32), tau=1.0, device=device, **({} if grid == "regular" else {"refine": [((0, 0), (16, 32), 1)]}))
        a, beta = 1e-9, law(1.0, density, 1.0)[1]
        s.body_force = (a, 0.0)
        s.set_uniform(1.0, (0.0, 0.0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            id = s.add_particles([[8.0, 8.0], [24.0, 8.0]], diameter=size(tau, density, s.viscosity), density=density)
        u0 = s.velocity()[0].mean()                                    # half a step of the force
        s.run(200)
        assert s.velocity()[0].mean() == pytest.approx(200 * a + u0, rel=1e-6)
        t, lag = 200.0, tau * (1 - beta) * a
        exact = u0 * t + a * t**2 / 2 - lag * (t - tau * -np.expm1(-t / tau))
        way = s.particle_positions(id) - [[8.0, 8.0], [24.0, 8.0]]
        assert np.abs(way[:, 0] / exact - 1).max() < 1e-3


@ALL
def test_a_heavy_grain_leaves_a_vortex(device):
    """Solid rotation: the place z = x + i y obeys z'' + z' / tau + (beta W² - i W / tau) z = 0, W the rotation."""
    n, turn = 64, 1600
    x, y = np.indices((n, n)) + 0.5 - n / 2
    q = 2 * np.pi * np.fft.fftfreq(n)
    s = lf.Solver((n, n), tau=1.0, device=device)
    u = 2 * np.pi / turn * np.stack([-y, x]) * np.exp(-(np.hypot(x, y) / 18) ** 6)
    s.set_body_force_field(s.viscosity * np.fft.ifft2((q[:, None] ** 2 + q[None, :] ** 2) * np.fft.fft2(u)).real)
    s.set_fields(1.0, u)
    s.run(15000)
    u = s.velocity()
    W = (u[1, 33, 32] - u[1, 31, 32]) / 2
    start = n / 2 + points(50, 2, -2, 2)
    for density, tau in ((1e5, 100.0), (1e5, 10.0), (1e-3, 0.3)):
        d = size(tau, density, s.viscosity)
        beta = law(d, density, s.viscosity)[1]
        id = s.add_particles(start, diameter=d, density=density)
        s.run(400)
        z0 = (start - n / 2) @ [1, 1j]
        p = np.roots([1, 1 / tau, beta * W**2 - 1j * W / tau])
        c = np.linalg.solve([[1, 1], p], np.stack([z0, 1j * W * z0]))
        z = (c * np.exp(p[:, None] * 400)).sum(axis=0)
        found = (s.particle_positions(id) - n / 2) @ [1, 1j]
        grown = np.abs(z / z0).mean()
        print(f"density {density:g}, tau {tau:g}: radius times {grown:.4f}, error {np.abs(found - z).max():.2e} cells")
        assert (grown > 1.01) if density > 1 else (grown < 0.999)
        assert np.abs(found - z).max() < 0.01


# ---- the whole law -----------------------------------------------------------------------------------------
@ALL
@pytest.mark.parametrize("grid", GRIDS)
def test_sand_in_water(grid, device):
    """Quartz of 0.2 mm in water: 0.0248 m/s by the drag of Schiller and Naumann, 0.036 by that of Stokes."""
    sim = lf.Simulation((0.04, 0.16), ref_length=0.04, cells=32, ref_velocity=0.05, viscosity=1e-6, density=1000.0,
                        periodic=(True, True), device=device,
                        refine={"regular": None, "adaptive": "adaptive"}.get(grid, [((0, 0), (0.02, 0.16), 1)]))
    sim.set_gravity((0, -G))
    start = points(20, 2) * (0.04, 0.16)
    sand = sim.add_particles(start, diameter=2e-4, density=2650.0)
    v = end_speed(2e-4, 2.65, 1e-6, G)
    assert v == pytest.approx(0.0248, abs=1e-4)
    sim.run(time=0.1)
    before, t = sand.positions(), sim.time
    sim.run(time=0.2)
    way = sand.positions() - before
    assert np.allclose(way[:, 1] / (sim.time - t), -v, rtol=1e-6) and np.abs(way[:, 0]).max() < 1e-12
    assert "2650" in repr(sand)


@pytest.mark.parametrize("density", [2.65, 0.1])
@pytest.mark.parametrize("tau", [3.0, 30.0])
def test_the_scheme_is_of_second_order(tau, density):
    """Smooth steady vortices, once at half the speed, with the sizes that give the same path: the error is 4 times
    less."""
    error, start, k = [], points(50, 2, 0, 32, seed=3), 2 * np.pi / 32
    for slower in (1, 2):
        def field(x):
            (a, b), u0 = k * x.T, 0.04 / slower
            return u0 * np.stack([np.sin(a) * np.cos(b), -np.cos(a) * np.sin(b)], axis=1)

        grain, g = law(size(tau * slower, density, 1 / 6), density, 1 / 6), np.array([0.0, -2e-3 / tau / slower**2])
        exact = path(field, start, 400 * slower, grain, g, parts=max(4, int(12 / tau)))
        error.append(np.sqrt(np.mean((scheme(field, start, 400 * slower, grain, g) - exact) ** 2)))
    print("error, in cells:", error)
    assert error[0] < 0.05 and 3.5 < error[0] / error[1] < 4.6


@ALL
@pytest.mark.parametrize("tau", [0.3, 3.0, 30.0])
def test_the_solver_takes_these_steps(tau, device):
    """The places of the solver are those of the scheme above, and close to the exact path through the same field."""
    s, u = vortices(device, 0.04)
    start, d, g = points(50, 2, 0, 32, seed=3), size(tau, 2.65, s.viscosity), np.array([0.0, -2e-3 / tau])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        id = s.add_particles(start, diameter=d, density=2.65)
    s.gravity = g
    s.run(400)
    x, grain = s.particle_positions(id), law(d, 2.65, s.viscosity)
    exact = path(lambda x: between(u, x), start, 400, grain, g, parts=max(4, int(12 / tau)))
    print("rms error, in cells:", np.sqrt(np.mean((x - exact) ** 2)))
    assert np.abs(x - start).max() > 3
    assert np.abs(x - scheme(lambda x: between(u, x), start, 400, grain, g)).max() < 1e-8
    assert np.sqrt(np.mean((x - exact) ** 2)) < 1e-4


@ALL
def test_grains_without_inertia_are_tracers(device):
    """A response time of 1e-7 steps; and grains as heavy as the fluid, of any size, move with it."""
    s, _ = vortices(device, 0.04)
    start = points(50, 2, 0, 32)
    dye = s.add_particles(start)
    fine = s.add_particles(start, diameter=size(1e-7, 2.65, s.viscosity), density=2.65)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        same = s.add_particles(start, diameter=size(20.0, 1.0, s.viscosity), density=1.0)
    s.run(400)
    x = s.particle_positions(dye)
    assert np.abs(x - start).max() > 5
    assert np.abs(s.particle_positions(fine) - x).max() < 1e-6
    assert np.abs(s.particle_positions(same) - x).max() < 0.02


@ALL
@pytest.mark.parametrize("grid", ["regular", "refined"])
def test_tracers_do_not_notice_grains(grid, device):
    start, out = points(300, 2), []
    for grains in (False, True):
        sim = box(2, 32, grid, device, viscosity=5e-3)
        sim.set_velocity(lambda x, y: (np.sin(2 * np.pi * y), np.sin(2 * np.pi * x)))
        first = sim.add_particles(start)
        if grains:
            sim.set_gravity((0, -1.0))
            sim.add_particles(start, diameter=2e-3, density=2000.0)
        last = sim.add_particles(start[::-1])
        sim.run(steps=100)
        out.append((first.positions(), last.positions()))
    assert np.array_equal(out[0], out[1])


@ALL
@pytest.mark.parametrize("grid", ["refined", "adaptive"])
@pytest.mark.parametrize("dim", [2, 3])
def test_refined_grid_as_a_fine_regular_grid(dim, grid, device):
    """Grains in decaying vortices: the ways on the refined grid against those on a regular grid of the finest level."""
    k = 2 * np.pi

    def flow(x, y, z=0.0):
        u = (np.sin(k * x) * np.cos(k * y), -np.cos(k * x) * np.sin(k * y))
        return u if dim == 2 else (*u, 0.0 * z)

    start, ends = points(300, dim), []
    for g, cells in ((grid, 32), ("regular", 64), ("regular", 32)):
        sim = box(dim, cells, g, device, viscosity=2e-3, u=0.1 if cells == 32 else 0.05, density=1000.0)
        if g == "adaptive":
            sim.set_adaptive_refinement(vorticity=0.1, max_level=1, every=16)
        sim.set_velocity(flow)
        sim.set_gravity((0, -5.0, 0)[:dim])
        sand = sim.add_particles(start, diameter=5e-3, density=2650.0)          # response time 0.002, end speed 0.006
        heavy = sim.add_particles(start, diameter=5e-3, density=1e5)            # 0.07, 0.3
        sim.run(time=1.0)
        ends.append(np.concatenate([sand.positions(), heavy.positions()]))
    fine, coarse = (np.sqrt(np.mean((e - ends[1]) ** 2)) for e in (ends[0], ends[2]))
    print(f"rms distance to the fine grid: {grid} {fine:.2e}, regular {coarse:.2e}")
    assert fine < coarse < 0.01


# ---- walls -------------------------------------------------------------------------------------------------
@ALL
@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("dim", [2, 3])
def test_grains_rest_on_the_floor(dim, grid, device, tmp_path):
    """Heavy grains end on the floor, light ones under the ceiling; they stay there when the flow starts and when the
    gravity turns round, and after a restart."""
    if (dim, grid) == (3, "adaptive"):
        pytest.skip("3D adaptive is slow")

    def setup():
        sim = box(dim, 32, grid, device, viscosity=1e-3, periodic=(True,) * (dim - 1) + (False,), u=0.1, density=1000.0)
        if grid == "adaptive":
            sim.set_adaptive_refinement(vorticity=0.3, max_level=1, every=50)
        g = np.zeros(dim)
        g[-1] = -50.0
        sim.set_gravity(g)
        start = points(200, dim)
        return (sim, start, sim.add_particles(start, diameter=7e-3, density=1e4),     # about 0.75 m/s
                sim.add_particles(start, diameter=7e-3, density=1.0))              # 0.12 m/s

    sim, start, heavy, light = setup()
    sim.run(time=0.1)
    some = heavy.positions()[:, -1] < 1e-6
    assert 0 < some.sum() < 200
    sim.run(time=10.0)
    x, y = heavy.positions(), light.positions()
    assert (x[:, -1] == 0).all() and np.abs(y[:, -1] - 1).max() < 1e-14      # on the face of the cells, not below
    assert np.abs(x[:, 0] - start[:, 0]).max() < 1e-6              # it falls straight
    sim.save_checkpoint(tmp_path / "rest.chk")
    again, _, heavy2, light2 = setup()
    again.load_checkpoint(tmp_path / "rest.chk")
    for s, a, b in ((sim, heavy, light), (again, heavy2, light2)):
        s.set_gravity((0.0,) * (dim - 1) + (50.0,))
        s.set_body_force(acceleration=(1.0,) + (0.0,) * (dim - 1))
        s.run(steps=100)
        assert np.array_equal(a.positions(), x) and np.array_equal(b.positions(), y)


@ALL
@pytest.mark.parametrize("grid", ["regular", "refined"])
def test_grains_land_on_a_cylinder(grid, device):
    sim = box(2, 32, grid, device, viscosity=1e-2, u=0.1)
    sim.add_geometry(lf.circle((0, 0), 0.2), offset=(0.5, 0.5))
    sim.set_gravity((0, -10.0))
    x = np.linspace(0.02, 0.98, 97)
    sand = sim.add_particles(np.stack([x, np.full(97, 0.9)], axis=1), diameter=1e-2, density=1e4)
    sim.run(time=0.7)
    y = sand.positions()[:, 1]
    over = np.abs(x - 0.5) < 0.195
    top = 0.5 + np.sqrt(0.04 - (x[over] - 0.5) ** 2)
    print("height above the surface, in cells:", 32 * np.abs(y[over] - top).max())
    assert np.abs(y[over] - top)[5:-5].max() < 0.2 / 32
    assert (y[np.abs(x - 0.5) > 0.21] < 0.1).all()


@ALL
@pytest.mark.parametrize("grid", ["regular", "refined"])
def test_grains_leave_through_an_outlet(grid, device):
    sim = box(2, 32, grid, device, viscosity=0.05, periodic=(False, True), size=(1.5, 1.0))
    sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0))
    sim.set_boundary("x+", "outflow")
    sim.set_velocity((1.0, 0.0))
    dust = sim.add_particles(points(100, 2), diameter=1e-3, density=2000.0)
    sim.run(time=1.8)
    x = dust.positions()
    assert (x[:, 0] > 1.5).all() and (x[:, 0] < 1.5 + 1 / 32).all()
    sim.run(steps=50)
    assert np.array_equal(dust.positions(), x)


# ---- runs in pieces, checkpoints, errors ---------------------------------------------------------------------
@ALL
@pytest.mark.parametrize("precision", ["double", "single"])
@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("dim", [2, 3])
def test_a_restart_goes_on_exactly(dim, grid, precision, device, tmp_path):
    def setup():
        sim = box(dim, 32, grid, device, periodic=(True,) + (False,) * (dim - 1), viscosity=5e-3, u=0.1, precision=precision)
        if grid == "adaptive":
            sim.set_adaptive_refinement(vorticity=0.2, max_level=1, every=20)
        k = 2 * np.pi
        dye = sim.add_particles(points(100, dim))
        sand = sim.add_particles(points(1500, dim, seed=2), diameter=8e-3, density=1e5)     # before the velocity
        sim.set_velocity(lambda x, y, z=0.0: (np.sin(np.pi * y), 0.3 * np.sin(k * x) * np.sin(np.pi * y), 0 * x)[:dim])
        sim.set_gravity((0, -1.0, 0)[:dim])
        return sim, dye, sand

    sim, dye, sand = setup()
    sim.run(steps=40)
    sim.save_checkpoint(tmp_path / "x.chk")
    before = sand.positions()
    sim.run(steps=30)
    sim.run(steps=17)
    again, dye2, sand2 = setup()
    again.load_checkpoint(tmp_path / "x.chk")
    assert np.array_equal(sand2.positions(), before)
    again.run(steps=47)
    assert np.array_equal(sand.positions(), sand2.positions()) and np.array_equal(dye.positions(), dye2.positions())
    tracers = box(dim, 32, grid, device, periodic=(True,) + (False,) * (dim - 1), viscosity=5e-3, u=0.1, precision=precision)
    tracers.add_particles(points(100, dim))
    tracers.add_particles(points(1500, dim))
    with pytest.raises(RuntimeError, match="particles is 100 . 1500 with a weight in the file"):
        tracers.load_checkpoint(tmp_path / "x.chk")


def test_warnings_outside_the_range_of_the_law():
    for grid in ("regular", "refined"):
        sim = box(2, 32, grid, viscosity=1e-3, density=1000.0)
        sim.set_gravity((0, -100.0))
        with pytest.warns(UserWarning, match="a diameter of .* cells; the drag is that of a sphere much smaller"):
            sim.add_particles([[0.2, 0.2]], diameter=0.6 / 32, density=1e6)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sim.add_particles([[0.2, 0.2]], diameter=0.2 / 32, density=1e3)
        with pytest.warns(UserWarning, match="Reynolds number of"):
            sim.run(steps=2000)                                        # the first one falls faster and faster
        fast = box(2, 32, grid, viscosity=1e-2, density=1000.0)
        fast.set_gravity((0, -1e4))
        fast.add_particles([[0.2, 0.2]], diameter=1e-3, density=1e9)
        with pytest.warns(UserWarning, match="cells per time step"):
            fast.run(steps=20)
        with warnings.catch_warnings():
            warnings.simplefilter("error")                             # once
            fast.run(steps=5)


def test_errors():
    sim = box(2, 32)
    for bad in ({"diameter": 1e-3}, {"density": 2.0}, {"diameter": 0.0, "density": 2.0}, {"diameter": 1e-3, "density": -1.0}):
        with pytest.raises(ValueError, match="give both diameter= and density="):
            sim.add_particles([[0.2, 0.2]], **bad)
    sim.add_particles([[0.2, 0.2]], diameter=1e-3, density=2.0)
    with pytest.raises(ValueError, match="need the gravity itself"):
        sim.add_scalar(1e-3, buoyancy=(0, 1.0))
    with pytest.raises(combinations.NotTogether, match="weight.*function of position"):
        sim.add_scalar(1e-3, buoyancy=lambda x, y: (x, y))
    sim.set_gravity((0, -1.0))
    sim.add_scalar(1e-3, expansion=0.1)                                # the way out
    sim.run(steps=2)
    other = box(2, 32)
    other.add_scalar(1e-3, buoyancy=(0, 1.0))
    other.add_particles([[0.2, 0.2]])
    with pytest.raises(ValueError, match="need the gravity itself"):
        other.add_particles([[0.2, 0.2]], diameter=1e-3, density=2.0)

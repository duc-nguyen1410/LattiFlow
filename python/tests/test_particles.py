"""Particles that follow the flow (Simulation.add_particles): exact in a uniform flow, second order in time, on the
streamlines of steady flows, not in walls and bodies, at rest in an outlet; on regular and refined grids; output and
checkpoints."""
import re
import warnings

import numpy as np
import pytest

import lattiflow as lf
from lattiflow import adjoint, ecs, runner

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
ALL = pytest.mark.parametrize("device", DEVICES)
GRIDS = ["regular", "refined", "adaptive"]


def box(dim=2, cells=32, grid="regular", device="cpu", viscosity=1e-2, periodic=True, size=None, u=0.05, **kw):
    """A unit box; refined: its middle, in every direction, on level 1; adaptive: the levels follow the flow."""
    refine = {"regular": None, "adaptive": "adaptive"}.get(grid, [((0.25,) * dim, (0.75,) * dim, 1)])
    return lf.Simulation(size or (1.0,) * dim, ref_length=1.0, cells=cells, ref_velocity=1.0, viscosity=viscosity,
                         lattice_velocity=u, periodic=(periodic,) * dim if isinstance(periodic, bool) else periodic,
                         device=device, refine=refine, **kw)


def points(n, dim, lo=0.0, hi=1.0, seed=1):
    return np.random.default_rng(seed).uniform(lo, hi, (n, dim))


def between(u, x):
    """The field u (dim, nx, ny) on the cell centres of a periodic box, linear between them, at x (n, 2) in cells."""
    i = np.floor(x - 0.5).astype(int)
    t = x - 0.5 - i
    n = u.shape[1:]
    out = 0.0
    for a in (0, 1):
        for b in (0, 1):
            w = (t[:, 0] if a else 1 - t[:, 0]) * (t[:, 1] if b else 1 - t[:, 1])
            out = out + w * u[:, (i[:, 0] + a) % n[0], (i[:, 1] + b) % n[1]]
    return out.T


def follow(u, x, steps, parts=1):
    """The way through the steady field u by Runge-Kutta steps of fourth order."""
    h = 1.0 / parts
    for _ in range(steps * parts):
        a = between(u, x)
        b = between(u, x + h / 2 * a)
        c = between(u, x + h / 2 * b)
        x = x + h / 6 * (a + 2 * b + 2 * c + between(u, x + h * c))
    return x


def heun(u, x, steps):
    """The scheme of the solver, in a steady field."""
    for _ in range(steps):
        v = between(u, x)
        x = x + (v + between(u, x + v)) / 2
    return x


# ---- free flow -------------------------------------------------------------------------------------------
@ALL
@pytest.mark.parametrize("precision", ["double", "single"])
@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("dim", [2, 3])
def test_uniform_flow_through_periodic_sides(dim, grid, precision, device):
    sim = box(dim, 32, grid, device, precision=precision)
    u = np.array([1.0, 0.5, -0.7])[:dim]
    sim.set_velocity(u)
    start = points(200, dim)
    dye = sim.add_particles(start)
    assert np.allclose(dye.positions(), start, atol=1e-14)
    sim.run(steps=1000)
    way = dye.positions() - start            # 1.56 times through the box: the crossings count
    assert way[:, 0].min() > 1.5
    assert np.abs(way - u * sim.time).max() < {"double": 1e-11, "single": 1e-4}[precision]


@ALL
def test_circles_in_solid_rotation_close_at_second_order(device):
    """The core of a vortex that a force keeps turns like a solid: a tracer is back at its start after one turn. The
    distance to the path through the measured (steady) velocity is four times smaller when a turn takes twice the
    steps."""
    n, error, closed = 64, [], []
    x, y = np.indices((n, n)) + 0.5 - n / 2
    q = 2 * np.pi * np.fft.fftfreq(n)
    q2 = q[:, None] ** 2 + q[None, :] ** 2
    for steps in (800, 1600):        # slow: at 400 the flow is compressible, 8 % faster, not the same
        s = lf.Solver((n, n), tau=1.0, device=device)
        u = 2 * np.pi / steps * np.stack([-y, x]) * np.exp(-(np.hypot(x, y) / 18) ** 6)
        s.set_body_force_field(s.viscosity * np.fft.ifft2(q2 * np.fft.fft2(u)).real)
        s.set_fields(1.0, u)
        s.run(15000)
        u = s.velocity()
        start = n / 2 + np.random.default_rng(4).uniform(-5, 5, (200, 2))
        dye = s.add_particles(start)
        s.run(steps)
        assert np.abs(s.velocity() - u).max() < 1e-11
        end = s.particle_positions(dye)
        assert np.abs(end - heun(u, start, steps)).max() < 1e-9
        error.append(np.sqrt(np.mean((end - follow(u, start, steps, 4)) ** 2)))
        closed.append(np.abs(np.hypot(*(end - n / 2).T) - np.hypot(*(start - n / 2).T)).max())
    print("after one turn, in cells: error", error, "change of the radius", closed)
    assert max(closed) < 1e-3
    assert 3.6 < error[0] / error[1] < 4.4


@ALL
def test_second_order_in_time_in_a_curved_flow(device):
    """Steady vortices held by a force, slow enough to be the same flow at half the speed: the error against the
    path through the measured velocity falls four times with half the time step."""
    n, error = 32, []
    k = 2 * np.pi / n
    x, y = np.indices((n, n)) + 0.5
    for u0, steps in ((0.04, 400), (0.02, 800)):
        s = lf.Solver((n, n), tau=1.0, device=device)
        u = u0 * np.stack([np.sin(k * x) * np.cos(k * y), -np.cos(k * x) * np.sin(k * y)])
        s.set_body_force_field(2 * k**2 * s.viscosity * u)
        s.set_fields(1.0, u)
        s.run(3000)
        u = s.velocity()
        start = np.random.default_rng(3).uniform(0, n, (50, 2))
        dye = s.add_particles(start)
        s.run(steps)
        assert np.abs(s.velocity() - u).max() < 1e-12
        error.append(np.sqrt(np.mean((s.particle_positions(dye) - follow(u, start, steps, 4)) ** 2)))
    print("error, in cells:", error)
    assert 3.3 < error[0] / error[1] < 4.7


@ALL
def test_few_and_many_take_the_same_way(device):
    """Few tracers read the velocity from the populations around them, many from the field of all cells."""
    out = []
    for n in (20, 2000):
        sim = box(2, 32, device=device)
        k = 2 * np.pi
        sim.set_velocity(lambda x, y: (np.sin(k * y), np.sin(k * x)))
        dye = sim.add_particles(points(2000, 2)[:n])
        sim.run(steps=200)
        out.append(dye.positions()[:20])
    assert np.abs(out[0] - out[1]).max() < 1e-13


@ALL
@pytest.mark.parametrize("grid", ["refined", "adaptive"])
@pytest.mark.parametrize("dim", [2, 3])
def test_refined_grid_as_a_fine_regular_grid(dim, grid, device):
    """Decaying vortices: the ways on the refined grid against those on a regular grid of the finest level."""
    k = 2 * np.pi

    def flow(x, y, z=0.0):
        u = (np.sin(k * x) * np.cos(k * y), -np.cos(k * x) * np.sin(k * y))
        return u if dim == 2 else (*u, 0.0 * z)

    start, ends = points(300, dim), []
    for g, cells in ((grid, 32), ("regular", 64), ("regular", 32)):
        sim = box(dim, cells, g, device, viscosity=2e-3, u=0.1 if cells == 32 else 0.05)
        if g == "adaptive":
            sim.set_adaptive_refinement(vorticity=0.1, max_level=1, every=16)
        sim.set_velocity(flow)
        dye = sim.add_particles(start)
        sim.run(time=1.0)
        ends.append(dye.positions())
    way = np.abs(ends[1] - start).max()
    fine, coarse = (np.sqrt(np.mean((e - ends[1]) ** 2)) for e in (ends[0], ends[2]))
    print(f"rms distance to the fine grid: {grid} {fine:.2e}, regular {coarse:.2e}, longest way {way:.2f}")
    assert way > 0.3 and fine < coarse < 0.01


def above(shape, x):
    """The distance of the points x to the polygon or the triangles of a convex shape around 0; < 0: inside."""
    if x.shape[1] == 2:
        a, side = np.asarray(shape), np.roll(shape, -1, axis=0) - shape
        n = np.stack([side[:, 1], -side[:, 0]], axis=1)
    else:
        a, b, c = (np.asarray(shape.vertices)[np.asarray(shape.triangles)[:, k]] for k in range(3))
        n = np.cross(b - a, c - a)
    n = n / np.linalg.norm(n, axis=1)[:, None]
    return (x @ n.T - (n * a).sum(axis=1)).max(axis=1)


# ---- walls ---------------------------------------------------------------------------------------------------
@ALL
@pytest.mark.parametrize("grid", ["regular", "refined"])
def test_streamline_between_plates(grid, device):
    """Poiseuille flow: a tracer keeps its height and has the speed of the parabola, also in the half cell beside
    the wall."""
    sim = box(2, 32, grid, device, viscosity=0.1, periodic=(True, False), collision="trt")
    sim.set_body_force(acceleration=(0.8, 0.0))                       # u = 4 y (1 - y)
    sim.set_velocity(lambda x, y: (4 * y * (1 - y), 0 * y))
    sim.run(steps=4000)
    y = np.array([0.002, 0.01, 0.1, 0.26, 0.4, 0.5, 0.77, 0.97, 0.999])
    start = np.stack([np.full(9, 0.1), y], axis=1)
    dye = sim.add_particles(start)
    sim.run(steps=1000)
    way = dye.positions() - start
    assert np.abs(way[:, 1]).max() < 1e-6
    assert np.abs(way[:, 0] / sim.units.dt / 1000 - 4 * y * (1 - y)).max() < 5e-3


@ALL
@pytest.mark.parametrize("grid", GRIDS)
def test_cavity_with_corners(grid, device):
    """A closed box with a moving lid, tracers up to the walls and in the corners: none leaves; in the steady flow
    each stays on its streamline."""
    sim = box(2, 32, grid, device, viscosity=1e-2, periodic=False, u=0.1)
    sim.set_boundary("y+", "wall", velocity=(1.0, 0.0))
    if grid == "adaptive":
        sim.set_adaptive_refinement(vorticity=0.3, max_level=1, every=50)
    edge = np.array([0.0, 1e-6, 0.01, 0.5, 0.99, 1 - 1e-6, 1.0])
    start = np.concatenate([np.stack(np.meshgrid(edge, edge), -1).reshape(-1, 2), points(1000, 2)])
    dye = sim.add_particles(start)
    for _ in range(8):
        sim.run(steps=400)
        x = dye.positions()
        assert x.min() >= -1e-9 and x.max() <= 1 + 1e-9
    assert np.abs(x - start)[49:].max(axis=1).min() > 1e-8     # all move


@ALL
def test_steady_streamlines_of_the_cavity(device):
    n = 40
    sim = box(2, n, "regular", device, viscosity=1e-2, periodic=False, u=0.1)
    sim.set_boundary("y+", "wall", velocity=(1.0, 0.0))
    sim.run(steps=12000)
    u = sim.velocity()
    psi = np.cumsum(u[0], axis=1) / n                       # on the upper faces of the cells
    psi = np.pad(psi, ((0, 0), (1, 0)))

    def at(x):
        i = np.clip(np.floor(x[:, 0] * n - 0.5).astype(int), 0, n - 2)
        j = np.clip(np.floor(x[:, 1] * n).astype(int), 0, n - 1)
        a, b = x[:, 0] * n - 0.5 - i, x[:, 1] * n - j
        return ((1 - a) * ((1 - b) * psi[i, j] + b * psi[i, j + 1]) + a * ((1 - b) * psi[i + 1, j] + b * psi[i + 1, j + 1]))

    start = np.array([[0.5, 0.6], [0.5, 0.5], [0.5, 0.35], [0.3, 0.7]])
    dye = sim.add_particles(start)
    sim.run(time=20.0)
    drift = np.abs(at(dye.positions()) - at(start))
    print("psi", at(start), "drift", drift)
    assert drift.max() < 0.02 * np.abs(psi).max()


@ALL
@pytest.mark.parametrize("dim", [2, 3])
def test_a_flow_into_a_corner(dim, device):
    """The whole fluid is thrown into a corner of a closed box."""
    sim = box(dim, 24, "regular", device, viscosity=2e-3, periodic=False, u=0.1)
    sim.set_velocity((1.0, 0.9, 0.8)[:dim])
    dye = sim.add_particles(points(3000, dim))
    for _ in range(10):
        sim.run(steps=50)
        x = dye.positions()
        assert np.isfinite(x).all() and x.min() >= -1e-9 and x.max() <= 1 + 1e-9


@ALL
@pytest.mark.parametrize("grid", ["regular", "refined", "adaptive"])
@pytest.mark.parametrize("method", ["interpolated", "staircase"])
@pytest.mark.parametrize("dim", [2, 3])
def test_no_tracer_enters_a_body_at_rest(dim, method, grid, device):
    """A periodic row of cylinders (spheres): a cloud of tracers is driven onto the body. The distance to the wall is
    linear between the cells, so a wall of radius R lies about h^2 / (8 R) per axis too deep for them."""
    if grid != "regular" and method == "staircase" or (dim, grid) == (3, "adaptive"):
        pytest.skip("one body of cells is enough; 3D adaptive is slow")
    sim = box(dim, 32, grid, device, viscosity=5e-3, u=0.1)
    c, R = (0.5,) * dim, 0.17
    shape = lf.circle((0, 0), R) if dim == 2 else lf.sphere((0, 0, 0), R)
    more = {"max_level": 1} if grid == "adaptive" else {}
    sim.add_geometry(shape, offset=c, method=method, **more)
    if grid == "adaptive":
        sim.set_adaptive_refinement(vorticity=0.3, max_level=1, every=50)
    sim.set_body_force(acceleration=(0.5,) + (0.0,) * (dim - 1))
    sim.set_velocity((0.8,) + (0.0,) * (dim - 1))
    x = points(20000, dim, 0.2, 0.8)
    h = sim.cell_size()
    dye = sim.add_particles(x[np.linalg.norm(x - c, axis=1) > R + 1.5 * h])
    least = np.inf
    for _ in range(20):
        sim.run(steps=50)
        x = dye.positions()
        assert np.isfinite(x).all()
        if method == "interpolated":
            x = x % 1.0 - c
            least = min(least, above(shape, x[np.linalg.norm(x, axis=1) < R + h]).min(initial=np.inf) / h)
        else:
            cell = tuple(np.minimum((x % 1.0) * 32, 31.999).astype(int).T)
            assert not sim.geometry()[cell].any()
    if method == "interpolated":
        print(f"{dim}D {grid}: smallest distance to the surface {least:.4f} cells")
        assert -dim * h / (8 * R) < least < 1.0


@ALL
def test_free_slip_wall(device):
    """Tracers slide along a free-slip wall, at its speed, and do not go through it."""
    sim = box(2, 32, "regular", device, periodic=(True, False))
    for face in ("y-", "y+"):
        sim.set_boundary(face, "free_slip")
    sim.set_velocity((1.0, 0.0))
    start = np.array([[0.1, 1e-4], [0.1, 0.01], [0.1, 0.5], [0.1, 0.9999]])
    dye = sim.add_particles(start)
    sim.run(steps=500)
    assert np.allclose(dye.positions() - start, [sim.time, 0.0], atol=1e-9)


# ---- inlet and outlet --------------------------------------------------------------------------------------
@ALL
@pytest.mark.parametrize("grid", ["regular", "refined"])
@pytest.mark.parametrize("kind", ["pressure", "outflow", "zero_gradient"])
def test_tracers_stay_where_they_leave(kind, grid, device):
    sim = box(2, 32, grid, device, viscosity=0.05, periodic=(False, True), size=(1.5, 1.0))
    sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0))
    sim.set_boundary("x+", kind)
    sim.set_velocity((1.0, 0.0))
    dye = sim.add_particles(points(300, 2))
    sim.run(time=0.4)
    assert (dye.positions()[:, 0] < 1.5).all()
    sim.run(time=1.4)
    x = dye.positions()
    assert (x[:, 0] > 1.5).all() and (x[:, 0] < 1.5 + 1 / 32).all()      # just outside, less than a cell
    sim.run(steps=50)
    assert np.array_equal(dye.positions(), x)


@ALL
def test_tracers_leave_through_a_velocity_boundary(device):
    """Fluid drawn off through the top, given as a velocity: tracers go out there and nowhere else."""
    sim = box(2, 32, "regular", device, viscosity=0.05, periodic=(True, False))
    sim.set_boundary("y-", "velocity", velocity=(0.0, 1.0))
    sim.set_boundary("y+", "velocity", velocity=(0.0, 1.0))
    sim.set_velocity((0.0, 1.0))
    dye = sim.add_particles(points(100, 2))
    sim.run(time=1.2)
    y = dye.positions()[:, 1]
    assert (y > 1.0).all() and (y < 1.0 + 1 / 32).all()


# ---- runs in pieces, checkpoints, output ----------------------------------------------------------------
def start_of_a_run(grid, device, dim=2, precision="double"):
    sim = box(dim, 32, grid, device, periodic=(True,) + (False,) * (dim - 1), viscosity=5e-3, u=0.1, precision=precision)
    if grid == "adaptive":
        sim.set_adaptive_refinement(vorticity=0.2, max_level=1, every=20)
    k = 2 * np.pi
    sim.set_velocity(lambda x, y, z=0.0: (np.sin(np.pi * y), 0.3 * np.sin(k * x) * np.sin(np.pi * y), 0 * x)[:dim])
    return sim, sim.add_particles(points(100, dim)), sim.add_particles(points(1500, dim, seed=2))


@ALL
@pytest.mark.parametrize("precision", ["double", "single"])
@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("dim", [2, 3])
def test_a_restart_goes_on_exactly(dim, grid, precision, device, tmp_path):
    sim, a, b = start_of_a_run(grid, device, dim, precision)
    sim.run(steps=40)
    sim.save_checkpoint(tmp_path / "x.chk")
    before = b.positions()
    sim.run(steps=30)
    sim.run(steps=17)
    again, a2, b2 = start_of_a_run(grid, device, dim, precision)
    again.load_checkpoint(tmp_path / "x.chk")
    assert np.array_equal(b2.positions(), before)
    again.run(steps=47)
    assert np.array_equal(a.positions(), a2.positions()) and np.array_equal(b.positions(), b2.positions())
    assert len(a.positions()) == 100 and len(b.positions()) == 1500


def test_a_checkpoint_of_another_setup(tmp_path):
    for grid in ("regular", "refined"):
        sim, *_ = start_of_a_run(grid, "cpu")
        sim.save_checkpoint(tmp_path / "with.chk")
        none = box(2, 32, grid, periodic=(True, False), viscosity=5e-3, u=0.1)
        with pytest.raises(RuntimeError, match="particles"):
            none.load_checkpoint(tmp_path / "with.chk")
        none.save_checkpoint(tmp_path / "none.chk")
        with pytest.raises(RuntimeError, match="particles"):
            sim.load_checkpoint(tmp_path / "none.chk")
        few = box(2, 32, grid, periodic=(True, False), viscosity=5e-3, u=0.1)
        few.add_particles(points(3, 2))
        with pytest.raises(RuntimeError, match=re.escape("particles is 100 + 1500 in the file but 3")):
            few.load_checkpoint(tmp_path / "with.chk")


def test_files_of_the_runner(tmp_path):
    sim, dye, _ = start_of_a_run("regular", "cpu")
    run = runner.Runner(sim, stop_step=20)
    out = runner.NpzSeries(str(tmp_path / "dye"), {"dye": lambda s: dye.positions()})
    run.add_output(out, runner.EverySteps(10))
    run.add_callback(lambda r: dye.write_vtk(tmp_path / f"dye_{r.step:04d}.vtp"), runner.EverySteps(10))
    run.run()
    last = sorted(tmp_path.glob("dye*.npz"))[-1]
    assert np.array_equal(np.load(last)["dye"], dye.positions())
    raw = (tmp_path / "dye_0020.vtp").read_bytes()
    data = raw[raw.index(b"\n_") + 2:]
    n = int(np.frombuffer(data[:8], "<u8")[0])
    x = np.frombuffer(data[8:8 + n], "<f8").reshape(-1, 3)
    assert np.array_equal(x[:, :2], dye.positions()) and not x[:, 2].any()
    ids = data[8 + n + 8:][:800]
    assert np.array_equal(np.frombuffer(ids, "<i8"), np.arange(100))
    assert "100 particles" in repr(dye)


# ---- other physics, errors ---------------------------------------------------------------------------------
@pytest.mark.parametrize("grid", ["regular", "refined"])
def test_with_two_fluids(grid):
    """The velocity of two fluids, here at rest but for a small swirl: the tracers move with it."""
    s = lf.Solver((64, 64), tau=0.8, device="cpu", **({} if grid == "regular" else dict(refine=[((0, 0), (64, 64), 1)])))
    s.add_phase_field(1.0, 2.0, 0.1, 0.1, 1e-4)
    phi = (lambda x, y: 0.5 + 0.5 * np.tanh((12 - np.hypot(x - 32, y - 32)) / 1.5))
    s.set_phase(phi if grid == "refined" else phi(*(np.indices((64, 64)) + 0.5)))
    s.body_force = (1e-5, 0.0)
    dye = s.add_particles(np.array([[10.0, 10.0], [32.0, 32.0]]))
    way = np.zeros((2, 2))
    for _ in range(100):
        s.run(1)
    way = s.particle_positions(dye) - [[10.0, 10.0], [32.0, 32.0]]
    assert (way[:, 0] > 0.01).all() and (way[:, 0] < 0.2).all()


def test_a_point_that_is_not_in_the_fluid():
    for grid in ("regular", "refined"):
        sim = box(2, 32, grid, periodic=(True, False))
        sim.add_geometry(lf.circle((0, 0), 0.1), offset=(0.5, 0.5))
        for bad in ([0.5, 0.5], [0.5, 0.45], [0.5, 1.01], [np.nan, 0.5]):
            with pytest.raises(ValueError, match="point 1"):
                sim.add_particles([[0.2, 0.2], bad])
        with pytest.raises(ValueError, match=r"shape \(n, 2\)"):
            sim.add_particles([0.2, 0.2])
        dye = sim.add_particles([[0.2, 0.2], [1.7, 0.2]])      # along x the box is periodic
        sim.run(steps=1)
        assert dye.positions().shape == (2, 2)


def test_errors_of_what_does_not_go_together():
    sim = box(2, 32)
    sim.add_particles([[0.2, 0.2]])
    with pytest.raises(ValueError, match="particles.*porous"):
        sim.add_geometry(lf.circle((0, 0), 0.1), offset=(0.5, 0.5), porosity=0.5, permeability=1e-4)
    with pytest.raises(ValueError, match="cannot be combined with lattiflow.ecs"):
        ecs.FlowMap(sim.solver, gpu_arrays=False)
    with pytest.raises(RuntimeError, match="particles"):
        sim.solver.adjoint(adjoint.dissipation())


def test_shapes_added_after_the_particles_on_a_refined_grid():
    """The blocks are made again: the particles are still there."""
    sim = box(2, 32, "refined")
    dye = sim.add_particles([[0.1, 0.1], [0.9, 0.2]])
    sim.add_geometry(lf.circle((0, 0), 0.1), offset=(0.5, 0.5))
    sim.set_velocity((1.0, 0.0))
    more = sim.add_particles([[0.2, 0.2]])
    sim.run(steps=20)
    assert dye.positions().shape == (2, 2) and more.positions()[0, 0] > 0.22

@pytest.mark.parametrize("add", [lambda s: s.add_particles([[0.5, 0.5]], diameter=0.01, density=2650.0),
                                 lambda s: s.add_geometry(lf.circle((0.5, 0.5), 0.15), density=2650.0)],
                         ids=["grain", "free body"])
def test_warning_without_the_density_of_the_fluid(add):
    with pytest.warns(UserWarning, match="Simulation got no density"):
        add(box(cells=16))
    for given in (1.0, 1000.0):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            add(box(cells=16, density=given))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        box(cells=16).add_particles([[0.5, 0.5]])      # tracers have no density

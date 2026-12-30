"""The inputs of an ocean surface layer on a refined grid (``refine=[...]``): the wind stress on a
free-slip face, a rotation that differs from plane to plane, the Stokes drift and a sponge
layer together with a rotation, with the calls of the uniform grid (test_stokes_drift.py).

Without boxes the result is that of the uniform solver to round-off. With boxes the exact
solutions hold across the level edges: an edge parallel to the surface ("top": the upper half
is level 1), an edge that crosses the surface and the bottom ("side": the part x < 1/2), and
both ("corner": the upper half of x < 1/2). The bounds are the measured values with a small
margin (the numbers in the comments)."""
import numpy as np
import pytest

import lattiflow as lf

# The coarsest grids run at a lattice velocity of 0.1 or just above it, of which Simulation
# warns; the flows here are parallel and the tests measure their errors.
pytestmark = pytest.mark.filterwarnings("ignore:lattice velocity")

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
NU_L = 0.1      # lattice viscosity of level 0, the same on every grid of a test
# (device, dim, boxes) of the runs to a steady state: in 3D on a CPU only the smallest; what runs
# there is compared with the CPU after a short run on a GPU (SHORT)
EDGES = [("cpu", 2, kind) for kind in ("top", "side", "corner")] + [("cpu", 3, "side")]
EDGES += [("gpu", 3, kind) for kind in ("top", "corner") if lf.gpu_available()]
SHORT = [(dim, kind) for device, dim, kind in EDGES if device == "cpu"]


def boxes(dim, kind):
    """Refinement boxes in units of the size of the box (see the top of the file)."""
    lo, hi = [0.0] * dim, [1.0] * dim
    if kind in ("top", "corner"):
        lo[-1] = 0.55
    if kind in ("side", "corner"):
        hi[0] = 0.45
    return [(tuple(lo), tuple(hi), 1)]


def box(n, H, U, nu, rho=1.0, dim=3, device="cpu", nu_l=NU_L, refine=None, wide=(16, 16),
        **options):
    """n cells over the height H (the last axis), periodic along the other axes with
    ``wide`` cells. refine: None for the uniform grid, [] for a refined grid without boxes,
    or a name of boxes(). With boxes n + 2 and ``wide`` must be whole blocks of 16 cells."""
    d = H / n
    size = tuple(w * d for w in wide[:dim - 1]) + (H,)
    if isinstance(refine, str):
        refine = [(tuple(a * s for a, s in zip(lo, size)), tuple(b * s for b, s in zip(hi, size)),
                   level) for lo, hi, level in boxes(dim, refine)]
    return lf.Simulation(size, ref_length=H, cells=n, ref_velocity=U, viscosity=nu, density=rho,
                         lattice_velocity=nu_l * U * H / nu / n,
                         periodic=(True,) * (dim - 1) + (False,), device=device, refine=refine,
                         **options)


def profile_errors(sim, exact, component=0):
    """max |u - exact(z)| of one velocity component: on level 0 (finer cells averaged), then
    in the cells of every finer level."""
    out = []
    for level in range(sim.levels):
        z = sim.coordinates(level)[-1]
        own = np.asarray(sim.level_map(level=level)) >= level
        out.append(np.abs(sim.velocity(level=level)[component] - exact(z))[own].max())
    return out


# ---- 1. wind stress on a free-slip face -----------------------------------------------------
TOP = {2: "y+", 3: "z+"}


def wind(dim, refine, device="cpu", n=14, wide=(16, 16), **options):
    """Fluid at rest under a stress on the top, no-slip bottom: H = 2, U = 0.05, the stress
    of the shear U / H (in 3D with a part along y too)."""
    H, U, nu, rho = 2.0, 0.05, 0.02, 1000.0
    tau = rho * nu * U / H
    sim = box(n, H, U, nu, rho, dim, device, refine=refine, wide=wide, **options)
    sim.set_boundary(TOP[dim], "free_slip", stress=(tau, -0.3 * tau) if dim == 3 else tau)
    return sim, lambda z: U * z / H


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lattice, collision", [
    (lattice, collision) for lattice in ("D2Q9", "D3Q19", "D3Q27")
    for collision in ("bgk", "trt", "mrt", "hrr") if (lattice, collision) != ("D3Q27", "mrt")])
def test_wind_stress_without_boxes_is_the_uniform_solver(device, lattice, collision):
    runs = []
    for refine in (None, []):
        sim, _ = wind(int(lattice[1]), refine, device, lattice=lattice, collision=collision)
        runs.append(sim.run(steps=300).velocity())
    assert np.abs(runs[0]).max() > 0.01                  # of U = 0.05: the layer has started
    assert np.abs(runs[1] - runs[0]).max() < 1e-15


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("eddy", [False, True])
def test_wind_stress_with_a_scalar_without_boxes_is_the_uniform_solver(device, eddy):
    # a scalar with buoyancy; eddy: with the eddy diffusivity of the Smagorinsky model
    runs = []
    for refine in (None, []):
        sim, _ = wind(3, refine, device, **(dict(smagorinsky=0.15, collision="mrt") if eddy else {}))
        sim.add_scalar(0.01, buoyancy=(0.0, 0.0, 2e-4), name="T",
                       turbulent_prandtl=0.7 if eddy else None)
        sim.set_scalar(lambda x, y, z: z + 0.2 * np.cos(np.pi * x / 2.0) * np.sin(np.pi * z), "T")
        sim.run(steps=300)
        runs.append((sim.velocity(), sim.scalar("T")))
    assert np.abs(runs[0][0][2]).max() > 1e-5            # the buoyancy moves the fluid (4e-5)
    assert np.abs(runs[1][0] - runs[0][0]).max() < 1e-15
    assert np.abs(runs[1][1] - runs[0][1]).max() < 1e-14


@pytest.mark.parametrize("device, dim, kind", EDGES)
def test_wind_stress_alone_across_a_level_edge(device, dim, kind):
    # steady u = tau z / (rho nu). With the level edge parallel to the face ("top") the linear
    # profile is exact on both levels (measured error / U: 6e-12). An edge that crosses the face
    # leaves the error of the level coupling in a shear flow, which falls with the lattice
    # velocity: measured 1.5e-4 ("side") and 2.1e-5 ("corner"); a Couette flow under a moving
    # wall on the same grids has 3.8e-5 and 8.1e-6.
    bound = {"top": 3e-11, "side": 3e-4, "corner": 5e-5}[kind]
    sim, exact = wind(dim, kind, device, n=14 if kind == "side" else 30, wide=(32, 16))
    assert sim.levels == 2
    # (the error of an edge that crosses the face grows slowly: after 4 H^2 / nu it is half of this)
    sim.run(time=12 * 2.0**2 / 0.02)
    errors = profile_errors(sim, exact)
    assert np.max(errors) / 0.05 < bound
    if dim == 3:
        assert np.max(profile_errors(sim, lambda z: -0.3 * exact(z), 1)) / 0.05 < bound


@pytest.mark.skipif(not lf.gpu_available(), reason="needs a GPU")
@pytest.mark.parametrize("dim, kind", SHORT)
def test_wind_stress_across_a_level_edge_on_a_gpu_is_that_on_the_cpu(dim, kind):
    u = [wind(dim, kind, device, n=14 if kind == "side" else 30, wide=(32, 16))[0].run(steps=500)
         .velocity() for device in DEVICES]
    assert np.abs(u[0]).max() > 0.01
    assert np.abs(u[1] - u[0]).max() < 1e-13


def layer(refine, device="cpu", shape=(32, 32), stress=(2e-5, 0.0), tau=0.8, **options):
    """Solver in lattice units: a wall at the bottom of the last axis, a free-slip face with
    a stress at its top, periodic along the other axes. refine: None, or boxes in level-0
    cells."""
    s = lf.Solver(shape, tau=tau, device=device, refine=refine, **options)
    wall, top = s.add_boundary("wall"), s.add_boundary("free_slip", stress=stress)
    ids = np.zeros(shape, np.uint8)
    ids[..., 0], ids[..., -1] = wall, top
    s.geometry = ids
    return s, wall, top


def start_steady(s, stress):
    """The steady shear flow of layer() without boxes: u = stress z / nu."""
    z = np.arange(s.shape[-1]) - 0.5
    u = np.zeros((s.dim,) + tuple(s.shape))
    for a in range(s.dim - 1):
        u[a] = stress[a] / 0.1 * np.clip(z, 0, s.shape[-1] - 2)
    s.set_fields(1.0, u)


def momentum(s):
    """Total momentum of the fluid of a refined solver in level-0 lattice units."""
    j = s.velocity() * s.density()
    fluid = np.asarray(s.geometry) == 0
    for axis in range(s.dim):
        fluid = fluid.repeat(j.shape[1 + axis] // s.shape[axis], axis=axis)
    return (j * fluid).reshape(s.dim, -1).sum(1) * np.prod(s.shape) / fluid.size


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(32, 32), (32, 16, 32)])
def test_wind_stress_gives_its_momentum_on_every_level(device, shape):
    """Per level-0 step the face gives the fluid the momentum stress x area, whatever the level
    of the cells next to it: a level-L cell gets the stress 2^L times, on 2^-(dim-1)L of the
    area, in 2^-dim L of the volume. Shown from rest by the first step, with the upper half
    refined."""
    dim = len(shape)
    stress = (2e-5, 0.0) if dim == 2 else (2e-5, -1e-5, 0.0)
    gain = np.multiply(stress[:dim - 1], np.prod(shape[:-1]))        # stress x area
    for refine in ([], [((0,) * (dim - 1) + (17,), shape, 1)]):
        s = layer(refine, device, shape, stress)[0]
        s.run(1)
        assert s.num_levels == 1 + len(refine)
        np.testing.assert_allclose(momentum(s)[:dim - 1], gain, rtol=1e-12)


@pytest.mark.parametrize("device, dim", [(d, 2) for d in DEVICES] + [(d, 3) for d in DEVICES[1:]])
def test_wind_stress_reaches_the_wall_across_a_level_edge(device, dim):
    # steady, the level edge crosses the face and the wall: the wall takes stress x area
    # (measured 6 H^2 / nu after the start at the steady flow without the edge, 2D: within 1e-9)
    shape = (32, 16) if dim == 2 else (32, 16, 16)                   # 14 cells between the faces
    stress = (2e-5, 0.0) if dim == 2 else (2e-5, -1e-5, 0.0)
    s, wall, _ = layer([((0,) * dim, (15,) + shape[1:], 1)], device, shape, stress)
    start_steady(s, stress)
    s.run(6 * 14**2 * 10)                                            # 6 H^2 / nu
    assert s.num_levels == 2
    np.testing.assert_allclose(s.boundary_force(wall)[0][:dim - 1],
                               np.multiply(stress[:dim - 1], np.prod(shape[:-1])), rtol=1e-7)


def test_wind_stress_and_a_force_per_cell_add():
    # a parallel flow is linear in its forces, also across the level edge below the surface
    def run(stress, force):
        sim = box(30, 1.0, 0.1, 0.025, dim=2, refine="top")
        sim.set_boundary("y+", "free_slip", stress=stress)
        if force:
            sim.set_body_force_field(pressure_gradient=lambda x, y: (force * y, 0 * y))
        return sim.run(steps=2000).velocity()

    both, alone, field = run(5e-4, 3e-3), run(5e-4, 0.0), run(None, 3e-3)
    assert np.abs(alone).max() > 0.005 and np.abs(field).max() > 0.005
    np.testing.assert_allclose(both, alone + field, rtol=0, atol=1e-12)


def test_wind_stress_set_changed_and_removed():
    for refine in ([], "corner"):       # a stress set and taken away again: as if never set
        runs = []
        for stress in (None, 2e-4):
            sim = box(30, 1.0, 0.1, 0.025, dim=2, refine=refine, wide=(32,))
            if stress:
                sim.set_boundary("y+", "free_slip", stress=stress)
            sim.set_boundary("y+", "free_slip")
            runs.append(sim.run(steps=100).velocity())
        assert np.array_equal(runs[0], runs[1]) and np.abs(runs[0]).max() < 1e-14
    # changed between two runs (update_boundary): as on the uniform grid
    runs = []
    for refine in (None, []):
        s, _, top = layer(refine, shape=(16, 16), stress=(1e-5, 0.0))
        s.run(50)
        s.update_boundary(top, "free_slip", stress=(-3e-5, 0.0))
        runs.append(s.run(50).velocity())
    assert np.abs(runs[0]).max() > 1e-5
    assert np.abs(runs[1] - runs[0]).max() < 1e-15


def test_wind_stress_errors_are_those_of_the_uniform_grid():
    for refine in (None, []):
        sim = box(14, 1.0, 0.1, 0.025, dim=2, refine=refine)
        with pytest.raises(ValueError, match="free_slip"):
            sim.set_boundary("y+", "wall", stress=0.1)
        with pytest.raises(ValueError, match="1 finite number"):
            sim.set_boundary("y+", "free_slip", stress=(0.1, 0.2))
        with pytest.raises(ValueError, match="2 finite number"):
            box(14, 1.0, 0.1, 0.025, refine=refine).set_boundary("z+", "free_slip", stress=0.1)
        with pytest.raises(TypeError, match="steady"):
            sim.set_boundary("y+", "free_slip", stress=lambda t: 0.1)
        s = lf.Solver((16, 16), device="cpu", refine=refine)
        with pytest.raises(ValueError, match="finite"):
            s.add_boundary("free_slip", stress=(float("nan"), 0.0))
        with pytest.raises(ValueError, match="FreeSlip"):
            s.add_boundary("wall", stress=(1e-4, 0.0))
        id = s.add_boundary("free_slip", stress=(1e-4, 0.0))
        with pytest.raises(ValueError, match="FreeSlip"):
            s.update_boundary(id, "wall", stress=(1e-4, 0.0))


def test_wind_stress_is_refused_where_it_does_not_act_yet():
    s = lf.Solver((16, 16), device="cpu", refine=[])
    s.add_boundary("free_slip", stress=(1e-4, 0.0))
    with pytest.raises(RuntimeError, match="slip.*two fluids"):
        s.add_phase_field(1.0, 1.0, 0.1, 0.1, 1e-3)


@pytest.mark.parametrize("lattice, face", [("D2Q9", "x+"), ("D2Q9", "y+"), ("D3Q19", "x-"),
                                           ("D3Q27", "x+"), ("D3Q19", "y+"), ("D3Q27", "z+")])
def test_wind_stress_beside_walls(lattice, face):
    """A closed box, a wall at the lower end of every other axis and free slip at its upper
    end: each cell next to the face gets the whole stress, also along the edges, and the mass
    stays (the face with the wind takes the edges from the walls, as on the uniform grid)."""
    dim = int(lattice[1])
    axis = "xyz".index(face[0])
    others = [a for a in range(dim) if a != axis]
    tau = np.array([0.01, -0.02])[:dim - 1]
    runs = []
    for refine in (None, []):
        sim = lf.Simulation((1.0,) * dim, ref_length=1.0, cells=14, ref_velocity=1.0,
                            viscosity=0.02, lattice_velocity=0.05, periodic=(False,) * dim,
                            lattice=lattice, device="cpu", refine=refine)
        for name in [face] + ["xyz"[a] + "+" for a in others]:
            sim.set_boundary(name, "free_slip")
        sim.set_boundary(face, "free_slip", stress=tau)
        mass = sim.solver.mass()
        sim.run(steps=1)                                      # from rest: rho dx du = tau dt
        row = np.take(sim.velocity(), -1 if face[1] == "+" else 0, axis=1 + axis)
        gain = np.reshape(tau * sim.units.dt / sim.units.dx, (-1,) + (1,) * (dim - 1))
        np.testing.assert_allclose(row[others], np.broadcast_to(gain, row[others].shape),
                                   rtol=1e-11)
        sim.run(steps=500)
        assert abs(sim.solver.mass() / mass - 1) < 2e-12
        runs.append((sim.velocity(), np.asarray(sim.solver.geometry)))
    np.testing.assert_array_equal(runs[1][1], runs[0][1])     # the same cells belong to the faces
    assert np.abs(runs[0][0]).max() > 0.01
    assert np.abs(runs[1][0] - runs[0][0]).max() < 1e-14


def test_wind_stress_checkpoint(tmp_path):
    def simulation():
        return wind(3, "corner", n=30, wide=(32, 16))[0]

    one = simulation().run(steps=30)
    one.solver.save_checkpoint(tmp_path / "c.bin")
    other = simulation()                                      # the stress is set by the script
    other.solver.load_checkpoint(tmp_path / "c.bin")
    np.testing.assert_array_equal(other.velocity(), one.velocity())
    np.testing.assert_array_equal(other.run(steps=30).velocity(), one.run(steps=30).velocity())


def test_wind_stress_in_single_precision():
    if not lf._core.single_precision_available():
        pytest.skip("built without single precision")
    runs = []
    for refine in (None, []):
        sim, exact = wind(3, refine, precision="single")
        runs.append(sim.run(steps=300).velocity())
    assert np.abs(runs[0]).max() > 0.01
    assert np.abs(runs[1] - runs[0]).max() < 1e-7
    sim, exact = wind(2, "side", precision="single", wide=(32,))
    sim.run(time=12 * 2.0**2 / 0.02)
    assert np.max(profile_errors(sim, exact)) / 0.05 < 1e-3


# ---- 2. a rotation that differs from plane to plane of z ------------------------------------
def turning(z, nz=16):
    """A Coriolis parameter per level-0 time step that changes with the height z (cells)."""
    z = np.asarray(z) / nz
    return np.stack([0.05 * np.sin(2 * np.pi * z), 0.03 * np.cos(2 * np.pi * z), 0.04 * z - 0.01], 1)


LEVELS = (32, 16, 32)     # cells of the solvers with two levels: two blocks along x and z


def level_boxes(kind):
    """boxes() in the cells of a solver of LEVELS cells."""
    lo, hi = boxes(3, kind)[0][:2]
    return [(tuple(n * a for n, a in zip(LEVELS, lo)), tuple(n * b - 1 for n, b in zip(LEVELS, hi)), 1)]


def shear_box(refine, device="cpu", rotation=None, shape=(16, 16, 16), **options):
    """Solver in lattice units: a wall at the bottom of z, a moving wall at its top, a
    disturbed start."""
    s = lf.Solver(shape, tau=0.7, device=device, refine=refine, **options)
    ids = np.zeros(s.shape, np.uint8)
    ids[:, :, 0] = s.add_boundary("wall")
    ids[:, :, -1] = s.add_boundary("wall", velocity=(0.04, 0.01, 0.0))
    s.geometry = ids
    if rotation is not None:
        s.set_rotation(rotation)
    x = (np.indices(s.shape) + 0.5) / np.reshape(shape, (3, 1, 1, 1)) * 2 * np.pi
    s.set_fields(1.0, 0.01 * np.stack([np.sin(x[1]) + np.cos(x[2]), np.sin(x[2] + x[0]),
                                       np.cos(x[0]) * np.sin(x[1])]))
    return s


def rotation_without_boxes(device, lattice, collision):
    """Largest difference of the velocity after 40 steps between the uniform solver and a
    refined one without boxes, with turning(z) per plane; and that between the array and the
    function on the refined one."""
    f = turning(np.arange(16) + 0.5)
    runs = [shear_box(refine, device, rotation, lattice=lattice, collision=collision).run(40).velocity()
            for refine, rotation in ((None, f), ([], f), ([], turning))]
    assert np.abs(runs[0]).max() > 0.01
    return np.abs(runs[1] - runs[0]).max(), np.abs(runs[2] - runs[1]).max()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lattice, collision", [
    ("D3Q19", "bgk"), ("D3Q19", "trt"), ("D3Q19", "mrt"), ("D3Q19", "hrr"), ("D3Q27", "bgk"),
    ("D3Q27", "trt")])
def test_rotation_per_plane_without_boxes_is_the_uniform_solver(device, lattice, collision):
    uniform, function = rotation_without_boxes(device, lattice, collision)
    assert uniform < 1e-15 and function == 0.0


def one_vector_on_levels(kind, device="cpu", steps=40):
    """With boxes: the same vector in every plane against set_rotation with that vector (the
    kernels of the sponge, which were there before). Largest difference of the velocity."""
    f = np.array([0.02, -0.05, 0.03])
    runs = []
    for rotation in (f, np.tile(f, (LEVELS[2], 1))):
        s = shear_box(level_boxes(kind), device, rotation, LEVELS)
        runs.append(s.run(steps).velocity())
        assert s.num_levels == 2 and 0.2 < (np.asarray(s.level_map()) > 0).mean() < 0.8
    return np.abs(runs[1] - runs[0]).max()


def array_or_function_on_levels(kind, device="cpu", steps=40):
    """With boxes: turning(z) given as a function, and as the array of its values in the
    level-0 planes, which the finer level gets interpolated. Largest difference of the
    velocity and the largest velocity."""
    nz = LEVELS[2]
    runs = [shear_box(level_boxes(kind), device, rotation, LEVELS).run(steps).velocity()
            for rotation in (lambda z: turning(z, nz), turning(np.arange(nz) + 0.5, nz))]
    return np.abs(runs[1] - runs[0]).max(), np.abs(runs[0]).max()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["top", "side"])
def test_same_vector_in_every_plane_is_set_rotation_on_every_level(device, kind):
    assert one_vector_on_levels(kind, device) < 1e-15


def test_rotation_per_plane_as_an_array_is_interpolated_on_a_finer_level():
    # the two differ by the interpolation of f between the planes: of second order in the
    # cell size, small against the velocity
    difference, velocity = array_or_function_on_levels("top")
    assert 0.0 < difference < 3e-3 * velocity     # measured 4.2e-5 of 4.0e-2 after 40 steps


def test_rotation_per_plane_errors_are_those_of_the_uniform_grid():
    for refine in (None, []):
        s = lf.Solver((16, 16, 16), device="cpu", refine=refine)
        for wrong, error, match in ((np.zeros((6, 3)), ValueError, "one vector per plane"),
                                    (np.full((16, 3), 2.0), ValueError, "below 2")):
            with pytest.raises(error, match=match):
                s.set_rotation(wrong)
                s.run(1)
        s = lf.Solver((16, 16, 16), device="cpu", refine=refine)
        s.set_drag(0.01)
        with pytest.raises(NotImplementedError, match="set_drag"):
            s.set_rotation(np.zeros((16, 3)))
            s.run(1)
        with pytest.raises(NotImplementedError, match="3D"):
            flat = lf.Solver((16, 16), device="cpu", refine=refine)
            flat.set_rotation(np.zeros((16, 3)))
            flat.run(1)


# ---- 4. a sponge layer together with a rotation ---------------------------------------------
RATE, F_Z = 0.05, 0.08   # sponge rate and Coriolis parameter per level-0 time step


def sponge_rotation(refine, device="cpu", planes=False, sponge_first=True, steps=(1, 40, 800)):
    """Uniform flow in a periodic box with a uniform sponge and a rotation about z, as in
    test_stokes_drift.py: W = u + i v follows dW/dt = -(rate + i f) W + rate W_t. Returns the
    largest error against the Crank-Nicolson factor of a level-0 step (relative to the start;
    exact without finer levels only), |W - W_inf| / |W_inf| at the end, the largest vertical
    velocity then, and the velocity."""
    target = np.array([0.02, 0.0, 0.0])
    s = lf.Solver(LEVELS if refine else (16, 16, 16), tau=0.8, device=device, refine=refine)
    calls = [lambda: s.set_sponge(np.full(s.shape, RATE), velocity=target),
             lambda: s.set_rotation(np.tile((0.0, 0.0, F_Z), (s.shape[2], 1)) if planes else F_Z)]
    for call in calls if sponge_first else calls[::-1]:
        call()
    u0 = np.array([0.03, -0.01, 0.004])
    s.set_fields(1.0, np.broadcast_to(u0[:, None, None, None], (3,) + s.shape).copy())
    w_inf = RATE * (target[0] + 1j * target[1]) / (RATE + 1j * F_Z)
    start = u0[0] + 1j * u0[1] - w_inf
    g = (1 - (RATE + 1j * F_Z) / 2) / (1 + (RATE + 1j * F_Z) / 2)
    errors, n = [], 0
    for more in steps:
        s.run(more)
        n += more
        u = s.velocity()
        errors.append(np.abs(u[0] + 1j * u[1] - w_inf - g**n * start).max() / abs(start))
    return (np.max(errors), np.abs(u[0] + 1j * u[1] - w_inf).max() / abs(w_inf), np.abs(u[2]).max(),
            u)


@pytest.mark.parametrize("device", DEVICES)
def test_sponge_with_rotation_without_boxes_is_the_uniform_solver(device):
    uniform = sponge_rotation(None, device)
    for planes, sponge_first in ((False, True), (False, False), (True, True), (True, False)):
        refined = sponge_rotation([], device, planes, sponge_first)
        assert refined[0] < 2e-14 and refined[1] < 4e-14      # the bounds of the uniform grid
        assert np.abs(refined[3] - uniform[3]).max() < 1e-15


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["top", "side"])
def test_sponge_with_rotation_has_its_fixed_point_on_every_level(device, kind):
    # a finer level takes two steps of half the rate and half the rotation, so the way to the
    # fixed point differs between the levels; the fixed point rate W_t / (rate + i f) does not
    for planes in (False, True):
        _, final, vertical, _ = sponge_rotation(level_boxes(kind), device, planes)
        assert final < 1e-12 and vertical < 1e-14


# ---- 3. the Stokes drift ---------------------------------------------------------------------
def drift(z, H=1.0, U=0.1, k=1.5):
    return U * np.exp(2 * k * (z - H)), 0.3 * U * np.exp(k * (z - H))


def drift_at_rest(n, refine, device="cpu", times=4.0, steps=None, nu_l=0.2, wide=(16, 16)):
    """As drift_steady of test_stokes_drift.py: the fluid at rest in the Eulerian mean, u = u_s,
    under a free-slip top over a no-slip bottom. Returns the simulation after the run."""
    H, U, nu = 1.0, 0.1, 0.025
    sim = box(n, H, U, nu, device=device, nu_l=nu_l, refine=refine, wide=wide)
    sim.set_boundary("z+", "free_slip")
    sim.set_stokes_drift(drift)
    sim.set_velocity(lambda x, y, z: (drift(z)[0], drift(z)[1], 0 * z))
    return sim.run(steps=steps) if steps else sim.run(time=times * H**2 / nu)


def own_cells(sim, level):
    """The cells of the uniform grid of ``level`` that are cells of the grid (not the repeated
    values of a coarser level)."""
    return np.asarray(sim.level_map(level=level)) >= level if sim.levels > 1 else np.s_[:]


def eulerian_mean_error(sim, U=0.1):
    """Largest |u - u_s| / U, every level in its own cells."""
    return np.max([np.abs((sim.velocity(level=level) - sim.stokes_drift(level=level))[:, own_cells(sim, level)]
                          ).max() for level in range(sim.levels)]) / U


def ekman_layer(n, refine, device="cpu", times=5.0, steps=None, nu_l=0.2, wide=(16, 16), exact=False):
    """The Stokes-Ekman layer of test_stokes_drift.py (wind stress, rotation, drift), from the
    drift or from the ``exact`` steady layer. Returns the simulation after the run."""
    H, nu, U, f, tau_rho, k = 1.0, 0.025, 0.1, 0.45, 0.1 * np.sqrt(0.025 * 0.45), 2.0
    sim = box(n, H, U, nu, 1.2, device=device, nu_l=nu_l, refine=refine, wide=wide)
    sim.set_boundary("z+", "free_slip", stress=(1.2 * tau_rho, 0.0))
    sim.set_rotation((0.0, 0.0, f))
    sim.set_stokes_drift(lambda z: (U * np.exp(2 * k * (z - H)), 0.0))
    def start(x, y, z):
        from test_stokes_drift import ekman_exact
        W = ekman_exact(z, H, nu, f, tau_rho, U, k)[0] if exact else 0 * z
        return U * np.exp(2 * k * (z - H)) + np.real(W), np.imag(W), 0 * z

    sim.set_velocity(start)
    return sim.run(steps=steps) if steps else sim.run(time=times * H**2 / nu)


def ekman_error(sim):
    """Largest error of the Eulerian mean against the exact layer, relative to its largest
    speed, every level in its own cells."""
    from test_stokes_drift import EKMAN, ekman_exact
    out = []
    for level in range(sim.levels):
        mean = sim.velocity(level=level) - sim.stokes_drift(level=level)
        W = ekman_exact(sim.coordinates(level)[2], EKMAN["H"], EKMAN["nu"], EKMAN["f"],
                        EKMAN["tau_rho"], EKMAN["U"], EKMAN["k"])[0]
        e = np.abs(mean[0] + 1j * mean[1] - W) / np.abs(W).max()
        out.append(e[own_cells(sim, level)].max())
    return np.max(out)


@pytest.mark.parametrize("device", DEVICES)
def test_stokes_drift_without_boxes_is_the_uniform_solver(device):
    for run in (drift_at_rest, ekman_layer):
        uniform, refined = run(14, None, device, steps=200), run(14, [], device, steps=200)
        np.testing.assert_array_equal(refined.stokes_drift(), uniform.stokes_drift())
        assert np.abs(uniform.velocity()).max() > 0.05
        assert np.abs(refined.velocity() - uniform.velocity()).max() < 1e-15


def test_stokes_drift_on_the_grid_of_a_level():
    sim = box(14, 1.0, 0.1, 0.025, refine="top")
    sim.set_stokes_drift(drift)
    assert sim.stokes_drift().shape == (3, 32, 32, 28) == sim.velocity().shape
    z = sim.coordinates(0)[2]
    np.testing.assert_allclose(sim.stokes_drift(level=0)[:2, 3, 5], drift(z), rtol=1e-14)
    assert not sim.stokes_drift(level=0)[2].any()
    sim.set_stokes_drift(None)
    assert not sim.stokes_drift().any()


@pytest.mark.parametrize("run", [drift_at_rest, ekman_layer])
def test_stokes_drift_on_level_1_is_the_uniform_grid_of_its_cells(run):
    # the whole box on level 1 (its one block) against the uniform grid with the cells and the
    # relaxation time of that level: every level factor of the drift, the stress and the
    # rotation per plane (measured 1.4e-15 and 2.2e-15)
    fine, whole = run(28, None, nu_l=0.4, times=1), run(14, "top", times=1)
    assert np.abs(fine.velocity()).max() > 0.05
    assert whole.levels == 2 and np.asarray(whole.level_map()).min() == 1
    assert np.abs(whole.velocity().mean((1, 2)) - fine.velocity().mean((1, 2))).max() < 1e-13


# With level edges (30 cells over the height, a half of the box on level 1), every level in its
# own cells. The error is that of the finer level, whose lattice viscosity is twice that of
# level 0: measured on the uniform grid of 60 cells with that viscosity 1.565e-3 (at rest) and
# 3.778e-3 (Ekman layer), with 30 cells and the viscosity of level 0 1.9e-4 and 8.9e-4.
def test_stokes_drift_checkpoint(tmp_path):
    """Wind stress, rotation and drift with a level edge: a run goes on from its checkpoint
    with the same bits (the inputs are set by the script)."""
    one = ekman_layer(30, "side", steps=30, wide=(32, 16))
    one.solver.save_checkpoint(tmp_path / "c.bin")
    other = ekman_layer(30, "side", steps=1, wide=(32, 16))
    other.solver.load_checkpoint(tmp_path / "c.bin")
    np.testing.assert_array_equal(other.velocity(), one.velocity())
    np.testing.assert_array_equal(other.run(steps=30).velocity(), one.run(steps=30).velocity())


@pytest.mark.skipif(not lf.gpu_available(), reason="long on a CPU")
@pytest.mark.parametrize("kind, wide, rest, ekman", [
    ("top", (16, 16), 1.598e-3, 3.736e-3), ("side", (32, 16), 1.812e-3, 4.566e-3),
    ("corner", (32, 16), 1.831e-3, 4.546e-3)])
def test_stokes_drift_across_a_level_edge(kind, wide, rest, ekman):
    # both start at the exact steady flow: 2 H^2 / nu later the error is there but for exp(-4.9)
    assert eulerian_mean_error(drift_at_rest(30, kind, "gpu", times=2, wide=wide)) < 1.05 * rest
    assert ekman_error(ekman_layer(30, kind, "gpu", times=2, wide=wide, exact=True)) < 1.05 * ekman


# ---- 5. the blocks change during the run (rebuild, adaptive refinement) -----------------------
def rebuild(s, boxes):
    return s._c.rebuild([(tuple(map(float, lo)), tuple(map(float, hi)), level) for lo, hi, level in boxes])


def ocean_box(boxes, device="cpu", sponge=False):
    """Solver of LEVELS cells at rest: a wall at the bottom of z, a free-slip face with a stress
    at its top, the Coriolis parameter turning(z), and with ``sponge`` a sponge layer in the
    lower half that pulls towards a velocity."""
    s = lf.Solver(LEVELS, tau=0.7, device=device, refine=boxes)
    ids = np.zeros(s.shape, np.uint8)
    ids[:, :, 0] = s.add_boundary("wall")
    ids[:, :, -1] = s.add_boundary("free_slip", stress=(4e-4, -2e-4, 0.0))
    s.geometry = ids
    if sponge:
        s.set_sponge(lambda x, y, z: 0.05 * (z < 12.0), velocity=(0.01, 0.005, 0.0))
    s.set_rotation(lambda z: turning(z, LEVELS[2]))
    s.set_uniform(1.0, (0.0, 0.0, 0.0))
    s.run(0)                                   # the blocks are made here
    return s


def steady_stress_through_a_change(device="cpu"):
    """The steady shear flow under a stress (16 x 32 cells), then the upper half goes to level 1
    and back: largest change of the velocity on level 0 after each change and 2000 steps more,
    relative to the largest velocity."""
    s = layer([], device, (16, 32), (2e-5, 0.0))[0]
    start_steady(s, (2e-5, 0.0))
    s.run(8 * 30**2 * 10)                                # 8 H^2 / nu
    before, out = s.velocity(0), []
    for boxes in ([((0, 17, 0), (15, 31, 0), 1)], []):
        assert rebuild(s, boxes)["changed"]
        out.append(np.abs(s.run(2000).velocity(0) - before).max() / np.abs(before).max())
    return out


def fixed_point_through_a_change(kind, device="cpu"):
    """A sponge and the same rotation in every plane, given per plane: the flow goes to the
    fixed point W_inf = rate W_t / (rate + i f) on level 0, then the blocks change and it
    must stay there. |W - W_inf| / |W_inf| before the change and 400 steps after it, and the
    largest vertical velocity."""
    target, u0 = np.array([0.02, 0.0, 0.0]), np.array([0.03, -0.01, 0.004])
    s = lf.Solver(LEVELS, tau=0.8, device=device, refine=[])
    s.set_sponge(np.full(s.shape, RATE), velocity=target)
    s.set_rotation(lambda z: np.tile((0.0, 0.0, F_Z), (len(z), 1)))
    s.set_fields(1.0, np.broadcast_to(u0[:, None, None, None], (3,) + s.shape).copy())
    w_inf = RATE * target[0] / (RATE + 1j * F_Z)

    def error():
        u = s.velocity()
        return np.abs(u[0] + 1j * u[1] - w_inf).max() / abs(w_inf), np.abs(u[2]).max()

    before = error()[0]
    s.run(800)                                 # exp(-0.05 * 800) = 4e-18
    assert rebuild(s, level_boxes(kind))["changed"] and s.num_levels == 2
    s.run(400)
    return (before,) + error()


# Measured: the shear flow 7.7e-12 of U after each change (a moving wall in its place 2.5e-12),
# the fixed point 8.5e-15 (top) and 2.1e-14 (side) of |W|, 2.3 away from it at the start.
@pytest.mark.parametrize("device", DEVICES)
def test_steady_states_stay_when_the_blocks_change(device):
    assert np.max(steady_stress_through_a_change(device)) < 1e-10
    for kind in ("top", "side"):
        before, after, vertical = fixed_point_through_a_change(kind, device)
        assert before > 0.1 and after < 1e-12 and vertical < 1e-14


def changing_blocks(device="cpu", sponge=True, steps=40):
    """The blocks change three times during a run under a stress, a rotation per plane and a
    sponge; against the run on level 0 alone and the run with the first boxes kept. Returns
    the two largest differences of the velocity on level 0 and the largest velocity."""
    plain, kept, s = (ocean_box(b, device, sponge) for b in ([], level_boxes("top"), []))
    for boxes in (level_boxes("top"), level_boxes("side"), []):
        s.run(steps)
        assert rebuild(s, boxes)["changed"]
    s.run(steps)
    u = s.velocity(0)
    return (np.abs(u - plain.run(4 * steps).velocity(0)).max(),
            np.abs(u - kept.run(4 * steps).velocity(0)).max(), np.abs(u).max())


# A flow from rest, 160 steps, so the grids differ by the error of the level edge in a transient.
# Measured: 8.9e-5 against level 0 alone and 2.1e-4 against the boxes kept, of a largest
# velocity 9.9e-3 (0.9 and 2.1 per cent). The sharp checks are the steady states above.
@pytest.mark.parametrize("device", DEVICES)
def test_blocks_change_under_a_stress_a_rotation_per_plane_and_a_sponge(device):
    plain, kept, velocity = changing_blocks(device)
    assert velocity > 1e-3 and plain < 0.015 * velocity and kept < 0.03 * velocity


def adaptive_ekman(device="cpu", steps=600):
    """The Stokes-Ekman layer (wind stress, rotation, drift) in one block with adaptive
    refinement, against level 1 everywhere from the start. Returns the number of changes, the
    largest level, and the largest difference of the velocity relative to U."""
    def make(refine):
        sim = box(14, 1.0, 0.1, 0.025, 1.2, device=device, nu_l=0.2, refine=refine)
        if not refine:
            sim.set_adaptive_refinement(vorticity=0.02, max_level=1, every=50 * sim.units.dt)
        sim.set_boundary("z+", "free_slip", stress=(1.2 * 0.1 * np.sqrt(0.025 * 0.45), 0.0))
        sim.set_rotation((0.0, 0.0, 0.45))
        sim.set_stokes_drift(lambda z: (0.1 * np.exp(4 * (z - 1.0)), 0.0))
        sim.set_velocity(lambda x, y, z: (0.1 * np.exp(4 * (z - 1.0)), 0 * z, 0 * z))
        return sim

    follows, fixed = make([]), make("top")
    follows.run(steps=steps), fixed.run(steps=steps)
    report = follows.solver._c.adaptive_report()
    return (report["changes"], int(np.asarray(follows.level_map()).max()),
            np.abs(follows.velocity() - fixed.velocity()).max() / 0.1)


def drift_through_a_change(device="cpu", steps=5000):
    """The Stokes-Ekman layer from rest with adaptive refinement: level 0 at first (one block
    of 14 cells), level 1 from the check after 50 steps, when the stress has made its shear,
    then on to the steady layer. Against level 1 from the start: the error of each against the
    exact layer, and the largest difference of the velocity relative to U."""
    H, nu, U, f, tau_rho, k = 1.0, 0.025, 0.1, 0.45, 0.1 * np.sqrt(0.025 * 0.45), 2.0
    sim = box(14, H, U, nu, 1.2, device=device, nu_l=0.2, refine=[])
    sim.set_adaptive_refinement(vorticity=0.3, max_level=1, every=50 * sim.units.dt)
    sim.set_boundary("z+", "free_slip", stress=(1.2 * tau_rho, 0.0))
    sim.set_rotation((0.0, 0.0, f))
    sim.set_stokes_drift(lambda z: (U * np.exp(2 * k * (z - H)), 0.0))
    assert np.asarray(sim.run(steps=1).level_map()).max() == 0
    assert np.asarray(sim.run(steps=50).level_map()).max() == 1
    sim.run(steps=steps - 51)
    fixed = ekman_layer(14, "top", device, steps=steps)
    return ekman_error(sim), ekman_error(fixed), np.abs(sim.velocity() - fixed.velocity()).max() / U


# Measured: error against the exact layer 1.646189e-2 with the change and 1.646255e-2 with
# level 1 from the start (14 cells; the two differ by 7e-7), velocities within 1.9e-5 U after
# 5000 steps = 5 H^2 / nu (the starts differ: from rest, and from the drift).
@pytest.mark.parametrize("device", DEVICES)
def test_stokes_drift_when_the_blocks_change(device):
    changed, fixed, difference = drift_through_a_change(device)
    assert abs(changed - fixed) < 2e-6 and difference < 5e-5


@pytest.mark.parametrize("device", DEVICES)
def test_stokes_drift_with_adaptive_refinement(device):
    changes, level, difference = adaptive_ekman(device)
    assert changes > 0 and level == 1 and difference < 1e-12   # measured 0: the same run


def test_wind_stress_with_adaptive_refinement_reaches_the_linear_profile():
    sim, exact = wind(2, [], n=30, wide=(32,))
    sim.set_adaptive_refinement(vorticity=0.02, max_level=1, every=200 * sim.units.dt)
    sim.run(time=12 * 2.0**2 / 0.02)
    assert sim.solver._c.adaptive_report()["changes"] > 0 and sim.levels == 2
    assert np.max(profile_errors(sim, exact)) / 0.05 < 1e-10      # measured 7.9e-12, 2 changes

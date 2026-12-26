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
# (device, dim, boxes) of the runs to a steady state: in 3D on a CPU only the smallest
EDGES = [(device, 2, kind) for device in DEVICES for kind in ("top", "side", "corner")]
EDGES += [("cpu", 3, "side")] + [("gpu", 3, kind) for kind in ("top", "side", "corner")
                                 if lf.gpu_available()]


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
    sim.run(time=12 * 2.0**2 / 0.02)
    errors = profile_errors(sim, exact)
    assert max(errors) / 0.05 < bound
    if dim == 3:
        assert max(profile_errors(sim, lambda z: -0.3 * exact(z), 1)) / 0.05 < bound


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
    shape = (32, 16) if dim == 2 else (32, 16, 16)                   # 14 cells between the faces
    stress = (2e-5, 0.0) if dim == 2 else (2e-5, -1e-5, 0.0)
    s, wall, _ = layer([((0,) * dim, (15,) + shape[1:], 1)], device, shape, stress)
    s.run(12 * 14**2 * 10)                                           # 12 H^2 / nu
    assert s.num_levels == 2
    np.testing.assert_allclose(s.boundary_force(wall)[0][:dim - 1],
                               np.multiply(stress[:dim - 1], np.prod(shape[:-1])), rtol=1e-9)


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
    s.add_phase_field(1.0, 1.0, 0.1, 0.1, 1e-3)
    with pytest.raises(RuntimeError, match="stress.*two fluids"):
        s.run(1)
    sim = box(14, 1.0, 0.1, 0.025, dim=2, refine=[])
    sim.set_adaptive_refinement(vorticity=0.1)
    sim.set_boundary("y+", "free_slip", stress=2e-4)
    with pytest.raises(RuntimeError, match="stress.*adaptive refinement"):
        sim.run(steps=1)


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
    assert max(profile_errors(sim, exact)) / 0.05 < 1e-3

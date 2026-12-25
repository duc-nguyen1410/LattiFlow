"""Stokes drift (Craik-Leibovich vortex force) and wind stress on a flat free-slip surface.

The flows of tests c to f depend on the height alone, so the boxes are 4 cells wide. The
bounds are the measured values with a small margin (the numbers in the comments)."""
import numpy as np
import pytest

import lattiflow as lf

# The coarsest grids run at a lattice velocity of 0.1 or just above it, of which Simulation
# warns; the flows here are parallel and the tests measure their errors.
pytestmark = pytest.mark.filterwarnings("ignore:lattice velocity")

# Lattice viscosity, the same on every grid of a test (the time step goes with the cell size
# squared).
NU_L, NU_S = 0.1, 0.2


def box(n, H, U, nu, rho=1.0, dim=3, device="cpu", nu_l=NU_L, **options):
    """n cells over the height H (the last axis), periodic along the other axes."""
    d = H / n
    return lf.Simulation((4 * d,) * (dim - 1) + (H,), ref_length=H, cells=n, ref_velocity=U,
                         viscosity=nu, density=rho, lattice_velocity=nu_l * U * H / nu / n,
                         periodic=(True,) * (dim - 1) + (False,), device=device, **options)


def orders(errors):
    return [float(np.log2(a / b)) for a, b in zip(errors, errors[1:])]


# ---- a. the same vector in every plane is set_rotation ----------------------------------
def same_vector(collision, device="cpu", **options):
    """Shear flow between walls with a rotation, given as one vector and as the same vector in
    every plane. Returns the largest differences of the populations and of the velocity, at
    the start and after 40 steps, and the largest velocity."""
    f = np.array([0.02, -0.05, 0.03])
    runs = []
    for per_plane in (False, True):
        s = lf.Solver((10, 8, 12), tau=0.7, device=device, collision=collision, **options)
        ids = np.zeros(s.shape, np.uint8)
        ids[:, :, 0] = s.add_boundary("wall")
        ids[:, :, -1] = s.add_boundary("wall", velocity=(0.04, 0.01, 0.0))
        s.geometry = ids
        s.set_rotation(np.tile(f, (12, 1)) if per_plane else f)
        s.set_fields(1.0, 0.01 * np.random.default_rng(1).standard_normal((3,) + s.shape))
        runs.append([s.populations(), s.velocity()])
        s.run(40)
        runs[-1] += [s.populations(), s.velocity()]
    differences = [np.abs(one - per_plane).max() for one, per_plane in zip(*runs)]
    return differences, np.abs(runs[0][3]).max()


@pytest.mark.parametrize("collision", ["bgk", "trt", "hrr", "mrt"])
def test_same_vector_in_every_plane_is_set_rotation(collision):
    # The two runs use kernels of their own, in which the compiler may fuse multiplications
    # and additions differently: equal bit for bit or in the last bits
    # (measured: at most 2.8e-16 on CPU builds, 0 on a GPU build).
    differences, velocity = same_vector(collision)
    assert max(differences) < 2e-15 and velocity > 0.01


@pytest.mark.parametrize("collision", ["bgk", "trt", "hrr", "mrt"])
def test_same_vector_in_every_plane_with_the_corrected_equilibrium(collision):
    differences, velocity = same_vector(collision, equilibrium="corrected")
    assert max(differences) < 2e-15 and velocity > 0.01


def test_rotation_per_plane_errors():
    s = lf.Solver((6, 6, 8), device="cpu")
    with pytest.raises(ValueError, match="one vector per plane"):
        s.set_rotation(np.zeros((6, 3)))
    with pytest.raises(ValueError, match="below 2"):
        s.set_rotation(np.full((8, 3), 2.0))
    s.set_drag(0.01)
    with pytest.raises(NotImplementedError, match="set_drag"):
        s.set_rotation(np.zeros((8, 3)))
    s.set_drag(None)
    s.set_rotation(np.full((8, 3), 0.01))
    with pytest.raises(NotImplementedError, match="set_drag"):
        s.set_drag(0.01)
    with pytest.raises(NotImplementedError, match="3D"):
        lf.Solver((8, 8), device="cpu").set_rotation(np.zeros((8, 3)))
    s = lf.Solver((16, 16, 16), device="cpu", refine=[])
    s.set_rotation(np.zeros((16, 3)))
    with pytest.raises(NotImplementedError, match="refined"):
        s.run(1)                                     # the blocks are made here


# ---- b. the force does no work -----------------------------------------------------------
def work_of_rotation(device="cpu"):
    """Work of the force F = -rho f(z) x u of one step, with u the velocity of the step,
    rho u = j + F / 2: the largest |F.u| and |sum of F.u|, relative to |F| |u|; the largest
    |F| |u|; the largest difference of u to the solver's velocity. j (momentum after
    streaming) and j + F (after the collision) are read with a second solver without any
    force, whose collision keeps the momentum of a cell."""
    shape = (8, 6, 12)
    z = (np.arange(12) + 0.5) / 12
    f = np.stack([0.05 * np.sin(2 * np.pi * z), 0.03 * np.cos(2 * np.pi * z), 0.04 * z - 0.01], 1)
    a = lf.Solver(shape, tau=0.8, device=device)
    a.set_rotation(f)
    x = (np.indices(shape) + 0.5) / np.reshape(shape, (3, 1, 1, 1)) * 2 * np.pi
    a.set_fields(1.0, 0.03 * np.stack([np.sin(x[1]) + np.cos(x[2]), np.sin(x[2] + x[0]),
                                       np.cos(x[0]) * np.sin(x[1])]))
    a.run(20)
    before = a.populations()
    a.run(1)
    reader = lf.Solver(shape, tau=0.8, device=device)

    def momentum(populations, steps):
        reader.set_populations(populations)
        reader.run(steps)
        return reader.velocity() * reader.density(), reader.density()

    j, rho = momentum(before, 1)
    force = momentum(a.populations(), 0)[0] - j
    u = (j + force / 2) / rho
    work = (force * u).sum(0)
    size = np.sqrt((force**2).sum(0) * (u**2).sum(0))
    return (np.abs(work).max() / size.max(), abs(work.sum()) / size.sum(), size.max(),
            np.abs(u - a.velocity()).max())


def test_rotation_per_plane_does_no_work():
    largest, total, size, velocity = work_of_rotation()
    assert size > 1.3e-5 and velocity < 2e-16      # measured 1.436e-5, 3.1e-17
    assert largest < 3e-13 and total < 3e-15       # measured 6.1e-14, 4.4e-16


# ---- c. u = u_s stays steady ---------------------------------------------------------------
def drift_steady(grids, device="cpu", times=4.0, log=None, nu_l=NU_S):
    """max |u - u_s| / max |u_s| after `times` viscous times H^2 / nu: no wind, no rotation,
    free-slip top, no-slip bottom, a drift that turns with depth."""
    H, U, nu = 1.0, 0.1, 0.025
    k = 1.5 / H

    def us(z):
        return U * np.exp(2 * k * (z - H)), 0.3 * U * np.exp(k * (z - H))

    errors = []
    for n in grids:
        sim = box(n, H, U, nu, device=device, nu_l=nu_l)
        sim.set_boundary("z+", "free_slip")
        sim.set_stokes_drift(us)
        sim.set_velocity(lambda x, y, z: (us(z)[0], us(z)[1], 0 * z))
        start = np.abs(sim.velocity() - sim.stokes_drift()).max() / U
        sim.run(time=times * H**2 / nu)
        d = (sim.velocity() - sim.stokes_drift()) / U
        errors.append(np.abs(d).max())
        if log:
            log(f"c n={n} steps={sim.solver.time_step} start={start:.1e} max={errors[-1]:.4e} "
                f"vertical={np.abs(d[2]).max():.1e} at z index {np.abs(d[0, 0, 0]).argmax()}")
    return errors


def test_fluid_at_rest_in_the_eulerian_mean_stays_at_rest():
    errors = drift_steady((8, 16, 32))     # the largest one is in the cells next to the surface
    # measured 1.1010e-3, 5.3728e-4, 1.7251e-4: orders 1.035, 1.639
    assert errors[2] < 1.9e-4 and min(orders(errors)) > 1.0


# ---- d. wind stress alone ---------------------------------------------------------------------
def stress_alone(dim, grids, device="cpu", times=12.0, log=None, nu_l=NU_L, **options):
    """Errors of the steady u = tau z / (rho nu) under a stress on the top, no-slip bottom,
    relative to the speed at the surface: in the cells next to the surface, and below."""
    H, U, nu, rho = 2.0, 0.05, 0.02, 1000.0
    tau = rho * nu * U / H
    top, below = [], []
    for n in grids:
        sim = box(n, H, U, nu, rho, dim, device, nu_l, **options)
        sim.set_boundary("z+" if dim == 3 else "y+", "free_slip",
                         stress=(tau, 0.0) if dim == 3 else tau)
        sim.run(time=times * H**2 / nu)
        z = sim.coordinates()[-1]
        v = sim.velocity()
        error = np.abs(v[0][(0,) * (dim - 1)] - tau * z / (rho * nu)) / U
        top.append(error[-1]), below.append(error[:-1].max())
        if log:
            log(f"d{dim} n={n} steps={sim.solver.time_step} tau_lbm={sim.units.tau:.3f} "
                f"top={top[-1]:.4e} below={below[-1]:.4e} "
                f"other components={np.abs(v[1:]).max() / U:.1e}")
    return top, below


@pytest.mark.parametrize("dim", [2, 3])
def test_wind_stress_alone(dim):
    grids = (8, 16, 32) if dim == 2 else (4, 8, 16)
    top, below = stress_alone(dim, grids)
    # The linear profile is exact in every cell, also in those next to the surface (a body
    # force there would leave them off by 6 nu^2 - 1/4 cells of the gradient, 0.19 at NU_L).
    assert max(top + below) < 3e-11


def test_wind_stress_errors_and_other_forces_add():
    sim = box(8, 1.0, 0.1, 0.025, dim=2)
    with pytest.raises(ValueError, match="free_slip"):
        sim.set_boundary("y+", "wall", stress=0.1)
    with pytest.raises(ValueError, match="1 finite number"):
        sim.set_boundary("y+", "free_slip", stress=(0.1, 0.2))
    with pytest.raises(ValueError, match="2 finite number"):
        box(8, 1.0, 0.1, 0.025).set_boundary("z+", "free_slip", stress=0.1)
    with pytest.raises(NotImplementedError, match="refined"):
        lf.Simulation((2.0, 1.0), ref_length=1.0, cells=16, ref_velocity=0.1, viscosity=0.025,
                      periodic=(True, False), refine=[], device="cpu").set_boundary(
                          "y+", "free_slip", stress=0.1)
    with pytest.raises(NotImplementedError, match="refined"):
        lf.Solver((16, 16), device="cpu", refine=[]).add_boundary("free_slip", stress=(1e-4, 0.0))
    with pytest.raises(TypeError, match="steady"):
        sim.set_boundary("y+", "free_slip", stress=lambda t: 0.1)
    with pytest.raises(ValueError, match="finite"):
        lf.Solver((8, 8), device="cpu").add_boundary("free_slip", stress=(float("nan"), 0.0))

    def run(stress, gradient):   # a parallel flow is linear in its forces
        sim = box(8, 1.0, 0.1, 0.025, dim=2)
        sim.set_boundary("y+", "free_slip", stress=stress)
        if gradient:
            sim.set_body_force_field(pressure_gradient=lambda x, y: (gradient * y, 0 * y))
        return sim.run(steps=3000).velocity()

    both, wind, field = run(2e-4, 3e-3), run(2e-4, 0.0), run(None, 3e-3)
    assert np.abs(wind).max() > 0.005 and np.abs(field).max() > 0.005
    np.testing.assert_allclose(both, wind + field, rtol=0, atol=1e-12)
    sim = box(8, 1.0, 0.1, 0.025, dim=2)             # a stress set and taken away again
    sim.set_boundary("y+", "free_slip", stress=2e-4)
    sim.set_boundary("y+", "free_slip")
    assert np.abs(sim.run(steps=100).velocity()).max() == 0.0


@pytest.mark.parametrize("lattice, face", [("D2Q9", "x+"), ("D2Q9", "y+"), ("D3Q19", "x-"),
                                           ("D3Q27", "x+"), ("D3Q19", "y+"), ("D3Q27", "z+")])
def test_wind_stress_beside_walls(lattice, face):
    """A closed box, a wall at the lower end of every other axis and free slip at its upper end:
    each cell next to the face gets the whole stress, also along the edges, and the mass stays."""
    dim = int(lattice[1])
    sim = lf.Simulation((1.0,) * dim, ref_length=1.0, cells=10, ref_velocity=1.0, viscosity=0.02,
                        lattice_velocity=0.05, periodic=(False,) * dim, lattice=lattice, device="cpu")
    axis = "xyz".index(face[0])
    others = [a for a in range(dim) if a != axis]
    for name in [face] + ["xyz"[a] + "+" for a in others]:
        sim.set_boundary(name, "free_slip")
    walls_have_the_edges = sim.solver.geometry
    tau = np.array([0.01, -0.02])[:dim - 1]
    sim.set_boundary(face, "free_slip", stress=tau)
    mass = sim.solver.mass()
    sim.run(steps=1)                                      # from rest: rho dx du = tau dt
    row = np.take(sim.velocity(), -1 if face[1] == "+" else 0, axis=1 + axis)
    gain = np.reshape(tau * sim.units.dt / sim.units.dx, (-1,) + (1,) * (dim - 1))
    np.testing.assert_allclose(row[others], np.broadcast_to(gain, row[others].shape), rtol=1e-11)
    sim.run(steps=2000)
    assert np.abs(sim.velocity()).max() > 0.01
    assert abs(sim.solver.mass() / mass - 1) < 2e-12     # measured 2.1e-13
    sim.set_boundary(face, "free_slip")                   # no wind
    np.testing.assert_array_equal(sim.solver.geometry, walls_have_the_edges)


def test_wind_stress_with_a_drag():
    # nu u'' = r u, u(0) = 0, nu u'(H) = tau / rho
    H, U, nu, rate = 1.0, 0.1, 0.025, 0.2
    tau, m = 0.0025, np.sqrt(rate / nu)
    errors = []
    for n in (8, 16, 32):
        sim = box(n, H, U, nu, dim=2)
        sim.set_boundary("y+", "free_slip", stress=tau)
        sim.set_drag(rate)
        sim.run(time=5 * H**2 / nu)
        exact = tau / (nu * m) * np.sinh(m * sim.coordinates()[1]) / np.cosh(m * H)
        errors.append(np.abs(sim.velocity()[0, 0] - exact).max() / exact.max())
    # measured 1.1191e-2, 2.9049e-3, 7.4167e-4: orders 1.946, 1.970
    assert errors[2] < 8e-4 and min(orders(errors)) > 1.9


@pytest.mark.parametrize("method", ["auto", "staircase", "ibm"])
def test_wind_stress_is_the_force_on_wall_and_body(method):
    sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=24, ref_velocity=1.0, viscosity=0.05,
                        periodic=(True, False), device="cpu")
    wall = sim.set_boundary("y-", "wall")
    sim.set_boundary("y+", "free_slip", stress=2e-3)
    body = sim.add_geometry(lf.circle((0.5, 0.5), 0.17, 60), method=method)
    sim.run(time=100.0)
    on_wall, on_body = sim.force(wall)[0], sim.force(body)[0]
    assert on_body > 1e-3
    assert abs((on_wall + on_body) / 2e-3 - 1) < 1e-10   # measured 1.0e-11


def test_wind_stress_in_single_precision():
    if not lf._core.single_precision_available():
        pytest.skip("built without single precision")
    top, below = stress_alone(3, (16,), precision="single")
    assert max(top + below) < 1e-3                       # measured 3.3e-4


# ---- e, f. Ekman layer under a wind stress, without and with the drift ---------------------
def ekman_exact(z, H, nu, f, tau_rho, Us=0.0, k=1.0):
    """W_E = u_E + i v_E of the steady layer and its first two derivatives:
        i f (W_E + W_s) = nu W_E'',  W_E(0) = 0,  nu W_E'(H) = tau / rho,
    with the drift W_s = Us exp(2 k (z - H)); Us = 0 is the Ekman layer
    W = tau sinh(lam z) / (rho nu lam cosh(lam H)), lam = (1 + i) sqrt(f / (2 nu))."""
    lam = (1 + 1j) * np.sqrt(f / (2 * nu))
    C = 1j * f * Us / (4 * nu * k**2 - 1j * f)
    b = -C * np.exp(-2 * k * H)
    a = (tau_rho / nu - 2 * k * C - b * lam * np.sinh(lam * H)) / (lam * np.cosh(lam * H))
    e = np.exp(2 * k * (z - H))
    W = C * e + a * np.sinh(lam * z) + b * np.cosh(lam * z)
    W1 = 2 * k * C * e + lam * (a * np.cosh(lam * z) + b * np.sinh(lam * z))
    W2 = 4 * k**2 * C * e + lam**2 * (a * np.sinh(lam * z) + b * np.cosh(lam * z))
    return W, W1, W2


# H = 3 Ekman depths sqrt(2 nu / f); the stress gives a surface speed of about U; 2 k H = 4
EKMAN = dict(H=1.0, nu=0.025, U=0.1, f=0.45, tau_rho=0.1 * np.sqrt(0.025 * 0.45), k=2.0)


def ekman(Us, grids, device="cpu", times=5.0, log=None, nu_l=NU_S):
    """Errors of the Eulerian mean u - u_s against ekman_exact, relative to its largest speed:
    the largest and the root mean square over the height, the one in the cells next to the
    surface, and the largest below them."""
    H, nu, U, f, tau_rho, k = (EKMAN[key] for key in ("H", "nu", "U", "f", "tau_rho", "k"))
    rho = 1.2
    largest, rms, top, below = [], [], [], []
    for n in grids:
        sim = box(n, H, U, nu, rho, device=device, nu_l=nu_l)
        sim.set_boundary("z+", "free_slip", stress=(rho * tau_rho, 0.0))
        sim.set_rotation((0.0, 0.0, f))
        if Us:
            sim.set_stokes_drift(lambda z: (Us * np.exp(2 * k * (z - H)), 0.0))
            sim.set_velocity(lambda x, y, z: (Us * np.exp(2 * k * (z - H)), 0 * z, 0 * z))
        sim.run(time=times * H**2 / nu)
        mean = (sim.velocity() - sim.stokes_drift())[:, 0, 0]
        W = ekman_exact(sim.coordinates()[2], H, nu, f, tau_rho, Us, k)[0]
        e = np.abs(mean[0] + 1j * mean[1] - W) / np.abs(W).max()
        largest.append(e.max()), rms.append(np.sqrt((e**2).mean()))
        top.append(e[-1]), below.append(e[:-1].max())
        if log:
            log(f"{'f' if Us else 'e'} n={n} steps={sim.solver.time_step} max={e.max():.4e} at "
                f"index {e.argmax()} top={e[-1]:.4e} below={e[:-1].max():.4e} rms={rms[-1]:.4e} "
                f"vertical={np.abs(mean[2]).max() / U:.1e} mlups={sim.solver.mlups:.1f}")
    return largest, rms, top, below


@pytest.mark.parametrize("Us", [0.0, EKMAN["U"]])
def test_exact_layers_solve_their_equations(Us):
    H, nu, U, f, tau_rho, k = (EKMAN[key] for key in ("H", "nu", "U", "f", "tau_rho", "k"))
    z = np.linspace(0.0, H, 401)
    W, W1, W2 = ekman_exact(z, H, nu, f, tau_rho, Us, k)
    Ws = Us * np.exp(2 * k * (z - H))
    assert np.abs(1j * f * (W + Ws) - nu * W2).max() < 1e-14 * f * U
    assert abs(W[0]) < 1e-16 and abs(nu * W1[-1] - tau_rho) < 1e-15 * tau_rho
    # the derivatives are those of W (centred differences, second order)
    h = z[1] - z[0]
    assert np.abs((W[2:] - W[:-2]) / (2 * h) - W1[1:-1]).max() < 2e-4 * np.abs(W1).max()
    assert np.abs((W[2:] - 2 * W[1:-1] + W[:-2]) / h**2 - W2[1:-1]).max() < 2e-4 * np.abs(W2).max()
    if Us == 0.0:
        lam = (1 + 1j) * np.sqrt(f / (2 * nu))
        np.testing.assert_allclose(W, tau_rho * np.sinh(lam * z) / (nu * lam * np.cosh(lam * H)),
                                   rtol=0, atol=1e-16)


def test_ekman_layer_under_a_wind_stress():
    largest, rms, top, below = ekman(0.0, (8, 16, 32))
    # measured: largest 7.2082e-3, 1.6645e-3, 3.9931e-4 (orders 2.115, 2.059), below the cells
    # next to the surface; there 3.5473e-3, 5.6624e-4, 1.0692e-4; root mean square 5.4597e-3,
    # 1.2474e-3, 2.9851e-4 (orders 2.130, 2.063)
    assert largest[2] < 4.4e-4 and min(orders(rms)) > 2.0
    assert below[2] < 4.4e-4 and min(orders(below)) > 2.0


def test_stokes_ekman_layer():
    largest, rms, top, below = ekman(EKMAN["U"], (8, 16, 32))
    # measured: largest 1.3103e-2, 3.1920e-3, 7.8531e-4 (orders 2.037, 2.023), below the cells
    # next to the surface; there 1.0229e-2, 2.4438e-3, 6.3340e-4; root mean square 9.8370e-3,
    # 2.3928e-3, 5.9041e-4 (orders 2.040, 2.019)
    assert largest[2] < 8.6e-4 and min(orders(rms)) > 1.95
    assert below[2] < 8.6e-4 and min(orders(below)) > 1.95


# ---- the sign of the vortex force, the lattices, scalars, the GPU -----------------------------
DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])


def rolls(us, device="cpu", lattice="D3Q19", **options):
    """Rolls along x between free-slip faces, in fluid that carries the drift us(z)."""
    n, U = 16, 0.1
    sim = lf.Simulation((4 / n, 2.0, 1.0), ref_length=1.0, cells=n, ref_velocity=U, viscosity=0.005,
                        periodic=(True, True, False), device=device, lattice=lattice, **options)
    for face in ("z-", "z+"):
        sim.set_boundary(face, "free_slip")
    sim.set_stokes_drift(us)
    sim.set_velocity(lambda x, y, z: (us(z)[0], -0.3 * U * np.sin(np.pi * y) * np.cos(np.pi * z),
                                      0.3 * U * np.cos(np.pi * y) * np.sin(np.pi * z)))
    return sim


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lattice", ["D3Q19", "D3Q27"])
def test_rolls_do_not_shear_the_drift(device, lattice):
    # Along x the vortex force w du_s/dz balances the advection of the drift, -w du_s/dz: an
    # Eulerian mean that is 0 along x stays 0. With the other sign it would grow by
    # 2 w du_s/dz per unit time, here to about the size of the drift itself.
    S = 0.1
    sim = rolls(lambda z: (S * z, 0.0), device, lattice)
    w = np.abs(sim.velocity()[2]).max()
    sim.run(time=8.0)
    along = np.abs(sim.velocity() - sim.stokes_drift())[0].max()
    assert np.abs(sim.velocity()[2]).max() > 0.3 * w        # the rolls are still there
    assert along < 0.02 * (2 * w * S * 8.0)


@pytest.mark.skipif(not lf.gpu_available(), reason="needs a GPU")
@pytest.mark.parametrize("collision", ["bgk", "trt", "hrr", "mrt"])
def test_gpu_equals_cpu(collision):
    runs = []
    for device in ("cpu", "gpu"):
        sim = rolls(lambda z: (0.1 * np.exp(2 * (z - 1)), 0.03 * z), device, collision=collision)
        sim.set_boundary("z+", "free_slip", stress=(1e-4, 5e-5))
        sim.set_rotation((0.0, 0.1, 0.2))
        sim.add_scalar(0.005, buoyancy=(0.0, 0.0, 0.01), name="T")
        sim.set_scalar(lambda x, y, z: z + 0.1 * np.cos(np.pi * y), "T")
        sim.run(steps=100)
        runs.append((sim.velocity(), sim.scalar("T")))
    for one, other in zip(*runs):
        np.testing.assert_allclose(one, other, rtol=0, atol=1e-12)


def test_a_scalar_is_carried_by_the_drift():
    # u = u_s = const: the wave T = cos(k x) moves with the drift and decays by diffusion
    n, Us, kappa, t = 32, 0.1, 0.002, 5.0
    sim = lf.Simulation((1.0, 4 / n, 4 / n), ref_length=1.0, cells=n, ref_velocity=Us, viscosity=0.002,
                        periodic=(True, True, False), device="cpu")
    for face in ("z-", "z+"):
        sim.set_boundary(face, "free_slip")
    sim.set_stokes_drift(lambda z: (Us, 0.0))
    sim.add_scalar(kappa, name="T")
    sim.set_velocity((Us, 0.0, 0.0))
    k = 2 * np.pi
    sim.set_scalar(lambda x, y, z: np.cos(k * x), "T")
    sim.run(time=t)
    x = sim.coordinates()[0]
    exact = np.exp(-kappa * k**2 * t) * np.cos(k * (x - Us * t))
    assert np.abs(sim.scalar("T")[:, 0, 0] - exact).max() < 2e-3    # measured 1.4e-3


def test_a_refused_call_changes_nothing():
    def flow(refuse):
        sim = box(8, 1.0, 0.1, 0.025)
        sim.set_boundary("z+", "free_slip", stress=(2e-4, 1e-4))
        sim.set_rotation((0.0, 0.0, 0.3))
        sim.set_stokes_drift(lambda z: (0.1 * z, 0.0))
        if refuse:
            with pytest.raises(ValueError, match="below 2"):
                sim.set_rotation((0.0, 0.0, 3.0 / sim.units.dt))
            with pytest.raises(ValueError, match="below 2"):
                sim.set_stokes_drift(lambda z: (1e4 * z, 0.0))
        sim.set_velocity((0.01, 0.0, 0.0))
        return sim.run(steps=50).velocity()

    np.testing.assert_array_equal(flow(True), flow(False))


def test_arrays_changed_after_a_call_have_no_effect():
    # set_stokes_drift gives the solver the rotation and the walls again
    u = []
    for change in (False, True):
        sim = box(8, 1.0, 0.1, 0.025)
        f, wall = np.array([0.0, 0.0, 0.3]), np.array([0.05, 0.0, 0.0])
        sim.set_rotation(f)
        sim.set_boundary("z-", "wall", velocity=wall)
        if change:
            f *= 10
            wall *= -1
        sim.set_stokes_drift(lambda z: (0.1 * z, 0.0))
        u.append(sim.run(steps=100).velocity())
    np.testing.assert_array_equal(u[0], u[1])


def test_the_drift_set_again_takes_a_new_viscosity():
    def velocity(nu, new=None):                           # the same time step for every nu
        sim = box(8, 1.0, 0.1, nu, nu_l=8 * nu)
        sim.set_boundary("z+", "free_slip")
        sim.set_stokes_drift(lambda z: (0.1 * np.exp(3 * (z - 1.0)), 0.02 * z))
        if new:
            sim.solver.set_tau(0.5 + 3 * 8 * new)
            sim.set_stokes_drift(lambda z: (0.1 * np.exp(3 * (z - 1.0)), 0.02 * z))
        return sim.run(steps=200).velocity()

    changed, old = velocity(0.0125, 0.025), velocity(0.0125)
    np.testing.assert_allclose(changed, velocity(0.025), rtol=0, atol=1e-14)
    assert np.abs(changed - old).max() > 1e-3


def test_checkpoint_with_a_drift_a_stress_and_a_rotation(tmp_path):
    pytest.importorskip("h5py")

    def simulation():
        sim = box(8, 1.0, 0.1, 0.025)
        sim.set_boundary("z+", "free_slip", stress=(2e-4, 1e-4))
        sim.set_rotation((0.0, 0.0, 0.3))
        sim.set_stokes_drift(lambda z: (0.1 * np.exp(3 * (z - 1.0)), 0.02 * z))
        return sim

    one = simulation()
    one.set_velocity((0.02, 0.0, 0.0))
    one.run(steps=30)
    one.solver.save_checkpoint(tmp_path / "c.h5")
    other = simulation()                                  # not stored: set again by the script
    other.solver.load_checkpoint(tmp_path / "c.h5")
    np.testing.assert_array_equal(other.velocity(), one.velocity())
    np.testing.assert_array_equal(other.run(steps=30).velocity(), one.run(steps=30).velocity())


# ---- g. units, removal, what is not supported ------------------------------------------------
def test_si_and_dimensionless_inputs_give_the_same_run():
    H, U, nu, rho, f, k, tau = 40.0, 0.08, 0.2, 1025.0, 0.012, 0.05, 0.3   # m, m/s, m2/s, kg/m3, 1/s, 1/m, Pa
    runs = []
    for L, V, R in ((1.0, 1.0, 1.0), (H, U, rho)):      # units of length, velocity, density
        T = L / V
        sim = lf.Simulation((H / L / 4, H / L / 4, H / L), ref_length=H / L, cells=16,
                            ref_velocity=U / V, viscosity=nu / (L * V), density=rho / R,
                            periodic=(True, True, False), device="cpu")
        sim.set_boundary("z+", "free_slip", stress=(tau / (R * V**2), 0.0))
        sim.set_rotation((0.0, 0.0, f * T))
        sim.set_stokes_drift(lambda z, L=L, V=V: (U / V * np.exp(2 * k * L * (z - H / L)),
                                                  0.5 * U / V * (z * L / H)))
        sim.set_velocity((0.0, 0.0, 0.0))
        sim.run(steps=400)
        assert sim.velocity().shape == sim.stokes_drift().shape == (3, 4, 4, 16)
        runs.append((sim.velocity() * V, sim.stokes_drift() * V, sim.solver.populations()))
    assert np.abs(runs[0][0]).max() > 0.2 * U
    np.testing.assert_allclose(runs[0][2], runs[1][2], rtol=0, atol=1e-13)   # the same lattice run
    np.testing.assert_allclose(runs[0][0], runs[1][0], rtol=0, atol=1e-12 * U)
    np.testing.assert_allclose(runs[0][1], runs[1][1], rtol=0, atol=1e-14 * U)
    z = (np.arange(16) + 0.5) * H / 16
    np.testing.assert_allclose(runs[1][1][0, 0, 0], U * np.exp(2 * k * (z - H)), rtol=1e-13)
    assert not runs[1][1][2].any()


def test_none_removes_the_drift():
    runs = []
    for drift in (False, True):
        sim = box(8, 1.0, 0.1, 0.025)
        sim.set_boundary("z+", "free_slip", stress=(2e-4, 1e-4))
        sim.set_rotation((0.0, 0.0, 0.3))
        if drift:
            sim.set_stokes_drift(lambda z: (0.1 * np.exp(3 * (z - 1.0)), 0.02 * z))
            assert np.abs(sim.stokes_drift()).max() > 0.05
            sim.set_stokes_drift(None)
            assert not sim.stokes_drift().any()
        sim.set_velocity((0.01, 0.0, 0.0))
        runs.append(sim.run(steps=200).velocity())
    np.testing.assert_array_equal(runs[0], runs[1])


def test_stokes_drift_errors():
    def us(z):
        return 0.1 * np.exp(3 * (z - 1.0)), 0.0

    with pytest.raises(NotImplementedError, match="3D"):
        box(8, 1.0, 0.1, 0.025, dim=2).set_stokes_drift(us)
    with pytest.raises(ValueError, match=r"periodic\[2\] = False"):
        lf.Simulation((1.0, 1.0, 1.0), ref_length=1.0, cells=8, ref_velocity=0.1, viscosity=0.025,
                      device="cpu").set_stokes_drift(us)
    with pytest.raises(NotImplementedError, match="refined"):
        lf.Simulation((2.0, 2.0, 2.0), ref_length=2.0, cells=16, ref_velocity=0.1, viscosity=0.025,
                      periodic=(True, True, False), refine=[], device="cpu").set_stokes_drift(us)
    sim = box(8, 1.0, 0.1, 0.025)
    with pytest.raises(TypeError, match="function of z"):
        sim.set_stokes_drift((0.1, 0.0))
    with pytest.raises(ValueError, match="two horizontal components"):
        sim.set_stokes_drift(lambda z: 0.1 * z)
    with pytest.raises(ValueError, match="finite"), np.errstate(divide="ignore"):
        sim.set_stokes_drift(lambda z: (1.0 / np.maximum(z, 0.0), 0.0))   # half a cell below
    sim.set_boundary("z+", "pressure")
    with pytest.raises(ValueError, match="'wall' or 'free_slip'"):
        sim.set_stokes_drift(us)
    sim.set_boundary("z+", "free_slip")
    sim.set_stokes_drift(us)
    with pytest.raises(ValueError, match="'wall' or 'free_slip'"):
        sim.set_boundary("z-", "partial_slip", slip_length=0.1)
    with pytest.raises(NotImplementedError, match="Stokes drift"):
        sim.set_drag(0.1)
    sim.set_drag(0.0)                                    # no drag
    with pytest.raises(NotImplementedError, match="Stokes drift"):
        sim.add_geometry(lf.sphere((0.25, 0.25, 0.5), 0.2))
    sim.set_rotation((0.0, 0.0, 0.2))                    # allowed: the two add
    for first in ("drag", "body"):
        other = box(8, 1.0, 0.1, 0.025)
        if first == "drag":
            other.set_drag(0.1)
        else:
            other.add_geometry(lf.sphere((0.25, 0.25, 0.5), 0.2))
        with pytest.raises(NotImplementedError, match="Stokes drift"):
            other.set_stokes_drift(us)
    # reached through the solver: porous zones, a phase field, the adjoint
    porous = box(8, 1.0, 0.1, 0.025)
    porous.set_stokes_drift(us)
    ids = porous.solver.geometry
    ids[:, :, 3] = porous.solver.add_porous(porosity=0.5, permeability=1.0)
    porous.solver.geometry = ids
    with pytest.raises(RuntimeError, match="Stokes drift.*porous zones"):
        porous.run(steps=1)
    phase = box(8, 1.0, 0.1, 0.025)
    phase.set_stokes_drift(us)
    phase.solver.add_phase_field(1.0, 1.0, 0.1, 0.1, 1e-3)
    with pytest.raises(RuntimeError, match="Stokes drift.*phase field"):
        phase.run(steps=1)
    adjoint = box(8, 1.0, 0.1, 0.025)
    adjoint.set_stokes_drift(us)
    with pytest.raises(RuntimeError, match="Stokes drift"):
        adjoint.solver.set_brinkman(np.zeros(adjoint.solver.shape))
        adjoint.run(steps=1)


# ---- h to k. a sponge layer together with a rotation and a Stokes drift ---------------------
def step_factor(rate, f):
    """Factor of one step for W - W_inf, W = u + i v: Crank-Nicolson for
    dW/dt = -(rate + i f) W + rate W_t, whose fixed point is W_inf = rate W_t / (rate + i f)."""
    return (1 - (rate + 1j * f) / 2) / (1 + (rate + 1j * f) / 2)


RATE, F_Z = 0.05, 0.08   # sponge rate and Coriolis parameter per time step


def sponge_rotation(planes, sponge_first=True, device="cpu", steps=(1, 40, 4000)):
    """Uniform flow in a periodic box with a uniform sponge and a rotation about z. Returns the
    largest error of W - W_inf against the factor of step_factor (relative to |W_0 - W_inf|),
    the one of the component along z against the factor of the sponge alone, |W - W_inf| /
    |W_inf| after the last run, and the populations."""
    target = np.array([0.02, 0.0, 0.0])
    s = lf.Solver((6, 5, 8), tau=0.8, device=device)
    calls = [lambda: s.set_sponge(np.full(s.shape, RATE), velocity=target),
             lambda: s.set_rotation(np.tile((0.0, 0.0, F_Z), (8, 1)) if planes else F_Z)]
    for call in calls if sponge_first else calls[::-1]:
        call()
    u0 = np.array([0.03, -0.01, 0.004])
    s.set_fields(1.0, np.broadcast_to(u0[:, None, None, None], (3,) + s.shape).copy())
    w_inf = RATE * (target[0] + 1j * target[1]) / (RATE + 1j * F_Z)
    start = u0[0] + 1j * u0[1] - w_inf
    g, gz = step_factor(RATE, F_Z), step_factor(RATE, 0.0).real
    errors, vertical, n = [], [], 0
    for more in steps:
        s.run(more)
        n += more
        u = s.velocity()
        errors.append(np.abs(u[0] + 1j * u[1] - w_inf - g**n * start).max() / abs(start))
        vertical.append(np.abs(u[2] - gz**n * u0[2]).max() / u0[2])
    final = np.abs(u[0] + 1j * u[1] - w_inf).max() / abs(w_inf)
    return max(errors), max(vertical), final, s.populations()


def test_sponge_with_rotation_is_crank_nicolson():
    one = sponge_rotation(False)
    # measured 3.6e-15, 3.7e-14, 8.2e-15
    assert one[0] < 2e-14 and one[1] < 2e-13 and one[2] < 4e-14
    for planes, sponge_first in ((False, False), (True, True), (True, False)):
        np.testing.assert_array_equal(sponge_rotation(planes, sponge_first)[3], one[3])


def drift_in_a_sponge(sheared, device="cpu", n=8, steps=(1, 40, 4000)):
    """A sponge in every cell that pulls the Eulerian mean to `target`, with a Stokes drift.
    Not sheared (the same drift at every height), a rotation about z, free-slip faces: the
    errors of sponge_rotation() for the Eulerian mean W_E = W - W_s, whose fixed point is
    rate (W_t + W_s) / (rate + i f) - W_s, and the largest vertical velocity. Sheared, no
    rotation, a wall below: the largest |u - u_s - target| / max |u_s| after the runs,
    started from u = u_s + target."""
    H, U, nu = 1.0, 0.1, 0.025
    target = np.array([0.3 * U, -0.2 * U, 0.0])
    sim = box(n, H, U, nu, device=device, nu_l=NU_S)
    sim.set_boundary("z+", "free_slip")
    if sheared:
        def us(z):
            return U * np.exp(3.0 * (z - H) / H), 0.3 * U * np.exp(1.5 * (z - H) / H)
        sim.set_boundary("z-", "wall", velocity=tuple(target))
    else:
        def us(z):
            return 0.5 * U + 0 * z, -0.25 * U
        sim.set_boundary("z-", "free_slip")
        sim.set_rotation(F_Z / sim.units.dt)
    sim.set_sponge(np.full(sim.shape, RATE / sim.units.dt), velocity=target)
    sim.set_stokes_drift(us)
    drift = sim.stokes_drift()
    if sheared:
        sim.set_velocity(drift + target[:, None, None, None])
        sim.run(steps=sum(steps))
        rest = sim.velocity() - drift - target[:, None, None, None]
        return np.abs(rest).max() / np.abs(drift).max()
    u0 = np.array([0.8 * U, 0.4 * U, 0.0])
    sim.set_velocity(tuple(u0))
    ws = complex(drift[0].max(), drift[1].max())
    w_inf = RATE * (target[0] + 1j * target[1] + ws) / (RATE + 1j * F_Z) - ws
    start = u0[0] + 1j * u0[1] - ws - w_inf
    g, errors, count = step_factor(RATE, F_Z), [], 0
    for more in steps:
        sim.run(steps=more)
        count += more
        e = sim.velocity() - drift
        errors.append(np.abs(e[0] + 1j * e[1] - w_inf - g**count * start).max() / abs(start))
    return max(errors), np.abs(e[0] + 1j * e[1] - w_inf).max() / abs(w_inf), np.abs(e[2]).max() / U


def test_sponge_relaxes_the_eulerian_mean_with_a_drift():
    step, final, vertical = drift_in_a_sponge(False)
    # measured 2.8e-15, 6.2e-15, 7.1e-17
    assert step < 2e-14 and final < 3e-14 and vertical < 5e-16
    # A sheared drift, u = u_s + target: not at rest to round-off (the error of the cells next
    # to the surface, test c, and the vertical vortex force against the pressure); measured
    # 1.9513e-3 with 8 cells, 5.3544e-4 with 16 (order 1.866)
    errors = [drift_in_a_sponge(True, n=n, steps=(4041 * (n // 8)**2,)) for n in (8, 16)]
    assert errors[1] < 5.6e-4 and min(orders(errors)) > 1.8


def ekman_over_a_sponge(Us, n, device="cpu", depth=2.0, width=0.75, rate=2.0, times=8.0,
                        nu_l=NU_S):
    """The layer of ekman() with n cells per H in a box `depth` deep, whose lowest `width` is a
    sponge layer for the Eulerian mean (peak rate `rate`). Errors as in ekman() in the
    uppermost H, against the exact layer over a wall at the bottom of this box, which is far
    away: the largest, the one in the cells next to the surface, the largest below them."""
    H, nu, U, f, tau_rho, k = (EKMAN[key] for key in ("H", "nu", "U", "f", "tau_rho", "k"))
    rho = 1.2
    sim = box(int(round(n * depth / H)), depth, U, nu, rho, device=device, nu_l=nu_l)
    sim.set_boundary("z+", "free_slip", stress=(rho * tau_rho, 0.0))
    sim.set_rotation((0.0, 0.0, f))
    sim.set_sponge(sim.sponge_ramp({"z-": width}, rate))
    if Us:
        sim.set_stokes_drift(lambda z: (Us * np.exp(2 * k * (z - depth)), 0.0))
        sim.set_velocity(lambda x, y, z: (Us * np.exp(2 * k * (z - depth)), 0 * z, 0 * z))
    sim.run(time=times * H**2 / nu)
    z = sim.coordinates()[2]
    mean = (sim.velocity() - sim.stokes_drift())[:, 0, 0]
    W = ekman_exact(z, depth, nu, f, tau_rho, Us, k)[0]
    e = (np.abs(mean[0] + 1j * mean[1] - W) / np.abs(W).max())[z > depth - H]
    return e.max(), e[-1], e[:-1].max()


@pytest.mark.parametrize("Us", [0.0, EKMAN["U"]])
def test_ekman_layer_over_a_sponge(Us):
    # measured: largest 1.6619e-3 without the drift and 3.4515e-3 with it, both below the cells
    # next to the surface; the layer over a wall with the same cell size (tests e and f, 16
    # cells) has 1.6645e-3 and 3.1920e-3
    largest, top, below = ekman_over_a_sponge(Us, 16)
    assert largest < (3.6e-3 if Us else 1.8e-3)


def test_sponge_rotation_and_drift_orders_removal_and_errors():
    def populations(calls):
        s = lf.Solver((6, 5, 8), tau=0.8, device="cpu")
        rate = 0.02 + 0.03 * np.random.default_rng(3).random(s.shape)
        for call in calls:
            if call == "sponge":
                s.set_sponge(rate, velocity=(0.02, 0.0, 0.0))
            elif call == "rotation":
                s.set_rotation((0.01, -0.02, 0.05))
            elif call == "planes":
                s.set_rotation(np.tile((0.01, -0.02, 0.05), (8, 1)))
            elif call == "no sponge":
                s.set_sponge(None)
            else:
                s.set_rotation(None)
        s.set_fields(1.0, 0.02 * np.random.default_rng(1).standard_normal((3,) + s.shape))
        s.run(30)
        return s.populations()

    both = populations(["sponge", "rotation"])
    for calls in (["rotation", "sponge"], ["planes", "sponge"], ["sponge", "planes"]):
        np.testing.assert_array_equal(populations(calls), both)
    for alone in ("sponge", "rotation"):       # taken away again: the run of the other alone
        assert not np.array_equal(populations([alone]), both)
        other = "rotation" if alone == "sponge" else "sponge"
        np.testing.assert_array_equal(populations(["sponge", "rotation", "no " + other]),
                                      populations([alone]))
        removed = populations(["planes", "sponge", "no " + other])
        if alone == "sponge":
            np.testing.assert_array_equal(removed, populations([alone]))
        else:   # a rotation per plane alone has kernels of its own: round-off (test a)
            assert np.abs(removed - populations([alone])).max() < 2e-15

    def us(z):
        return 0.1 * np.exp(3 * (z - 1.0)), 0.02 * z

    def velocity(calls):
        sim = box(8, 1.0, 0.1, 0.025)
        sim.set_boundary("z+", "free_slip", stress=(2e-4, 0.0))
        sim.set_rotation((0.0, 0.0, 0.3))
        for call in calls:
            if call == "sponge":
                sim.set_sponge(sim.sponge_ramp({"z-": 0.5}, 2.0), velocity=(0.01, 0.0, 0.0))
            elif call == "drift":
                sim.set_stokes_drift(us)
            elif call == "no sponge":
                sim.set_sponge(None)
            else:
                sim.set_stokes_drift(None)
        sim.set_velocity((0.02, 0.0, 0.0))
        return sim.run(steps=100).velocity()

    both = velocity(["sponge", "drift"])
    np.testing.assert_array_equal(velocity(["drift", "sponge"]), both)
    for alone in ("sponge", "drift"):
        assert not np.array_equal(velocity([alone]), both)
        other = "drift" if alone == "sponge" else "sponge"
        np.testing.assert_array_equal(velocity(["sponge", "drift", "no " + other]),
                                      velocity([alone]))

    # still refused: a drag with a sponge or with a rotation per plane, a sponge with a
    # rotation in 2D
    s = lf.Solver((6, 6, 8), device="cpu")
    s.set_sponge(np.full(s.shape, 0.1))
    with pytest.raises(NotImplementedError, match="set_drag"):
        s.set_drag(0.01)
    s.set_rotation(np.full((8, 3), 0.01))
    with pytest.raises(NotImplementedError, match="set_drag"):
        s.set_drag(0.01)
    flat = lf.Solver((8, 8), device="cpu")
    flat.set_rotation(0.01)
    with pytest.raises(NotImplementedError, match="in 2D, set_rotation"):
        flat.set_sponge(np.full(flat.shape, 0.1))
    sim = box(8, 1.0, 0.1, 0.025)
    sim.set_sponge(np.full(sim.shape, 0.1))
    sim.set_stokes_drift(us)
    with pytest.raises(NotImplementedError, match="Stokes drift"):
        sim.set_drag(0.1)

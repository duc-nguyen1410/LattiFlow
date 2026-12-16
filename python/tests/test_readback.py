"""What a solver gives back is the state it was given: initial states with drag, sponge, bodies
and scalars, fields by name, and refusals where a value would have no meaning."""
import numpy as np
import pytest

import lattiflow as lf


def solver(shape, **k):
    return lf.Solver(shape, device="cpu", **k)


def drop(n=32):
    s = solver((n, n))
    s.add_phase_field(1.0, 10.0, 0.1, 0.1, sigma=1e-3, width=4)
    x, y = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, indexing="ij")
    s.set_phase(0.5 - 0.5 * np.tanh(2 * (np.hypot(x - n / 2, y - n / 2) - n / 4) / 4))
    s.body_force = (1e-5, 0.0)
    s.run(50)
    return s


def test_fields_by_name_with_a_phase_field():
    s = drop()
    u = s.velocity()
    assert np.abs(u).max() > 1e-5
    np.testing.assert_allclose(s.derived("value", "velocity"), u, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(s.derived("value", "density"), s.density(), rtol=1e-12)
    np.testing.assert_allclose(s.vorticity(), s.vorticity(u), rtol=1e-9, atol=1e-14)


def test_no_wall_force_and_no_dissipation_with_a_phase_field():
    n = 16
    s = solver((n, n))
    w = s.add_boundary("wall")
    g = np.zeros((n, n), np.uint8)
    g[:, 0] = g[:, -1] = w
    s.geometry = g
    s.add_phase_field(1.0, 10.0, 0.1, 0.1, sigma=1e-3, width=4)
    s.set_phase(np.ones((n, n)))
    s.run(2)
    with pytest.raises(RuntimeError, match="phase field"):
        s.boundary_force(w)
    with pytest.raises(RuntimeError, match="phase field"):
        s.derived("dissipation")
    with pytest.raises(RuntimeError, match="phase field"):
        s.derived("strain_rate", method="moments")


@pytest.mark.parametrize("refine", [None, [((4, 4), (12, 12), 1)]])
def test_initial_velocity_in_a_porous_sponge(refine):
    n = 16
    s = solver((n, n), **({} if refine is None else {"refine": refine}))
    p = s.add_porous(0.5, 20.0)
    if refine is None:
        s.geometry = np.full((n, n), p, np.uint8)
        s.set_sponge(np.full((n, n), 0.2), velocity=(0.01, 0.02))
    else:
        s.geometry = lambda x, y: np.full(np.shape(x), p, np.uint8)
        s.set_sponge(lambda x, y: np.full(np.shape(x), 0.2), velocity=(0.01, 0.02))
    s.set_uniform(1.0, (0.05, 0.0))
    u = s.velocity()
    np.testing.assert_allclose(u[0], 0.05, rtol=1e-6)
    np.testing.assert_allclose(u[1], 0.0, atol=1e-8)


@pytest.mark.parametrize("refine", [None, [((32, 16), (64, 48), 1)]])
def test_initial_state_after_a_run_with_an_immersed_body(refine):
    def make():
        s = solver((96, 64), tau=0.6, **({} if refine is None else {"refine": refine}))
        s.add_geometry(lf.circle((48, 32), 6), method="ibm")
        s.set_uniform(1.0, (0.05, 0.0))
        return s

    s = make()
    s.run(20)
    s.set_uniform(1.0, (0.05, 0.0))
    u = s.velocity()
    np.testing.assert_allclose(u[0], 0.05, rtol=1e-6)
    np.testing.assert_allclose(u[1], 0.0, atol=1e-8)
    fresh = make()
    s.run(1)
    fresh.run(1)
    np.testing.assert_allclose(s.velocity(), fresh.velocity(), atol=1e-12)


def test_gravity_switched_on_uses_the_present_scalar():
    n = 16
    T = np.sin(2 * np.pi * (np.arange(n) + 0.5) / n)[:, None] * np.ones((1, n))

    def run(refresh):
        s = solver((n, n), tau=0.8)
        s.add_scalar(0.1, expansion=1.0)
        s.set_uniform(1.0, (0.0, 0.0))
        s.set_scalar(T)
        s.run(60)
        s.gravity = (0.0, -1e-4)
        if refresh:
            s.set_buoyancy(0, 1.0)
        s.run(1)
        return s.velocity()

    np.testing.assert_allclose(run(False), run(True), rtol=1e-12, atol=1e-18)


def test_curl_of_the_vorticity_by_name():
    n = 16
    x = (np.arange(n) + 0.5) * 2 * np.pi / n
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    u = 0.05 * np.array([np.sin(2 * Z) + np.cos(Y), np.sin(X) + np.cos(Z), np.sin(Y) + np.cos(X)])
    s = solver((n, n, n))
    s.set_fields(1.0, u)
    w = np.array(s.vorticity())
    for name in ("vorticity", "curl", "enstrophy_density"):
        want = np.array(s.derived(name, w))
        np.testing.assert_allclose(s.derived(name, "vorticity"), want, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("bc", [dict(scalar=1e-3, scalar_bc="flux"),
                                dict(scalar=0.0, scalar_bc="robin", scalar_transfer=0.05)])
def test_nusselt_needs_walls_with_a_fixed_value(bc):
    s = solver((4, 12))
    a, b = s.add_boundary("wall", scalar=1.0), s.add_boundary("wall", **bc)
    g = np.zeros((4, 12), np.uint8)
    g[:, 0], g[:, -1] = a, b
    s.geometry = g
    s.add_scalar(0.2)
    s.run(1)
    with pytest.raises(RuntimeError, match="fixed"):
        s.nusselt()


@pytest.mark.parametrize("refine", [None, [((8, 4), (16, 12), 1)]])
def test_velocity_of_an_inlet_with_a_profile(refine):
    n = 16
    s = solver((32, n), **({} if refine is None else {"refine": refine}))
    i = s.add_boundary("velocity", velocity=lambda x, y: (0.05 * np.sin(np.pi * y / n), 0 * y))
    o = s.add_boundary("pressure")
    if refine is None:
        g = np.zeros(s.shape, np.uint8)
        g[0], g[-1] = i, o
        s.geometry = g
    else:  # the inlet lies on level 1
        s.geometry = lambda x, y: np.where(x < 1, i, np.where(x > 31, o, 0)).astype(np.uint8)
    s.set_uniform(1.0, (0.0, 0.0))
    s.run(1)
    u = s.velocity()
    m = u.shape[2]
    want = 0.05 * np.sin(np.pi * (np.arange(m) + 0.5) / m)
    np.testing.assert_allclose(u[0, 0], want, rtol=1e-6)


def test_force_on_an_inlet_with_a_profile():
    """The same inlet given as a number and as a profile: the same force."""
    n = 16

    def run(velocity):
        s = solver((24, n))
        i, o = s.add_boundary("velocity", velocity=velocity), s.add_boundary("pressure")
        g = np.zeros((24, n), np.uint8)
        g[0], g[-1] = i, o
        s.geometry = g
        s.set_uniform(1.0, (0.05, 0.0))
        s.run(50)
        return np.hstack(s.boundary_force(i))

    np.testing.assert_allclose(run(lambda x, y: (0 * y + 0.05, 0 * y)), run((0.05, 0.0)),
                               rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("refine", [None, [((8, 8), (24, 24), 1)]])
def test_scalar_moves_with_a_velocity_set_after_it(refine):
    """set_scalar, then set_uniform: the same start as the other order."""
    n = 32

    def run(scalar_first):
        s = solver((n, n), tau=0.7, **({} if refine is None else {"refine": refine}))
        s.add_scalar(0.05)
        T = lambda x, y: np.sin(2 * np.pi * x / n)
        x = (np.arange(n) + 0.5)[:, None] * np.ones((1, n))
        values = T(x, 0) if refine is None else T
        if scalar_first:
            s.set_scalar(values)
            s.set_uniform(1.0, (0.1, 0.0))
        else:
            s.set_uniform(1.0, (0.1, 0.0))
            s.set_scalar(values)
        s.run(1)
        return np.asarray(s.scalar())

    np.testing.assert_allclose(run(True), run(False), atol=1e-6)


def test_coarse_read_out_leaves_wall_cells_out():
    s = solver((32, 32), tau=0.7, refine=[((8, 8), (24, 24), 1)])
    w = s.add_boundary("wall", scalar=0.0)
    s.geometry = lambda x, y: np.where((x - 16.2) ** 2 + (y - 16.2) ** 2 < 9, w, 0)
    s.add_scalar(0.05)
    s.set_uniform(1.0, (0.0, 0.0))
    s.set_scalar(1.0)
    assert set(np.unique(np.asarray(s.scalar(0, level=0)).round(6))) <= {0.0, 1.0}


def test_failed_build_is_not_a_built_grid():
    """A body that leaves its level: every later call says so again, none runs on half a grid."""
    s = solver((96, 64), tau=0.6, refine=[((50, 18), (62, 46), 1)])
    s.add_geometry(lf.circle((48, 32), 6), method="ibm")
    for _ in range(2):
        with pytest.raises((ValueError, RuntimeError)):
            s.run(5)


def test_adjoint_of_a_diverged_flow_is_not_converged():
    from lattiflow import adjoint
    s = solver((16, 10), tau=0.8)
    w = s.add_boundary("wall")
    g = np.zeros((16, 10), np.uint8)
    g[:, 0] = g[:, -1] = w
    s.geometry = g
    s.body_force = (1e-5, 0.0)
    s.run(20)
    p = s.populations()
    p[3, 4, :] = np.nan
    s.set_populations(p)
    s.run(60)
    r = s.adjoint(adjoint.dissipation(), max_steps=200)
    assert not r["converged"]
    assert not r["residual"] < 1.0


def test_diffusivity_set_after_a_field():
    """set_scalar_diffusivity after set_diffusivity_field: the number holds."""
    n = 16
    T = np.sin(2 * np.pi * (np.arange(n) + 0.5) / n)[:, None] * np.ones((1, n))

    def run(number_last):
        s = solver((n, n), tau=0.8)
        s.add_scalar(0.05)
        s.set_uniform(1.0, (0.0, 0.0))
        s.set_scalar(T)
        s.set_diffusivity_field(np.full((n, n), 0.2 if number_last else 0.1))
        if number_last:
            s.set_scalar_diffusivity(0, 0.1)
        s.run(50)
        return s.scalar()

    np.testing.assert_allclose(run(True), run(False), rtol=1e-12, atol=1e-15)

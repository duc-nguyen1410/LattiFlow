"""Scalar source terms and sponge layers through the Python API."""
import numpy as np
import pytest

import lattiflow


def test_constant_and_velocity_source():
    s = lattiflow.Solver((8, 6), device="cpu")
    s.set_uniform(1.0, (0.02, -0.01))
    a = s.add_scalar(0.05)
    b = s.add_scalar(0.02)
    s.set_scalar_source(a, rate=1e-3)
    s.set_scalar_source(b, velocity=(0.5, 0.25))
    s.set_scalar(0.5, a)
    s.set_scalar(0.5, b)
    s.run(200)
    np.testing.assert_allclose(s.scalar(a), 0.5 + 200 * 1e-3, rtol=0, atol=1e-12)
    np.testing.assert_allclose(s.scalar(b), 0.5 + 200 * (0.5 * 0.02 - 0.25 * 0.01), rtol=0, atol=1e-12)
    assert s.total_scalar(a) == pytest.approx(48 * 0.7, abs=1e-10)


def test_field_source_parabola_3d():
    # uniform source between two walls at C = 0 (z normal): C = q / (2 D) z (H - z)
    N, D = 16, 1.0 / 6.0
    s = lattiflow.Solver((4, 4, N + 2), device="cpu")
    w = s.add_boundary("wall", scalar=0.0)
    ids = np.zeros(s.shape, np.uint8)
    ids[:, :, 0] = ids[:, :, -1] = w
    s.geometry = ids
    s.add_scalar(D)
    q0 = 8 * D / N**2
    s.set_scalar_source(0, field=np.full(s.shape, q0))
    s.run(int(25 * N * N / (np.pi**2 * D)))
    z = np.arange(1, N + 1)
    exact = q0 / (2 * D) * (z - 0.5) * (N + 0.5 - z)
    # the error is a uniform offset from the half-way wall of D3Q7 (second order in 1/N)
    assert np.abs(s.scalar()[1, 1, 1:-1] - exact).max() < 7.5e-3


def test_sponge_ramp():
    r = lattiflow.sponge_ramp((40, 20), {"x+": 10, "y-": 4}, rate=0.1)
    assert r.shape == (40, 20)
    assert r[:30, 4:].max() == 0.0                      # zero outside the layers
    assert r[-1, 10] == pytest.approx(0.1 * 0.95**2)    # last cell centre: half a cell from the face
    assert r[30, 10] == pytest.approx(0.1 * 0.05**2)    # quadratic rise from the inner edge
    assert r[0, 0] == pytest.approx(0.1 * (3.5 / 4)**2)
    assert r.max() < 0.1
    with pytest.raises(ValueError, match="face"):
        lattiflow.sponge_ramp((40, 20), {"z+": 3}, rate=0.1)


def test_sponge_decay_and_profiles():
    # whole-domain sponge towards a shear u = S y and a linear scalar profile.
    # Start: target + A sin(pi y / N), zero at the walls: the difference keeps its
    # shape and decays at the rate of the sponge plus that of diffusion.
    N, sigma, nu, steps = 32, 0.05, 0.1, 40
    S, G, k = 0.05 / N, 1.0 / N, np.pi / N
    s = lattiflow.Solver((8, N + 2), tau=3 * nu + 0.5, device="cpu")
    bottom = s.add_boundary("wall", scalar=0.0)
    top = s.add_boundary("wall", velocity=(S * N, 0.0), scalar=G * N)
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0], ids[:, -1] = bottom, top
    s.geometry = ids
    s.add_scalar(nu)
    y = np.broadcast_to(np.arange(N + 2) - 0.5, s.shape)   # walls at y = 0 and N in this coordinate
    target_u = np.zeros((2,) + s.shape)
    target_u[0] = S * y
    s.set_sponge(np.full(s.shape, sigma), velocity=target_u, scalars=[G * y])
    start = target_u.copy()
    start[0] += 0.02 * np.sin(k * y)
    s.set_fields(np.ones(s.shape), start)
    s.set_scalar(G * y + 0.5 * np.sin(k * y))
    s.run(steps)
    f = ((1 - sigma / 2) / (1 + sigma / 2)) ** steps * np.exp(-nu * k**2 * steps)
    fluid = slice(1, N + 1)
    du = (s.velocity()[0] - S * y)[3, fluid] / (0.02 * np.sin(k * y[3, fluid]))
    dc = (s.scalar() - G * y)[3, fluid] / (0.5 * np.sin(k * y[3, fluid]))
    np.testing.assert_allclose(du, f, rtol=2e-3)          # every cell decays alike
    np.testing.assert_allclose(dc, f, rtol=2e-3)
    rate = -np.log(du[N // 2]) / steps - nu * k**2
    assert rate == pytest.approx(sigma, rel=3e-4)         # sigma (1 + sigma^2 / 12)
    s.run(700)
    np.testing.assert_allclose(s.velocity()[0, 3, 1:-1], S * y[3, 1:-1], rtol=0, atol=1e-10 * S * N)
    np.testing.assert_allclose(s.scalar()[3, 1:-1], G * y[3, 1:-1], rtol=0, atol=1e-10)


def test_sponge_from_rest_reaches_the_profile():
    # any start ends at the target: from rest, with a non-uniform rate
    N = 16
    s = lattiflow.Solver((8, N + 2), tau=0.8, device="cpu")
    top = s.add_boundary("wall", velocity=(0.04, 0.0))
    bottom = s.add_boundary("wall")
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0], ids[:, -1] = bottom, top
    s.geometry = ids
    y = np.broadcast_to(np.arange(N + 2) - 0.5, s.shape)
    target = np.zeros((2,) + s.shape)
    target[0] = 0.04 / N * y
    s.set_sponge(0.02 + 0.03 * np.random.default_rng(0).random(s.shape), velocity=target)
    s.run(1500)
    np.testing.assert_allclose(s.velocity()[:, :, 1:-1], target[:, :, 1:-1], rtol=0, atol=1e-12)


def test_sponge_constant_targets_and_removal():
    s = lattiflow.Solver((8, 6), device="cpu")
    s.add_scalar(0.05)
    s.add_scalar(0.05)
    sigma = 0.1
    s.set_sponge(np.full(s.shape, sigma), velocity=(0.01, 0.0), scalars=[0.25, None])
    s.set_uniform(1.0, (0.05, 0.02))
    s.set_scalar(1.0, 0)
    s.set_scalar(1.0, 1)
    s.run(50)
    f = ((1 - sigma / 2) / (1 + sigma / 2)) ** 50
    np.testing.assert_allclose(s.velocity()[0], 0.01 + 0.04 * f, rtol=0, atol=1e-13)
    np.testing.assert_allclose(s.scalar(0), 0.25 + 0.75 * f, rtol=0, atol=1e-13)
    np.testing.assert_allclose(s.scalar(1), 1.0, rtol=0, atol=1e-13)   # None: not relaxed
    s.set_sponge(None)                                                # remove it
    u = s.velocity().copy()
    s.run(20)
    # the flow keeps the last half step of the sponge force, then stays as it is
    half = 0.5 * sigma * 0.04 * f
    np.testing.assert_allclose(s.velocity()[0], u[0] - half, rtol=0, atol=1e-13)
    np.testing.assert_allclose(s.velocity()[1], u[1] - 0.5 * sigma * 0.02 * f, rtol=0, atol=1e-13)
    np.testing.assert_allclose(s.scalar(0), 0.25 + 0.75 * f, rtol=0, atol=1e-13)


def test_internal_wave_frequency():
    # T = Gamma y + T': the background gradient enters as the source -Gamma v
    n, nbv, nu = 32, 0.01, 0.02
    k = 2 * np.pi / n
    s = lattiflow.Solver((n, n), tau=3 * nu + 0.5, device="cpu")
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    v0 = 1e-4
    s.set_fields(np.ones(s.shape), v0 * np.array([np.sin(k * x) * np.cos(k * y),
                                                  -np.cos(k * x) * np.sin(k * y)]))
    s.add_scalar(nu, expansion=1.0)
    s.gravity = (0.0, -nbv)
    s.set_scalar_source(0, velocity=(0.0, -nbv))
    omega = nbv / np.sqrt(2)
    steps = int(2.6 * 2 * np.pi / omega)
    v = s.run_probes(steps, [(0, n // 4)])["velocity"][:, 1, 0]
    i = np.nonzero(v[:-1] * v[1:] < 0)[0]
    zeros = i + v[i] / (v[i] - v[i + 1])
    measured = np.pi * (len(zeros) - 1) / (zeros[-1] - zeros[0])
    assert measured == pytest.approx(omega, rel=8e-3)       # 6.6e-3 at n = 32, second order in 1 / n


def test_checkpoint_with_source_and_sponge(tmp_path):
    def build():
        s = lattiflow.Solver((16, 12), device="cpu")
        s.add_scalar(0.03, expansion=1.0)
        s.gravity = (0.0, -1e-4)
        s.set_scalar_source(0, rate=1e-4, velocity=(0.0, -0.01))
        s.set_sponge(lattiflow.sponge_ramp(s.shape, {"x+": 6}, rate=0.1), velocity=(0.01, 0.0),
                     scalars=[0.0])
        return s

    a = build()
    x, y = np.meshgrid(np.arange(16), np.arange(12), indexing="ij")
    a.set_fields(np.ones(a.shape), 0.01 * np.array([np.sin(2 * np.pi * y / 12), 0 * x]))
    a.set_scalar(0.1 * np.cos(2 * np.pi * x / 16))
    a.run(30)
    a.save_checkpoint(tmp_path / "state.lfc")
    saved = a.scalar().copy()
    a.run(30)
    b = build()                      # the source and the sponge are set by the script again
    b.load_checkpoint(tmp_path / "state.lfc")
    np.testing.assert_array_equal(b.scalar(), saved)
    b.run(30)
    np.testing.assert_array_equal(a.populations(), b.populations())
    np.testing.assert_array_equal(a.populations(0), b.populations(0))
    np.testing.assert_array_equal(a.scalar(), b.scalar())
    np.testing.assert_array_equal(a.velocity(), b.velocity())


def test_populations_round_trip_with_source():
    s = lattiflow.Solver((8, 6), device="cpu")
    s.add_scalar(0.05)
    s.set_scalar_source(0, rate=1e-3)
    s.set_sponge(np.full(s.shape, 0.1), scalars=[0.2])
    s.set_scalar(0.5)
    s.run(10)
    c = s.scalar().copy()
    s.set_populations(s.populations(0), 0)
    np.testing.assert_allclose(s.scalar(), c, rtol=0, atol=1e-14)


def test_errors():
    s = lattiflow.Solver((8, 6), device="cpu")
    s.add_scalar(0.05)
    with pytest.raises(ValueError, match="shape"):
        s.set_scalar_source(0, field=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="shape"):
        s.set_sponge(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="below 2"):
        s.set_sponge(np.full(s.shape, 2.0))
    with pytest.raises(ValueError, match="one entry per scalar"):
        s.set_sponge(np.full(s.shape, 0.1), scalars=[0.0, 0.0])
    s.set_sponge(np.full(s.shape, 0.1))
    from lattiflow import ecs
    with pytest.raises(NotImplementedError, match="sponge"):
        ecs.FlowMap(s)
    with pytest.raises(RuntimeError, match="sponge"):
        s.set_brinkman(np.zeros(s.shape))
        s.run(1)
    t = lattiflow.Solver((8, 6), device="cpu")
    t.add_scalar(0.05)
    t.set_scalar_source(0, rate=1e-3)
    with pytest.raises(NotImplementedError, match="source"):
        ecs.FlowMap(t)
    # RefinedSolver takes both calls (python/tests/test_refined_source_sponge.py)
    r = lattiflow.RefinedSolver((32, 32), device="cpu")
    r.add_scalar(0.05)
    r.build()
    r.set_sponge(np.full((32, 32), 0.1), scalars=[0.0])
    r.set_scalar_source(0, rate=1.0)
    r.set_scalar(0.5)
    r.run(2)
    c = 0.5
    for _ in range(2):                       # dC/dt = 1 - 0.1 C, trapezoidal per step
        c = (0.95 * c + 1.0) / 1.05
    np.testing.assert_allclose(r.scalar(), c, rtol=1e-12)


def test_sponge_with_ibm_body_raises():
    s = lattiflow.Solver((48, 32), device="cpu")
    s.add_geometry(lattiflow.circle((16.0, 16.0), 4.0), velocity=(0.01, 0.0))   # moving: IBM
    s.set_sponge(lattiflow.sponge_ramp(s.shape, {"x+": 8}, rate=0.1))
    with pytest.raises(RuntimeError, match="sponge"):
        s.run(1)

"""Boundary catalogue: free slip, partial slip, inlet profiles and time-varying
amplitude, zero-gradient outlet, pressure inlet, scalar flux and Robin walls
(the checks of test_boundaries.cpp / test_refined.cpp through the Python API;
docs/boundaries/boundary-guide.md)."""
import numpy as np
import pytest

import lattiflow

DEVICES = ["cpu"] + (["gpu"] if lattiflow.gpu_available() else [])


def _slab(kind_bottom, kind_top, H, device="cpu", tau=0.8, collision="bgk", **kw):
    s = lattiflow.Solver((4, H + 2), tau=tau, device=device, precision="double",
                         collision=collision)
    b, t = s.add_boundary(kind_bottom, **kw), s.add_boundary(kind_top, **kw)
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0], ids[:, -1] = b, t
    s.geometry = ids
    return s


@pytest.mark.parametrize("alias", ["free_slip", "symmetry", "stress_free"])
def test_free_slip_half_channel_equals_full(alias):
    H, F = 12, 1e-6
    half = _slab("wall", alias, H)
    full = _slab("wall", "wall", 2 * H)
    for s in (half, full):
        s.body_force = (F, 0)
        s.run(3000)
    uh, uf = half.velocity()[0, 1, 1:-1], full.velocity()[0, 1, 1:H + 1]
    assert np.abs(uh - uf).max() < 1e-12 * np.abs(uf).max() + 1e-18


@pytest.mark.parametrize("ls", [0.0, 2.0, 10.0])
def test_partial_slip_poiseuille(ls):
    H, F = 24, 1e-6
    s = _slab("partial_slip", "partial_slip", H, collision="trt", slip_length=ls)
    nu = s.viscosity
    y = np.arange(1, H + 1)
    exact = F / (2 * nu) * ((y - 0.5) * (H + 0.5 - y) + H * ls)
    u0 = np.zeros((2,) + s.shape)
    u0[0, :, 1:-1] = exact
    s.set_fields(np.ones(s.shape), u0)
    s.body_force = (F, 0)
    s.run(8000)
    u = s.velocity()[0, 1, 1:-1]
    assert np.abs(u - exact).max() / exact.max() < 2e-3


def _duct(device, velocity, nx=64, H=16, amplitude=1.0, outlet="zero_gradient", side="wall"):
    s = lattiflow.Solver((nx, H + 2), tau=0.8, device=device, precision="double")
    wall = s.add_boundary(side)
    inlet = s.add_boundary("velocity", velocity=velocity, amplitude=amplitude)
    outlet = s.add_boundary(outlet)
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    ids[0, 1:-1], ids[-1, 1:-1] = inlet, outlet
    s.geometry = ids
    return s, inlet


def _mass_flux(s):
    return (s.density() * s.velocity()[0])[1:-1, 1:-1].sum(axis=1)


def _parabola(y, H=16, U=0.04):
    return np.where((y > 0.5) & (y < H + 0.5), 4 * U * (y - 0.5) * (H + 0.5 - y) / H**2, 0.0)


@pytest.mark.parametrize("device", DEVICES)
def test_profile_inlet(device):
    H = 16
    s, _ = _duct(device, lambda x, y: (_parabola(y - 0.5), 0 * y), outlet="pressure")
    s.run(20000)
    q = _mass_flux(s)
    p = _parabola(np.arange(1, H + 1))
    assert np.abs(q / q[0] - 1).max() < 1e-9
    assert abs(q[0] / p.sum() - 1) < 1e-2      # the corner links carry no inflow
    u = s.velocity()[0, s.shape[0] // 2, 1:-1]
    assert np.abs(u / u.mean() - p / p.mean()).max() < 1e-2


@pytest.mark.parametrize("device", DEVICES)
def test_zero_gradient_outlet_free_slip_channel(device):
    # plug flow has no streamwise pressure gradient: the zero-gradient outlet
    # passes the inflow exactly and the density stays steady (with no-slip
    # walls it does not: boundary-guide.md section 5)
    H, U = 16, 0.04
    s, _ = _duct(device, (U, 0), side="free_slip")
    s.run(6000)
    m0 = s.density()[1:-1, 1:-1].mean()
    s.run(2000)
    q = _mass_flux(s)
    assert np.abs(q / q[0] - 1).max() < 1e-9
    assert abs(q[0] / (U * (H - 1 / 3)) - 1) < 1e-9   # corner links: H - 1/3
    assert abs(s.density()[1:-1, 1:-1].mean() / m0 - 1) < 1e-9


def test_profile_array_equals_callable():
    nx, H = 32, 16
    u = np.zeros((2, nx, H + 2))
    u[0] = _parabola(np.arange(H + 2))[None, :]
    a, _ = _duct("cpu", u, nx=nx)
    b, _ = _duct("cpu", lambda x, y: (_parabola(y - 0.5), 0 * y), nx=nx)
    a.run(200)
    b.run(200)
    assert np.array_equal(a.velocity(), b.velocity())


def test_profile_as_a_function_in_3d():
    def inlet(x, y, z):
        return 0.004 * z, 0 * z, 0.001 * y

    u = []
    for profile in (np.stack(inlet(*(np.indices((12, 8, 10)) + 0.5))), inlet):
        s = lattiflow.Solver((12, 8, 10), device="cpu")
        ids = np.full(s.shape, s.add_boundary("wall"), np.uint8)
        ids[:, 1:-1, 1:-1] = 0
        ids[0, 1:-1, 1:-1] = s.add_boundary("velocity", velocity=profile)
        ids[-1, 1:-1, 1:-1] = s.add_boundary("pressure")
        s.geometry = ids
        s.run(50)
        u.append(s.velocity())
    assert np.abs(u[0]).max() > 0.01
    np.testing.assert_array_equal(u[0], u[1])


def test_two_inlets_from_one_array():
    # the array is filled again for the second inlet, before the geometry is set
    u = []
    for same in (False, True):
        s = lattiflow.Solver((24, 12), device="cpu")
        work = np.zeros((2,) + s.shape)
        work[0] = 0.03
        first = s.add_boundary("velocity", velocity=work)
        if not same:
            work = np.zeros((2,) + s.shape)
        work[0] = 0.01
        second = s.add_boundary("velocity", velocity=work)
        ids = np.zeros(s.shape, np.uint8)
        ids[0, :6], ids[0, 6:], ids[-1] = first, second, s.add_boundary("pressure")
        s.geometry = ids
        s.run(50)
        u.append(s.velocity())
    np.testing.assert_array_equal(u[0], u[1])


def test_time_varying_amplitude():
    T, H = 1000, 16
    amp = lambda t: 1 + 0.5 * np.sin(2 * np.pi * t / T)  # noqa: E731
    s, _ = _duct("cpu", lambda x, y: (_parabola(y - 0.5), 0 * y), nx=32, amplitude=amp,
                 outlet="pressure")
    s.run(T)
    r = []
    for _ in range(8):
        s.run(T // 8)
        r.append(_mass_flux(s)[0] / amp(s.time_step - 1))
    assert np.ptp(r) / np.max(r) < 1e-2          # flux / a(t) stays constant
    assert abs(r[0] / _parabola(np.arange(1, H + 1)).sum() - 1) < 3e-2
    # a constant amplitude again: back to one run() call; the profile stays
    s.update_boundary(2, "velocity", amplitude=2.0)
    assert not s._amplitudes
    s.run(3000)
    assert abs(_mass_flux(s)[0] / (2 * _parabola(np.arange(1, H + 1)).sum()) - 1) < 3e-2


def test_pressure_inlet():
    nx, H = 64, 16
    s = lattiflow.Solver((nx, H + 2), tau=0.8, device="cpu", precision="double")
    wall, pin, pout = (s.add_boundary("wall"), s.add_boundary("pressure", density=1.003),
                       s.add_boundary("pressure", density=1.0))
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    ids[0, 1:-1], ids[-1, 1:-1] = pin, pout
    s.geometry = ids
    s.run(20000)
    q = _mass_flux(s)
    assert q.min() > 0 and np.ptp(q) / q.mean() < 1e-3


@pytest.mark.parametrize("bc", ["flux", "robin"])
def test_scalar_flux_and_robin(bc):
    H, D, C1 = 24, 0.1, 1.0
    s = lattiflow.Solver((4, H + 2), tau=0.8, device="cpu", precision="double")
    if bc == "flux":
        q = 2e-3
        bottom = s.add_boundary("wall", scalar=q, scalar_bc="flux")
    else:
        h, cinf = 0.05, 3.0
        q = h * (cinf - C1) / (1 + h * H / D)
        bottom = s.add_boundary("wall", scalar=cinf, scalar_bc="robin", scalar_transfer=h)
    top = s.add_boundary("wall", scalar=C1)
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0], ids[:, -1] = bottom, top
    s.geometry = ids
    s.add_scalar(D)
    s.run(int(10 * H * H / D))   # the slowest diffusive mode decays below 1e-10
    y = np.arange(1, H + 1)
    c = s.scalar()[1, 1:-1]
    assert np.abs(c - (C1 + q / D * (H + 0.5 - y))).max() / (q * H / D) < 1e-6


@pytest.mark.parametrize("kind,match", [("free_slip", "free-slip"), ("partial_slip", "partial-slip"),
                                        ("zero_gradient", "zero_gradient")])
def test_adjoint_rejects_new_boundaries(kind, match):
    s = lattiflow.Solver((8, 8), device="cpu")
    g = np.zeros((8, 8), np.uint8)
    g[-1] = s.add_boundary(kind)
    s.geometry = g
    with pytest.raises(RuntimeError, match=match):
        s.set_brinkman(np.zeros((8, 8)))


@pytest.mark.parametrize("kind,match", [("symmetry", "FreeSlip"), ("zero_gradient", "ZeroGradient")])
def test_unsteady_adjoint_rejects_new_boundaries(kind, match):
    s = lattiflow.Solver((8, 8), device="cpu")
    g = np.zeros((8, 8), np.uint8)
    g[-1] = s.add_boundary(kind)
    s.geometry = g
    with pytest.raises(RuntimeError, match=match):
        s.unsteady_adjoint(None, 2, gradient=False)
    with pytest.raises(RuntimeError, match=match):
        s.tangent_steps(np.zeros((8, 8, 9)), 2)


def test_adjoint_rejects_profile():
    s, _ = _duct("cpu", lambda x, y: (_parabola(y - 0.5), 0 * y), nx=16, outlet="pressure")
    with pytest.raises(RuntimeError, match="profile"):
        s.set_brinkman(np.zeros(s.shape))


@pytest.mark.parametrize("kind,scalar_bc,match", [("wall", "flux", "Flux / Robin"),
                                                  ("wall", "robin", "Flux / Robin"),
                                                  ("free_slip", "value", "FreeSlip|free-slip")])
def test_scalar_adjoint_rejects_new_boundaries(kind, scalar_bc, match):
    s = lattiflow.Solver((8, 8), device="cpu")
    g = np.zeros((8, 8), np.uint8)
    g[:, -1] = s.add_boundary(kind, scalar=1.0, scalar_bc=scalar_bc, scalar_transfer=0.1)
    s.geometry = g
    s.add_scalar(0.1)
    with pytest.raises(RuntimeError, match=match):
        s.set_brinkman(np.zeros((8, 8)))
    with pytest.raises(RuntimeError, match=match):
        s.tangent_step(np.zeros((8, 8, 9)), scalars=np.zeros((1, 8, 8, 5)))


def test_unknown_kind_lists_new_names():
    s = lattiflow.Solver((8, 8), device="cpu")
    with pytest.raises(ValueError, match="free_slip"):
        s.add_boundary("slippery")
    with pytest.raises(ValueError, match="robin"):
        s.add_boundary("wall", scalar=1.0, scalar_bc="convective")


@pytest.mark.parametrize("device", DEVICES)
def test_refined_slip_and_profile(device):
    # level-1 band across the channel: the refinement interface crosses the
    # partial-slip walls and the inlet profile is evaluated on both levels
    NX, NY, ls, F = 64, 48, 4.0, 1e-6
    H = NY - 2
    s = lattiflow.RefinedSolver((NX, NY), tau=0.8, device=device, precision="double")
    wall = s.add_boundary("partial_slip", slip_length=ls)
    s.build(geometry=lambda x, y: np.where((y < 1) | (y > NY - 1), wall, 0),
            refine=[((16, 0), (48, NY), 1)])
    s.body_force = (F, 0)
    nu = (0.8 - 0.5) / 3
    s.run(30000)  # slowest mode: about 10 e-foldings
    for L in range(s.num_levels):
        n = 1 << L
        u, lev = s.velocity(L)[0], s.level_map(L)
        y = (np.arange(NY * n) + 0.5) / n - 1.0
        exact = F / (2 * nu) * (y * (H - y) + H * ls)
        mask = (lev == L) & ((y > 0) & (y < H))[None, :]
        err = np.abs(u - exact[None, :])[mask].max() / exact.max()
        assert err < 1e-2, (L, err)


def test_refined_profile_matches_uniform():
    # without refinement the RefinedSolver's inlet profile equals the Solver's
    nx, H = 32, 14
    prof = lambda x, y: (_parabola(y - 0.5, H), 0 * y)  # noqa: E731
    a, _ = _duct("cpu", prof, nx=nx, H=H)
    r = lattiflow.RefinedSolver((nx, H + 2), tau=0.8, device="cpu", precision="double")
    wall, inlet, outlet = (r.add_boundary("wall"), r.add_boundary("velocity", velocity=prof),
                           r.add_boundary("zero_gradient"))
    r.build(geometry=lambda x, y: np.where((y < 1) | (y > H + 1), wall,
                                           np.where(x < 1, inlet, np.where(x > nx - 1, outlet, 0))))
    a.run(300)
    r.run(300)
    assert np.abs(a.velocity() - r.velocity(0)).max() < 1e-12

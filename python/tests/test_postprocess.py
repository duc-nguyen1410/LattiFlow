"""Post-processing from Python: derivative operators and derived fields,
reductions, VTK extras, device arrays, FFT / spectra / PDFs, time averages.
The numerical checks of the operators are in tests/test_postprocess.cpp;
here: the API, shapes, NumPy agreement and the statistics in lattiflow.post."""
import time

import numpy as np
import pytest

import lattiflow
from lattiflow import post

DEVICES = ["cpu"] + (["gpu"] if lattiflow.gpu_available() else [])


def _tg(n=32, u0=0.02, device="cpu", precision="double", nz=None, steps=50):
    """Decaying Taylor-Green vortex (periodic)."""
    shape = (n, n) if nz is None else (n, n, nz)
    s = lattiflow.Solver(shape, tau=0.8, device=device, precision=precision)
    k = 2 * np.pi / n
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    ux, uy = -u0 * np.cos(k * x) * np.sin(k * y), u0 * np.sin(k * x) * np.cos(k * y)
    rho = 1 - 0.75 * u0**2 * (np.cos(2 * k * x) + np.cos(2 * k * y))
    if nz is not None:
        ux, uy, rho = (np.repeat(a[..., None], nz, axis=2) for a in (ux, uy, rho))
        u = np.stack([ux, uy, np.zeros_like(ux)])
    else:
        u = np.stack([ux, uy])
    s.set_fields(rho, u)
    s.run(steps)
    return s


def _vorticity_numpy(u):
    """Central differences with periodic wrap (dv/dx - du/dy)."""
    dvdx = 0.5 * (np.roll(u[1], -1, 0) - np.roll(u[1], 1, 0))
    dudy = 0.5 * (np.roll(u[0], -1, 1) - np.roll(u[0], 1, 1))
    return dvdx - dudy


# ---- operators -------------------------------------------------------------
def test_operators_match_numpy_periodic():
    s = _tg()
    u = s.velocity()
    w = s.vorticity()
    assert w.shape == s.shape
    np.testing.assert_allclose(w, _vorticity_numpy(u), atol=1e-15)
    np.testing.assert_allclose(s.curl(u), w, atol=1e-15)          # array input = name input
    g = s.grad("velocity")
    assert g.shape == (2, 2) + s.shape
    np.testing.assert_allclose(g[0, 0] + g[1, 1], s.div(), atol=1e-15)
    rho = s.density()
    gr = s.grad(rho, dx=0.5)
    np.testing.assert_allclose(gr[0], (np.roll(rho, -1, 0) - np.roll(rho, 1, 0)), atol=1e-15)
    lap = s.laplacian("density")
    ref = sum(np.roll(rho, 1, a) + np.roll(rho, -1, a) for a in (0, 1)) - 4 * rho
    np.testing.assert_allclose(lap, ref, atol=1e-14)


def test_derived_fields_shapes_and_identities():
    s = _tg()
    S = s.strain_rate()
    assert S.shape == (2, 2) + s.shape
    np.testing.assert_allclose(S[0, 1], S[1, 0])
    np.testing.assert_allclose(s.dissipation(), 2 * s.viscosity * (S**2).sum(axis=(0, 1)), rtol=1e-12)
    w = s.vorticity()
    Q = s.q_criterion()
    np.testing.assert_allclose(Q, 0.25 * w**2 - 0.5 * (S**2).sum(axis=(0, 1)), atol=1e-18)
    # 2D Liutex: R = sign(w) (|w| - sqrt(w^2 - 4 lci^2)) where complex, 0 else
    R = s.liutex()
    assert np.all(np.abs(R) <= np.abs(w) + 1e-15)
    assert np.all(R * w >= 0)
    np.testing.assert_allclose(s.liutex_magnitude(), np.abs(R))
    om = s.omega_criterion()
    assert om.min() >= 0 and om.max() <= 1
    assert s.stream_function().shape == s.shape
    assert s.wall_shear_stress().shape == (2,) + s.shape
    Sm = s.strain_rate("moments")
    rel = np.abs(Sm - S).max() / np.abs(S).max()
    assert rel < 1e-2, rel   # one step apart + O(dx^2): see test_postprocess.cpp


def test_stream_function_recovers_velocity():
    s = _tg(n=64, steps=10)
    psi = s.stream_function()
    u = s.velocity()
    dpsidy = 0.5 * (np.roll(psi, -1, 1) - np.roll(psi, 1, 1))
    inner = (slice(2, -2), slice(2, -2))
    assert np.abs(dpsidy[inner] - u[0][inner]).max() < 1e-2 * np.abs(u[0]).max()
    dpsidx = 0.5 * (np.roll(psi, -1, 0) - np.roll(psi, 1, 0))
    assert np.abs(-dpsidx[inner] - u[1][inner]).max() < 1e-2 * np.abs(u[1]).max()


def test_lambda2_3d_and_names():
    s = _tg(n=16, nz=4, steps=5)
    l2 = s.lambda2()
    Q = s.q_criterion()
    core = np.abs(Q) > 0.1 * Q.max()
    assert np.all((l2[core] < 0) == (Q[core] > 0))
    assert s.liutex().shape == (3,) + s.shape
    with pytest.raises(ValueError):
        s.derived("not_a_quantity")
    with pytest.raises(ValueError):
        s.grad(np.zeros((5, 5)))


# ---- reductions ------------------------------------------------------------
def test_reductions_exact():
    s = lattiflow.Solver((16, 12))
    x, y = np.meshgrid(np.arange(16), np.arange(12), indexing="ij")
    f = 1.0 + x + 2.0 * y
    assert s.integrate(f, dx=0.5) == pytest.approx(f.sum() * 0.25, rel=1e-14)
    assert s.mean(f) == pytest.approx(f.mean(), rel=1e-14)
    assert s.norm(f) == pytest.approx(np.sqrt((f * f).sum()), rel=1e-14)
    assert s.norm(f, 1) == pytest.approx(np.abs(f).sum(), rel=1e-14)
    assert s.norm(f, np.inf) == f.max()
    assert s.rms(f) == pytest.approx(np.sqrt((f * f).mean()), rel=1e-14)
    assert s.max(f) == (f.max(), (15, 11))
    assert s.min(f) == (f.min(), (0, 0))
    np.testing.assert_allclose(s.plane_average(f, axis=1), f.mean(axis=0), rtol=1e-14)
    assert s.surface_integral(f, axis=0, index=3) == pytest.approx(f[3].sum())
    assert s.integrate(f, region=((2, 3), (5, None))) == pytest.approx(f[2:5, 3:].sum())
    mask = f > 10
    assert s.integrate(f, region=mask) == pytest.approx(f[mask].sum())
    box, part = ((2, 3), (5, None)), f[2:5, 3:]
    assert s.rms(f, region=box) == pytest.approx(np.sqrt((part**2).mean()), rel=1e-14)
    np.testing.assert_allclose(s.plane_average(f, axis=1, region=box), [np.nan] * 3 + list(part.mean(axis=0)))
    assert s.surface_integral(f, axis=0, index=3, region=box) == pytest.approx(f[3, 3:].sum())
    assert s.flux_through(1, 4, field=np.stack([f, -f]), dx=0.5, region=box) == pytest.approx(-0.5 * f[2:5, 4].sum())
    np.testing.assert_allclose(s.pdf(f, bins=5, range=(5, 30), region=box)[1],
                               np.histogram(part, bins=5, range=(5, 30), density=True)[0], rtol=1e-12)
    # wall cells are excluded
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = s.add_boundary("wall")
    s.geometry = ids
    assert s.integrate(f) == pytest.approx(f[:, 1:-1].sum())
    assert np.isnan(s.plane_average(f, axis=1)[0])


def test_flux_and_energy():
    s = _tg()
    u = s.velocity()
    assert s.kinetic_energy() == pytest.approx(0.5 * (u**2).sum(), rel=1e-13)
    assert s.enstrophy() == pytest.approx(0.5 * (s.vorticity() ** 2).sum(), rel=1e-13)
    assert s.flux_through(0, 5) == pytest.approx(u[0, 5].sum(), abs=1e-15)
    v = s.integrate("velocity")
    assert v.shape == (2,)
    urms = np.sqrt((u**2).sum(axis=0).mean())
    assert s.reynolds_number(32) == pytest.approx(urms * 32 / s.viscosity, rel=1e-13)


def test_nusselt_conduction():
    H = 12
    s = lattiflow.Solver((24, H + 2), tau=0.8)
    hot, cold = s.add_boundary("wall", scalar=[1.0]), s.add_boundary("wall", scalar=[0.0])
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    s.geometry = ids
    s.add_scalar(0.1)
    z = np.clip((np.arange(H + 2) - 0.5) / H, 0, 1)
    s.set_scalar(np.tile(1 - z, (24, 1)))
    s.run(200)
    nu = s.nusselt()
    assert nu["wall"] == pytest.approx(1, abs=1e-6)
    assert nu["volume"] == pytest.approx(1, abs=1e-12)
    assert nu["dissipation_t"] == pytest.approx(1, abs=1e-6)
    assert np.isnan(nu["dissipation_u"])   # no gravity: Ra = 0
    assert nu["height"] == H and nu["delta"] == 1
    assert s.sherwood(0)["wall"] == nu["wall"]
    assert s.sherwood(0, delta=2, height=H / 2)["wall"] == pytest.approx(nu["wall"] / 4, rel=1e-12)
    np.testing.assert_allclose(s.plane_average("scalar")[1:-1], 1 - z[1:-1], atol=1e-6)


# ---- VTK -------------------------------------------------------------------
def test_vtk_extra(tmp_path):
    s = _tg(n=8, steps=2)
    s.start_averaging(["velocity"])
    s.run(2)
    p = s.write_vtk(tmp_path / "a", extra=("vorticity", "q_criterion", "avg:velocity",
                                           "reynolds_stress", "strain_rate"))
    text = open(p, "rb").read()
    for name, comps in [(b"vorticity", b"1"), (b"q_criterion", b"1"), (b"avg_velocity", b"3"),
                        (b"reynolds_stress", b"9"), (b"strain_rate", b"9")]:
        assert b'Name="' + name + b'" NumberOfComponents="' + comps + b'"' in text, name
    with pytest.raises(ValueError):
        s.write_vtk(tmp_path / "b", extra=("nonsense",))
    out = lattiflow.VtkSeries(tmp_path / "s", extra=("vorticity",))
    assert b"vorticity" in open(out.write(s), "rb").read()


# ---- device arrays ---------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
def test_device_results(device):
    single = lattiflow._core.single_precision_available()
    s = _tg(device=device, precision="single" if single else "double")
    w = s.vorticity(device=True)
    host = np.from_dlpack(w) if device == "cpu" else pytest.importorskip("cupy").from_dlpack(w).get()
    assert host.dtype == (np.float32 if single else np.float64) and host.shape == s.shape
    np.testing.assert_allclose(host, s.vorticity(), rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("nz", [None, 8])
def test_device_result_of_every_quantity(device, nz):
    s = _tg(n=16, nz=nz, device=device, steps=2)
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = s.add_boundary("wall")
    s.geometry = ids
    names = ["div", "curl", "laplacian", "strain_rate", "dissipation", "q_criterion", "liutex", "liutex_magnitude",
             "liutex_omega", "omega_criterion", "delta_criterion", "wall_shear_stress"]
    for name in names + ["stream_function" if nz is None else "lambda2"]:
        call = lambda **kw: getattr(s, name)(*["velocity"] * (name == "laplacian"), **kw)  # noqa: B023, E731
        host, there = call(), call(device=True)
        there = np.from_dlpack(there) if device == "cpu" else pytest.importorskip("cupy").from_dlpack(there).get()
        assert abs(host).max() > 0, name
        np.testing.assert_array_equal(there, host, err_msg=name)


def test_cupy_in_cupy_out():
    if not lattiflow.gpu_available():
        pytest.skip("no GPU")
    cupy = pytest.importorskip("cupy")
    s = _tg(device="gpu")
    u = cupy.asarray(s.velocity())
    w = s.curl(u)
    assert isinstance(w, cupy.ndarray)
    np.testing.assert_allclose(w.get(), s.vorticity(), atol=1e-15)
    # a CuPy array on a CPU solver: copied over, CuPy back
    c = _tg(device="cpu")
    w2 = c.curl(cupy.asarray(c.velocity()))
    assert isinstance(w2, cupy.ndarray)
    np.testing.assert_allclose(w2.get(), c.vorticity(), atol=1e-15)


# ---- spectra, PDFs ---------------------------------------------------------
def test_fft_peak_and_parseval():
    n = 32
    x = np.arange(n)
    f = np.cos(2 * np.pi * 3 * x / n)[:, None] * np.ones((n, n))
    c = post.fft(f)
    m = np.unravel_index(np.argmax(np.abs(c)), c.shape)
    assert m in [(3, 0), (n - 3, 0)]
    assert (np.abs(c) ** 2).sum() == pytest.approx((f * f).mean())
    s = _tg(n=n)
    k, E = s.energy_spectrum()
    dk = k[1] - k[0]
    assert E.sum() * dk * s.num_cells == pytest.approx(s.kinetic_energy(), rel=1e-12)
    # Taylor-Green: all energy at |k| = sqrt(2) 2 pi / n (shell 1 of width 2 pi / n)
    assert np.argmax(E) == 1
    k1, E1 = s.energy_spectrum(axis=0)
    assert E1.sum() * (k1[1] - k1[0]) * s.num_cells == pytest.approx(s.kinetic_energy(), rel=1e-12)
    assert np.argmax(E1) == 1
    assert s.fft("velocity").shape == (2, n, n)


def test_spectrum_slope_and_nonperiodic_axis():
    n = 128
    rng = np.random.default_rng(0)
    kx = np.fft.fftfreq(n) * n
    K = np.sqrt(kx[:, None] ** 2 + kx[None, :] ** 2)
    amp = np.zeros_like(K)
    amp[K > 0] = K[K > 0] ** (-5 / 3 / 2 - 0.5)   # E(k) ~ k^-5/3 in 2D shells
    u = np.stack([np.fft.ifftn(amp * np.exp(2j * np.pi * rng.random((n, n)))).real
                  for _ in range(2)])
    k, E = post.energy_spectrum(u)
    sel = slice(4, 30)
    slope = np.polyfit(np.log(k[sel]), np.log(E[sel]), 1)[0]
    assert slope == pytest.approx(-5 / 3, abs=0.15)
    # channel: walls on y, so only x is transformed
    s = lattiflow.Solver((32, 18))
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = s.add_boundary("wall")
    s.geometry = ids
    assert post.periodic_axes(s) == (0,)
    with pytest.raises(ValueError):
        s.energy_spectrum(axis=1)


def test_pdf_and_moments():
    s = lattiflow.Solver((200, 100))
    rng = np.random.default_rng(2)
    g = rng.standard_normal(s.shape)
    c, d = s.pdf(g, bins=40, range=(-4, 4))
    assert (d * (c[1] - c[0])).sum() == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_allclose(d, np.exp(-c**2 / 2) / np.sqrt(2 * np.pi), atol=0.02)
    assert abs(s.skewness(g)) < 0.05
    assert s.flatness(g) == pytest.approx(3, abs=0.1)
    uni = rng.random(s.shape)
    c, d = s.pdf(uni, bins=10, range=(0, 1))
    np.testing.assert_allclose(d, 1, atol=0.05)
    assert s.flatness(uni) == pytest.approx(1.8, abs=0.05)
    ca, cb, h = s.joint_pdf(g, uni, bins=(8, 5))
    assert h.shape == (8, 5)
    assert (h * (ca[1] - ca[0]) * (cb[1] - cb[0])).sum() == pytest.approx(1.0)
    # wall cells are left out
    ids = np.zeros(s.shape, np.uint8)
    ids[:, :50] = s.add_boundary("wall")
    s.geometry = ids
    g[:, :50] = 100.0
    c, d = s.pdf(g)
    assert c.max() < 10


def test_time_spectrum_and_strouhal():
    dt = 0.5
    t = dt * np.arange(4000)
    sig = np.sin(2 * np.pi * 0.0123 * t) + 0.1 * np.random.default_rng(3).standard_normal(t.size)
    assert post.dominant_frequency(sig, dt) == pytest.approx(0.0123, rel=5e-3)
    assert post.strouhal(sig, dt, length=10.0, velocity=0.5) == pytest.approx(0.0123 * 20, rel=5e-3)
    f, P = post.time_spectrum(sig, dt, nperseg=1000)
    assert f[np.argmax(P)] == pytest.approx(0.0123, abs=f[1])


# ---- time averages ---------------------------------------------------------
def test_time_average_of_steady_flow_is_the_field():
    H = 10
    s = lattiflow.Solver((4, H + 2), tau=0.8)
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = s.add_boundary("wall")
    s.geometry = ids
    s.body_force = (1e-6, 0)
    s.run(4000)
    s.start_averaging(["velocity", "density"])
    s.run(50)
    assert s.averaging_samples == 50
    np.testing.assert_allclose(s.time_average("velocity"), s.velocity(), rtol=1e-6, atol=1e-14)
    assert np.abs(s.reynolds_stress()).max() < 1e-16
    assert np.abs(s.time_rms("velocity")).max() < 1e-8


@pytest.mark.parametrize("device", DEVICES)
def test_time_average_matches_snapshots(device):
    a = _tg(n=16, device=device, steps=0)
    b = _tg(n=16, device=device, steps=0)
    a.start_averaging(["velocity", "density"], every=3)
    snaps, rhos = [], []
    for _ in range(12):
        a.run(3)
        b.run(3)
        snaps.append(b.velocity())
        rhos.append(b.density())
    U, R = np.array(snaps), np.array(rhos)
    np.testing.assert_array_equal(a.populations(), b.populations())   # bit-identical
    np.testing.assert_allclose(a.time_average("velocity"), U.mean(0), rtol=1e-12, atol=1e-18)
    rs = np.einsum("tixy,tjxy->ijxy", U, U) / len(U) - np.einsum("ixy,jxy->ijxy", U.mean(0), U.mean(0))
    np.testing.assert_allclose(a.reynolds_stress(), rs, atol=1e-17)
    np.testing.assert_allclose(a.time_rms("density"), R.std(0), atol=1e-12)
    cov = a.time_covariance("velocity", "density")
    ref = np.einsum("tixy,txy->ixy", U, R) / len(U) - U.mean(0) * R.mean(0)
    np.testing.assert_allclose(cov, ref, atol=1e-16)
    a.stop_averaging()
    a.run(3)
    assert a.averaging_samples == 12
    a.reset_averaging()
    assert a.averaging_samples == 0


@pytest.mark.parametrize("refine", [None, [((4, 4), (12, 12), 1)]])
def test_averages_without_products(refine):
    a, b = (lattiflow.Solver((16, 16), tau=0.8, refine=refine) for _ in range(2))
    wave = np.sin(2 * np.pi * np.indices((16, 16)) / 16)
    for s, products in ((a, True), (b, False)):
        s.set_fields(1.0, 0.02 * wave[::-1])
        s.start_averaging(["velocity"], every=2, products=products)
        s.run(20)
    assert a.averaging_samples == b.averaging_samples == 10
    np.testing.assert_array_equal(a.time_average("velocity"), b.time_average("velocity"))
    assert abs(a.time_rms("velocity")).max() > 0
    for call in (b.reynolds_stress, lambda: b.time_rms("velocity")):
        with pytest.raises((ValueError, RuntimeError), match="products"):
            call()


def test_time_average_of_periodic_signal():
    # an oscillating body force: the mean of u over whole periods at a cell
    s = lattiflow.Solver((4, 4), tau=1.0)
    s.start_averaging(["velocity"])
    T, F = 40, 1e-5
    ts = s.monitor(ux=lambda: float(s.velocity()[0].mean()))
    for t in range(4 * T):
        s.body_force = (F * np.cos(2 * np.pi * (t + 0.5) / T), 0)
        s.run(1)
        ts.record()
    u = ts["ux"]
    assert s.time_average("velocity")[0].mean() == pytest.approx(u.mean(), rel=1e-10, abs=1e-18)
    assert abs(u.mean()) < 0.05 * np.abs(u).max()
    assert len(ts) == 4 * T and ts.time_step[-1] == 4 * T


def test_averaging_off_costs_nothing():
    a, b = _tg(n=64, steps=0), _tg(n=64, steps=0)
    a.start_averaging(["velocity"])
    a.stop_averaging()
    a.run(20)
    b.run(20)
    np.testing.assert_array_equal(a.populations(), b.populations())
    t0 = time.perf_counter()
    b.run(200)
    off = time.perf_counter() - t0
    c = _tg(n=64, steps=0)
    t0 = time.perf_counter()
    c.run(200)
    ref = time.perf_counter() - t0
    print(f"MLUPS: {b.mlups:.1f} after stop_averaging, {c.mlups:.1f} never averaged "
          f"({off:.3f} s vs {ref:.3f} s)")


def test_time_series_runs_remainder():
    s = lattiflow.Solver((4, 4), tau=1.0)
    ts = s.monitor(t=lambda: s.time_step)
    ts.run(25, every=10)
    assert s.time_step == 25 and list(ts.time_step) == [10, 20]
    with pytest.raises(ValueError):
        ts.run(5, every=0)


def test_delta_2d_is_discriminant():
    """2D Delta is the cubic discriminant of G padded with zeros: (Q/3)^3 for
    a discretely divergence-free field (same units as in 3D)."""
    N = 32
    s = lattiflow.Solver((N, N), tau=0.8)
    x, y = np.indices((N, N)) * 2 * np.pi / N
    g = s.grad(np.sin(x) * np.sin(y) + 0.4 * np.cos(2 * x) + 0.3 * np.sin(x + 2 * y))
    u = np.stack([g[1], -g[0]])
    q, d = s.q_criterion(u), s.delta_criterion(u)
    assert np.abs(d - (q / 3) ** 3).max() < 1e-12 * np.abs(q / 3).max() ** 3


def test_scalar_spectrum_excludes_walls():
    s = lattiflow.Solver((16, 10), tau=0.8)
    wall = s.add_boundary("wall")
    ids = np.zeros((16, 10), np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    s.geometry = ids
    s.add_scalar(0.1)
    c = np.zeros((16, 10))  # walls 0, fluid 3 + sin: the old version saw a k = 0 part
    c[:, 1:-1] = 3 + np.sin(2 * np.pi * np.arange(16) / 16)[:, None]
    s.set_scalar(c)
    k, E = s.scalar_spectrum(0, axis=0)
    # mean over the fluid removed, walls zero: only k = 1 carries variance
    assert np.count_nonzero(E > 1e-12 * E.max()) == 1

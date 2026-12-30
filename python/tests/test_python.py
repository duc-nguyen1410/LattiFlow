"""Tests of the Python API: shapes, errors, and physics through NumPy."""
import numpy as np
import pytest

import lattiflow

DEVICES = ["cpu"] + (["gpu"] if lattiflow.gpu_available() else [])
PRECISIONS = ["double", "single"]


# ---------------------------------------------------------------------------
# API basics
# ---------------------------------------------------------------------------
def test_defaults_and_shapes():
    s = lattiflow.Solver((16, 8), device="cpu")
    assert (s.lattice, s.dim, s.shape, s.device) == ("D2Q9", 2, (16, 8), "cpu")
    assert s.density().shape == (16, 8)
    assert s.velocity().shape == (2, 16, 8)
    assert s.geometry.shape == (16, 8) and s.geometry.dtype == np.uint8
    np.testing.assert_allclose(s.density(), 1.0)
    assert s.mass() == pytest.approx(16 * 8)
    assert s.viscosity == pytest.approx((0.6 - 0.5) / 3)

    s3 = lattiflow.Solver((8, 6, 4), device="cpu")
    assert s3.lattice == "D3Q19"
    assert s3.velocity().shape == (3, 8, 6, 4)
    assert lattiflow.Solver((4, 4, 4), lattice="d3q27", device="cpu").lattice == "D3Q27"


def test_set_fields_broadcasting_and_indexing():
    s = lattiflow.Solver((6, 5), device="cpu")
    rho = 1.0 + 0.01 * np.arange(30).reshape(6, 5)
    s.set_fields(rho, (0.02, -0.01))
    np.testing.assert_allclose(s.density(), rho, rtol=1e-12)
    u = s.velocity()
    np.testing.assert_allclose(u[0], 0.02, rtol=1e-12)
    np.testing.assert_allclose(u[1], -0.01, rtol=1e-12)
    # rho[x, y] really is cell (x, y): a value at x=1, y=3 comes back there
    r = np.ones((6, 5))
    r[1, 3] = 1.5
    s.set_fields(r, np.zeros((2, 6, 5)))
    assert s.density()[1, 3] == pytest.approx(1.5)
    assert s.density()[3, 1] == pytest.approx(1.0)


def test_results_are_independent_arrays():
    s = lattiflow.Solver((4, 4), device="cpu")
    a = s.density()
    a[:] = 7.0
    np.testing.assert_allclose(s.density(), 1.0)


def test_errors():
    with pytest.raises(ValueError):
        lattiflow.Solver((8, 8), lattice="D3Q19")
    with pytest.raises(ValueError):
        lattiflow.Solver((8, 8), lattice="D2Q5")
    with pytest.raises(ValueError):
        lattiflow.Solver((8, 8), tau=0.5)
    with pytest.raises(ValueError):
        lattiflow.Solver((8,))
    s = lattiflow.Solver((8, 8), device="cpu")
    with pytest.raises(ValueError):
        s.set_fields(np.ones((4, 4)), (0, 0))
    with pytest.raises(ValueError):
        s.geometry = np.zeros((4, 4), dtype=np.uint8)
    with pytest.raises(ValueError):  # id 7 was never registered
        s.geometry = np.full((8, 8), 7, dtype=np.uint8)
    with pytest.raises(TypeError):
        s.geometry = np.zeros((8, 8), dtype=bool)
    with pytest.raises(ValueError):
        s.add_boundary("slip")


def test_geometry_roundtrip_and_fluid_count():
    s = lattiflow.Solver((10, 6), device="cpu")
    wall = s.add_boundary("wall")
    ids = np.zeros(s.shape, dtype=np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    s.geometry = ids
    np.testing.assert_array_equal(s.geometry, ids)
    assert s.num_fluid_cells == 10 * 4


# ---------------------------------------------------------------------------
# Physics
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("shape", [(32, 32), (32, 32, 4)])
def test_taylor_green(device, precision, shape):
    U, tau, steps = 0.01, 0.8, 300
    s = lattiflow.Solver(shape, tau=tau, device=device, precision=precision)
    k = 2 * np.pi / shape[0]
    grids = np.indices(shape)
    x, y = grids[0], grids[1]
    u = np.zeros((len(shape),) + shape)
    u[0] = -U * np.cos(k * x) * np.sin(k * y)
    u[1] = U * np.sin(k * x) * np.cos(k * y)
    rho = 1 - 0.75 * U**2 * (np.cos(2 * k * x) + np.cos(2 * k * y))
    s.set_fields(rho, u)
    m0 = s.mass()
    s.run(steps)
    shape_fn = -np.cos(k * x) * np.sin(k * y)
    amp = np.sum(s.velocity()[0] * shape_fn) / np.sum(shape_fn**2)
    exact = U * np.exp(-2 * s.viscosity * k**2 * steps)
    assert abs(amp - exact) / exact < 1e-2
    # single: round-off of f ~ w_i every step (docs/methods.md §3); measured 2.7e-6
    assert abs(s.mass() - m0) / m0 < (2e-5 if precision == "single" else 1e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision", PRECISIONS)
def test_poiseuille(device, precision):
    H, tau, umax = 16, 0.8, 0.01
    s = lattiflow.Solver((4, H + 2), tau=tau, device=device, precision=precision)
    wall = s.add_boundary("wall")
    ids = np.zeros(s.shape, dtype=np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    s.geometry = ids
    nu = s.viscosity
    F = 8 * nu * umax / H**2
    s.body_force = (F, 0)
    assert s.body_force == pytest.approx((F, 0.0))
    s.run(7000)
    y = np.arange(1, H + 1)
    exact = F / (2 * nu) * (y - 0.5) * (H + 0.5 - y)
    ux = s.velocity()[0, 0, 1:-1]
    assert np.linalg.norm(ux - exact) / np.linalg.norm(exact) < 5e-3
    # boundary cells report their boundary values
    np.testing.assert_allclose(s.velocity()[:, :, 0], 0.0)


def drop(s):
    x, y = np.indices(s.shape)
    s.add_phase_field(1.0, 10.0, 0.1, 0.1, 5e-3, 4.0, 0.02)
    s.set_phase(0.5 - 0.5 * np.tanh(2 * (np.hypot(x - 24, y - 16) - 9) / 4.0))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("use, options", [
    (drop, {}),
    (lambda s: s.add_geometry(lattiflow.circle((0.0, 0.0), 6.0), offset=(20.3, 16.2), porosity=0.6, permeability=2.0,
                              velocity=(0.02, 0.01)), {}),
    (lambda s: None, {"collision": "hrr"})], ids=["two_fluids", "moving_porous", "hrr"])
def test_single_is_close_to_double(use, options, device):
    u = []
    for precision in PRECISIONS:
        s = lattiflow.Solver((48, 32), tau=0.6, device=device, precision=precision, **options)
        use(s)
        x, y = (2 * np.pi * (c + 0.5) / n for c, n in zip(np.indices(s.shape), s.shape))
        if "collision" in options:
            s.set_fields(np.ones(s.shape), 0.03 * np.stack([np.sin(y), np.sin(x)]))
        s.body_force = (1e-5, 0)
        s.run(200)
        u.append(s.velocity())
    assert abs(u[0]).max() > 1e-3
    np.testing.assert_allclose(u[1], u[0], rtol=0, atol=5e-6)  # measured 1.8e-6, 4.7e-7 and 3.1e-7


def test_update_boundary_changes_inflow():
    s = lattiflow.Solver((40, 10), tau=0.8, device="cpu")
    wall = s.add_boundary("wall")
    inlet = s.add_boundary("velocity", velocity=(0.01, 0))
    outlet = s.add_boundary("pressure", density=1.0)
    ids = np.zeros(s.shape, dtype=np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    ids[0, 1:-1] = inlet
    ids[-1, 1:-1] = outlet
    s.geometry = ids
    s.run(3000)
    q1 = (s.density() * s.velocity()[0])[20, 1:-1].sum()
    s.update_boundary(inlet, "velocity", velocity=(0.02, 0))
    s.run(3000)
    q2 = (s.density() * s.velocity()[0])[20, 1:-1].sum()
    assert q2 / q1 == pytest.approx(2.0, rel=0.02)


@pytest.mark.skipif(not lattiflow.gpu_available(), reason="no GPU backend")
def test_gpu_matches_cpu():
    out = []
    for device in ("cpu", "gpu"):
        s = lattiflow.Solver((24, 16), tau=0.7, device=device)
        x, y = np.indices(s.shape)
        s.set_fields(1.0, np.stack([0.02 * np.sin(2 * np.pi * y / 16), 0 * x]))
        s.run(100)
        out.append(s.velocity())
    np.testing.assert_allclose(out[0], out[1], atol=1e-12)


# ---------------------------------------------------------------------------
# Full state (populations) and changing parameters, used by lattiflow.ecs
# ---------------------------------------------------------------------------
def _convection_box(device, tau=0.8):
    """Small 2D box heated from below, with buoyancy, so restoring the state
    must restore the scalar's buoyancy force too."""
    nx, ny = 24, 14
    s = lattiflow.Solver((nx, ny), tau=tau, device=device, precision="double")
    hot = s.add_boundary("wall", scalar=1.0)
    cold = s.add_boundary("wall", scalar=0.0)
    ids = np.zeros((nx, ny), dtype=np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    s.geometry = ids
    s.add_scalar(0.05, expansion=1.0, reference=0.5)
    rng = np.random.default_rng(1)
    s.set_scalar(np.linspace(1, 0, ny)[None, :] + 0.05 * rng.standard_normal((nx, ny)))
    s.gravity = (0.0, -1e-3)
    return s


@pytest.mark.parametrize("device", DEVICES)
def test_populations_roundtrip_restores_state(device):
    s = _convection_box(device)
    s.run(200)
    f, h = s.populations(), s.populations(0)
    assert f.shape == (*s.shape, 9) and h.shape == (*s.shape, 5)
    s.run(100)
    u_a, c_a = s.velocity(), s.scalar()
    s.set_populations(f)
    s.set_populations(h, 0)
    s.run(100)
    assert np.max(np.abs(s.velocity() - u_a)) < 1e-14
    assert np.max(np.abs(s.scalar() - c_a)) < 1e-13


@pytest.mark.parametrize("device", DEVICES)
def test_set_tau_and_diffusivity_match_new_solver(device):
    a = _convection_box(device, tau=0.8)
    b = _convection_box(device, tau=0.6)
    a.set_scalar_diffusivity(0, 0.02)
    b.set_tau(0.8)
    b.set_scalar_diffusivity(0, 0.02)
    assert b.tau == 0.8 and abs(b.viscosity - 0.1) < 1e-15
    assert b.scalar_diffusivity(0) == 0.02
    a.run(300)
    b.run(300)
    assert np.max(np.abs(a.velocity() - b.velocity())) < 1e-15
    assert np.max(np.abs(a.scalar() - b.scalar())) < 1e-14


def test_finalize_releases_every_solver():
    import subprocess
    import sys
    code = '''
import lattiflow
s = lattiflow.Solver((8, 8), device="cpu")
r = lattiflow.Solver((32, 32), refine=[], device="cpu")
s.run(1), r.run(1)
lattiflow.finalize()
lattiflow.finalize()
for call in (s.mass, r.mass, lambda: s.run(1), lambda: lattiflow.Solver((8, 8), device="cpu")):
    try:
        call()
    except RuntimeError as error:
        print("shut down" in str(error))
'''
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.split() == ["True"] * 4, out


def test_started_programs_have_all_cores():
    """The OpenMP runtime binds the main thread to one core: a program that Python starts must not
    inherit it."""
    import os
    import subprocess
    import sys
    # of the program that started this one: this one would have a single core with the fault
    if not hasattr(os, "sched_getaffinity") or len(os.sched_getaffinity(os.getppid())) < 2:
        pytest.skip("needs Linux and more than one core")
    code = ("import os, subprocess, sys; n = len(os.sched_getaffinity(0)); import lattiflow; "
            "lattiflow.Solver((8, 8), device='cpu').run(1); child = 'import os; print(len(os.sched_getaffinity(0)))'; "
            "print(n, subprocess.run([sys.executable, '-c', child], capture_output=True, text=True).stdout)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    before, after = out.split()[-2:]
    assert after == before and int(after) > 1, out

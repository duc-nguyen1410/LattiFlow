"""Zero-copy device arrays (DLPack) and point probes of the regular Solver.
Both must give exactly the values of the NumPy getters."""
import numpy as np
import pytest

import lattiflow

DEVICES = ["cpu"] + (["gpu"] if lattiflow.gpu_available() else [])


def _host(a, device):
    """DLPack array -> NumPy (a copy for GPU arrays, via CuPy)."""
    if device == "cpu":
        return np.from_dlpack(a)
    cupy = pytest.importorskip("cupy")
    return cupy.from_dlpack(a).get()


def _solver(device, precision="double", dim=2, buoyant=True):
    """A small non-trivial state: walls, a porous block, a body force, a
    (buoyant) scalar and a perturbed initial flow."""
    shape = (24, 16) if dim == 2 else (12, 10, 8)
    s = lattiflow.Solver(shape, tau=0.7, device=device, precision=precision)
    wall = s.add_boundary("wall", velocity=(0.02,) + (0.0,) * (dim - 1), scalar=[1.0])
    porous = s.add_porous(0.6, 2.0)
    ids = np.zeros(shape, np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    ids[3:6, 4:7] = porous
    s.geometry = ids
    s.body_force = (1e-5,) + (0.0,) * (dim - 1)
    s.add_scalar(0.05, expansion=0.5 if buoyant else 0.0)
    s.gravity = (0.0, -1e-4) + (0.0,) * (dim - 2)
    rng = np.random.default_rng(1)
    s.set_fields(1.0 + 0.01 * rng.standard_normal(shape), 0.01 * rng.standard_normal((dim,) + shape))
    s.set_scalar(rng.random(shape))
    s.run(7)
    return s


def _cells(dim):
    # fluid cells, a wall cell, porous cells
    if dim == 2:
        return np.array([[0, 5], [10, 8], [23, 1], [7, 0], [4, 5], [5, 6]])
    return np.array([[0, 5, 0], [6, 4, 7], [11, 1, 3], [7, 0, 2], [4, 5, 1]])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision", ["double", "single"])
@pytest.mark.parametrize("dim", [2, 3])
def test_device_arrays_equal_getters(device, precision, dim):
    s = _solver(device, precision, dim)
    rho = _host(s.device_array("density"), device)
    u = _host(s.device_array("velocity"), device)
    c = _host(s.device_array("scalar"), device)
    f = _host(s.device_array("populations"), device)
    h = _host(s.device_array("populations", 0), device)
    assert f.dtype == (np.float32 if precision == "single" else np.float64)
    assert rho.shape == s.shape and u.shape == (dim,) + s.shape and c.shape == s.shape
    np.testing.assert_array_equal(rho, s.density())
    np.testing.assert_array_equal(u, s.velocity())
    np.testing.assert_array_equal(c, s.scalar())
    np.testing.assert_array_equal(f.astype(np.float64), s.populations())
    np.testing.assert_array_equal(h.astype(np.float64), s.populations(0))


@pytest.mark.parametrize("device", DEVICES)
def test_cupy_view_is_zero_copy(device):
    if device != "gpu":
        pytest.skip("GPU only")
    cupy = pytest.importorskip("cupy")
    s = _solver(device)
    a = s.device_array("populations")
    assert a.__dlpack_device__()[0] == 2  # kDLCUDA
    f1 = cupy.from_dlpack(a)
    f2 = cupy.from_dlpack(s.device_array("populations"))
    assert f1.data.ptr == f2.data.ptr  # same memory, no copy


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim", [2, 3])
def test_write_through_population_view(device, dim):
    # Writing populations through the view = set_populations(): same next steps.
    a, b = _solver(device, dim=dim, buoyant=False), _solver(device, dim=dim, buoyant=False)
    new = _solver(device, dim=dim, buoyant=False).run(5)
    pf, ph = new.populations(), new.populations(0)
    a.set_populations(pf)
    a.set_populations(ph, 0)
    if device == "cpu":
        np.from_dlpack(b.device_array("populations"))[...] = pf
        np.from_dlpack(b.device_array("populations", 0))[...] = ph
    else:
        cupy = pytest.importorskip("cupy")
        cupy.from_dlpack(b.device_array("populations"))[...] = cupy.asarray(pf)
        cupy.from_dlpack(b.device_array("populations", 0))[...] = cupy.asarray(ph)
        cupy.cuda.Device().synchronize()
    np.testing.assert_array_equal(b.populations(), pf)
    a.run(4)
    b.run(4)
    np.testing.assert_array_equal(b.velocity(), a.velocity())
    np.testing.assert_array_equal(b.scalar(), a.scalar())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision", ["double", "single"])
@pytest.mark.parametrize("dim", [2, 3])
def test_probe_equals_fields(device, precision, dim):
    s = _solver(device, precision, dim)
    cells = _cells(dim)
    p = s.probe(cells)
    idx = tuple(cells.T)
    rho, u, c = s.density(), s.velocity(), s.scalar()
    np.testing.assert_array_equal(p["density"], rho[idx])
    np.testing.assert_array_equal(p["velocity"], u[(slice(None),) + idx])
    np.testing.assert_array_equal(p["scalar"], c[idx][None, :])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim", [2, 3])
def test_run_probes_equals_stepwise_getters(device, dim):
    a, b = _solver(device, dim=dim), _solver(device, dim=dim)
    cells = _cells(dim)
    idx = tuple(cells.T)
    t0 = a.time_step
    rec = a.run_probes(14, cells, every=3)  # 4 samples, then 2 more steps
    assert a.time_step == t0 + 14
    np.testing.assert_array_equal(rec["time_step"], t0 + 3 * np.arange(1, 5))
    assert rec["density"].shape == (4, len(cells))
    assert rec["velocity"].shape == (4, dim, len(cells))
    assert rec["scalar"].shape == (4, 1, len(cells))
    for k in range(4):
        b.run(3)
        np.testing.assert_array_equal(rec["density"][k], b.density()[idx])
        np.testing.assert_array_equal(rec["velocity"][k], b.velocity()[(slice(None),) + idx])
        np.testing.assert_array_equal(rec["scalar"][k, 0], b.scalar()[idx])
    b.run(2)
    np.testing.assert_array_equal(a.populations(), b.populations())


def test_probe_errors():
    s = lattiflow.Solver((8, 6), device="cpu")
    with pytest.raises(IndexError):
        s.probe([(8, 0)])
    with pytest.raises(TypeError):
        s.probe([(1.5, 2.0)])
    with pytest.raises(ValueError):
        s.run_probes(4, [(1, 1)], every=0)
    with pytest.raises(ValueError):
        s.device_array("pressure")
    assert s.probe(np.zeros((0, 2), int))["density"].shape == (0,)


def test_torch_from_dlpack():
    torch = pytest.importorskip("torch")
    device = "gpu" if lattiflow.gpu_available() and torch.cuda.is_available() else "cpu"
    s = _solver(device)
    t = torch.from_dlpack(s.device_array("velocity"))
    np.testing.assert_array_equal(t.cpu().numpy(), s.velocity())

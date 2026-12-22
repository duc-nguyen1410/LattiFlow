"""Passive scalar through the Python API."""
import numpy as np
import pytest

import lattiflow

DEVICES = ["cpu"] + (["gpu"] if lattiflow.gpu_available() else [])


def test_scalar_api_basics():
    s = lattiflow.Solver((16, 8), device="cpu")
    assert s.num_scalars == 0
    with pytest.raises(RuntimeError):
        s.scalar()
    assert s.add_scalar(0.05) == 0
    assert s.num_scalars == 1 and s.scalar_diffusivity() == pytest.approx(0.05)
    with pytest.raises(IndexError):
        s.scalar(1)
    np.testing.assert_allclose(s.scalar(), 0.0)          # starts at zero
    s.set_scalar(2.5)
    np.testing.assert_allclose(s.scalar(), 2.5, rtol=1e-12)
    assert s.total_scalar() == pytest.approx(2.5 * 16 * 8)
    field = np.random.default_rng(0).random(s.shape)
    s.set_scalar(field)
    np.testing.assert_allclose(s.scalar(), field, rtol=1e-12)
    with pytest.raises(ValueError):
        s.set_scalar(np.zeros((4, 4)))
    with pytest.raises(ValueError):
        s.add_scalar(0.0)
    with pytest.raises(ValueError):
        s.add_boundary("wall", scalar_bc="hot")
    with pytest.raises(ValueError):
        s.add_boundary("wall", scalar=[1.0, 2.0], scalar_bc=["value"] * 3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(64, 4), (64, 4, 4)])
def test_diffusion_decay(device, shape):
    D, A, steps = 0.05, 0.1, 800
    s = lattiflow.Solver(shape, device=device)
    s.add_scalar(D)
    k = 2 * np.pi / shape[0]
    x = np.indices(shape)[0]
    s.set_scalar(1 + A * np.sin(k * x))
    s.run(steps)
    amp = 2 * np.mean((s.scalar() - 1) * np.sin(k * x))
    assert amp == pytest.approx(A * np.exp(-D * k**2 * steps), rel=1e-2)


def test_heated_wall_shorthand_and_vtk(tmp_path):
    # A wall given `scalar=` holds that value: steady linear profile.
    H = 16
    s = lattiflow.Solver((4, H + 2), device="cpu")
    hot = s.add_boundary("wall", scalar=1.0)
    cold = s.add_boundary("wall", scalar=0.0)
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    s.geometry = ids
    s.add_scalar(0.1)
    s.run(6000)
    y = np.arange(1, H + 1)
    np.testing.assert_allclose(s.scalar()[1, 1:-1], 1 - (y - 0.5) / H, atol=1e-6)
    # boundary cells report their value; VTK output carries the scalar field
    assert s.scalar()[0, 0] == 1.0 and s.scalar()[0, -1] == 0.0
    from test_vtk import read_vti
    arrays, _, _ = read_vti(s.write_vtk(tmp_path / "t", precision="double"))
    np.testing.assert_array_equal(arrays["scalar"][..., 0], s.scalar())


def test_run_keeps_the_callers_denormal_numbers():
    # During a run the CPU threads flush numbers below 1.2e-38 to zero (they are
    # slow); afterwards the caller's arithmetic must work as before.
    single = lattiflow._core.single_precision_available()
    s = lattiflow.Solver((32, 16), device="cpu", precision="single" if single else "double")
    s.add_scalar(0.02)
    c = np.zeros(s.shape, np.float32)
    c[:16] = 1.0                                    # a diffusing edge next to exact zeros
    s.set_scalar(c)
    s.run(50)
    assert np.isfinite(s.scalar()).all()
    tiny = np.float32(1e-38) * np.float32(0.01)     # 1e-40 is a denormal number
    assert tiny > 0

"""Several scalars and buoyancy through the Python API."""
import numpy as np
import pytest

import lattiflow


def heated_cavity(N=32, Ra=1e3, Pr=0.71, U=0.1, device="cpu"):
    nu = U * N * np.sqrt(Pr / Ra)
    kappa = nu / Pr
    s = lattiflow.Solver((N + 2, N + 2), tau=3 * nu + 0.5, device=device)
    hot = s.add_boundary("wall", scalar=1.0)
    cold = s.add_boundary("wall", scalar=0.0)
    insulated = s.add_boundary("wall")
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = insulated
    ids[0, 1:-1], ids[-1, 1:-1] = hot, cold
    s.geometry = ids
    s.add_scalar(kappa, expansion=1.0, reference=0.5)
    s.set_scalar(0.5)
    s.gravity = (0.0, -U * U / N)
    return s, kappa


def test_heated_cavity_nusselt():
    # de Vahl Davis (1983): Nu = 1.118 at Ra = 1e3
    N = 32
    s, kappa = heated_cavity(N)
    assert s.gravity == (0.0, pytest.approx(-0.1**2 / N))
    s.run(8000)
    T = s.scalar()[1:-1, 1:-1]
    ux = s.velocity()[0, 1:-1, 1:-1]
    nu = 1 + N / kappa * np.mean(ux * T)
    assert nu == pytest.approx(1.118, rel=1e-2)
    # warm fluid rises next to the hot (left) wall
    assert s.velocity()[1, 1, N // 2] > 0


def test_passive_without_gravity():
    # expansion alone does nothing until gravity is set
    s, _ = heated_cavity()
    s.gravity = (0.0, 0.0)
    s.run(2000)
    assert np.abs(s.velocity()).max() < 1e-12


def test_two_scalars_api_and_vtk(tmp_path):
    s = lattiflow.Solver((8, 6), device="cpu")
    assert s.add_scalar(0.1) == 0
    assert s.add_scalar(0.02, expansion=-0.5) == 1
    assert s.num_scalars == 2
    assert s.scalar_diffusivity(1) == pytest.approx(0.02)
    # one entry per scalar: hold scalar 0 at 1, scalar 1 insulated
    w = s.add_boundary("wall", scalar=[1.0, None])
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = w
    s.geometry = ids
    s.set_scalar(0.25, 1)
    assert s.scalar(0)[0, 0] == 1.0 and s.scalar(1)[0, 0] == 0.0
    np.testing.assert_allclose(s.scalar(1)[:, 1:], 0.25)
    assert s.total_scalar(1) == pytest.approx(0.25 * 8 * 5)
    from test_vtk import read_vti
    arrays, _, _ = read_vti(s.write_vtk(tmp_path / "two", precision="double"))
    assert "scalar0" in arrays and "scalar1" in arrays and "scalar" not in arrays
    np.testing.assert_array_equal(arrays["scalar1"][..., 0], s.scalar(1))
    for _ in range(2):
        s.add_scalar(0.1)
    with pytest.raises(RuntimeError):
        s.add_scalar(0.1)  # at most 4

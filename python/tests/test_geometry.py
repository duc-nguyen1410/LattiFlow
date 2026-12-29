"""Bodies from STL / polygons (interpolated bounce-back) through the Python API."""
import os

import numpy as np
import pytest

import lattiflow


def test_stl_round_trip(tmp_path):
    m = lattiflow.sphere(radius=2.0, subdivisions=2)
    assert m.triangles.shape == (320, 3)
    lattiflow.save_stl(m, tmp_path / "s.stl")
    back = lattiflow.load_stl(tmp_path / "s.stl")
    assert back.triangles.shape == m.triangles.shape
    np.testing.assert_allclose(np.sort(np.linalg.norm(back.vertices, axis=1)), 2.0, rtol=1e-6)
    # ASCII STL is read too
    (tmp_path / "t.stl").write_text(
        "solid t\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\n"
        "endloop\nendfacet\nendsolid t\n")
    assert lattiflow.load_stl(tmp_path / "t.stl").triangles.shape == (1, 3)


def test_save_stl_reports_an_incomplete_file(tmp_path, file_size_limit):
    path = tmp_path / "s.stl"
    lattiflow.save_stl(lattiflow.sphere(subdivisions=1), path)
    old = path.read_bytes()
    with file_size_limit(len(old) - 10):      # only the last bytes do not fit
        with pytest.raises(RuntimeError, match=r"s\.stl"):
            lattiflow.save_stl(lattiflow.sphere(radius=2.0, subdivisions=1), path)
    assert path.read_bytes() == old
    assert os.listdir(tmp_path) == ["s.stl"]


def test_2d_body_and_force():
    s = lattiflow.Solver((64, 32), device="cpu")
    cyl = s.add_geometry(lattiflow.circle((32, 16), 5.0))
    ids = s.geometry
    inside = ids == cyl
    x, y = np.indices(s.shape) + 0.5
    np.testing.assert_array_equal(inside, (x - 32) ** 2 + (y - 16) ** 2 < 25)
    s.body_force = (1e-6, 0)
    s.run(200)
    F, T = s.boundary_force(cyl, centre=(32, 16))
    assert F.shape == (2,) and F[0] > 0 and abs(F[1]) < 1e-3 * F[0]
    assert abs(T) < 1e-3 * F[0] * 5  # symmetric body: no torque
    with pytest.raises(ValueError):
        s.add_geometry(lattiflow.sphere())  # a mesh in 2D


def test_3d_body_from_file(tmp_path):
    lattiflow.save_stl(lattiflow.sphere(radius=1.0, subdivisions=4), tmp_path / "ball.stl")
    s = lattiflow.Solver((24, 24, 24), device="cpu")
    ball = s.add_geometry(tmp_path / "ball.stl", scale=6.0, offset=12.0)
    n = (s.geometry == ball).sum()
    assert abs(n - 4 / 3 * np.pi * 6**3) < 0.05 * n
    s.body_force = (1e-6, 0, 0)
    s.run(50)
    F, T = s.boundary_force(ball, centre=(12, 12, 12))
    assert F.shape == (3,) and T.shape == (3,) and F[0] > 0


def test_interpolated_differs_from_staircase():
    """With the interpolated wall the force depends less on where the circle lies between the cells."""
    change = {}
    for method in ("interpolated", "staircase"):
        forces = []
        for centre in ((32.0, 16.0), (32.5, 16.5)):
            s = lattiflow.Solver((64, 32), device="cpu")
            body = s.add_geometry(lattiflow.circle(centre, 5.3), method=method)
            s.body_force = (1e-6, 0)
            s.run(300)
            forces.append(s.boundary_force(body)[0][0])
        assert min(forces) > 0
        change[method] = abs(forces[1] / forces[0] - 1)
    assert change["interpolated"] < 0.5 * change["staircase"]  # measured 0.6 % and 2.2 %
    with pytest.raises(ValueError):
        lattiflow.Solver((16, 16), device="cpu").add_geometry(lattiflow.circle((8, 8), 3), method="x")

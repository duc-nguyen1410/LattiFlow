"""Immersed boundary method (moving bodies) through the Python API."""
import numpy as np
import pytest

import lattiflow


def test_moving_cylinder():
    s = lattiflow.Solver((64, 32), device="cpu")
    cyl = s.add_geometry(lattiflow.circle((20, 16), 4.0), velocity=(0.02, 0))  # auto -> ibm
    assert (s.geometry == 0).all()  # IBM bodies mark no cells
    np.testing.assert_allclose(s.body_position(cyl), (20, 16), atol=1e-9)
    s.run(100)
    np.testing.assert_allclose(s.body_position(cyl), (22, 16), atol=1e-9)
    # The impulsive start sets off sound waves in this small periodic box:
    # average the force over time.
    F = np.mean([(s.run(1), s.boundary_force(cyl)[0])[1] for _ in range(200)], axis=0)
    assert F[0] < 0 and abs(F[1]) < 1e-2 * abs(F[0])  # drag against the motion
    x, y = s.body_position(cyl).astype(int)
    assert s.velocity()[0, x, y] > 0.01  # the fluid inside moves with the body
    s.set_body_motion(cyl, velocity=(0, 0), angular_velocity=0.001)
    s.run(10)
    np.testing.assert_allclose(s.body_position(cyl), (26, 16), atol=1e-9)


def test_static_ibm_and_errors():
    s = lattiflow.Solver((32, 32, 32), device="cpu")
    ball = s.add_geometry(lattiflow.sphere(radius=5.0, subdivisions=3), offset=16.0, method="ibm")
    s.body_force = (1e-6, 0, 0)
    s.run(50)
    F, T = s.boundary_force(ball, centre=(16, 16, 16))
    assert F.shape == (3,) and T.shape == (3,) and F[0] > 0
    wall = s.add_geometry(lattiflow.sphere(radius=3.0), offset=(6, 6, 6))  # interpolated
    with pytest.raises(ValueError):
        s.set_body_motion(wall, velocity=(0.01, 0, 0))  # not an IBM body
    with pytest.raises(ValueError):
        s.add_geometry(lattiflow.sphere(), offset=24.0, method="staircase", velocity=(0.01, 0, 0))

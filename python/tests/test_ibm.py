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


@pytest.mark.parametrize("mass_ratio", [2.0, 10.0])
def test_body_and_fluid_keep_their_momentum(mass_ratio):
    """A cylinder released with v0 in fluid at rest, a periodic box, next to no spring: its momentum
    and that of the fluid outside it add up to m v0 at any time. The fluid inside moves with it."""
    v0, volume, N = 0.05, np.pi * 8**2, 128
    m = mass_ratio * volume
    s = lattiflow.Solver((N, N), tau=0.52, device="cpu")
    b = s.add_geometry(lattiflow.circle((64.2, 64.1), 8.0, 360), velocity=(0, v0),
                       spring=dict(mass=m, stiffness=1e-12))
    for _ in range(4):
        s.run(1000)
        v = s.body_history(b)["velocity"][-1, 1]
        fluid = (s.density() * s.velocity()[1]).sum() - volume * v
        assert m * v + fluid == pytest.approx(m * v0, rel=0.01)
    assert v < 0.6 * v0  # the drag has moved momentum to the fluid


def test_spring_mounted_cylinder():
    s = lattiflow.Solver((64, 64), device="cpu", tau=0.6)
    v0, Tn = 0.005, 200.0
    cyl = s.add_geometry(lattiflow.circle((32, 32), 6.0), velocity=(0, v0),
                         spring=dict(mass_ratio=3.0, reduced_velocity=Tn * 0.01 / 12, U=0.01,
                                     D=12, dof="y"))
    assert (s.geometry == 0).all()  # auto -> ibm
    np.testing.assert_allclose(s.body_velocity(cyl), (0, v0))
    s.run(150)
    h = s.body_history(cyl)
    assert h["displacement"].shape == (150, 2) and h["force"].shape == (150, 2)
    np.testing.assert_allclose(s.body_displacement(cyl), h["displacement"][-1], atol=1e-12)
    np.testing.assert_allclose(s.body_velocity(cyl), h["velocity"][-1], atol=1e-12)
    assert abs(h["displacement"][:, 0]).max() == 0  # x is not free
    y = h["displacement"][:, 1]
    assert 0.05 < y.max() < v0 * Tn / (2 * np.pi)  # added mass slows it down
    assert y[-1] < y.max()  # past the first maximum (about T/4 = 60 steps)
    assert len(s.body_history(cyl, clear=True)["force"]) == 150
    assert len(s.body_history(cyl)["force"]) == 0


def test_spring_errors():
    s = lattiflow.Solver((48, 48), device="cpu")
    circ = lattiflow.circle((24, 24), 5.0)
    with pytest.raises(ValueError):
        s.add_geometry(circ, spring=dict(mass_ratio=2.0, stiffness=-1e-3))  # k < 0
    with pytest.raises(ValueError):
        s.add_geometry(circ, spring=dict(mass=100.0, stiffness=1e-3, zeta=0.1))  # unknown key
    with pytest.raises(ValueError):
        s.add_geometry(circ, spring=dict(mass=100.0, reduced_velocity=5.0))  # needs U and D
    fixed = s.add_geometry(circ, method="ibm")
    with pytest.raises(ValueError):
        s.body_history(fixed)  # not spring-mounted

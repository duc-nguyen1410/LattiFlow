"""Immersed-boundary bodies on the block-refined solver through the Python API."""
import numpy as np
import pytest

import lattiflow


def test_matches_regular_solver_without_refinement():
    """One level: the refined solver runs the same IBM as Solver (round-off)."""
    circle = lattiflow.circle((30.3, 33.6), 6.0, 96)
    reg = lattiflow.Solver((64, 64), tau=0.7, device="cpu")
    a = reg.add_geometry(circle, method="ibm", velocity=(0.02, -0.01), angular_velocity=0.003)
    ref = lattiflow.RefinedSolver((64, 64), tau=0.7, device="cpu")
    b = ref.add_geometry(circle, method="ibm", velocity=(0.02, -0.01), angular_velocity=0.003)
    ref.build()
    reg.run(60)
    ref.run(60)
    assert np.allclose(ref.velocity(level=0), reg.velocity(), rtol=0, atol=1e-12)
    (f1, t1), (f2, t2) = reg.boundary_force(a, (32, 32)), ref.boundary_force(b, (32, 32))
    assert np.allclose(f1, f2, rtol=1e-10) and t1 == pytest.approx(t2, rel=1e-10)
    assert np.allclose(reg.body_position(a), ref.body_position(b), atol=1e-12)


def test_level_units_and_errors():
    s = lattiflow.RefinedSolver((64, 64), tau=0.6, device="cpu")
    b = s.add_geometry(lattiflow.circle((30, 33), 4.0, 64), velocity=(0.05, 0))
    assert s.body_level(b) == -1
    s.build(refine_near={b: 2})
    assert s.num_levels == 3 and s.body_level(b) == 2
    assert np.allclose(s.body_position(b)[:2], (30, 33), atol=1e-9)  # level-0 units
    s.run(10)
    assert s.body_displacement(b)[0] == pytest.approx(0.5, abs=1e-12)
    assert s.body_velocity(b)[0] == pytest.approx(0.05)
    force, torque = s.boundary_force(b)
    assert force.shape == (2,) and np.all(np.isfinite(force)) and np.isfinite(torque)
    with pytest.raises(ValueError, match="before build"):      # a resting wall after build()
        s.add_geometry(lattiflow.circle((10, 10), 2.0), method="interpolated")

    s = lattiflow.RefinedSolver((64, 64), tau=0.6, device="cpu")
    s.build(refine=[((16, 16), (48, 48), 1)])
    with pytest.raises(ValueError, match="must lie inside level 1"):
        s.add_geometry(lattiflow.circle((19, 32), 2.0, 32), method="ibm")
    b = s.add_geometry(lattiflow.circle((32, 32), 2.0, 32), method="ibm")
    s.set_body_motion(b, velocity=(0.1, 0))
    with pytest.raises(RuntimeError, match="must lie inside level 1"):
        s.run(200)


def test_oscillating_cylinder_matches_uniform_fine_grid():
    """Body on level 1 vs Solver on the fine grid: same force (level-0 units)."""
    T0, A0 = 100, 0.5
    w = 2 * np.pi / T0
    ref = lattiflow.RefinedSolver((48, 48), tau=0.6, device="cpu")
    b = ref.add_geometry(lattiflow.circle((24, 24), 2.5, 64), method="ibm")
    ref.build(refine=[((10, 10), (38, 38), 1)])
    uni = lattiflow.Solver((96, 96), tau=0.7, device="cpu")
    a = uni.add_geometry(lattiflow.circle((24, 24), 2.5, 64), scale=2.0, method="ibm")
    fr, fu = [], []
    for s in range(2 * T0):
        v = A0 * w * np.sin(w * (s + 0.5))
        ref.set_body_motion(b, velocity=(v, 0))
        uni.set_body_motion(a, velocity=(v, 0))
        ref.run(1)
        f = 0.0
        for _ in range(2):
            uni.run(1)
            f += uni.boundary_force(a)[0][0] / 2
        fu.append(f / 2)                       # fine -> level-0 units (2D: 2^-1)
        fr.append(ref.boundary_force(b)[0][0])
    fr, fu = np.array(fr[T0:]), np.array(fu[T0:])
    assert np.abs(fr - fu).max() < 0.05 * np.abs(fu).max()

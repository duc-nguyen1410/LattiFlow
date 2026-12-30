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


def test_spring_mounted_cylinder():
    """Spring mount: Solver's history without boxes (round-off); on level 1 one
    row per level-0 step in level-0 units; the errors."""
    circle = lattiflow.circle((24.2, 23.9), 3.0, 96)
    spring = dict(mass_ratio=3.0, reduced_velocity=5.0, U=0.03, D=6.0, damping=0.02, dof="xy")

    def make(refine):
        s = lattiflow.Solver((48, 48), tau=0.6, device="cpu", refine=refine)
        b = s.add_geometry(circle, velocity=(0.002, 0.004), spring=spring)
        s.body_force = (1e-5, 0)
        return s, b

    (u, bu), (r, br), (f, bf) = make(None), make([]), make([((8, 8), (40, 40), 1)])
    for s in (u, r, f):
        s.run(80)
    hu, hr, hf = u.body_history(bu), r.body_history(br), f.body_history(bf)
    assert f.num_levels == 2 and f.body_level(bf) == 1
    for key in ("displacement", "velocity", "force"):
        assert hu[key].shape == hf[key].shape == (80, 2)
        np.testing.assert_allclose(hr[key], hu[key], rtol=0, atol=1e-10 * np.abs(hu[key]).max())
    np.testing.assert_allclose(hf["displacement"][-1], f.body_displacement(bf), atol=1e-12)
    np.testing.assert_allclose(hf["velocity"][-1], f.body_velocity(bf), atol=1e-12)
    np.testing.assert_allclose(hf["force"][-1], f.boundary_force(bf)[0], atol=1e-12)

    # the uniform grid with the fine cell size: same motion at the end of every level-0 step
    fine = lattiflow.Solver((96, 96), tau=0.7, device="cpu")
    b = fine.add_geometry(2 * circle, velocity=(0.002, 0.004), spring={**spring, "D": 12.0})
    fine.body_force = (0.5e-5, 0)
    fine.run(160)
    y = fine.body_history(b)["displacement"][1::2] / 2
    assert np.abs(hf["displacement"] - y).max() < 0.02 * np.abs(y).max()
    assert len(f.body_history(bf, clear=True)["force"]) == 80
    assert len(f.body_history(bf)["force"]) == 0

    fixed = f.add_geometry(lattiflow.circle((24.2, 32.9), 2.0), method="ibm")
    with pytest.raises(ValueError, match="not a spring-mounted body"):
        f.body_history(fixed)
    with pytest.raises(ValueError, match="stiffness and damping must be >= 0"):
        f.add_geometry(circle, spring=dict(mass_ratio=2.0, stiffness=-1e-3))
    with pytest.raises(ValueError, match="unknown spring keys"):
        f.add_geometry(circle, spring=dict(mass=100.0, stiffness=1e-3, zeta=0.1))
    with pytest.raises(ValueError, match="staircase body does not move"):
        make([])[0].add_geometry(circle, spring=spring, method="staircase")
    with pytest.raises(ValueError, match="needs WallMethod::IBM"):
        make([])[0].add_geometry(circle, spring=spring, method="interpolated")


@pytest.mark.parametrize("mass_ratio", [0.5, 1.0])
def test_light_spring_mounted_cylinder(mass_ratio):
    """Bodies as light as the fluid and lighter: a swing in fluid at rest on level 1 and on the
    uniform fine grid (12 cells per diameter, tau = 0.52; with an explicit coupling both run away)."""
    v0, Tn, y = 0.005, 800.0, []
    for h, tau, refine in ((1, 0.51, [((16, 16), (48, 48), 1)]), (2, 0.52, None)):
        s = lattiflow.Solver((64 * h, 64 * h), tau=tau, device="cpu", refine=refine)
        m = mass_ratio * np.pi * (3.0 * h) ** 2
        b = s.add_geometry(lattiflow.circle((32.2 * h, 31.9 * h), 3.0 * h, 96), velocity=(0, v0),
                           spring=dict(mass=m, stiffness=m * (2 * np.pi / (Tn * h)) ** 2))
        s.run(1500 * h)
        y.append(s.body_history(b)["displacement"][h - 1::h, 1] / h)
    assert np.isfinite(y).all()
    assert 0.02 * v0 * Tn < np.max(y[1]) < v0 * Tn / (2 * np.pi)  # the fluid slows it down
    assert np.abs(y[0] - y[1]).max() < 0.02 * np.abs(y[1]).max()


def test_spring_mounted_body_leaves_its_level():
    s = lattiflow.Solver((48, 48), tau=0.6, device="cpu", refine=[((16, 16), (32, 32), 1)])
    s.add_geometry(lattiflow.circle((24, 24), 3.0), velocity=(0, 0.05),
                   spring=dict(mass_ratio=10.0, stiffness=1e-4))
    with pytest.raises(RuntimeError, match="must lie inside level 1"):
        s.run(500)

"""Porous shapes that move on a refined grid: a body on one level, under the rules of an
immersed body (``RefinedSolver.add_geometry(shape, porosity=..., velocity=... / spring=...)``)."""
import numpy as np
import pytest

import lattiflow

DEVICES = ["cpu"] + (["gpu"] if lattiflow.gpu_available() else [])
DISC = lattiflow.circle((0.0, 0.0), 6.0)
BOX = [((16, 8), (80, 56), 1)]


def refined(refine, u=(0.0, 0.0), shape=(96, 64)):
    s = lattiflow.Solver(shape, tau=0.8, device="cpu", refine=refine)
    s.set_uniform(1.0, u)
    return s


@pytest.mark.parametrize("eps", [1.0, 0.5])
def test_one_level_equals_the_regular_grid(eps):
    out = []
    for options in ({}, {"refine": []}):
        s = lattiflow.Solver((96, 64), tau=0.8, device="cpu", **options)
        s.set_uniform(1.0, (0.03, 0.0))
        z = s.add_geometry(DISC, offset=(40.3, 32.4), porosity=eps, permeability=3.0,
                           velocity=(-0.02, 0.01), angular_velocity=1e-3)
        s.body_force = (1e-6, 0.0)
        s.run(60)
        out.append((s.velocity(), np.append(*s.boundary_force(z, centre=(40.0, 30.0))),
                    s.body_position(z)))
    (u0, f0, c0), (u1, f1, c1) = out
    assert abs(f0[0]) > 1e-3
    np.testing.assert_allclose(f1, f0, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(u1, u0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(c1, c0, rtol=0, atol=1e-12)


def test_a_force_per_cell_acts_in_the_pores_as_on_the_regular_grid():
    # porosity below 1: only the share eps of the force per cell acts on the fluid in the pores
    y = (np.arange(64) + 0.5) / 64
    field = np.zeros((2, 96, 64))
    field[0] = 1e-4 * np.sin(2 * np.pi * y)
    out = []
    for options in ({}, {"refine": []}):
        s = lattiflow.Solver((96, 64), tau=0.8, device="cpu", **options)
        s.set_body_force_field(field)
        s.set_uniform(1.0, (0.0, 0.0))
        z = s.add_geometry(DISC, offset=(40.3, 24.4), porosity=0.5, permeability=3.0,
                           velocity=(-0.02, 0.0))
        s.run(60)
        out.append((s.velocity(), s.boundary_force(z)[0]))
    (u0, f0), (u1, f1) = out
    np.testing.assert_allclose(f1, f0, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(u1, u0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("eps", [1.0, 0.4])
def test_on_level_one_the_two_frames_and_the_zone_at_rest(eps, device):
    # level 1 around the shape: marked cells (at rest), velocity 0 in a stream, moving in fluid at rest
    U, out = 0.04, []
    for motion in ({}, {"velocity": (0.0, 0.0)}, {"velocity": (-U, 0.0)}):
        moving = "velocity" in motion and motion["velocity"][0] != 0
        s = lattiflow.RefinedSolver((96, 64), tau=0.8, device=device)
        z = s.add_geometry(DISC, offset=(56.3, 32.4), porosity=eps, permeability=5.0, forchheimer=0,
                           **motion)
        s.build(refine=BOX)
        s.set_uniform(1.0, (0.0, 0.0) if moving else (U, 0.0))
        s.run(300)
        out.append(s.boundary_force(z)[0][0])
        if moving:
            np.testing.assert_allclose(s.body_displacement(z), (-U * 300, 0.0), atol=1e-9)
    rest, zero, moving = out
    assert rest > 1e-3
    np.testing.assert_allclose(zero, rest, rtol=0.02)
    np.testing.assert_allclose(moving, zero, rtol=0.02)


def test_level_one_against_level_zero():
    # the same shape and motion without and with a finer level around it
    out = []
    for refine in ([], BOX):
        s = refined(refine)
        z = s.add_geometry(DISC, offset=(56.3, 32.4), porosity=0.6, permeability=5.0,
                           velocity=(-0.04, 0.0))
        s.run(300)
        out.append(s.boundary_force(z)[0])
    assert out[0][0] > 1e-3
    np.testing.assert_allclose(out[1][0], out[0][0], rtol=0.05)


@pytest.mark.parametrize("far", [[], [((64, 16), (80, 48), 2)]])
def test_the_edge_belongs_to_the_level_of_the_shape(far):
    # added before or after the blocks are made, also with a finer level somewhere else
    out = []
    for first in (True, False):
        s = lattiflow.RefinedSolver((96, 64), tau=0.8, device="cpu")
        if not first:
            s.build(refine=BOX + far)
        z = s.add_geometry(DISC, offset=(36.3, 32.4), porosity=0.6, permeability=5.0, velocity=(0.02, 0.0))
        if first:
            s.build(refine=BOX + far)
        s.set_uniform(1.0, (0.0, 0.0))
        s.run(100)
        assert s.body_level(z) == 1 and s._moving_zones[z][3] == 1
        out.append(s.boundary_force(z)[0])
    assert abs(out[0][0]) > 1e-3
    np.testing.assert_allclose(out[0], out[1], rtol=0, atol=1e-13)


SPHERE = lattiflow.sphere((0.0, 0.0, 0.0), 4.0)


def moving_sphere(refine, motion, u=0.0, steps=150):
    s = lattiflow.Solver((48, 32, 32), tau=0.8, device="cpu", **({} if refine is None else {"refine": refine}))
    z = s.add_geometry(SPHERE, offset=(28.3, 16.2, 15.9), porosity=0.6, permeability=5.0, **motion)
    s.set_uniform(1.0, (u, 0.0, 0.0))
    s.run(steps)
    return s, z, np.asarray(s.boundary_force(z)[0])


@pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")
def test_3d_one_level_equals_the_regular_grid():
    (s0, z0, f0), (s1, z1, f1) = (moving_sphere(refine, dict(velocity=(-0.03, 0.01, 0.0), angular_velocity=(
        0.0, 0.0, 1e-3)), steps=40) for refine in (None, []))
    assert f0[0] > 1e-3
    np.testing.assert_allclose(f1, f0, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(s1.velocity(), s0.velocity(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(s1.body_position(z1), s0.body_position(z0), rtol=0, atol=1e-12)


@pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")
def test_3d_on_level_one_the_two_frames_and_the_zone_at_rest():
    U, boxes = 0.04, [((8, 8, 8), (40, 24, 24), 1)]
    rest, zero, moving = (moving_sphere(boxes, motion, u) for motion, u in (
        ({}, U), (dict(velocity=(0.0, 0.0, 0.0)), U), (dict(velocity=(-U, 0.0, 0.0)), 0.0)))
    assert moving[0].body_level(moving[1]) == 1 and rest[2][0] > 1e-3
    # measured 1.5e-2 (the edge of the moving shape is a cell wide) and 4e-4
    np.testing.assert_allclose(zero[2][0], rest[2][0], rtol=0.02)
    np.testing.assert_allclose(moving[2][0], zero[2][0], rtol=0.005)


def test_on_springs_on_level_one():
    out = []
    for refine in ([], BOX):
        s = refined(refine, u=(0.03, 0.0))
        z = s.add_geometry(DISC, offset=(40.3, 32.4), porosity=0.7, permeability=0.5,
                           spring=dict(mass_ratio=2.0, stiffness=0.02, dof="xy"))
        s.run(200)
        h = s.body_history(z)
        assert h["displacement"].shape == (200, 2) and np.isfinite(h["force"]).all()
        out.append(h)
    assert out[0]["displacement"][:, 0].max() > 0.5
    scale = abs(out[0]["displacement"][:, 0]).max()
    assert abs(out[1]["displacement"][:, 0] - out[0]["displacement"][:, 0]).max() < 0.05 * scale


def test_errors():
    s = refined(BOX)
    with pytest.raises(ValueError, match="no sharp wall"):
        s.add_geometry(DISC, offset=(40, 32), method="ibm", porosity=0.4, permeability=5.0,
                       velocity=(0.01, 0))
    z = s.add_geometry(DISC, offset=(66.3, 32.4), porosity=0.5, permeability=5.0, velocity=(0.05, 0.0))
    with pytest.raises(RuntimeError, match="must lie inside level 1"):
        s.run(400)  # it leaves the blocks of its level
    with pytest.raises(RuntimeError, match="not written to a checkpoint"):
        s.save_checkpoint("never_written.lfc")


# ---- adaptive refinement: the blocks go with the shape --------------------------------------------

def adaptive(max_level=1, every=16):
    s = lattiflow.Solver((96, 64), tau=0.8, device="cpu", refine=[])
    s.set_adaptive_refinement(vorticity=50.0, velocity=0.05, max_level=max_level, every=every)
    return s


@pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")
@pytest.mark.parametrize("direction", [1, -1])
def test_the_blocks_go_with_a_porous_shape_round_a_periodic_axis(direction):
    # more than three times round x; the force stays that of the same run with fixed blocks
    U = 0.08 * direction
    s = adaptive()
    z = s.add_geometry(DISC, offset=(40.3, 32.4), porosity=0.5, permeability=5.0, velocity=(U, 0.0))
    fixed = refined([((0, 8), (96, 56), 1)])
    zf = fixed.add_geometry(DISC, offset=(40.3, 32.4), porosity=0.5, permeability=5.0, velocity=(U, 0.0))
    f = []
    for _ in range(40):
        s.run(100)
        fixed.run(100)
        f.append((s.boundary_force(z)[0][0], fixed.boundary_force(zf)[0][0]))
        assert s.body_level(z) == 1
    f = np.array(f)
    assert abs(s.body_displacement(z)[0]) > 3.3 * 96
    assert abs(f[:, 1]).min() > 1e-3
    assert abs(f[:, 0] / f[:, 1] - 1).max() < 0.03


@pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")
def test_a_porous_shape_on_springs_with_adaptive_refinement():
    out = []
    for follow in (False, True):
        s = adaptive(every=8) if follow else refined(BOX)
        s.set_uniform(1.0, (0.03, 0.0))
        z = s.add_geometry(DISC, offset=(40.3, 32.4), porosity=0.7, permeability=0.5,
                           spring=dict(mass_ratio=2.0, stiffness=0.02, dof="xy"))
        s.run(200)
        out.append(s.body_history(z)["displacement"][:, 0])
    assert np.isfinite(out[1]).all() and out[0].max() > 0.5
    assert abs(out[1] - out[0]).max() < 0.05 * abs(out[0]).max()

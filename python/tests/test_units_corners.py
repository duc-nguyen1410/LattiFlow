"""The corner cells (3D: edge cells) where two faces of a lattiflow.Simulation meet: an inlet or
outlet has those that it shares with a free-slip face, a wall those that it shares with an inlet or
outlet (docs/boundaries/boundary-guide.md, section 9)."""
import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
BOX = [((0.0, 0.0), (0.5, 0.5), 1)]                      # finer cells in a corner of the inlet
GRIDS = {"2D": {}, "2D refined": dict(refine=BOX), "3D": dict(lattice="D3Q27", cells=8)}


def channel(side="free_slip", outlet="pressure_extrapolated", grid="2D", device="cpu", **side_options):
    """Uniform inflow u = 1 along x, an outlet, and the same kind of face on all sides."""
    dim = int(grid[0])
    sim = lf.Simulation((2.0,) + (1.0,) * (dim - 1), ref_length=1.0, ref_velocity=1.0,
                        viscosity=0.05, density=1.0, periodic=(False,) * dim, device=device,
                        **{"cells": 16, **GRIDS[grid]})
    for face in [axis + end for axis in "yz"[:dim - 1] for end in "-+"]:
        sim.set_boundary(face, side, **side_options)
    sim.set_boundary("x-", "velocity", velocity=(1.0,) + (0.0,) * (dim - 1))
    sim.set_boundary("x+", outlet)
    return sim


def error_of_the_stream(sim, steps=400):
    """Start from the uniform stream, the exact solution; largest error in any cell."""
    exact = np.eye(sim.dim)[0]
    sim.set_velocity(tuple(exact))
    sim.run(steps=steps)
    return np.abs(sim.velocity() - exact.reshape((-1,) + (1,) * sim.dim)).max()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("outlet", ["pressure", "pressure_extrapolated", "outflow", "zero_gradient"])
@pytest.mark.parametrize("grid", GRIDS)
def test_uniform_stream_between_free_slip_sides(grid, outlet, device):
    # measured 1.4e-15 to 5.9e-14; 0.18 to 0.58 when the free-slip faces had the corners
    assert error_of_the_stream(channel("free_slip", outlet, grid, device)) < 1e-12


@pytest.mark.parametrize("outlet", ["pressure", "outflow"])
@pytest.mark.parametrize("refined", [False, True])
def test_half_a_channel_with_a_free_slip_middle_is_the_whole_channel(refined, outlet):
    """Developing flow between two walls. (The outlets that extrapolate differ by some 1e-5: beside
    the free-slip face they take the fluid cell itself, not its mirror image.)"""
    def velocity(height, top, boxes):
        sim = lf.Simulation((4.0, height), ref_length=1.0, cells=16, ref_velocity=1.0, viscosity=0.02,
                            periodic=(False, False), refine=boxes if refined else None, device="cpu")
        sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0))
        sim.set_boundary("x+", outlet)
        sim.set_boundary("y+", top)
        sim.set_velocity((1.0, 0.0))
        sim.run(steps=600)
        return sim.velocity()

    box = ((1.0, 0.0), (2.0, 0.4), 1)                    # finer cells at the wall
    half = velocity(1.0, "free_slip", [box])
    whole = velocity(2.0, "wall", [box, ((1.0, 1.6), (2.0, 2.0), 1)])
    assert 1.15 < half[0].max() < 1.35                   # the stream speeds up in the middle
    assert np.abs(half - whole[:, :, :half.shape[2]]).max() < 1e-12      # measured 2e-14


@pytest.mark.parametrize("refine", [None, BOX])
@pytest.mark.parametrize("side, holder", [("free_slip", "x-"), ("wall", "y-"), ("partial_slip", "y-")])
def test_corner_of_an_inlet(side, holder, refine):
    kinds = {"x-": "velocity", "y-": side}
    for order in ("x-", "y-"), ("y-", "x-"):
        sim = lf.Simulation((2.0, 1.0), ref_length=1.0, cells=16, ref_velocity=1.0, viscosity=0.05,
                            periodic=(False, False), refine=refine, device="cpu")
        ids = {face: sim.set_boundary(face, kinds[face]) for face in order}
        i, j = (int(o) - 1 for o in sim.origin)          # the last cells outside the fluid
        g = sim.solver.geometry
        assert (g[i, j], g[i, j + 1], g[i + 1, j]) == (ids[holder], ids["x-"], ids["y-"])


def test_edges_in_3d():
    sim = lf.Simulation((1.0, 1.0, 1.0), ref_length=1.0, cells=4, ref_velocity=1.0, viscosity=0.05,
                        periodic=(False,) * 3, device="cpu")
    slip, wall = sim.set_boundary("z-", "free_slip"), sim.set_boundary("y-", "wall")
    wind = sim.set_boundary("z+", "free_slip", stress=(0.1, 0.0))
    inlet = sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0, 0.0))
    g = sim.solver.geometry
    assert (g[0, 1:-1, 0] == inlet).all()                # inlet and free slip
    assert (g[0, 0, 1:-1] == wall).all()                 # inlet and wall
    assert (g[1:-1, 0, 0] == slip).all()                 # wall and free slip: the later axis
    assert (g[0, 1:-1, -1] == wind).all()                # inlet and a face with a wind stress


def test_sides_change_between_wall_and_free_slip_during_a_run():
    sim = channel("wall")
    sim.run(steps=5)
    for side in ("free_slip", "wall", "free_slip"):
        sim.set_boundary("y-", side), sim.set_boundary("y+", side)
        np.testing.assert_array_equal(sim.solver.geometry, channel(side).solver.geometry)
        sim.run(steps=5)
    assert error_of_the_stream(sim) < 1e-12


def test_a_refined_grid_keeps_its_corners_after_the_first_step():
    for side, other in ("wall", "free_slip"), ("free_slip", "wall"):
        sim = channel(side, grid="2D refined")
        sim.set_boundary("y+", other)                    # before the first step it can change
        sim.set_boundary("y+", side)
        sim.run(steps=1)
        for face, kind in ("y-", other), ("x+", "wall"):
            with pytest.raises(RuntimeError, match=f"making face {face[0]}.* '{kind}' now would mark "
                                                   "some of them anew: set the faces before the"):
                sim.set_boundary(face, kind)
    # no inlet or outlet beside the face: no cell changes its owner
    sim = lf.Simulation((2.0, 1.0), ref_length=1.0, cells=16, ref_velocity=1.0, viscosity=0.05,
                        periodic=(True, False), refine=BOX, device="cpu")
    sim.set_boundary("y-", "wall", velocity=(1.0, 0.0))
    sim.set_boundary("y+", "wall")
    sim.run(steps=1)
    sim.set_boundary("y+", "free_slip")
    assert error_of_the_stream(sim) < 1e-12              # carried by the lower wall alone

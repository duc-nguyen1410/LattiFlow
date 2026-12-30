"""Blocks that change during a run with porous zones (add_porous, add_geometry(shape, porosity=...)).

A porous zone stays on one level, as on a fixed refined grid. A porous shape is treated like a body
at rest: the blocks at the shape are on the finest level from the start and stay there. The blocks of
a zone that the geometry function marks keep the level that they have at the start. The rule of the
vorticity decides about all other blocks."""

import numpy as np
import pytest

import lattiflow as lf
from test_follow import NX, NY, U, channel, vortex
from test_refined_rebuild_force import DEVICES, rebuild

PLUG = dict(porosity=0.6, permeability=20.0)
AT_SHAPE = (slice(4 * 18, 4 * 30), slice(4 * 26, 4 * 38))  # cells of level 2 around the shape


def with_shape(device, boxes=(), follow=(0.05, 2, 20), **kw):
    """The channel of test_follow.py with a porous cylinder in it."""
    s, _ = channel(device, follow=follow, boxes=boxes, **kw)
    zone = s.add_geometry(lf.circle(centre=(24, 32), radius=4), **PLUG)
    s.set_uniform(1.0, (U, 0.0))
    return s, zone


@pytest.mark.parametrize("device", DEVICES)
def test_a_porous_shape_and_its_wake(device, tmp_path):
    """The finest level is around the shape all the time, and the other blocks follow the flow
    behind it. New blocks change neither the mass nor the flow in the zone: the same step with and
    without them."""
    s, zone = with_shape(device)
    inside = s._cell_ids() == zone
    assert zone >= 128 and inside.any() and (s.level_map(2)[AT_SHAPE] == 2).all()
    cells, changed, worst = [s.num_cells], 0, 0.0
    for _ in range(20):
        s.run(19)
        s.save_checkpoint(tmp_path / "flow")
        before = s.blocks
        s.run(1)  # the last one before a check
        assert (s.level_map(2)[AT_SHAPE] == 2).all()
        cells.append(s.num_cells)
        if s.blocks != before:
            changed += 1
            same = with_shape(device)[0]
            same.load_checkpoint(tmp_path / "flow")
            assert same.blocks == before
            same._c.set_adaptive_refinement(0.05, U, 10**6, 2)  # no check in this step
            same.run(1)
            assert same.blocks == before
            assert s.mass() == pytest.approx(same.mass(), rel=1e-14)
            worst = np.maximum(worst, np.abs(s.velocity(2) - same.velocity(2))[:, inside].max())
    print(f"cells {cells}, changes {changed}; largest difference of the velocity in the zone between the step "
          f"with new blocks and the step without: {worst:.1e}")
    assert changed > 0 and cells[-1] > cells[0]
    assert np.isfinite(s.velocity()).all()
    assert worst < 1e-12  # measured on a CPU: 0, the blocks of the zone are not touched


@pytest.mark.parametrize("device", DEVICES)
def test_flow_through_a_porous_shape(device):
    """The flow through and around the porous cylinder with the levels that follow it, against the
    finest level everywhere and against level 0 everywhere at the same time."""
    steps = 600
    fine = with_shape(device, boxes=[((0, 0), (NX, NY), 2)], follow=(0.05, 2, 10**6))[0]
    coarse = lf.Solver((NX, NY), tau=0.52, device=device, refine=[])
    side, inlet = coarse.add_boundary("free_slip"), coarse.add_boundary("velocity", velocity=(U, 0.0))
    outlet = coarse.add_boundary("pressure")
    coarse.geometry = lambda x, y: np.where(x < 1, inlet, np.where(x > NX - 1, outlet,
                                                                 np.where((y < 1) | (y > NY - 1), side, 0)))
    coarse.add_geometry(lf.circle(centre=(24, 32), radius=4), **PLUG)
    coarse.set_uniform(1.0, (U, 0.0))
    s, zone = with_shape(device)
    for run in (fine, coarse, s):
        run.run(steps)
    reference = fine.velocity(0)
    errors = [np.abs(run.velocity(0) - reference).max() / U for run in (coarse, s)]
    through = [run.velocity(0)[0][20:28, 28:36].mean() / U for run in (fine, coarse, s)]
    report = s._c.adaptive_report()
    print(f"levels {np.bincount(s.level_map(2).ravel(), minlength=3)}, changes {report['changes']}; velocity along "
          f"x around the centre of the zone over U: finest level everywhere {through[0]:.4f}, level 0 "
          f"{through[1]:.4f}, levels that follow {through[2]:.4f}; largest difference from the finest level "
          f"everywhere: level 0 {errors[0]:.2e} U, levels that follow {errors[1]:.2e} U")
    assert through[0] < 0.9  # the zone slows the flow
    assert errors[1] < 0.2 * errors[0]  # measured on a CPU: 1.1e-3 U against 6.0e-2 U of level 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("own", [1, 2, 3])
def test_a_porous_shape_with_its_own_level(device, own):
    """``max_level`` of the shape below, equal to and above the one of the rule (2): the shape lies on its
    level all the time, and the flow in it is that of a box of this level around it that stays."""
    circle, n = lf.circle(centre=(24, 32), radius=4), 2 ** max(own, 2)
    at = (slice(n * 21, n * 27), slice(n * 29, n * 35))  # inside the shape (blocks of level 3 are 2 cells wide)
    s, _ = channel(device)
    zone = s.add_geometry(circle, max_level=own, **PLUG)
    fixed, _ = channel(device, follow=(0.05, 2, 10**6), boxes=[((16, 24), (32, 40), own)])
    fixed.add_geometry(circle, max_level=own, **PLUG)
    for run in (s, fixed):
        run.set_uniform(1.0, (U, 0.0))
    inside = s._cell_ids() == zone
    for _ in range(15):
        s.run(20)
        assert (s.level_map(max(own, 2))[at] == own).all()
    fixed.run(300)
    report = s._c.adaptive_report()
    difference = np.abs(s.velocity() - fixed.velocity())[:, inside].max() / U
    print(f"level of the shape {own}: levels {np.bincount(s.level_map(3).ravel(), minlength=4)}, changes "
          f"{report['changes']}; largest difference of the velocity in the zone from a box of this level that stays: "
          f"{difference:.2e} U")
    assert report["changes"] > 0 and np.isfinite(s.velocity()).all()
    assert difference < 1e-3  # measured on a CPU: 8.4e-5, 3.0e-5 and 4.4e-5 U for the levels 1, 2 and 3


@pytest.mark.parametrize("device", DEVICES)
def test_a_porous_shape_beside_a_wall_with_another_level(device):
    """A porous cylinder of level 1 and a solid one of level 2 in the same stream: each keeps its level
    while the blocks behind them follow the flow."""
    s, _ = channel(device)
    zone = s.add_geometry(lf.circle(centre=(24, 16), radius=3), max_level=1, **PLUG)
    s.add_geometry(lf.circle(centre=(24, 48), radius=3), method="staircase", max_level=2)
    s.set_uniform(1.0, (U, 0.0))
    porous, wall = (slice(4 * 20, 4 * 28), slice(4 * 12, 4 * 20)), (slice(4 * 20, 4 * 28), slice(4 * 44, 4 * 52))
    mass = s.mass()
    for _ in range(15):
        s.run(20)
        levels = s.level_map(2)
        assert (levels[porous] == 1).all() and (levels[wall] == 2).all()
    report = s._c.adaptive_report()
    print(f"levels {np.bincount(s.level_map(2).ravel(), minlength=3)}, changes {report['changes']}; the mass changed "
          f"by {s.mass() / mass - 1:+.1e} of it (inlet and outlet)")
    assert report["changes"] > 0 and np.isfinite(s.velocity()).all()
    assert s._cell_ids().max() == zone or (s._cell_ids() == zone).any()


def patch(zone):
    """A porous square, marked by the geometry function."""
    return lambda x, y: np.where((abs(x - 56) < 6) & (abs(y - 20) < 6), zone, 0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("level", [0, 1])
def test_a_zone_of_the_geometry_function_keeps_its_level(device, level):
    """A vortex goes over a porous square that the geometry function marks. Its blocks, and those
    beside them, keep the level of the start: level 0, or the one of ``refine_near``."""
    s = lf.Solver((NX, NY), tau=0.52, device=device, refine=[])
    zone = s.add_porous(**PLUG)
    s.geometry = patch(zone)
    if level:
        s.build(refine_near={zone: level})
    s.set_adaptive_refinement(vorticity=0.05, velocity=U, max_level=2, every=16)
    s.set_fields(1.0, lambda x, y: vortex(x, y, centre=(40.0, 22.0)))
    at_zone = (slice(4 * 50, 4 * 62), slice(4 * 14, 4 * 26))
    seen = set()
    for _ in range(12):
        s.run(40)
        assert (s.level_map(2)[at_zone] == level).all()
        seen.add(int(s.level_map().max()))
    report = s._c.adaptive_report()
    print(f"levels {np.bincount(s.level_map(2).ravel(), minlength=3)}, changes {report['changes']}, "
          f"finest level seen {max(seen)}")
    assert report["changes"] > 0 and max(seen) == 2
    assert np.isfinite(s.velocity()).all()


def test_a_zone_whose_blocks_would_change_is_named():
    """Without the layer of Python that holds the blocks: boxes that make the cells of a zone anew
    are refused, with the number of the zone, and the run goes on with the blocks it has."""
    s = lf.Solver((NX, NY), tau=0.52, device="cpu", refine=[((32, 0), (64, 32), 1)])
    zone = s.add_porous(**PLUG)
    s.geometry = patch(zone)
    s.set_fields(1.0, lambda x, y: vortex(x, y, centre=(40.0, 22.0)))
    s.run(2)
    before = s.blocks
    with pytest.raises(RuntimeError, match=f"porous zone {zone}"):
        rebuild(s, [((32, 0), (64, 32), 2)])
    assert s.blocks == before
    assert rebuild(s, [((32, 0), (64, 32), 1), ((0, 32), (32, 64), 1)])["changed"]  # other blocks may change
    s.run(2)
    assert np.isfinite(s.velocity()).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("units", ["SI", "dimensionless"])
def test_simulation(device, units):
    """A porous cylinder in a channel with the calls of a fixed refined grid: the finest level is at
    the shape, the rest follows the flow; against the finest level everywhere."""
    d, u, nu, rho = (0.01, 0.2, 2e-5, 1.2) if units == "SI" else (1.0, 1.0, 1 / 100, 1.0)

    def make(refine):
        sim = lf.Simulation(x=(0.0, 12 * d), y=(0.0, 8 * d), ref_length=d, cells=8, ref_velocity=u, viscosity=nu,
                            density=rho, periodic=(False, False), device=device, refine=refine)
        sim.set_boundary("x-", "velocity", velocity=(u, 0.0))
        sim.set_boundary("x+", "pressure")
        sim.set_boundary("y-", "free_slip")
        sim.set_boundary("y+", "free_slip")
        zone = sim.add_geometry(lf.circle(centre=(3 * d, 4 * d), radius=0.5 * d), porosity=0.6,
                                permeability=(0.2 * d) ** 2)
        sim.set_velocity((u, 0.0))
        return sim, zone

    (sim, zone), (fixed, _) = make([]), make([((0.0, 0.0), (12 * d, 8 * d), 2)])
    sim.set_adaptive_refinement(vorticity=0.05, max_level=2, every=20 * sim.units.dt)
    at_shape = sim.solver._cell_ids() == zone
    assert at_shape.any() and (sim.solver.level_map(2)[at_shape] == 2).all()
    for run in (sim, fixed):
        run.run(steps=400)
    assert (sim.solver.level_map(2)[at_shape] == 2).all()
    report = sim.solver._c.adaptive_report()
    difference = np.abs(sim.velocity() - fixed.velocity()).max() / u
    print(f"levels {np.bincount(sim.solver.level_map(2).ravel(), minlength=3)}, changes {report['changes']}; "
          f"largest difference of the velocity from the finest level everywhere {difference:.2e} u")
    assert np.isfinite(sim.velocity()).all()
    assert difference < 0.02  # measured on a CPU: 3.8e-3 u

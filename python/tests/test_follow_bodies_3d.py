"""Adaptive refinement with immersed bodies in 3D: the blocks around a sphere are on its level and go with
it. What does not depend on the dimension (levels of the shapes, boxes, refused inputs) is in
test_follow_bodies.py."""
import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
SHAPE = (48, 32, 32)
U = 0.05
pytestmark = pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")


def box(device="cpu", follow=(1.0, 1, 16), shape=SHAPE, **kw):
    """Fluid at rest between periodic sides. ``follow``: vorticity, max_level, every."""
    s = lf.Solver(shape, tau=0.52, device=device, refine=[], **kw)
    s.set_adaptive_refinement(vorticity=follow[0], velocity=U, max_level=follow[1], every=follow[2])
    return s


def levels_at(s, centre, half):
    """The levels of the blocks in the cube of half width ``half`` (level-0 cells) around ``centre``."""
    n = 2 ** (s.num_levels - 1)
    lo = [int(np.floor((c - half) * n)) for c in centre]
    hi = [int(np.ceil((c + half) * n)) for c in centre]
    return np.unique(s.level_map()[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]).tolist()


@pytest.mark.parametrize("device", DEVICES)
def test_the_blocks_go_with_a_sphere(device):
    """A sphere goes 4 diameters through fluid at rest, along a line that is on no axis. Nothing but the body
    is given: the finest level is around it all the time and the blocks behind it are coarse again."""
    s = box(device)
    start, radius = np.array((12.0, 13.0, 16.0)), 3.0
    body = s.add_geometry(lf.sphere(start, radius, 3), method="ibm", velocity=(U, 0.25 * U, 0.0))
    assert levels_at(s, start, radius + 1) == [1] and s.body_level(body) == 1
    assert s.level_map().min() == 0
    mass, cells = s.mass(), [s.num_cells]
    for k in range(1, 7):
        s.run(80)
        centre = s.body_position(body)
        assert centre == pytest.approx(start + 80 * k * np.array((U, 0.25 * U, 0.0)), abs=1e-9)
        assert levels_at(s, centre, radius + 1) == [1]
        cells.append(s.num_cells)
    print("cells", cells, "mass", s.mass() / mass - 1, s._c.adaptive_report())
    assert max(levels_at(s, start, radius)) == 0  # coarse again where it started
    assert max(cells) < 1.5 * cells[0]
    assert s.mass() == pytest.approx(mass, rel=1e-5)  # measured -1.6e-6, as in 2D (test_follow_bodies.py)
    assert np.isfinite(s.velocity()).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["prescribed", "on springs"])
def test_pieces_of_a_run_and_a_restart(device, kind, tmp_path):
    """run() in pieces and a restart from a file in the middle give the same run: the same blocks, the
    numbers to round-off (bit for bit with one thread, as test_follow_bodies.py says)."""
    def make():
        s = box(device)
        motion = dict(angular_velocity=(0.0, 0.001, 0.002)) if kind == "prescribed" else dict(
            spring=dict(mass_ratio=4.0, reduced_velocity=5.0, U=U, D=6.0, damping=0.02, dof="xyz"))
        return s, s.add_geometry(lf.sphere((14.3, 15.6, 16.2), 3.0, 3), method="ibm",
                                 velocity=(U, 0.02, -0.01), **motion)

    def state(s, body):
        return [s.populations(), s.body_position(body), *s.boundary_force(body, (14, 14, 14))]

    (once, a), (pieces, b) = make(), make()
    once.run(60)
    for n in (7, 9, 1, 15, 28):
        pieces.run(n)
    assert once.blocks == pieces.blocks
    for x, y in zip(state(once, a), state(pieces, b)):
        assert np.allclose(x, y, rtol=0, atol=1e-12)
    once.save_checkpoint(tmp_path / "flow")
    once.run(120)
    again, c = make()
    again.load_checkpoint(tmp_path / "flow")
    assert again.time_step == 60 and again.blocks == pieces.blocks
    again.run(120)
    if kind == "prescribed":  # the blocks behind the body became coarse after the file was written
        assert once.blocks != pieces.blocks
    assert once.blocks == again.blocks
    for x, y in zip(state(once, a), state(again, c)):
        assert np.allclose(x, y, rtol=0, atol=1e-12)


@pytest.mark.parametrize("method", ["ibm", "interpolated"])
def test_each_shape_has_its_level(method):
    """Two spheres with the levels 0 and 2 where the rule has 1, and nothing else given."""
    s = box(shape=(80, 32, 32))  # 5 blocks: those around the first sphere have no finer ones beside them
    a = s.add_geometry(lf.sphere((10, 16, 16), 3, 3), method=method, max_level=0)
    b = s.add_geometry(lf.sphere((56, 16, 16), 2, 3), method=method, max_level=2)
    assert s.num_levels == 3
    assert levels_at(s, (10, 16, 16), 4) == [0] and levels_at(s, (56, 16, 16), 3) == [2]
    if method == "ibm":
        assert (s.body_level(a), s.body_level(b)) == (0, 2)
    s.run(20)
    assert levels_at(s, (10, 16, 16), 4) == [0] and levels_at(s, (56, 16, 16), 3) == [2]
    assert np.isfinite(s.boundary_force(a)[0]).all() and np.isfinite(s.boundary_force(b)[0]).all()


@pytest.mark.parametrize("device", DEVICES)
def test_simulation(device):
    """A sphere that moves as a function of time, in metres and seconds."""
    sim = lf.Simulation(x=(0.0, 0.03), y=(0.0, 0.02), z=(0.0, 0.02), ref_length=0.005, cells=8,
                        ref_velocity=0.1, viscosity=1e-5, density=1000.0, device=device, refine=[])
    sim.set_adaptive_refinement(vorticity=1.0, max_level=1)
    w = 2 * np.pi * 0.1 / 0.02
    body = sim.add_geometry(lf.sphere((0.012, 0.01, 0.01), 0.002, 3),
                            velocity=lambda t: (0.0, 0.002 * w * np.cos(w * t), 0.0))
    assert sim.levels == 2 and sim.solver.body_level(body) == 1
    sim.run(steps=60)
    assert levels_at(sim.solver, sim.solver.body_position(body), 4) == [1]
    assert np.isfinite(np.array(sim.force(body))).all()

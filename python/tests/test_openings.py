"""Simulation.add_opening and Solver.mark_opening: inlets and outlets of a vessel in any direction."""
import numpy as np
import pytest

import lattiflow as lf
from test_fluid_inside import tube


def turned(points, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray(points, float) @ np.array([[c, s], [-s, c]])


def along(sim, angle, at, half=0.5, n=200, mass=False):
    """Velocity (``mass``: times density) along and across a channel through (0, 0) in the direction ``angle``,
    on a line across it."""
    t = np.array([np.cos(angle), np.sin(angle)])
    w = (np.arange(n) + 0.5) / n * 2 * half - half
    pts = at * t + np.outer(w, [-t[1], t[0]])
    x, y = sim.coordinates(level=0) if sim._refined else sim.coordinates()
    u = sim.velocity(level=0) if sim._refined else sim.velocity()
    if mass:
        u = u * (sim.density(level=0) if sim._refined else sim.density())
    h = x[1] - x[0]
    i, j = (pts[:, 0] - x[0]) / h, (pts[:, 1] - y[0]) / h
    a, b = np.floor(i).astype(int), np.floor(j).astype(int)
    f, g = i - a, j - b
    v = [(1 - f) * (1 - g) * q[a, b] + f * (1 - g) * q[a + 1, b] + (1 - f) * g * q[a, b + 1] + f * g * q[a + 1, b + 1]
         for q in u]
    return w, v[0] * t[0] + v[1] * t[1], v[1] * t[0] - v[0] * t[1]


def channel(cells, angle=0.5, refine=None, ends=1.5, length=1.5, time=12.0, method="auto", **opening):
    """A channel of width 1 in the direction ``angle``, cut at -length and +length: an inlet and a pressure outlet."""
    sim = lf.Simulation(x=(-2, 2), y=(-2, 2), periodic=(False, False), ref_length=1.0, cells=cells, ref_velocity=1.0,
                        viscosity=0.1, device="cpu", **({} if refine is None else dict(refine=refine)))
    sim.add_geometry(turned([(-ends, -0.5), (ends, -0.5), (ends, 0.5), (-ends, 0.5)], angle), fluid="inside", method=method)
    t = np.array([np.cos(angle), np.sin(angle)])
    opening = opening or dict(velocity=1.0, profile="parabolic")
    a = sim.add_opening(-length * t, t, 0.5, **opening)
    b = sim.add_opening(length * t, -3 * t, 0.6, pressure=0.0)
    sim.run(time=time)
    return sim, a, b


def error(sim, angle=0.5):
    w, u, v = along(sim, angle, 0.3)
    inner = np.abs(w) < 0.42                         # the line between cell centres is not good beside the wall
    return np.maximum(np.abs(u - 1.5 * (1 - 4 * w**2))[inner].max(), np.abs(v)[inner].max())


def test_slanted_channel():
    """The exact profile of a long channel, better with more cells, and what enters leaves."""
    coarse, fine = channel(16)[0], channel(32)[0]
    e = error(coarse), error(fine)
    assert e[1] < 0.03 and e[1] < 0.7 * e[0]
    # the mass: the volume grows by 2 % on the way, because the pressure and so the density falls
    flow = [along(fine, 0.5, x, mass=True)[1].mean() for x in (-1.0, 0.0, 1.0)]
    assert np.ptp(flow) < 0.005 and abs(flow[1] - 1) < 0.02


@pytest.mark.parametrize("method", ["auto", "staircase"])
def test_the_vessel_may_go_on_behind_the_cut(method):
    """The flow between the cuts is the same as in a vessel that ends there; behind them the fluid stays at rest."""
    a, cells = channel(16, method=method)[0], []
    for refine in (None, []):
        b = channel(16, ends=2.3, refine=refine, method=method)[0]
        cells.append(b.geometry())
        assert b.num_fluid_cells == (cells[-1] == 0).sum()
        assert abs(along(a, 0.5, 0.3)[1] - along(b, 0.5, 0.3)[1]).max() < 1e-3
        x, y = np.meshgrid((np.arange(64) + 0.5) / 16 - 2, (np.arange(64) + 0.5) / 16 - 2, indexing="ij")
        s = x * np.cos(0.5) + y * np.sin(0.5)
        behind = (np.abs(s) > 1.5 + 4.5 / 16) & (b.geometry() == 0)
        assert behind.sum() > 50
        assert np.abs(b.velocity()[:, behind]).max() < 1e-12
        assert np.ptp(b.density()[behind]) < 1e-12
    assert np.array_equal(*cells)


def test_an_opening_after_a_look_at_the_grid():
    """geometry() makes the blocks; a vessel and its openings may still come after it."""
    sim = lf.Simulation(x=(0, 2), y=(0, 2), periodic=(False, False), ref_length=1.0, cells=16, ref_velocity=1.0,
                        viscosity=0.1, device="cpu", refine=[])
    sim.geometry()
    sim.add_geometry([(0.2, 0.5), (1.8, 0.5), (1.8, 1.5), (0.2, 1.5)], fluid="inside")
    ids = [set(np.unique(sim.geometry()))]
    for x, n in ((0.5, 1), (1.5, -1)):
        sim.add_opening((x, 1.0), (n, 0), 0.5, pressure=0.0)
        ids.append(set(np.unique(sim.geometry())))
    assert ids == [{0, 2}, {0, 2, 3}, {0, 2, 3, 4}]          # 1: the walls of the box
    sim.run(steps=2)
    with pytest.raises(RuntimeError, match="after the run has started"):
        sim.add_opening((1.0, 1.0), (1, 0), 0.5, pressure=0.0)


@pytest.mark.parametrize("method", ["auto", "staircase"])
def test_force_on_a_vessel_at_rest(method):
    """The pressure at rest does not push, also with cells of two sizes at the two openings (staircase walls only: an
    interpolated wall lies inside one level). In a steady flow the force on the wall with fine cells in one half lies
    between those with coarse and with fine cells everywhere."""
    along_wall = []
    everywhere, halves = [((0, 0), (64, 32), 1)], ([((32, 0), (64, 32), 1)], [((0, 0), (32, 32), 1)])
    for refine in (None, [], everywhere, *(halves if method == "staircase" else ())):
        s = lf.Solver((64, 32), tau=0.8, device="cpu", refine=refine)
        w = s.add_geometry([(2, 8), (62, 8), (62, 24), (2, 24)], fluid="inside", method=method)
        i, o = s.add_boundary("velocity", velocity=(0, 0)), s.add_boundary("pressure")
        s.mark_opening(i, (8, 16), (1, 0), 8)
        s.mark_opening(o, (56, 16), (-1, 0), 8)
        s.run(5)
        assert max(np.abs(s.boundary_force(id)[0]).max() for id in (w, i, o)) < 1e-12
        s.update_boundary(i, velocity=(0.02, 0))
        s.run(3000)
        along_wall.append(s.boundary_force(w)[0][0])
    uniform, coarse, fine = along_wall[:3]
    assert coarse == pytest.approx(uniform, rel=1e-9)
    assert fine == pytest.approx(coarse, rel=0.05)                 # staircase: 0.0827 and 0.0855
    assert all(coarse < force < fine for force in along_wall[3:])  # staircase: 0.0828 and 0.0854


def test_blocks_give_the_same_flow():
    a, b = channel(16)[0], channel(16, refine=[])[0]
    assert np.array_equal(a.geometry(), b.geometry())
    assert np.abs(a.velocity() - b.velocity(level=0)).max() < 1e-11


def test_fine_blocks():
    """Openings and walls in cells of half the size."""
    sim = channel(16, refine=[((-2, -2), (2, 2), 1)])[0]
    assert error(sim) < 0.05


def test_a_flow_that_changes_in_time():
    """velocity=f(t): the speed in the channel follows. A pressure instead of a speed: the flow of theory."""
    speed = lambda t: 0.5 * (1 - np.cos(np.pi * t / 8))                                       # noqa: E731
    sim, _, _ = channel(16, time=4.0, velocity=speed)               # starts gently: no sound waves
    # the middle follows about 0.15 later (the way of the sound from the opening): 0.03 less while the speed grows
    assert along(sim, 0.5, 0.0)[1].mean() == pytest.approx(0.5, abs=0.04)
    sim.run(time=4.0)
    assert along(sim, 0.5, 0.0)[1].mean() == pytest.approx(1.0, rel=0.05)
    sim, _, _ = channel(16, time=20.0, pressure=3.6)               # dp = 12 nu rho u L / h^2 = 3.6 for u = 1, L = 3
    assert along(sim, 0.5, 0.0)[1].mean() == pytest.approx(1.0, rel=0.05)


def branch(refine=None):
    """A channel that splits into two at +-45 degrees, the same above and below y = 0."""
    s = np.sqrt(0.5)
    up = [(0.01, 0.5), (1.2, 1.69), (1.2 + 0.5 * s, 1.69 - 0.5 * s), (0.5, 0)]    # no side through cell centres
    shape = [(-1.5, 0.5)] + up[:1] + up[1:] + [(x, -y) for x, y in up[-2::-1]] + [(-1.5, -0.5)]
    sim = lf.Simulation(x=(-2, 2), y=(-2, 2), periodic=(False, False), ref_length=1.0, cells=24, ref_velocity=1.0,
                        viscosity=0.05, device="cpu", **({} if refine is None else dict(refine=refine)))
    sim.add_geometry(shape, fluid="inside")
    sim.add_scalar(0.05, name="drug")
    sim.add_opening((-1.5, 0), (1, 0), 0.5, velocity=lf.bio.pulse(0.5, 2.0), profile="parabolic", scalar={"drug": 1.0})
    for y in (1, -1):
        middle = np.array([1.2 + 0.25 * s, y * (1.69 - 0.25 * s)])
        sim.add_opening(middle, (-1, -y), 0.3, pressure=0.0)
    sim.run(time=9.0)
    return sim


@pytest.mark.parametrize("refine", [None, []])
def test_a_branch_splits_the_flow_in_half(refine):
    sim = branch(refine)
    u, c = sim.velocity(), sim["drug"]
    assert np.abs(u[0] - u[0][:, ::-1]).max() < 1e-10 and np.abs(u[1] + u[1][:, ::-1]).max() < 1e-10
    assert np.abs(u).max() > 0.3
    fluid = sim.geometry() == 0
    assert c[fluid].min() > 0.8 and c[fluid].max() < 1 + 1e-6      # the drug has reached both ends


def test_open_ends_of_a_mesh_are_closed_flat():
    """A tube without its two lids is the same vessel; the flow through it is that of a pipe."""
    v, t = tube(6, 4, 28, (8, 8), 48)
    lids = np.any(t >= 96, axis=1)
    runs = []
    for tri in (t, t[~lids]):
        for refine in (None, []):
            s = lf.Solver((32, 16, 16), tau=0.8, device="cpu", collision="trt", refine=refine)
            wall = s.add_geometry((v, tri), fluid="inside")
            r2 = lambda y, z: (y - 8)**2 + (z - 8)**2                                          # noqa: E731
            i = s.add_boundary("velocity", velocity=lambda x, y, z: (0.04 * np.maximum(1 - r2(y, z) / 36, 0), 0 * x, 0 * x))
            o = s.add_boundary("pressure")
            s.mark_opening(i, (4, 8, 8), (1, 0, 0), 6)
            s.mark_opening(o, (28, 8, 8), (-1, 0, 0), 9)
            s.run(800)
            runs.append((s.geometry, s.velocity() * s.density()))
            assert set(np.unique(s.geometry)) == {0, wall, i, o}
    for g, u in runs[1:]:
        assert np.array_equal(g, runs[0][0]) and np.abs(u - runs[0][1]).max() < 1e-12
    flux = runs[0][1][0][4:28].sum(axis=(1, 2)) / (0.02 * np.pi * 36)
    assert np.ptp(flux[2:-2]) < 0.01 and abs(flux.mean() - 1) < 0.03


@pytest.mark.parametrize("refine", [None, []])
def test_flow_rate(refine):
    """What the openings let in is what the mass inside grows by, in every step; it is the flow in the channel."""
    s = lf.Solver((32, 32), tau=0.8, device="cpu", refine=refine)
    s.add_geometry([(4, 8), (28, 8), (28, 24), (4, 24)], fluid="inside", method="staircase")
    i, o = s.add_boundary("velocity", velocity=(0.05, 0)), s.add_boundary("pressure", density=1.001)
    s.mark_opening(i, (4, 16), (1, 0), 8)
    s.mark_opening(o, (28, 16), (-1, 0), 8)
    fluid = None
    for steps in (3, 40, 400):
        s.run(steps)
        fluid = s.geometry == 0 if fluid is None else fluid
        enters, before = s.flow_rate(i) + s.flow_rate(o), s.density()[fluid].sum()
        assert abs(enters) > 1e-6 and s.flow_rate(i) > 0.5
        s.run(1)
        assert s.density()[fluid].sum() - before == pytest.approx(enters, abs=1e-11)
    with pytest.raises(ValueError, match="not a velocity or pressure"):
        s.flow_rate(s.add_boundary("outflow"))
    with pytest.raises(ValueError, match="not a registered"):
        s.flow_rate(200)


@pytest.mark.parametrize("refine", [None, [], [((-2, -2), (2, 2), 1)]])
def test_flow_rate_of_a_simulation(refine):
    """In m2/s, on every level: the speed times the width at the inlet, and nearly as much leaves at the outlet."""
    sim, i, o = channel(16, refine=refine)
    q = sim.flow_rate(i)
    assert q == pytest.approx(1.0, rel=0.01)
    lost = 1 + sim.flow_rate(o) / q                  # at the walls: they are at their exact place, not steps
    assert 0 <= lost < (0.002 if refine else 0.006)
    assert along(sim, 0.5, 0.0, mass=True)[1].mean() == pytest.approx(q, rel=0.02)


def test_stress_on_a_curved_wall():
    """Poiseuille flow in a slanted channel and in a pipe, water and blood: the stress is that of the pressure drop."""
    t = np.array([np.cos(0.5), np.sin(0.5)])
    for refine in (None, [((-2, -2), (2, 2), 1)]):
        sim, inlet, _ = channel(32 if refine is None else 16, refine=refine)
        s = sim.surface_shear_stress(inlet - 1)                                # the shape came just before
        assert s["area"] == pytest.approx([3, 1, 3, 1]) and s["position"][0] == pytest.approx([0.5 * t[1], -0.5 * t[0]])
        for k in (0, 2):
            assert s["stress"][k] == pytest.approx(6 * 0.1 * t, abs=0.03)      # 6 nu rho u / h
        assert np.isnan(s["stress"][1::2]).all()                               # the two ends are openings
    with pytest.raises(ValueError, match="shape at rest"):
        sim.surface_shear_stress(inlet)


def test_stress_in_a_pipe_of_blood():
    """Half the pressure drop per length times the radius, whatever the viscosity law is."""
    nu = lambda shear_rate: 0.02 + 0.1 / (1 + 0.5 * shear_rate)                                # noqa: E731
    v, t = tube(0.5, -1.5, 1.5, (0, 0), 48)
    sim = lf.Simulation(x=(-1.5, 1.5), y=(-0.75, 0.75), z=(-0.75, 0.75), periodic=(True, False, False), ref_length=1.0,
                        cells=16, ref_velocity=1.0, viscosity=0.05, device="cpu")
    wall = sim.add_geometry((v, t), fluid="inside")
    sim.set_viscosity(nu)
    sim.set_body_force((0.4, 0.0, 0.0))
    sim.run(time=20.0)
    s = sim.surface_shear_stress(wall)
    side = np.abs(s["position"][:, 0]) < 1.4
    assert s["stress"][side, 0] == pytest.approx(0.4 * 0.5 / 2, rel=0.08)
    assert np.abs(s["stress"][side, 1:]).max() < 0.003


def test_stress_in_a_pipe_that_beats():
    """Womersley's exact solution for the force 0.4 (1 + cos(w t)): the mean, the size and the delay of the stress."""
    R, nu, w = 0.5, 0.05, 2.8                                                                 # layer: 3 cells
    v, t = tube(R, -1.0, 1.0, (0, 0), 48)
    sim = lf.Simulation(x=(-1.0, 1.0), y=(-0.75, 0.75), z=(-0.75, 0.75), periodic=(True, False, False), ref_length=1.0,
                        cells=16, ref_velocity=1.0, viscosity=nu, device="cpu")
    wall = sim.add_geometry((v, t), fluid="inside")
    sim.set_body_force(acceleration=lambda t: (0.4 * (1 + np.cos(w * t)), 0.0, 0.0))
    sim.run(time=8.0)
    times, mean = [], []
    for _ in range(12):
        sim.run(time=2 * np.pi / w / 12)
        s = sim.surface_shear_stress(wall)
        side = np.abs(s["position"][:, 0]) < 0.9
        times.append(sim.time)
        mean.append(np.average(s["stress"][side, 0], weights=s["area"][side]))
    times = np.array(times)
    fit = np.linalg.lstsq(np.stack([np.ones(12), np.cos(w * times), np.sin(w * times)], axis=1), mean, rcond=None)[0]
    z = R * np.sqrt(w / nu) * np.exp(0.75j * np.pi)
    k = np.cumprod(np.concatenate([[1.0], (-z**2 / 4) / np.arange(1, 40)]))                    # (-z^2/4)^n / n!
    f = np.cumprod(np.concatenate([[1.0], 1.0 / np.arange(1, 40)]))                           # 1 / n!
    j0, j1 = (k * f).sum(), z / 2 * (k * f / np.arange(1, 41)).sum()
    exact = -nu * 0.4 / (1j * w) * z / R * j1 / j0                                            # times exp(i w t)
    beat = fit[1] - 1j * fit[2]
    assert fit[0] == pytest.approx(0.4 * R / 2, rel=0.03)
    assert abs(beat) == pytest.approx(abs(exact), rel=0.03)
    assert abs(np.degrees(np.angle(beat / exact))) < 5


def vessel(refine=None):
    s = lf.Solver((32, 32), device="cpu", refine=refine)
    s.add_geometry([(4, 8), (28, 8), (28, 24), (4, 24)], fluid="inside")
    return s


@pytest.mark.parametrize("refine", [None, []])
def test_errors(refine):
    s = lf.Solver((32, 32), device="cpu", refine=refine)
    id = s.add_boundary("pressure")
    with pytest.raises(RuntimeError, match="cut into a vessel"):
        s.mark_opening(id, (4, 16), (1, 0), 8)
    for centre, normal, radius, message in (((4, 16), (-1, 0), 8, "no fluid in front"), ((16, 2), (0, 1), 2, "no fluid in front"),
                                            ((4, 16), (0, 0), 8, "normal"), ((4, 16), (1, 0), 0, "radius")):
        s = vessel(refine)
        with pytest.raises(ValueError, match=message):
            s.mark_opening(s.add_boundary("pressure"), centre, normal, radius)
            s.run(1)
    s = vessel(refine)
    with pytest.raises(ValueError, match="1..255"):
        s.mark_opening(s.add_boundary("pressure") + 256, (4, 16), (1, 0), 8)


def test_errors_of_add_opening():
    sim = lf.Simulation(x=(0, 2), y=(0, 2), periodic=(False, False), ref_length=1.0, cells=16, ref_velocity=1.0,
                        viscosity=0.1, device="cpu")
    with pytest.raises(RuntimeError, match="cut into a vessel"):
        sim.add_opening((0.5, 1), (1, 0), 0.5, pressure=0.0)
    sim.add_geometry([(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)], fluid="inside")
    for more, message in ((dict(), "velocity"), (dict(velocity=1.0, pressure=0.0), "one of them"),
                          (dict(velocity=1.0, profile="round"), "parabolic"), (dict(pressure=0.0, profile="parabolic"), "velocity"),
                          (dict(velocity=1.0, radius=-1), "radius")):
        with pytest.raises(ValueError, match=message):
            sim.add_opening((0.5, 1), (1, 0), **{"radius": 0.5, **more})

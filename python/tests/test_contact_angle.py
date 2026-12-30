"""Contact angle of two fluids at a wall (add_boundary(contact_angle=), docs/multiphase-guide.md)."""
import numpy as np
import pytest

import lattiflow as lf

W = 4.0


def on_a_wall(shape, angles, ratio=1.0, scheme="lattice", **options):
    """Two fluids between walls at the first and the last cell of the last axis."""
    s = lf.Solver(shape, device="cpu", precision="double", **options)
    ids = np.zeros(shape, np.uint8)
    for side, angle in zip((0, -1), angles):
        ids[..., side] = s.add_boundary("wall", contact_angle=angle)
    s.geometry = ids
    s.add_phase_field(1.0, ratio, 0.1, 0.1, 0.02 * ratio, W, 0.1, scheme)
    return s


def drop(shape, angle, radius, steps, ratio=1.0, scheme="lattice", first=90):
    """A drop on the lower wall, as large as half a disc (3D: half a ball) of this radius. It starts as the part
    of a circle (ball) with the angle ``first``."""
    s = on_a_wall(shape, (angle, 90), ratio, scheme)
    x, t = np.indices(shape) + 0.5, np.radians(first)
    c = np.cos(t)
    R = radius * (np.sqrt(np.pi / 2 / (t - np.sin(t) * c)) if len(shape) == 2 else
                  np.cbrt(2 / ((2 + c) * (1 - c) ** 2)))
    r = np.sqrt(sum((x[a] - shape[a] / 2) ** 2 for a in range(len(shape) - 1)) + (x[-1] - 1 + R * c) ** 2)
    s.set_phase(0.5 + 0.5 * np.tanh(2 * (R - r) / W))
    start = s.phase().sum()
    s.run(steps)
    assert s.phase().sum() == pytest.approx(start, rel=1e-11)
    return s


def measured_angle(phi):
    """From a circle through the line phi = 1/2, without the three cells beside the wall."""
    points = []
    for a, first in ((0, 0), (1, 3)):  # crossings along x and along the height
        f = np.moveaxis(phi[:, 1:-1], a, 0) - 0.5
        i, j = np.nonzero(f[:-1] * f[1:] < 0)
        cut = i + 0.5 + f[i, j] / (f[i, j] - f[i + 1, j])
        p = np.stack((cut, j + 0.5) if a == 0 else (j + 0.5, cut))
        points.append(p[:, p[1] > 3])
    p = np.concatenate(points, axis=1)
    x, y, c = np.linalg.lstsq(np.c_[2 * p.T, np.ones(p.shape[1])], (p**2).sum(0), rcond=None)[0]
    return np.degrees(np.arccos(-y / np.sqrt(c + x * x + y * y)))


@pytest.mark.parametrize("scheme", ["lattice", "weno5"])
@pytest.mark.parametrize("angle", [30, 60, 90, 120, 150])
def test_a_drop_takes_the_angle(angle, scheme):
    """From both sides, so that no drop passes that is still on its way."""
    for first in (angle - 3, angle + 3):
        s = drop((128, 44), angle, 18, 16000, scheme=scheme, first=first)
        assert measured_angle(s.phase()) == pytest.approx(angle, abs=0.3 if angle == 90 else 2)


@pytest.mark.parametrize("scheme", ["lattice", "weno5"])
def test_a_drop_takes_the_angle_in_3d(scheme):
    s = drop((64, 64, 26), 60, 14, 6000, scheme=scheme)
    assert measured_angle((s.phase()[:, 31] + s.phase()[:, 32]) / 2) == pytest.approx(60, abs=2)


@pytest.mark.parametrize("scheme", ["lattice", "weno5"])
def test_a_drop_a_thousand_times_heavier(scheme):
    s = drop((128, 44), 60, 18, 40000, ratio=1000.0, scheme=scheme)
    assert measured_angle(s.phase()) == pytest.approx(60, abs=2)


def test_90_degrees_is_the_wall_without_an_angle():
    phase = {}
    for given in ({}, {"contact_angle": 90}, {"contact_angle": 89}):
        s = lf.Solver((40, 24), device="cpu", precision="double")
        ids = np.zeros(s.shape, np.uint8)
        ids[:, [0, -1]] = s.add_boundary("wall", **given)
        s.geometry = ids
        s.add_phase_field(1.0, 10.0, 0.1, 0.1, 0.02, W, 0.1)
        x, y = np.indices(s.shape) + 0.5
        s.set_phase(0.5 + 0.5 * np.tanh(2 * (8 - np.hypot(x - 20, y - 1)) / W))
        s.run(200)
        phase[given.get("contact_angle")] = s.phase()
    np.testing.assert_array_equal(phase[None], phase[90])
    assert np.abs(phase[None] - phase[89]).max() > 1e-4


def test_the_angle_of_each_wall():
    """A column of the heavy fluid between two walls: its edge leans by the angles of both walls."""
    s = on_a_wall((96, 26), (60, 120))
    x = np.indices(s.shape)[0] + 0.5
    s.set_phase(0.5 + 0.5 * np.tanh(2 * (24 - np.abs(x - 48)) / W))
    s.run(12000)
    f = s.phase()[48:, 1:-1] - 0.5
    j = np.arange(f.shape[1])
    i = (f > 0).sum(0) - 1
    edge = i + f[i, j] / (f[i, j] - f[i + 1, j])     # where phi = 1/2, for each height
    slope = np.polyfit(j[4:-4], edge[4:-4], 1)[0]     # 60 and 120 fit one straight line
    assert np.degrees(np.arctan2(1, -slope)) == pytest.approx(60, abs=2)


def test_a_staircase_body_and_a_change_during_the_run():
    s = lf.Solver((64, 48), device="cpu", precision="double")
    box = [(12.0, 0.0), (52.0, 0.0), (52.0, 10.0), (12.0, 10.0)]
    body = s.add_geometry(box, method="staircase", contact_angle=60)
    s.add_phase_field(1.0, 1.0, 0.1, 0.1, 0.02, W, 0.1)
    x, y = np.indices(s.shape) + 0.5
    s.set_phase(0.5 + 0.5 * np.tanh(2 * (12 - np.hypot(x - 32, y - 10)) / W))

    def width():
        return (s.phase()[:, 10] > 0.5).sum()

    s.run(4000)
    wide = width()
    s.update_boundary(body, contact_angle=120)
    s.run(4000)
    assert wide > 26 > 22 > width()                   # 24 at the start


@pytest.mark.parametrize("angle", [60, 120])
def test_a_refined_grid(angle):
    """The fine cells everywhere, below the middle, and around the interface alone (they go with it)."""
    def start(x, y):
        return 0.5 + 0.5 * np.tanh(4 * (9 - np.hypot(x - 32, y - 1)) / W)

    phases = []
    for refine in ([((0, 0), (64, 32), 1)], [((0, 0), (64, 16), 1)], []):
        s = lf.Solver((64, 32), device="cpu", precision="double", refine=refine)
        lower, upper = s.add_boundary("wall", contact_angle=angle), s.add_boundary("wall")
        s.geometry = lambda x, y, a=lower, b=upper: np.where(y < 1, a, np.where(y > 31, b, 0))
        s.add_phase_field(1.0, 1.0, 0.05, 0.05, 0.01, W, 0.05)
        if not refine:
            s.set_adaptive_refinement(max_level=1, every=8)
        s.set_phase(start)
        s.run(8000)
        phases.append(s.phase())
        assert measured_angle(phases[-1][:, 1:-1]) == pytest.approx(angle, abs=2)
    np.testing.assert_allclose(phases[1], phases[0], atol=0.01)
    np.testing.assert_allclose(phases[2], phases[0], atol=0.01)


def test_errors():
    s = lf.Solver((16, 16), device="cpu")
    for angle in (0, 180, -10, float("nan")):
        with pytest.raises(ValueError, match="between 0 and 180"):
            s.add_boundary("wall", contact_angle=angle)
    with pytest.raises(ValueError, match="for a Wall boundary"):
        s.add_boundary("free_slip", contact_angle=60)
    square = [(4.0, 4.0), (12.0, 4.0), (12.0, 12.0), (4.0, 12.0)]
    with pytest.raises(ValueError, match='method="staircase"'):
        s.add_geometry(square, contact_angle=60)


def test_check_warns_about_an_angle_that_was_not_tested_or_has_no_effect():
    s = lf.Solver((16, 16), device="cpu")
    s.add_boundary("wall", contact_angle=60)
    s.add_boundary("wall", contact_angle=10)

    def found():
        return [(f.level, f.value) for f in lf.check(s) if f.check == "contact_angle"]

    assert found() == [("warning", 60), ("warning", 10)]
    s.add_phase_field(1.0, 10.0, 0.1, 0.1, 0.01)
    assert found() == [("warning", 10)]


def test_simulation_takes_the_angle():
    """The same drop in SI units gives the numbers of the solver, also with update_boundary."""
    dx, sigma = 1e-4, 0.02
    sim = lf.Simulation((96 * dx, 32 * dx), ref_length=32 * dx, cells=32, ref_velocity=0.1, viscosity=1e-5,
                        periodic=(True, False), device="cpu", precision="double")
    wall = sim.set_boundary("y-", "wall", contact_angle=120)
    sim.set_boundary("y+", "wall")
    sim.add_phase_field(density=(900, 1000), viscosity=1e-5, surface_tension=sigma)
    sim.set_phase(distance=lambda x, y: 14 * dx - np.hypot(x - 48 * dx, y), pressure=0.0)
    sim.update_boundary(wall, contact_angle=60)
    start = sim.phase()[:, 0].sum()
    sim.run(steps=100)

    s = lf.Solver((96, 34), device="cpu", precision="double", tau=sim.solver.tau, collision=sim.solver.collision)
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0], ids[:, -1] = s.add_boundary("wall", contact_angle=60), s.add_boundary("wall")
    s.geometry = ids
    to = sim.units.to_lattice
    nu = float(to(1e-5, "viscosity"))
    s.add_phase_field(*to((900.0, 1000.0), "density"), nu, nu, float(to(sigma, "force_per_length")))
    x, y = np.indices(s.shape) + 0.5
    s.set_phase(0.5 + 0.5 * np.tanh(2 * (14 - np.hypot(x - 48, y - 1)) / W))
    s.run(100)                                         # rounding grows: 6e-14 here, 8e-7 after 300 steps
    np.testing.assert_allclose(sim.phase(), s.phase()[:, 1:-1], atol=1e-9)
    assert sim.phase()[:, 0].sum() > start + 0.05      # it spreads

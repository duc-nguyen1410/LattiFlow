"""Porous shapes that move: ``add_geometry(shape, porosity=..., velocity=... / spring=...)``."""
import numpy as np
import pytest

import lattiflow
from lattiflow.shape import D2Q9_C

DEVICES = ["cpu"] + (["gpu"] if lattiflow.gpu_available() else [])
DISC = lattiflow.circle((0.0, 0.0), 8.0)


def box(shape=(96, 64), u=(0.0, 0.0), device="cpu", **options):
    s = lattiflow.Solver(shape, tau=0.8, device=device, **options)
    s.set_uniform(1.0, u)
    return s


def momentum(s):
    return s.populations().sum(axis=(0, 1)) @ D2Q9_C


def test_calls_of_a_body():
    s = box()
    z = s.add_geometry(DISC, offset=(30.3, 32.4), porosity=1.0, permeability=4.0, forchheimer=0,
                       velocity=(0.02, 0.01))
    assert 128 <= z <= 255
    assert not s.geometry.any()  # no cell is marked: the medium fills parts of cells
    np.testing.assert_allclose(s.body_position(z), (30.3, 32.4), atol=0.02)  # the centroid
    start = s.body_position(z)
    s.run(100)
    np.testing.assert_allclose(s.body_displacement(z), (2.0, 1.0), atol=1e-12)
    np.testing.assert_allclose(s.body_position(z) - start, (2.0, 1.0), atol=1e-12)
    np.testing.assert_allclose(s.body_velocity(z), (0.02, 0.01))
    force, torque = s.boundary_force(z)
    assert force[0] < -1e-4 and force[1] < -1e-5  # the fluid at rest holds the body back
    s.set_body_motion(z, (0.0, 0.0))
    s.run(1)
    np.testing.assert_allclose(s.body_displacement(z), (2.0, 1.0), atol=1e-12)
    assert s.boundary_force(z)[0][0] > 0  # now the fluid that it set in motion pushes it on
    with pytest.raises(ValueError, match="not a spring-mounted body"):
        s.body_history(z)


@pytest.mark.parametrize("device", DEVICES)
def test_momentum_balance_while_the_body_accelerates(device):
    # no walls, no body force: what the fluid gains in a step is minus the force on the medium
    # (porosity 1), to round-off, while the speed of the body changes from step to step
    s = box(device=device)
    z = s.add_geometry(DISC, offset=(30.3, 32.4), porosity=1.0, permeability=2.0, forchheimer=0.3,
                       velocity=(0.0, 0.0))
    worst = 0.0
    for n in range(60):
        v = 0.04 * np.sin(2 * np.pi * (n + 1) / 60)
        s.set_body_motion(z, (v, 0.5 * v), angular_velocity=2e-3)
        before = momentum(s)
        s.run(1)
        gain = momentum(s) - before
        force = s.boundary_force(z)[0]
        worst = np.maximum(worst, abs(gain + force).max())
        assert abs(force).max() > 1e-6
    assert worst < 1e-10  # 7e-12 measured


def test_porosity_below_one_and_acceleration():
    # porosity eps < 1: the part 1 - eps of each covered cell is solid and follows the body by
    # itself, so the fluid gains -F + (1 - eps) (volume of the shape) a per step
    eps, a = 0.6, 1e-4
    s = box()
    z = s.add_geometry(DISC, offset=(30.3, 32.4), porosity=eps, permeability=0.05, forchheimer=0,
                       velocity=(0.0, 0.0))
    volume = np.pi * 8.0**2
    for n in range(200):
        s.set_body_motion(z, (a * (n + 1), 0.0))
        before = momentum(s)
        s.run(1)
        gain = momentum(s) - before
    force = s.boundary_force(z)[0]
    np.testing.assert_allclose(gain[0] + force[0], (1 - eps) * volume * a, rtol=5e-3)
    # the drag carries the fluid in the pores (and the body sets fluid around it in motion)
    assert -force[0] > eps * volume * a
    # the fluid in the shape moves with it
    u = s.velocity()[0]
    x, y = (int(round(v)) for v in s.body_position(z))
    np.testing.assert_allclose(u[x, y], a * 200, rtol=0.02)


def test_galilean_pair():
    # the shape moving at -U through fluid at rest, and the shape with velocity 0 in fluid that
    # moves at U: the same force at every step
    U = 0.04
    runs = []
    for body, fluid in (((-U, 0.0), (0.0, 0.0)), ((0.0, 0.0), (U, 0.0))):
        s = box(u=fluid)
        z = s.add_geometry(DISC, offset=(60.3, 32.4), porosity=0.7, permeability=1.0, velocity=body)
        f = []
        for _ in range(40):
            s.run(10)
            f.append(s.boundary_force(z)[0])
        runs.append(np.array(f))
    moving, resting = runs
    assert resting[-1, 0] > 1e-3
    assert abs(moving[:, 0] / resting[:, 0] - 1).max() < 0.01
    assert abs(moving[:, 1] - resting[:, 1]).max() < 0.01 * resting[-1, 0]


@pytest.mark.parametrize("eps, K, collision", [(1.0, 1.0, "bgk"), (0.4, 20.0, "bgk"), (0.4, 20.0, "trt"),
                                               (0.4, 20.0, "mrt"), (0.4, 20.0, "hrr"), (0.25, 50.0, "trt")])
def test_velocity_zero_is_close_to_the_zone_at_rest(eps, K, collision):
    # the same shape as marked cells (at rest), as a moving shape with velocity 0, and moving
    # through fluid at rest. Porosity below 1: the pressure on the solid part (without it the force is
    # 24 % too low at porosity 0.4); slow, since the pressure lost at the entrance of the pores, of the
    # order u u / eps^2, differs between the sharp and the smooth edge (8 % at porosity 0.25 and u = 0.02)
    U, out = 0.08 if eps == 1.0 else 5e-4, []
    for motion in ({}, {"velocity": (0.0, 0.0)}, {"velocity": (-U, 0.0)}):
        s = box(u=(0.0, 0.0) if "velocity" in motion and motion["velocity"][0] else (U, 0.0),
                collision=collision)
        z = s.add_geometry(DISC, offset=(40.3, 32.4), porosity=eps, permeability=K, forchheimer=0,
                           **motion)
        s.run(400)
        force = []
        for _ in range(1 if eps == 1.0 else 60):  # the mean over the sound waves of the start
            force.append(s.boundary_force(z, centre=(40.3, 32.4))[0][0])
            s.run(10)
        out.append(np.mean(force))
    rest, zero, moving = out
    assert rest > 0.06 * U
    # 2.5 to 4.7 % measured below porosity 1: the edge of the moving shape is a cell wide, an error that
    # halves with the cell size (the zone at rest is the more accurate one)
    np.testing.assert_allclose(zero, rest, rtol=0.015 if eps == 1.0 else 0.06)
    np.testing.assert_allclose(moving, zero, rtol=0.004)  # 0.05 to 0.22 % measured


@pytest.mark.parametrize("collision", ["bgk", "trt", "mrt", "hrr"])
def test_faster_flow_through_a_moving_shape(collision):
    # as above at the speed 0.08: the edge of the moving shape loses less pressure than the sharp one of the
    # zone at rest, on every grid (known issue 64). 0.3 to 4.8 % measured
    U, out = 0.08, []
    for motion in ({}, {"velocity": (0.0, 0.0)}, {"velocity": (-U, 0.0)}):
        s = box(u=(0.0, 0.0) if motion.get("velocity", (0.0,))[0] else (U, 0.0), collision=collision)
        z = s.add_geometry(DISC, offset=(40.3, 32.4), porosity=0.4, permeability=20.0, forchheimer=0, **motion)
        s.run(400)
        force = []
        for _ in range(60):  # the mean over the sound waves of the start
            force.append(s.boundary_force(z, centre=(40.3, 32.4))[0][0])
            s.run(10)
        out.append(np.mean(force))
    rest, zero, moving = out
    np.testing.assert_allclose([zero, moving], rest, rtol=0.1)


@pytest.mark.parametrize("motion, low, high", [({}, 0.98, 1.02), ({"velocity": (0.0, 0.0)}, 0.75, 1.0)])
def test_pressure_at_the_faces_of_a_slab(motion, low, high):
    # flow through a slab: the pressure falls by rho u^2 (1 / eps^2 - 1) / 2 where the fluid enters the pores and
    # rises by as much where it leaves them. 1.00 of it for the zone at rest, 0.8 for the shape (known issue 64)
    n, a, b, eps, K, u = 96, 24, 60, 0.25, 50.0, 0.01
    s = box((n, 4), u=(u, 0.0), collision="trt")
    s.add_geometry([(a, -9), (b, -9), (b, 13), (a, 13)], porosity=eps, permeability=K, forchheimer=0, **motion)
    s.body_force = (0.1 / K * u * (b - a) / n, 0.0)  # balances the drag
    s.run(12000)
    p = (s.density()[:, 2] - 1) / 3
    if not motion:
        p[a:b] /= eps  # the density of a zone at rest holds porosity x pressure
    x = np.arange(n) + 0.5

    def value(first, last, at):  # the straight line through the cells first ... last - 1, at a face
        return np.polyval(np.polyfit(x[first:last], p[first:last], 1), at)

    fall = value(a - 16, a - 6, a) - value(a + 6, a + 16, a)
    rise = value(b + 6, b + 16, b) - value(b - 16, b - 6, b)
    exact = s.velocity()[0][:a].mean() ** 2 * (1 / eps**2 - 1) / 2
    assert low < fall / exact < high and low < rise / exact < high, (fall / exact, rise / exact)


def test_turning_shape():
    # a square that turns in fluid at rest: a torque against the turning, no net force
    s = box((64, 64))
    square = [(-9, -9), (9, -9), (9, 9), (-9, 9)]
    z = s.add_geometry(square, offset=(32.0, 32.0), porosity=1.0, permeability=0.5, forchheimer=0,
                       angular_velocity=2e-3)
    s.run(200)
    force, torque = s.boundary_force(z, centre=(32.0, 32.0))
    assert torque < -1e-3 and abs(force).max() < 1e-6 * abs(torque)
    # a point of the fluid in the shape turns with it
    u = s.velocity()
    np.testing.assert_allclose(u[1][38, 32], 2e-3 * 6.5, rtol=0.1)


def test_on_springs_momentum_and_history():
    # free along x without a spring force, in fluid that moves: body and fluid share the momentum
    U, m = 0.03, 300.0
    s = box(u=(U, 0.0))
    z = s.add_geometry(DISC, offset=(30.3, 32.4), porosity=1.0, permeability=0.02, forchheimer=0,
                       spring=dict(mass=m, stiffness=0.0, dof="x"))
    total = momentum(s)[0]
    s.run(300)
    h = s.body_history(z)
    assert h["velocity"].shape == (300, 2) and np.isfinite(h["force"]).all()
    v = h["velocity"][:, 0]
    # the stream takes the body along (the first steps: the start of the stream at once)
    assert (np.diff(v[3:100]) > 0).all() and 0.2 * U < v[-1] < U
    np.testing.assert_allclose(momentum(s)[0] + m * v[-1], total, rtol=1e-10)
    np.testing.assert_allclose(s.body_displacement(z)[0], h["displacement"][-1, 0], rtol=1e-12)
    np.testing.assert_allclose(s.body_velocity(z)[0], v[-1])
    # Newton's law of the body: m (v' - v) = F of the step
    np.testing.assert_allclose(m * np.diff(v), h["force"][1:, 0], rtol=1e-9, atol=1e-14)


def test_small_permeability_on_a_spring_is_stable():
    # nu / K = 100 per step with a body as heavy as the fluid it displaces
    s = box(u=(0.03, 0.0))
    z = s.add_geometry(DISC, offset=(30.3, 32.4), porosity=1.0, permeability=1e-3, forchheimer=0,
                       spring=dict(mass_ratio=1.0, stiffness=0.05, dof="xy"))
    s.run(500)
    h = s.body_history(z)
    assert np.isfinite(h["displacement"]).all() and abs(h["velocity"]).max() < 0.03
    # no ringing from step to step after the start of the stream at once
    assert abs(np.diff(h["velocity"][10:, 0])).max() < 1e-3


def test_set_body_motion_of_a_shape_at_rest_and_errors():
    s = box()
    z = s.add_geometry(DISC, offset=(30.3, 32.4), porosity=0.8, permeability=4.0)
    assert (s.geometry == z).sum() > 150
    s.set_body_motion(z, (0.01, 0.0))  # the marked cells become a moving shape
    assert not s.geometry.any()
    s.run(10)
    np.testing.assert_allclose(s.body_displacement(z), (0.1, 0.0), atol=1e-12)
    with pytest.raises(ValueError, match="no sharp wall"):
        s.add_geometry(DISC, offset=(60, 32), method="ibm", porosity=0.4, permeability=5.0,
                       velocity=(0.01, 0))
    # a moving shape that reaches a porous zone at rest
    rest = s.add_geometry(DISC, offset=(50.0, 32.4), porosity=0.8, permeability=4.0)
    with pytest.raises(RuntimeError, match="reached cells of a porous zone at rest"):
        s.run(600)
    t = box()
    t.add_geometry(DISC, offset=(30.3, 32.4), porosity=0.8, permeability=4.0, velocity=(0.01, 0))
    with pytest.raises(RuntimeError, match="porous shape that moves"):
        t.set_sponge(np.zeros(t.shape) + 0.01)


@pytest.mark.parametrize("sign", [1, -1])
def test_three_times_round_a_periodic_axis(sign):
    # the shape passes the periodic end of x more than three times, forward and backward: the
    # force stays that of the shape with velocity 0 in fluid that moves the other way
    U, small = 0.08 * sign, lattiflow.circle((0.0, 0.0), 6.0)
    runs = []
    for body, fluid in (((U, 0.0), (0.0, 0.0)), ((0.0, 0.0), (-U, 0.0))):
        s = box((64, 48), u=fluid)
        z = s.add_geometry(small, offset=(20.3, 24.4), porosity=1.0, permeability=1.0, forchheimer=0,
                           velocity=body)
        f = []
        for _ in range(26):
            s.run(100)
            f.append(s.boundary_force(z)[0][0])
        runs.append(np.array(f))
        if body[0]:
            assert abs(s.body_displacement(z)[0]) > 3.2 * 64
    assert abs(runs[1]).min() > 1e-5
    assert abs(runs[0] / runs[1] - 1).max() < 0.01  # 0.3 % measured


@pytest.mark.parametrize("kind", ["velocity", "spring"])
def test_simulation_in_si_units_equals_the_solver(kind):
    # the same case on Simulation (metres, seconds, kilograms) and by hand on Solver
    from lattiflow.units import Simulation
    D, rho, nu, U, K = 0.01, 1000.0, 1.0e-5, 0.05, 2.0e-6
    sim = Simulation(x=(-2 * D, 2 * D), y=(-2 * D, 2 * D), cells=8, length=D, velocity=U, viscosity=nu,
                     density=rho, device="cpu")
    dx, dt = sim.units.dx, sim.units.dt
    m, k = 2.0 * rho * np.pi * D**2 / 4, 1.0
    si = dict(velocity=(0.0, 0.1 * U), angular_velocity=3.0) if kind == "velocity" else dict(
        spring=dict(mass=m, stiffness=k, dof="xy"))
    by_hand = dict(velocity=(0.0, 0.005), angular_velocity=3.0 * dt) if kind == "velocity" else dict(
        spring=dict(mass=m / (rho * dx**2), stiffness=k * dt**2 / (rho * dx**2), dof="xy"))
    id = sim.add_geometry(lattiflow.circle((0.0, 0.0), D / 2), porosity=0.6, permeability=K, **si)
    sim.set_velocity((U, 0.0))
    solver = lattiflow.Solver((32, 32), tau=0.5 + 3 * nu * dt / dx**2, device="cpu")
    body = solver.add_geometry(lattiflow.circle((16.0, 16.0), 4.0), porosity=0.6, permeability=K / dx**2,
                               **by_hand)
    solver.set_uniform(1.0, (0.05, 0.0))
    sim.run(steps=40)
    solver.run(40)
    newton = rho * dx**3 / dt**2  # per metre of depth
    f = solver.boundary_force(body)[0] * newton
    assert abs(f[0]) > 0 and np.allclose(sim.force(id), f, rtol=0, atol=1e-9 * abs(f).max())
    assert abs(sim.velocity() - solver.velocity() * dx / dt).max() < 1e-11 * U
    assert np.allclose(sim.body_position(id), (solver.body_position(body) - 16.0) * dx, rtol=0, atol=1e-9 * D)
    if kind == "spring":
        a, b = sim.body_history(id), solver.body_history(body)
        for key, factor in (("displacement", dx), ("velocity", dx / dt), ("force", newton)):
            assert abs(b[key]).max() > 0
            assert abs(a[key] - b[key] * factor).max() < 1e-9 * abs(b[key]).max() * factor


def test_a_flow_that_is_not_finite_stops_with_a_message():
    s = box()
    z = s.add_geometry(DISC, offset=(30.3, 32.4), porosity=0.5, permeability=4.0, velocity=(0.01, 0.0))
    s.run(2)
    u = np.zeros((2,) + s.shape)
    u[0, 28:33, 30:35] = 1e200  # its square is infinite; NaN itself is refused by set_fields()
    s.set_fields(np.ones(s.shape), u)
    with pytest.raises(RuntimeError, match="is not finite any more"):
        s.run(2)

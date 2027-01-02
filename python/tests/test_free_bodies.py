"""Bodies that fall or rise freely: density= of add_geometry()."""
import numpy as np
import pytest

import lattiflow as lf


def momentum(s, volume, v):
    """Of the fluid outside the body, which moves with v and holds fluid of its own velocity."""
    return (s.density() * s.velocity()).reshape(len(v), -1).sum(axis=1) - volume * v


@pytest.mark.parametrize("dim, density", [(2, 0.5), (2, 2.0), (3, 1.5)])
def test_momentum_of_body_and_fluid(dim, density):
    """In a periodic box m v and the momentum of the fluid outside add up to (m - V) g t: the weight less
    that of the displaced fluid, which the pressure of the solver does not hold."""
    N, R = ((96, 96), 8.0) if dim == 2 else ((28, 28, 28), 5.0)
    c = tuple(np.array(N) / 2 + 0.2)
    volume = np.pi * R**2 if dim == 2 else 4 / 3 * np.pi * R**3
    g = np.zeros(dim)
    g[-1] = -2e-5
    s = lf.Solver(N, tau=0.55, device="cpu")
    s.gravity = tuple(g)
    b = s.add_geometry(lf.circle(c, R, 360) if dim == 2 else lf.sphere(c, R), density=density)
    s.run(1000 if dim == 2 else 500)
    v = s.body_history(b)["velocity"][-1]
    want = (density - 1) * volume * g * s.time_step
    np.testing.assert_allclose(density * volume * v + momentum(s, volume, v), want, atol=0.02 * np.abs(want).max())
    assert v[-1] * (density - 1) < 0  # a light body rises


@pytest.mark.parametrize("kind, dim, level", [("free", 2, 0), ("free", 3, 0), ("free", 2, 1), ("spring", 2, 0), ("spring", 2, 1), ("moved", 2, 0)])
def test_a_body_across_a_periodic_side(kind, dim, level):
    """The box is periodic everywhere, so a body that lies across its sides at the start moves as one in the middle."""
    n, R, out = (64, 6.0, []) if dim == 2 else (24, 4.0, [])
    for middle in (n / 2 + 0.2, 0.2):
        c = (middle,) * dim
        s = lf.Solver((n,) * dim, tau=0.55, device="cpu", refine=[((0,) * dim, (n,) * dim, 1)] if level else None)
        shape = lf.circle(c, R, 240) if dim == 2 else lf.sphere(c, R)
        if kind == "free":
            s.gravity = (0.0,) * (dim - 1) + (-4e-5,)
            b = s.add_geometry(shape, density=2.0)
        else:
            s.set_uniform(1.0, (0.03, 0.01))
            b = s.add_geometry(shape, **(dict(spring=dict(mass=226.0, stiffness=0.05, dof="xy")) if kind == "spring" else dict(velocity=(0.02, 0.0))))
        s.run(100)
        if kind == "moved":  # the fluid inside takes part in the jump of the velocity
            s.set_body_motion(b, velocity=(0.03, 0.0))
            s.run(1)
            out.append(s.boundary_force(b)[0])
        else:
            h = s.body_history(b)
            out.append(np.r_[h["displacement"][-1], R * np.atleast_1d(h["angle"][-1])])
    print(kind, dim, level, *out)
    assert np.abs(out[0]).max() > 1e-3
    np.testing.assert_allclose(out[1], out[0], atol=2e-3 * np.abs(out[0]).max())


@pytest.mark.parametrize("dim", [2, 3])
def test_level_one_equals_the_uniform_fine_grid(dim):
    """An ellipse (3D: an ellipsoid) that starts at an angle with a spin, falls, drifts and turns."""
    R = np.array([4.0, 2.0] if dim == 2 else [3.0, 1.7, 2.2])
    turn = np.array([[np.cos(0.6), 0, np.sin(0.6)], [0, 1, 0], [-np.sin(0.6), 0, np.cos(0.6)]])
    if dim == 2:
        t = 2 * np.pi * np.arange(180) / 180
        shape = np.stack([R[0] * np.cos(t), R[1] * np.sin(t)], 1) @ turn[::2, ::2]
    else:
        ball = lf.sphere((0, 0, 0), 1.0)
        shape = ((np.asarray(ball.vertices) * R) @ turn, ball.triangles)
    n, steps, out = (48, 32)[dim - 2], (200, 100)[dim - 2], []
    spin = np.array([0.002] if dim == 2 else [0.001, 0.002, -0.001])
    for h, tau, refine in ((1, 0.55, [((8,) * dim, (n - 8,) * dim, 1)]), (2, 0.6, None)):
        s = lf.Solver((n * h,) * dim, tau=tau, device="cpu", refine=refine)
        s.gravity = (0,) * (dim - 1) + (-0.04 / steps / h,)
        b = s.add_geometry(shape, scale=float(h), offset=(n / 2 + 0.1) * h, density=2.0,
                           angular_velocity=spin / h if dim == 3 else spin[0] / h)
        s.run(steps * h)
        hist = s.body_history(b)
        out.append((hist["displacement"][-1] / h, np.atleast_1d(hist["angle"][-1])))
    (x, a), (xf, af) = out
    assert xf[-1] < -0.3 and np.abs(af).max() > 0.01
    assert np.abs(x - xf).max() < 0.05 * np.abs(xf).max()
    assert np.abs(a - af).max() < 0.1 * np.abs(af).max()


def test_heavy_brick_turns_as_eulers_equations():
    """3D, 10^6 times heavier than the fluid (its drag slows a body of 10^4 by 0.6 %), spun about the axis of its middle moment of inertia (it
    tumbles): angular velocity and rotation against Euler's equations (fourth-order steps)."""
    a = np.array([8.0, 5.0, 3.0])
    corners = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * a + 12
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    w0 = np.array([0.002, 0.03, 0.002])
    s = lf.Solver((24, 24, 24), tau=0.6, device="cpu")
    b = s.add_geometry((corners, faces), density=1e6, angular_velocity=w0)
    s.run(400)
    h = s.body_history(b)
    inertia = np.diag([a[1]**2 + a[2]**2, a[0]**2 + a[2]**2, a[0]**2 + a[1]**2]) / 12

    def rate(y):
        Q, w = y[:3], y[3]
        J = Q @ inertia @ Q.T
        return np.vstack([np.cross(w, Q.T).T, np.linalg.solve(J, -np.cross(w, J @ w))])

    y = np.vstack([np.eye(3), w0])
    for _ in range(400):
        k1 = rate(y)
        k2 = rate(y + k1 / 2)
        k3 = rate(y + k2 / 2)
        y = y + (k1 + 2 * k2 + 2 * k3 + rate(y + k3)) / 6
    assert np.abs(h["angular_velocity"][-1] - y[3]).max() < 0.002 * 0.03
    angle = np.linalg.norm(h["angle"][-1])
    k = h["angle"][-1] / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    Q = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
    assert np.abs(Q - y[:3]).max() < 0.005


def test_centre_is_that_of_the_mass():
    """A right triangle: a third of the sides from its corner; it falls without a turn at first."""
    s = lf.Solver((48, 48), device="cpu", tau=0.8)
    b = s.add_geometry(np.array([[15.0, 15.0], [33.0, 15.0], [15.0, 27.0]]), density=2.0)
    np.testing.assert_allclose(s.body_position(b), (21, 19), atol=1e-12)


@pytest.mark.parametrize("refine", [None, [((8, 8), (40, 40), 1)]])
def test_checkpoint(tmp_path, refine):
    def make():
        s = lf.Solver((48, 48), tau=0.6, device="cpu", refine=refine)
        s.gravity = (1e-5, -1e-4)
        return s, s.add_geometry(np.array([[19.0, 20.0], [29.0, 20.0], [19.0, 28.0]]), density=1.5)

    (a, i), (b, _) = make(), make()
    a.run(40)
    a.save_checkpoint(tmp_path / "s.chk")
    b.load_checkpoint(tmp_path / "s.chk")
    a.run(40)
    b.run(40)
    ha, hb = a.body_history(i), b.body_history(i)
    for key in ha:
        assert len(hb[key]) == 80
        np.testing.assert_allclose(hb[key], ha[key], rtol=0, atol=1e-10 * np.abs(ha[key]).max())


def test_run_stops_near_a_wall_and_near_a_body():
    kw = dict(x=(0, 4), y=(0, 6), ref_length=1.0, cells=10, ref_velocity=1.0, viscosity=0.05, device="cpu")
    sim = lf.Simulation(periodic=(True, False), **kw)
    sim.set_boundary("y-", "wall")
    sim.set_boundary("y+", "wall")
    sim.set_gravity((0, -3.0))
    ball = sim.add_geometry(lf.circle((2, 1.5), 0.5), density=3.0)
    with pytest.raises(RuntimeError, match="within about two cells of a wall"):
        sim.run(time=10.0)
    assert 0.5 < sim.body_position(ball)[1] < 0.8  # the surface about two cells of 0.1 above the wall
    times = sim.body_history(ball)["time"]          # the steps before the error count
    assert times[0] == pytest.approx(sim.units.dt) and times[-1] == pytest.approx(sim.time)

    sim = lf.Simulation(periodic=(True, True), **kw)
    sim.set_gravity((0, -3.0))
    fixed = sim.add_geometry(lf.circle((2, 1.5), 0.5), method="ibm")
    sim.add_geometry(lf.circle((2, 3.2), 0.5), density=3.0)
    with pytest.raises(RuntimeError, match=f"of the body with id {fixed}"):
        sim.run(time=10.0)


def test_units_and_errors():
    """kg/m3 and m/s2 against the solver in its units; what does not go together."""
    kw = dict(x=(0, 0.04), y=(0, 0.04), ref_length=0.01, cells=12, ref_velocity=0.05, viscosity=1e-5, density=970.0,
              device="cpu")
    circle = lf.circle((0.02, 0.02), 0.005)
    sim = lf.Simulation(**kw)
    sim.set_gravity((0, -0.5))
    b = sim.add_geometry(circle, density=1120.0)
    sim.run(steps=100)
    u = sim.units
    s = lf.Solver((48, 48), tau=0.5 + 3 * u.to_lattice(1e-5, "viscosity"), device="cpu", collision=sim.solver.collision)
    s.gravity = (0, -0.5 * u.dt**2 / u.dx)
    c = s.add_geometry(lf.circle((24, 24), 6), density=1120 / 970)
    s.run(100)
    np.testing.assert_allclose(sim.body_history(b)["displacement"], s.body_history(c)["displacement"] * u.dx, rtol=1e-6)

    with pytest.raises(ValueError, match="has a spring or falls"):
        sim.add_geometry(circle, density=1100.0, spring=dict(mass=1.0, stiffness=1.0))
    with pytest.raises(NotImplementedError, match="porous shape does not fall"):
        sim.add_geometry(circle, density=1100.0, porosity=0.5, permeability=1e-6)
    with pytest.raises(ValueError, match="density must be > 0"):
        sim.add_geometry(circle, density=0.0)
    with pytest.raises(ValueError, match="at the start, not a function"):
        sim.add_geometry(circle, density=1100.0, velocity=lambda t: (0.0, t))
    sim = lf.Simulation(**kw)
    sim.add_scalar(1e-5, buoyancy=(0, 0.1))
    with pytest.raises(ValueError, match="give the scalar expansion="):
        sim.add_geometry(circle, density=1100.0)

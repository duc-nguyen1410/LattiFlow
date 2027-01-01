"""Bodies that the flow turns (2D): spring=dict(inertia=, torsion=) of add_geometry()."""
import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])


def ellipse(a, b, centre=(0.0, 0.0), n=360):
    t = 2 * np.pi * np.arange(n) / n
    return np.stack([centre[0] + a * np.cos(t), centre[1] + b * np.sin(t)], axis=1)


@pytest.mark.parametrize("refine", [None, [((12, 12), (36, 36), 1)]])
def test_heavy_body_swings_with_the_exact_frequency(refine):
    """10^4 times heavier than the fluid it displaces: a = W0 sin(w t) / w, with the period of the
    trapezoidal rule, w = 2 atan(pi / Tn); a record per step of the solver in its units."""
    R, Tn, W0 = 6.0, 400.0, 1e-3
    inertia = 1e4 * np.pi * R**4 / 2
    s = lf.Solver((48, 48), tau=0.6, device="cpu", refine=refine)
    b = s.add_geometry(lf.circle((24, 24), R, 90), angular_velocity=W0,
                       spring=dict(inertia=inertia, torsion=inertia * (2 * np.pi / Tn) ** 2))
    s.run(1000)
    h = s.body_history(b)
    assert h["angle"].shape == h["angular_velocity"].shape == h["torque"].shape == (1000,)
    w, t = 2 * np.arctan(np.pi / Tn), np.arange(1, 1001)
    assert np.abs(h["angle"] - W0 / w * np.sin(w * t)).max() < 5e-3 * W0 / w
    assert np.abs(h["angular_velocity"] - W0 * np.cos(w * t)).max() < 5e-3 * W0
    assert not h["displacement"].any()


@pytest.mark.parametrize("ratio", [0.5, 2.0])
def test_body_and_fluid_keep_their_angular_momentum(ratio):
    """A cylinder released with a spin in fluid at rest: I w and the angular momentum of the fluid
    outside it add up to I W0, before the flow reaches the sides of the box. The fluid inside turns with
    the body, but for a lag while the body slows down fast (4 % of I W0 at step 500, ratio 0.5)."""
    R, N, W0 = 8.0, 128, 0.005
    unit = np.pi * R**4 / 2
    c = np.array([64.2, 64.1])
    s = lf.Solver((N, N), tau=0.52, device="cpu")
    b = s.add_geometry(lf.circle(c, R, 360), angular_velocity=W0, spring=dict(inertia=ratio * unit))
    x, y = np.arange(N) + 0.5 - c[:, None]
    for steps in (2000, 1000):
        s.run(steps)
        w = s.body_history(b)["angular_velocity"][-1]
        u = s.density() * s.velocity()
        fluid = (x[:, None] * u[1] - y[None, :] * u[0]).sum() - unit * w
        assert ratio * unit * w + fluid == pytest.approx(ratio * unit * W0, rel=0.01)
    assert 0 < w < 0.7 * W0  # the friction has moved it to the fluid


@pytest.mark.parametrize("ratio", [0.5, 2.0])
def test_shift_and_turn_together(ratio):
    """An ellipse free along x and y and to turn, released at an angle: the momentum of body and fluid is
    kept, and the motion on level 1 is that on the uniform grid of the same cells."""
    a, b = 6.0, 3.0
    turned = ellipse(a, b) @ np.array([[np.cos(0.6), np.sin(0.6)], [-np.sin(0.6), np.cos(0.6)]])
    m, inertia = ratio * np.pi * a * b, ratio * np.pi * a * b * (a**2 + b**2) / 4
    out = []
    for h, refine, tau in ((1, None, 0.54), (0.5, [((8, 8), (40, 40), 1)], 0.52)):
        N = int(96 * h)
        s = lf.Solver((N, N), tau=tau, device="cpu", refine=refine)
        d = s.add_geometry(turned * h + 48.2 * h, velocity=(0.03, 0.0), angular_velocity=0.001 / h,
                           spring=dict(mass=m * h**2, stiffness=0.0, dof="xy", inertia=inertia * h**4))
        s.run(int(600 * h))
        hist = s.body_history(d)
        out.append((hist["displacement"][int(1 / h) - 1:: 1] / h, hist["angle"]))
        if refine is None:
            fluid = (s.density() * s.velocity()).reshape(2, -1).sum(axis=1) - np.pi * a * b * hist["velocity"][-1]
            np.testing.assert_allclose(m * hist["velocity"][-1] + fluid, (0.03 * m, 0), atol=0.02 * 0.03 * m)
    (xu, au), (xr, ar) = out
    assert np.abs(xr[-1] - xu[-1]).max() < 0.03 * np.abs(xu[-1]).max()
    assert abs(ar[-1] - au[-1]) < 0.03 * np.abs(au).max()


@pytest.mark.parametrize("refine", [None, [((8, 8), (40, 40), 1)]])
def test_checkpoint(tmp_path, refine):
    def make():
        s = lf.Solver((48, 48), tau=0.6, device="cpu", refine=refine)
        s.body_force = (1e-5, 0)
        return s, s.add_geometry(ellipse(6, 3, (24.2, 23.9)), angular_velocity=0.002,
                                 spring=dict(inertia=2000.0, torsion=0.01, damping=0.01))

    (a, i), (b, _) = make(), make()
    a.run(40)
    a.save_checkpoint(tmp_path / "s.chk")
    b.load_checkpoint(tmp_path / "s.chk")
    a.run(40)
    b.run(40)
    ha, hb = a.body_history(i), b.body_history(i)
    for key in ha:
        assert len(hb[key]) == 80
        np.testing.assert_allclose(hb[key], ha[key], rtol=0, atol=1e-10 * max(np.abs(ha[key]).max(), 1e-3))


def test_simulation_in_physical_units():
    """The motion of the solver with the converted values; angle in rad, torque in N m per metre."""
    D, rho, U = 0.01, 1000.0, 0.05
    sim = lf.Simulation(x=(-2 * D, 2 * D), y=(-2 * D, 2 * D), ref_length=D, cells=12, ref_velocity=U,
                        viscosity=1e-5, density=rho, device="cpu")
    inertia = 2 * rho * np.pi * D**4 / 32
    spring = dict(inertia=inertia, torsion=inertia * 4.0, damping=0.1)
    b = sim.add_geometry(lf.circle((0, 0), D / 2), angular_velocity=2.0, spring=spring)
    sim.run(steps=200)
    h, u = sim.body_history(b), sim.units
    s = lf.Solver((48, 48), tau=0.5 + 3 * u.to_lattice(1e-5, "viscosity"), device="cpu",
                  collision=sim.solver.collision)
    m = rho * u.dx**2
    c = s.add_geometry(lf.circle((24, 24), 6), angular_velocity=2.0 * u.dt,
                       spring=dict(inertia=inertia / (m * u.dx**2), torsion=4 * inertia / (m * u.dx**2) * u.dt**2,
                                   damping=0.1))
    s.run(200)
    g = s.body_history(c)
    np.testing.assert_allclose(h["angle"], g["angle"], rtol=1e-6)
    np.testing.assert_allclose(h["angular_velocity"], g["angular_velocity"] / u.dt, rtol=1e-6)
    np.testing.assert_allclose(h["torque"], g["torque"] * m * u.dx**2 / u.dt**2, rtol=1e-6)


def test_errors():
    s = lf.Solver((48, 48), device="cpu")
    circle = lf.circle((24, 24), 5.0)
    for spring, message in ((dict(torsion=1.0), "needs 'inertia'"), (dict(inertia=0.0), "inertia must be > 0"),
                            (dict(inertia=1.0, torsion=-1.0), "torsion and damping must be >= 0"),
                            (dict(inertia=1.0, stiffness=1.0), "exactly one of 'mass' or 'mass_ratio'")):
        with pytest.raises(ValueError, match=message):
            s.add_geometry(circle, spring=spring)
    with pytest.raises(ValueError, match="a porous shape on a spring does not turn"):
        s.add_geometry(circle, porosity=0.5, permeability=1.0, spring=dict(inertia=1.0))
    with pytest.raises(NotImplementedError, match="for 2D"):
        lf.Solver((24, 24, 24), device="cpu").add_geometry(lf.sphere((12, 12, 12), 4.0), spring=dict(inertia=1.0))

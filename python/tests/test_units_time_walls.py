"""Boundary values and body motions given as functions of time (lattiflow.Simulation,
docs/units-guide.md): exact solutions, the order in time, the schedule and the errors,
on a uniform and on a refined grid."""
import numpy as np
import pytest

import lattiflow as lf

H, NU = 1.0, 0.02                                        # m, m^2/s
W = 2 * np.pi / 5.0                                      # 1/s
BELOW = [((0.0, 0.0), (0.5, 0.5), 1)]                    # finer cells next to the lower wall


def _channel(cells=32, refine=None, **kw):
    return lf.Simulation((0.5, H), ref_length=H, cells=cells, ref_velocity=0.5, viscosity=NU,
                         density=1.0, periodic=(True, False), refine=refine,
                         lattice_velocity=0.1 * 32 / cells, device="cpu", precision="double", **kw)


def _layer(y, t, nu):
    """Periodic solution between a wall at y = 0 with the value cos(W t) and one at H with 0."""
    k = np.sqrt(1j * W / nu)
    return (np.sinh(k * (H - y)) / np.sinh(k * H) * np.exp(1j * W * t)).real


def _wall_errors(cells, refine=None):
    sim = _channel(cells, refine)
    T = sim.add_scalar(NU, name="T")
    sim.set_boundary("y-", "wall", velocity=lambda t: (0.5 * np.cos(W * t), 0.0),
                     scalar={"T": lambda t: 3.0 * np.cos(W * t)})
    sim.set_boundary("y+", "wall", scalar={"T": 0.0})
    sim.set_velocity(lambda x, y: (0.5 * _layer(y, 0.0, NU), 0.0))
    sim.set_scalar(lambda x, y: 3.0 * _layer(y, 0.0, NU), T)
    sim.run(time=12.5)                                   # two and a half periods
    y = sim.coordinates()[1]
    exact = _layer(y, sim.time, NU)
    return (np.abs(sim["u"][0] / 0.5 - exact).max(), np.abs(sim["T"] / 3.0 - exact).max())


def test_oscillating_wall_and_wall_temperature_are_second_order():
    coarse, fine = _wall_errors(16), _wall_errors(32)
    for a, b in zip(coarse, fine):
        assert b < 5e-3 and a / b > 3.0, (coarse, fine)


def test_oscillating_wall_on_a_refined_grid():
    assert np.max(_wall_errors(32, BELOW)) < 5e-3


def test_scalar_flux_that_depends_on_time():
    """The scalar in the channel is what came through the wall."""
    sim = _channel()
    sim.add_scalar(NU, name="T")
    sim.set_boundary("y-", "wall", scalar=lambda t: 0.1 * (1 + np.sin(W * t)), scalar_bc="flux")
    sim.set_boundary("y+", "wall")
    sim.run(time=3.0)
    came = 0.1 * (sim.time + (1 - np.cos(W * sim.time)) / W)
    assert sim["T"].mean() * H == pytest.approx(came, rel=1e-4)


def test_inlet_profile_that_depends_on_time():
    sim = lf.Simulation((2.0, H), ref_length=H, cells=16, ref_velocity=0.5, viscosity=NU, density=1.0,
                        periodic=(False, False), device="cpu")
    sim.set_boundary("x-", "velocity", every=0.02,
                     velocity=lambda x, y, t: (2.0 * y * (1 - y) * (1 + 0.5 * np.sin(W * t)), 0 * y))
    sim.set_boundary("x+", "pressure")
    for face in ("y-", "y+"):
        sim.set_boundary(face, "wall")
    sim.run(time=6.25)                                   # sin(W t) = 1
    y = sim.coordinates()[1]
    assert np.abs(sim["u"][0, 0] - 3.0 * y * (1 - y)).max() < 0.03


@pytest.mark.parametrize("refine", [None, [((-1.5, -1.5), (1.5, 1.5), 1)]])
def test_body_follows_a_function_of_time(refine):
    sim = lf.Simulation(x=(-2, 2), y=(-2, 2), ref_length=1.0, cells=8, ref_velocity=1.0, viscosity=0.1,
                        density=1.0, refine=refine, device="cpu")
    w = 2 * np.pi / 2.0
    body = sim.add_geometry(lf.circle((0.1, 0.0), 0.5), method="ibm",
                            velocity=lambda t: (0.3 * w * np.cos(w * t), 0.0),
                            angular_velocity=lambda t: np.sin(w * t))
    for _ in range(4):
        sim.run(time=0.37)
        exact = 0.1 + 0.3 * np.sin(w * sim.time)
        np.testing.assert_allclose(sim.body_position(body), [exact, 0.0], atol=1e-4)
    sim.set_body_motion(body, velocity=(0.0, 0.0))       # a constant ends the function
    x = sim.body_position(body)
    sim.run(steps=5)
    np.testing.assert_allclose(sim.body_position(body), x, atol=1e-12)


def test_restart_gives_the_same_run(tmp_path):
    def setup():
        sim = _channel(16)
        sim.set_boundary("y-", "wall", velocity=lambda t: (0.5 * np.sin(W * t), 0.0))
        sim.set_boundary("y+", "wall")
        return sim
    a = setup()
    a.run(steps=30)
    a.solver.save_checkpoint(tmp_path / "c")
    a.run(steps=30)
    b = setup()
    b.solver.load_checkpoint(tmp_path / "c")
    b.run(steps=30)
    assert np.array_equal(a["u"], b["u"])


def test_errors():
    sim = _channel(16)
    with pytest.raises(ValueError, match="every= is for a function of the time"):
        sim.set_boundary("y-", "wall", every=0.1)
    with pytest.raises(ValueError, match="is for an inlet"):
        sim.set_boundary("y-", "wall", velocity=lambda x, y: (y, 0.0))
    with pytest.raises(ValueError, match="takes the velocity at the start"):
        sim.add_geometry(lf.circle((0.25, 0.5), 0.1), velocity=lambda t: (0.0, 1.0),
                         spring=dict(mass=1.0, stiffness=1.0))

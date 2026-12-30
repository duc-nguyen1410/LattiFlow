"""Forces and scalar sources given as functions of position and time
(lattiflow.Simulation, docs/units-guide.md): exact solutions in time, the order
in time, the start, the schedule (every=) and the error messages, on a uniform
and on a refined grid."""
import numpy as np
import pytest

from lattiflow.units import Simulation

L, NU, KAPPA, A = 1.0, 0.005, 0.005, 0.2                 # m, m^2/s, m^2/s, m/s^2
K, W = 2 * np.pi / L, 2 * np.pi / 0.8                   # 1/m, 1/s
REFINED = [((0.0, 0.0), (0.5, 0.5), 1)]


def _box(cells=32, refine=None, **kw):
    """Periodic box of 1 m; the time step falls with the square of the cell size."""
    return Simulation((L, L), length=L, cells=cells, velocity=0.1, viscosity=NU, density=2.0,
                      lattice_velocity=0.05 * 32 / cells, refine=refine, device="cpu", **kw)


def _answer(t, rate):
    """y' = cos(W t) - rate y, y(0) = 0."""
    return (rate * (np.cos(W * t) - np.exp(-rate * t)) + W * np.sin(W * t)) / (rate**2 + W**2)


@pytest.mark.parametrize("refine", [None, REFINED])
@pytest.mark.parametrize("first", ["force", "velocity", "neither"])
def test_oscillating_uniform_force_leaves_no_offset(refine, first):
    """du/dt = A cos(W t) from rest: u = A sin(W t) / W, whatever the order of
    the calls. A start that misses half of the first force would leave
    A dt / 2 = 0.08 m/s^2 * dt for ever."""
    sim = _box(refine=refine)
    dt = sim.units.dt

    def force():
        sim.set_body_force(acceleration=lambda t: (A * np.cos(W * t), 0.0))

    if first == "force":
        force()
        sim.set_velocity((0.0, 0.01))
    else:
        if first == "velocity":
            sim.set_velocity((0.0, 0.01))
        force()
    error = []
    for _ in range(5):
        sim.run(steps=11)
        error.append(sim.velocity()[0] - A / W * np.sin(W * sim.time))
    bound = A * dt * (W * dt if refine is None else 0.15)  # refined: known issue 25 at the edge
    assert np.abs(error).max() < bound
    across = np.abs(sim.velocity()[1] - (0.0 if first == "neither" else 0.01)).max()
    assert across < (1e-12 if refine is None else bound)


@pytest.mark.parametrize("refine", [None, REFINED])
def test_force_of_position_and_time_is_second_order(refine):
    """a = A sin(K y) cos(W t) along x against viscosity: error / 4 with half
    the cell size and a quarter of the time step."""
    errors = []
    for cells in (32, 64):
        sim = _box(cells, refine)
        sim.set_body_force_field(lambda x, y, t: (A * np.sin(K * y) * np.cos(W * t), 0.0))
        sim.run(time=0.5)
        u = sim.velocity(level=0)[0]
        y = sim.coordinates(level=0)[1]
        errors.append(np.abs(u - A * np.sin(K * y) * _answer(sim.time, NU * K**2)).max())
    print(errors)
    assert errors[1] < errors[0] / 3.4
    assert errors[1] < 2e-3 * A / W


@pytest.mark.parametrize("refine", [None, REFINED])
def test_force_field_in_time_on_every_level(refine):
    """A force field that does not depend on x, y is exact up to O(dt^2) on
    every level: u = A sin(W t) / W."""
    sim = _box(refine=refine)
    sim.set_body_force_field(pressure_gradient=lambda x, y, t: (2.0 * A * np.cos(W * t), 0.0))
    sim.run(time=0.6)
    dt = sim.units.dt
    assert np.abs(sim.velocity()[0] - A / W * np.sin(W * sim.time)).max() < A * dt * (W * dt)


@pytest.mark.parametrize("refine", [None, REFINED])
def test_source_of_position_and_time_is_second_order(refine):
    """dC/dt = KAPPA lap C + 3 sin(K y) cos(W t), given to add_scalar; and a
    uniform rate(t) with a velocity term and a steady function of position."""
    errors = []
    for cells in (32, 64) if refine else (64, 128):
        sim = _box(cells, refine)
        i = sim.add_scalar(KAPPA, source=lambda x, y, t: 3.0 * np.sin(K * y) * np.cos(W * t))
        sim.run(time=0.5)
        y = sim.coordinates(level=0)[1]
        errors.append(np.abs(sim.scalar(i, level=0) - 3.0 * np.sin(K * y)
                             * _answer(sim.time, KAPPA * K**2)).max())
    print(errors)
    # at 32 cells the errors in space and in time partly cancel, which lowers the ratio
    # (measured: 3.8 on the uniform grid, 2.9 at the level edge of the refined one)
    assert errors[1] < errors[0] / (2.8 if refine else 3.6)
    assert errors[1] < 2e-3 * 3.0 / W

    sim = _box(refine=refine)
    i = sim.add_scalar(KAPPA)
    sim.set_scalar_source(i, rate=lambda t: np.cos(W * t), field=lambda x, y: 0.0 * x + 0.5)
    sim.run(time=0.5)
    exact = np.sin(W * sim.time) / W + 0.5 * sim.time
    assert np.abs(sim.scalar(i) - exact).max() < (W * sim.units.dt) ** 2 / W


def test_every_holds_the_value_of_the_middle():
    """Times of the evaluations, and an error that falls with the square of
    every, at most (W every)^2 / 8 of the velocity amplitude A / W."""
    errors = {}
    for k in (1, 5, 10):
        sim, calls = _box(), []
        dt = sim.units.dt

        def force(x, y, t):
            calls.append(t / dt)
            return A * np.cos(W * t), 0.0

        sim.set_body_force_field(force, every=k * dt)
        errors[k] = 0.0
        for _ in range(80):                             # the pieces of the run do not matter
            sim.run(steps=1)
            error = np.abs(sim.velocity()[0] - A / W * np.sin(W * sim.time)).max()
            errors[k] = np.maximum(errors[k], error / (A / W))
        assert calls == pytest.approx([0.0] + [n + (k + 1) / 2 for n in range(0, 80, k)])
        assert errors[k] < (W * k * dt) ** 2 / 8
    print(errors)
    assert errors[10] / errors[5] == pytest.approx(4, rel=0.05)


@pytest.mark.parametrize("refine", [None, REFINED])
def test_restart_and_new_start(refine, tmp_path):
    """A run from a checkpoint equals the run that wrote it, bit for bit;
    set_velocity during a run starts again at t = 0, with the terms of t = 0."""
    def case():
        sim = _box(refine=refine)
        sim.add_scalar(KAPPA, source=lambda x, y, t: np.sin(K * x) * np.cos(W * t))
        sim.set_body_force_field(lambda x, y, t: (A * np.sin(K * y) * np.cos(W * t), 0.0),
                                 every=5 * sim.units.dt)
        sim.set_body_force(lambda t: (0.0, A * np.cos(W * t)))
        return sim

    one, two = case(), case()
    one.run(steps=13)
    one.solver.save_checkpoint(tmp_path / "a.chk")
    two.solver.load_checkpoint(tmp_path / "a.chk")
    assert np.array_equal(one.velocity(), two.velocity())
    assert np.array_equal(one.scalar(), two.scalar())
    first = one.run(steps=14).velocity()
    assert np.array_equal(first, two.run(steps=14).velocity())
    assert np.array_equal(one.scalar(), two.scalar())
    one.set_velocity((0.0, 0.0))                        # one new start: t = 0
    one.set_scalar(0.0)
    assert one.time == 0 and np.abs(one.velocity()).max() < 1e-15
    assert np.abs(one.run(steps=27).velocity() - first).max() < 1e-13


@pytest.mark.parametrize("refine", [None, REFINED])
def test_steady_functions_and_replacing(refine):
    """f(x, y) is as before and evaluated once; a steady term replaces one that
    depends on time; the force of a background stays."""
    sim, calls = _box(refine=refine, background_velocity=lambda x, y: (0.1 * np.sin(K * y), 0.0)), []

    def steady(x, y, scale=1.0):                        # an argument with a default is not the time
        calls.append(1)
        return scale * A + 0.0 * x, 0.0

    sim.set_body_force(lambda t: (5.0, 0.0))
    sim.set_body_force((0.0, 0.0))
    sim.set_body_force_field(lambda x, y, t: (5.0, 0.0))
    sim.set_body_force_field(steady)
    sim.set_velocity((0.0, 0.0), total=False)
    sim.run(steps=20)
    assert len(calls) == sim.levels and not sim.solver._timed
    u = sim.velocity(total=False)
    assert np.abs(u[0] - A * sim.time).max() < 0.15 * A * sim.units.dt
    assert np.abs(u[1]).max() < 0.15 * A * sim.units.dt
    sim.set_body_force_field(lambda x, y, t: (0.0, 0.0))  # the background is still held
    sim.run(steps=20)
    assert np.abs(sim.velocity(total=False)[0] - u[0].mean()).max() < A * sim.units.dt


def test_errors_of_functions():
    sim = _box()
    sim.add_scalar(KAPPA)
    with pytest.raises(ValueError, match="every= is for a function of the time"):
        sim.set_body_force((1.0, 0.0), every=0.1)
    with pytest.raises(ValueError, match="every must be at least half a time step"):
        sim.set_body_force(lambda t: (1.0, 0.0), every=0.0)
    with pytest.raises(ValueError, match="takes all 2 coordinates and then t"):
        sim.set_body_force_field(lambda x, t: (1.0, 0.0))
    with pytest.raises(ValueError, match="force density must return 2 components, got 1"):
        sim.set_body_force_field(pressure_gradient=lambda x, y, t: (x,))
    sim = _box()
    sim.set_body_force(lambda t: (1.0, 0.0))
    with pytest.raises(NotImplementedError, match="call run and probe in turn"):
        sim.solver.run_probes(2, [(1, 1)])
    with pytest.raises(NotImplementedError, match="depends on time"):
        sim.solver.unsteady_adjoint(steps=2)
    from lattiflow import ecs
    with pytest.raises(NotImplementedError, match="depends on time"):
        ecs.FlowMap(sim.solver)


def test_immersed_body_with_an_oscillating_force():
    """A refined grid takes a uniform force that depends on time together with
    an immersed body, added after the force, and then a force field."""
    from lattiflow import circle
    sim = _box(refine=[((0.1, 0.1), (0.9, 0.9), 1)])
    sim.set_body_force(lambda t: (A * np.cos(W * t), 0.0))
    body = sim.add_geometry(circle((0.5, 0.5), 0.1), method="ibm")
    sim.run(steps=8)
    assert sim.force(body)[0] > 0
    sim.set_body_force_field(lambda x, y, t: (0.0 * x, A))
    across = sim.force(body)[1]
    sim.run(steps=8)
    assert sim.force(body)[1] > 100 * abs(across)


@pytest.mark.parametrize("refine", [None, [((0.0, 0.0), (8e-3, 8e-3), 1)]])
def test_stokes_layer(refine):
    """Water over a plate, driven to and fro by a uniform pressure gradient in
    time, started on the exact periodic solution."""
    nu, u0, w = 1e-6, 0.01, 2 * np.pi / 10
    delta = np.sqrt(2 * nu / w)
    sim = Simulation(x=(0, 8e-3), y=(0, 16e-3), length=16e-3, cells=32, velocity=u0, viscosity=nu,
                     density=1000.0, periodic=(True, False), device="cpu",
                     refine=refine)
    sim.set_boundary("y+", "free_slip")
    sim.set_body_force(pressure_gradient=lambda t: (1000.0 * u0 * w * np.cos(w * t), 0.0))
    sim.set_velocity(lambda x, y: (u0 * np.exp(-y / delta) * np.sin(y / delta), 0.0))
    sim.run(time=2.5)
    y, t = sim.coordinates()[1], sim.time
    exact = u0 * (np.sin(w * t) - np.exp(-y / delta) * np.sin(w * t - y / delta))
    error = np.abs(sim.velocity()[0] - exact).max() / u0
    print(error)
    assert error < 0.01

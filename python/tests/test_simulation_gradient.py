"""``Simulation.gradient``: the discrete adjoint in the units of the simulation."""
import numpy as np
import pytest

import lattiflow as lf
from lattiflow import adjoint

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
U, P, D, T_HOT = 0.1, 2.0, 2e-4, 3.0  # m/s, Pa, m²/s, K


def channel(device="cpu", velocity=U, pressure=P, diffusivity=D, hot=T_HOT, rate=None, scalar=True, steps=12000):
    """A channel with an obstacle, a hot lower wall and some drag, in SI units with dx, dt and the
    density far from 1; the simulation, and the ids of the inlet, the outlet, the hot wall and the obstacle."""
    sim = lf.Simulation((0.024, 0.012), ref_length=0.012, cells=12, ref_velocity=0.1, viscosity=2e-4, density=800.0,
                        periodic=(False, False), device=device, precision="double")
    if scalar:
        sim.add_scalar(diffusivity, name="T")
    value = (lambda v: {"scalar": {"T": v}}) if scalar else (lambda v: {})
    ids = (sim.set_boundary("x-", "velocity", velocity=(velocity, 0.0), **value(0.0)),
           sim.set_boundary("x+", "pressure", pressure=pressure),
           sim.set_boundary("y-", "wall", **value(hot)))
    sim.set_boundary("y+", "wall")
    body = sim.add_boundary("wall")
    g = np.zeros(sim.shape, np.uint8)
    g[8:10, 5:7] = body
    sim.set_geometry(g)
    drag = np.zeros(sim.shape)
    drag[12:18, 2:9] = 5.0  # 1/s
    full = np.zeros(sim.solver.shape)
    full[sim._inner] = drag if rate is None else rate
    sim.solver.set_brinkman(full * sim.units.dt)
    sim.set_velocity((velocity, 0.0))
    sim.run(steps=steps)
    return sim, ids + (body,), drag


def objectives(sim, ids):
    """name: (objective, its value from the output of the simulation)."""
    dx, fluid = sim.units.dx, sim.geometry() == 0
    u, rho, T = sim.velocity(), sim.density() / sim.units.rho0, sim.scalar("T")
    target, weight = np.stack([0.5 * U + 0 * T, 0 * T]), np.zeros(sim.shape)
    weight[20, 3:9] = 2.0
    points = [(20, 3), (21, 8)]
    return {
        "pressure": (adjoint.mean_pressure(sim, 0, 3), sim.pressure()[3][fluid[3]].mean()),
        "flow rate": (adjoint.flow_rate(sim, 0, 15), (rho * u[0])[15].sum() * dx),
        "drag": (adjoint.force(ids[3], (1.0, 0.0)), sim.force(ids[3])[0]),
        "target": (adjoint.velocity_target(target, weight), (weight / 2 * ((u - target) ** 2).sum(0)).sum()),
        "mean T": (adjoint.mean_scalar(sim, s="T"), T[fluid].mean()),
        "T at points": (adjoint.scalar_at(sim, points, "T"), sum(T[p] for p in points)),
        "heat": (adjoint.boundary_flux(ids[2]), sim.scalar_flux(ids[2], "T"))}


@pytest.mark.parametrize("device", DEVICES)
def test_objectives_are_the_outputs(device):
    sim, ids, _ = channel(device)
    for name, (objective, value) in objectives(sim, ids).items():
        got = sim.gradient(objective, max_steps=1)["objective"]
        assert got == pytest.approx(value, rel=1e-6), name


@pytest.mark.parametrize("name", ["pressure", "drag", "heat", "losses"])
def test_gradients_are_the_differences(name):
    """Each input is changed in its own unit (m/s, Pa, 1/s, m²/s, K) and the run repeated."""
    sim, ids, drag = channel()

    def objective(sim):
        return adjoint.dissipation() if name == "losses" else objectives(sim, ids)[name][0]
    r = sim.gradient(objective(sim))
    assert r["converged"] and r["gradient"].shape == sim.shape

    def difference(h, **change):
        j = [sim.gradient(objective(sim), max_steps=1)["objective"]
             for sim in (channel(**{k: v(s * h) for k, v in change.items()})[0] for s in (1, -1))]
        return (j[0] - j[1]) / (2 * h)
    cell = np.zeros(sim.shape)
    cell[14, 4] = 1.0
    inlet, outlet, wall, _ = ids
    pairs = {
        "velocity": (difference(1e-4, velocity=lambda h: U + h), r["boundary_gradient"][inlet, 0]),
        "pressure": (difference(0.05, pressure=lambda h: P + h), r["boundary_gradient"][outlet, 3]),
        "rate": (difference(0.05, rate=lambda h: drag + h * cell), r["gradient"][14, 4])}
    if name == "heat":
        pairs["diffusivity"] = (difference(1e-7, diffusivity=lambda h: D + h), r["diffusivity_gradient"].sum())
        pairs["wall value"] = (difference(0.01, hot=lambda h: T_HOT + h), r["scalar_boundary_gradient"][wall, 0])
    for what, (wanted, got) in pairs.items():
        assert got == pytest.approx(wanted, rel=2e-4), what


@pytest.mark.parametrize("device", DEVICES)
def test_over_a_time(device):
    """The numbers of ``Solver.unsteady_adjoint`` after conversion; the integral is the mean times the time."""
    sim, ids, _ = channel(device, scalar=False, steps=50)
    u, before = sim.units, sim.velocity()
    time, start, steps = 30 * u.dt, 10 * u.dt, 30
    force = adjoint.force(ids[3], (1.0, 0.0))
    r = sim.gradient(force, time, average_from=start)
    s = sim.solver.unsteady_adjoint(force, steps, average_from=11)
    newton = u.factor("force_per_length")
    assert r["objective"] == pytest.approx(s["objective"] * newton, rel=1e-12)
    np.testing.assert_allclose(r["gradient"], s["gradient"][sim._inner] * newton * u.dt, rtol=1e-12,
                               atol=1e-12 * np.abs(r["gradient"]).max())
    np.testing.assert_allclose(r["boundary_gradient"][:, :3],
                               s["boundary_gradient"][:, :3] * newton / u.factor("velocity"), rtol=1e-12,
                               atol=1e-12 * np.abs(r["boundary_gradient"]).max())  # two runs on a GPU: round-off
    whole = sim.gradient(force, time, average_from=start, average=False)
    assert whole["objective"] == pytest.approx(r["objective"] * 20 * u.dt, rel=1e-12)
    np.testing.assert_allclose(whole["gradient"], r["gradient"] * 20 * u.dt, rtol=1e-10,
                               atol=1e-10 * np.abs(whole["gradient"]).max())
    np.testing.assert_array_equal(sim.velocity(), before)  # the state did not change
    last = sim.gradient(None, time, final=adjoint.mean_pressure(sim, 0, 3))
    sim.run(steps=31)  # J at step 30 has the values that the outputs show one step later
    assert last["objective"] == pytest.approx(sim.pressure()[3].mean(), rel=1e-9)


def test_wrong_input():
    sim = channel(scalar=False, steps=1)[0]
    with pytest.raises(ValueError, match="need time"):
        sim.gradient(adjoint.dissipation(), average=False)
    with pytest.raises(ValueError, match="at least one time step"):
        sim.gradient(adjoint.dissipation(), sim.units.dt, average_from=sim.units.dt)
    with pytest.raises(ValueError, match=r"Objective.a must have shape \(24, 12\)"):
        sim.gradient(adjoint.Objective(a=np.ones(sim.solver.shape)))
    fine = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=32, ref_velocity=1.0, viscosity=0.02, density=1.0,
                         periodic=(True, True), refine=[((0.2, 0.2), (0.6, 0.6), 1)], device="cpu")
    with pytest.raises(NotImplementedError, match="refined"):
        fine.gradient(adjoint.dissipation())

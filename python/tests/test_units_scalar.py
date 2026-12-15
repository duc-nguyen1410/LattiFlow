"""Scalars in the physical-units front end (lattiflow.Simulation, docs/units-guide.md):
conduction between two walls, the diffusivity in m^2/s from the decay of a sine
mode, a Simulation against the same case set up on Solver in lattice units, the
snapshot writer, and the error messages."""
import numpy as np
import pytest

import lattiflow
from lattiflow import runner
from lattiflow.units import Simulation

# water in a channel of height 1 mm at about 1 cm/s
NU, RHO, H, U = 1.0e-6, 1000.0, 1.0e-3, 0.01
KW = dict(length=H, velocity=U, viscosity=NU, density=RHO, device="cpu")


def test_conduction_between_two_walls_is_linear_in_metres():
    """Walls held at 290 and 310: the steady profile is the straight line
    through the wall values at y = -H/2 and y = +H/2."""
    sim = Simulation(x=(0, H / 4), y=(-H / 2, H / 2), cells=16, periodic=(True, False), **KW)
    i = sim.add_scalar(1.0e-6, initial=300.0)                 # m^2/s
    assert i == 0 and sim.solver.num_scalars == 1
    assert sim.solver.scalar_diffusivity(0) == pytest.approx(
        1.0e-6 * sim.units.dt / sim.units.dx ** 2, rel=1e-14)
    assert np.array_equal(sim.scalar(), np.full(sim.shape, 300.0))
    sim.set_boundary("y-", "wall", scalar=290.0)
    sim.set_boundary("y+", "wall", scalar=310.0)
    sim.run(time=4.0)                                         # 39 diffusion times H^2/(pi^2 kappa)
    x, y = sim.coordinates()
    exact = 290.0 + 20.0 * (y + H / 2) / H
    c = sim.scalar(i)
    assert c.shape == sim.shape == (4, 16)
    assert np.abs(c - exact).max() < 1e-9                     # measured 1.1e-11 (values near 300)


def test_diffusivity_from_the_decay_of_a_sine_mode():
    """Periodic box at rest: the mode sin(k x) decays at the rate kappa k^2 (1/s).
    Twice the cells with a quarter of the time step (the same lattice
    diffusivity, 0.16): the error falls four times."""
    kappa, k = 1.0e-6, 2 * np.pi / H
    rate = {}
    for cells, lattice_velocity in ((32, 0.05), (64, 0.025)):
        sim = Simulation(size=(H, H / 8), cells=cells, lattice_velocity=lattice_velocity, **KW)
        sim.add_scalar(kappa)
        x, _ = sim.coordinates()
        mode = np.sin(k * x)[:, None] * np.ones(sim.shape)
        sim.set_scalar(1.0 + 0.5 * mode)
        sim.run(time=0.5 / (kappa * k * k))
        amplitude = 2 * np.mean((sim.scalar() - 1.0) * mode)
        rate[cells] = np.log(0.5 / amplitude) / sim.time
        assert abs(sim.scalar().mean() - 1.0) < 1e-13        # conserved
    exact = kappa * k * k                                     # 39.48 1/s
    error = {cells: abs(r / exact - 1) for cells, r in rate.items()}
    assert error[32] < 1.0e-3                                 # measured 7.5e-4
    assert error[64] < 2.5e-4                                 # measured 1.9e-4
    assert 3.5 < error[32] / error[64] < 4.5                  # measured 3.99: second order


def _heated_channel(sim_or_none):
    """Inlet carrying scalar 0 = 1, outlet, lower wall holding scalar 1 at 5."""
    nx, ny = 32, 16
    y = (np.arange(ny) + 0.5) / ny
    c0 = np.ones((nx, ny)) * y                                # initial field of scalar 0
    if sim_or_none is not None:
        sim = sim_or_none
        a = sim.add_scalar(1.0e-6)
        b = sim.add_scalar(2.0e-6, initial=3.0)
        sim.set_boundary("x-", "velocity", velocity=(U, 0.0), scalar=[1.0, None])
        sim.set_boundary("x+", "pressure", pressure=0.0)
        sim.set_boundary("y-", "wall", scalar=[None, 5.0])
        sim.set_scalar(c0)
        sim.run(steps=300)
        return sim.scalar(a), sim.scalar(b), sim.velocity()
    un = lattiflow.Units.from_flow(H, ny, U, NU, RHO)
    d = [float(un.to_lattice(kappa, "viscosity")) for kappa in (1.0e-6, 2.0e-6)]
    assert d == pytest.approx([0.08, 0.16], rel=1e-14)        # kappa dt / dx^2
    u_lat = un.to_lattice(U, "velocity")
    assert u_lat == pytest.approx(0.05, rel=1e-14)
    s = lattiflow.Solver((nx + 2, ny + 2), tau=un.tau, device="cpu")
    wall = s.add_boundary("wall")
    s.add_scalar(d[0])
    s.add_scalar(d[1])
    s.set_scalar(3.0, 1)
    inlet = s.add_boundary("velocity", velocity=(u_lat, 0.0), scalar=[1.0, None])
    outlet = s.add_boundary("pressure", density=1.0)
    hot = s.add_boundary("wall", scalar=[None, 5.0])
    ids = np.zeros(s.shape, dtype=np.uint8)
    ids[0], ids[-1] = inlet, outlet
    ids[:, 0], ids[:, -1] = hot, wall
    s.geometry = ids
    s.set_scalar(np.pad(c0, 1, mode="edge"), 0)
    s.run(300)
    inner = (slice(1, -1), slice(1, -1))
    return (s.scalar(0)[inner], s.scalar(1)[inner],
            s.velocity()[(slice(None),) + inner] * un.factor("velocity"))


def test_simulation_scalars_are_bit_identical_to_solver():
    """The same bits as a Solver given the converted values (the conversion
    itself, kappa dt / dx^2, is exact to rounding: 1e-14 above)."""
    sim = Simulation((2 * H, H), cells=16, periodic=(False, False), **KW)
    a = _heated_channel(sim)
    b = _heated_channel(None)
    for fa, fb in zip(a, b):
        assert np.array_equal(fa, fb)
    assert a[0].min() < 0.5 and a[1].max() > 3.5              # both scalars have moved
    assert not np.array_equal(a[0], a[1])


def test_buoyancy_accelerates_the_fluid_at_g_beta_delta_c():
    """Periodic box, scalar uniform at reference + 2 K: every cell feels the
    acceleration -g beta (C - reference), so the velocity gains that times t,
    in m/s. (The gain between two times: a force set after the initial
    state adds half a step once, 1/64 of the velocity here.)"""
    g, beta, t = (0.0, -9.81), 2.0e-4, 0.01
    sim = Simulation((H, H), cells=16, periodic=(True, True), **KW)
    sim.add_scalar(1.0e-6, initial=302.0, expansion=beta, reference=300.0)
    sim.set_gravity(g)
    assert sim.solver.gravity == pytest.approx(
        (0.0, -9.81 * sim.units.dt ** 2 / sim.units.dx), rel=1e-14)
    sim.run(time=t)
    u0, t0 = sim.velocity(), sim.time
    sim.run(time=t)
    u = sim.velocity() - u0
    exact = 9.81 * beta * 2.0 * (sim.time - t0)
    assert np.abs(u[0]).max() < 1e-15
    assert np.abs(u[1] / exact - 1).max() < 1e-10


def test_a_number_and_a_uniform_array_start_the_same_run():
    out = []
    for value in (0.7, np.full((32, 16), 0.7)):
        sim = Simulation((2 * H, H), cells=16, periodic=(False, False), **KW)
        sim.add_scalar(1.0e-6)
        sim.set_boundary("x-", "velocity", velocity=(U, 0.0), scalar=1.0)
        sim.set_boundary("x+", "pressure")
        sim.set_boundary("y+", "wall", scalar=2.0)
        sim.set_scalar(value)
        out.append(sim.run(steps=200).scalar())
    assert np.array_equal(*out)


def test_snapshots_store_the_scalar(tmp_path):
    sim = Simulation(x=(0, H / 4), y=(-H / 2, H / 2), cells=16, periodic=(True, False), **KW)
    sim.add_scalar(1.0e-6)
    sim.add_scalar(1.0e-6, initial=2.0)
    sim.set_boundary("y+", "wall", scalar=[1.0, None])
    series = runner.NpzSeries(tmp_path / "s", fields={"scalar": "scalar",
                                                      "salt": lambda s: s.scalar(1)})
    run = runner.Runner(sim, stop_step=40, progress=None)
    run.add_output(series, runner.EverySteps(20))
    run.run()
    data = runner.load_npz(tmp_path / "s")
    assert data["scalar"].shape[1:] == sim.shape and data["salt"].shape[1:] == sim.shape
    assert np.array_equal(data["scalar"][-1], sim.scalar(0))
    assert np.array_equal(data["salt"][-1], sim.scalar(1))
    assert np.array_equal(data["y"], sim.coordinates()[1])


def test_scalar_errors_say_what_is_wrong():
    sim = Simulation((2 * H, H), cells=16, periodic=(True, False), **KW)
    with pytest.raises(IndexError, match="no scalar: call add_scalar first"):
        sim.scalar()
    sim.add_scalar(1.0e-6)
    with pytest.raises(IndexError, match="from 0 to 0.*got 1"):
        sim.scalar(1)
    with pytest.raises(IndexError, match="got -1"):
        sim.scalar(-1)
    with pytest.raises(IndexError, match="got 2"):
        sim.set_scalar(1.0, 2)
    with pytest.raises(ValueError, match=r"shape \(32, 16\).*got \(34, 18\)"):
        sim.set_scalar(np.zeros((34, 18)))
    with pytest.raises(ValueError, match="'flux' is not wrapped"):
        sim.set_boundary("y-", "wall", scalar=1.0, scalar_bc="flux")


# ---- buoyancy= : the coefficient in front of the scalar in the momentum equation ----

def _box(**kw):
    return Simulation((1.0, 1.0), length=1.0, cells=16, velocity=1.0, viscosity=0.05,
                      density=1.0, periodic=(True, True), device="cpu", **kw)


def test_buoyancy_vector_equals_gravity_times_expansion():
    """buoyancy=(0, g beta) gives the same run, bit for bit, as gravity
    (0, -g) with expansion=beta."""
    g, beta = 9.81, 2.0e-4
    a = _box()
    a.add_scalar(1.0e-3, initial=2.0, expansion=beta, reference=1.0)
    a.set_gravity((0.0, -g))
    b = _box()
    b.add_scalar(1.0e-3, initial=2.0, reference=1.0, buoyancy=(0.0, g * beta))
    x, y = a.coordinates()
    c0 = 1.0 + np.sin(2 * np.pi * x)[:, None] * np.ones_like(y)[None, :]
    for s in (a, b):
        s.set_scalar(c0)
        s.run(steps=50)
    # the solver stores gravity * expansion split differently: compare closely, not by bits
    assert np.abs(a.velocity()).max() > 0
    np.testing.assert_allclose(b.velocity(), a.velocity(), rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(b.scalar(), a.scalar(), rtol=1e-12, atol=1e-15)


def test_buoyancy_coefficient_accelerates_the_fluid():
    """A uniform excess dC in a periodic box: du/dt = buoyancy * dC, in the
    units of the user (here a dimensionless coefficient of 3)."""
    sim = _box()
    sim.add_scalar(1.0e-3, initial=0.5, reference=0.25, buoyancy=(0.0, 3.0))
    sim.run(time=0.05)
    u0, t0 = sim.velocity(), sim.time
    sim.run(time=0.05)
    gain = (sim.velocity() - u0)[1]
    exact = 3.0 * 0.25 * (sim.time - t0)
    assert np.abs(gain - exact).max() <= 1e-10 * exact
    assert np.abs((sim.velocity() - u0)[0]).max() <= 1e-12


def test_two_scalars_with_opposite_buoyancy_cancel():
    """Temperature and salinity with coefficients +1 and -0.5: with dT = 1
    and dS = 2 the two forces cancel and the fluid stays at rest."""
    sim = _box()
    sim.add_scalar(1.0e-3, initial=1.0, buoyancy=(0.0, 1.0))
    sim.add_scalar(1.0e-4, initial=2.0, buoyancy=(0.0, -0.5))
    sim.run(steps=40)
    assert np.abs(sim.velocity()).max() <= 1e-13
    only_t = _box()
    only_t.add_scalar(1.0e-3, initial=1.0, buoyancy=(0.0, 1.0))
    only_t.run(steps=40)
    assert np.abs(only_t.velocity()[1]).max() > 1e-3


def test_buoyancy_errors():
    sim = _box()
    with pytest.raises(ValueError, match="one per axis"):
        sim.add_scalar(1.0e-3, buoyancy=(0.0, 1.0, 0.0))
    with pytest.raises(ValueError, match="not both"):
        sim.add_scalar(1.0e-3, expansion=1.0, buoyancy=(0.0, 1.0))
    sim.add_scalar(1.0e-3, buoyancy=(0.0, 1.0))
    with pytest.raises(ValueError, match="one direction of gravity"):
        sim.add_scalar(1.0e-3, buoyancy=(1.0, 0.0))
    with pytest.raises(ValueError, match="not both"):
        sim.set_gravity((0.0, -1.0))
    assert sim.solver.num_scalars == 1          # the refused calls added nothing
    other = _box()
    other.set_gravity((0.0, -1.0))
    with pytest.raises(ValueError, match="set_gravity was called"):
        other.add_scalar(1.0e-3, buoyancy=(0.0, 1.0))
    passive = _box()
    passive.add_scalar(1.0e-3, buoyancy=(0.0, 0.0))   # zero: a passive scalar
    passive.set_gravity((0.0, -1.0))                  # so gravity may still be set

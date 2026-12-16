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


@pytest.mark.parametrize("refine", [None, [((0.5, 0.0), (1.0, 1.0), 1)]])
def test_set_scalar_takes_a_function_of_position(refine):
    """The value at the centre of every cell of every level, in metres."""
    sim = Simulation(x=(-1.0, 1.0), y=(0.0, 0.875), length=1.0, cells=16, velocity=1.0,
                     viscosity=0.02, density=1.0, periodic=(True, False), refine=refine,
                     device="cpu")
    sim.add_scalar(0.02)
    i = sim.add_scalar(0.02)
    sim.set_scalar(lambda x, y: 1.0 - y + 0.1 * x, i)
    x, y = np.meshgrid(*sim.coordinates(), indexing="ij")
    coarse = np.asarray(sim.level_map()) < sim.levels - 1      # shows the value of the coarse centre
    h = 2 * sim.cell_size()
    xc, yc = (np.where(coarse, lo + (np.floor((a - lo) / h) + 0.5) * h, a)
              for a, lo in ((x, -1.0), (y, 0.0)))
    assert coarse.any() == (refine is not None)
    assert np.abs(sim.scalar(i) - (1.0 - yc + 0.1 * xc)).max() < 1e-14
    assert not sim.scalar(0).any()
    sim.set_scalar(lambda x, y: 0.25, i)                       # a constant works too
    assert np.abs(sim.scalar(i) - 0.25).max() < 1e-15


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


# ---- flux and Robin faces in SI units -------------------------------------------
KAPPA = 4.0e-6            # m^2/s; with 8 cells across H the lattice diffusivity is 0.16


def _slab():
    """Fluid at rest between the faces y = 0 and y = H, 8 cells, scalar at 300."""
    sim = Simulation(x=(0, H / 2), y=(0, H), cells=8, periodic=(True, False), **KW)
    sim.add_scalar(KAPPA, initial=300.0)
    return sim


@pytest.mark.parametrize("face, other", [("y-", "y+"), ("y+", "y-")])
@pytest.mark.parametrize("q", [0.04, -0.04])                  # K m/s
def test_flux_face_gives_the_slope_q_over_kappa(face, other, q):
    """A face with the flux q into the fluid and a face held at 300: the steady
    profile is linear with -kappa dC/dn = q, n the distance from the flux face
    (the normal pointing into the fluid). Positive q heats the fluid."""
    sim = _slab()
    sim.set_boundary(face, "wall", scalar=q, scalar_bc="flux")
    sim.set_boundary(other, "wall", scalar=300.0)
    assert sim.solver.scalar_diffusivity(0) == pytest.approx(0.16, rel=1e-14)
    sim.run(time=5.0)             # 49 decay times 4 H^2 / (pi^2 kappa) of the slowest mode
    y = sim.coordinates()[1]
    n = y if face == "y-" else H - y
    exact = 300.0 + q / KAPPA * (H - n)                       # 300 +- 10 K at the flux face
    c = sim.scalar()
    assert np.sign(c[0, 0 if face == "y-" else -1] - 300.0) == np.sign(q)
    assert np.abs(c - exact).max() < 1e-10                    # measured 1.2e-11 K (values near 300)
    slope = np.polyfit(n, c[0], 1)[0]                         # K/m
    assert abs(slope / (-q / KAPPA) - 1) < 1e-11              # measured 1.1e-12


@pytest.mark.parametrize("h", [8.0e-3, 8.0e-2])               # m/s: Biot number h H / kappa = 2, 20
def test_robin_face_balances_conduction_and_transfer(h):
    """A face held at 300 and a Robin face with surroundings at 280: the steady
    profile is linear and the flux into the fluid at the Robin face,
    -kappa dC/dn = h (C_inf - C_face), equals the conduction through the slab,
    so C_face = (300 + Bi C_inf) / (1 + Bi) with Bi = h H / kappa."""
    c_inf = 280.0
    sim = _slab()
    sim.set_boundary("y-", "wall", scalar=300.0)
    sim.set_boundary("y+", "wall", scalar=c_inf, scalar_bc="robin", scalar_transfer=h)
    sim.run(time=5.0)
    y = sim.coordinates()[1]
    biot = h * H / KAPPA
    c_face = (300.0 + biot * c_inf) / (1 + biot)              # 286.67 and 280.95
    c = sim.scalar()
    assert np.abs(c - (300.0 + (c_face - 300.0) * y / H)).max() < 1e-11   # measured 1.5e-12 K
    slope, at_zero = np.polyfit(y, c[0], 1)
    # value on the Robin face; measured 1.8e-12 K
    assert abs(slope * H + at_zero - c_face) < 1e-11
    # flux into the fluid at y+ (n = -y): -kappa dC/dn = kappa dC/dy
    assert KAPPA * slope == pytest.approx(h * (c_inf - c_face), rel=1e-12)   # measured 1.1e-13


def _flux_robin_channel(sim_or_none):
    """Inlet and outlet; lower wall: flux for scalar 0, value for scalar 1;
    upper wall: insulated for scalar 0, Robin for scalar 1."""
    nx, ny, q, h, c_inf = 32, 16, 2.0e-3, 4.0e-3, 2.0
    if sim_or_none is not None:
        sim = sim_or_none
        a = sim.add_scalar(1.0e-6)
        b = sim.add_scalar(2.0e-6, initial=3.0)
        sim.set_boundary("x-", "velocity", velocity=(U, 0.0), scalar=[1.0, None])
        sim.set_boundary("x+", "pressure", pressure=0.0)
        sim.set_boundary("y-", "wall", scalar=[q, 5.0], scalar_bc=["flux", "auto"])
        sim.set_boundary("y+", "wall", scalar=[None, c_inf], scalar_bc=["auto", "robin"],
                         scalar_transfer=[None, h])
        sim.run(steps=300)
        return sim.scalar(a), sim.scalar(b), sim.velocity()
    un = lattiflow.Units.from_flow(H, ny, U, NU, RHO)
    q_lat, h_lat = float(un.to_lattice(q, "velocity")), float(un.to_lattice(h, "velocity"))
    assert q_lat == pytest.approx(q * un.dt / un.dx, rel=1e-14)       # 0.01
    assert h_lat == pytest.approx(h * un.dt / un.dx, rel=1e-14)       # 0.02
    s = lattiflow.Solver((nx + 2, ny + 2), tau=un.tau, device="cpu")
    s.add_boundary("wall")
    s.add_scalar(float(un.to_lattice(1.0e-6, "viscosity")))
    s.add_scalar(float(un.to_lattice(2.0e-6, "viscosity")))
    s.set_scalar(3.0, 1)
    inlet = s.add_boundary("velocity", velocity=(un.to_lattice(U, "velocity"), 0.0),
                           scalar=[1.0, None])
    outlet = s.add_boundary("pressure", density=1.0)
    lower = s.add_boundary("wall", scalar=[q_lat, 5.0], scalar_bc=["flux", "auto"])
    upper = s.add_boundary("wall", scalar=[None, c_inf], scalar_bc=["auto", "robin"],
                           scalar_transfer=[0.0, h_lat])
    ids = np.zeros(s.shape, dtype=np.uint8)
    ids[0], ids[-1] = inlet, outlet
    ids[:, 0], ids[:, -1] = lower, upper
    s.geometry = ids
    s.run(300)
    inner = (slice(1, -1), slice(1, -1))
    return (s.scalar(0)[inner], s.scalar(1)[inner],
            s.velocity()[(slice(None),) + inner] * un.factor("velocity"))


def test_flux_and_robin_are_bit_identical_to_solver():
    """The same bits as a Solver given the flux and the transfer coefficient
    times dt / dx (``to_lattice(..., "velocity")``)."""
    sim = Simulation((2 * H, H), cells=16, periodic=(False, False), **KW)
    a = _flux_robin_channel(sim)
    b = _flux_robin_channel(None)
    for fa, fb in zip(a, b):
        assert np.array_equal(fa, fb)
    assert a[0][:, 0].max() > 0.01 and a[1][:, -1].min() < 2.99     # both faces have acted
    # the rules are in use: another flux or coefficient changes the fields
    other = Simulation((2 * H, H), cells=16, periodic=(False, False), **KW)
    other.add_scalar(1.0e-6)
    other.add_scalar(2.0e-6, initial=3.0)
    other.set_boundary("x-", "velocity", velocity=(U, 0.0), scalar=[1.0, None])
    other.set_boundary("x+", "pressure", pressure=0.0)
    other.set_boundary("y-", "wall", scalar=[1.0e-3, 5.0], scalar_bc=["flux", "auto"])
    other.set_boundary("y+", "wall", scalar=[None, 2.0], scalar_bc=["auto", "robin"],
                       scalar_transfer=2.0e-3)                # one number: for every scalar
    other.run(steps=300)
    assert not np.array_equal(other.scalar(0), a[0])
    assert not np.array_equal(other.scalar(1), a[1])


def test_flux_and_robin_errors_say_what_is_wrong():
    sim = Simulation((2 * H, H), cells=16, periodic=(True, False), **KW)
    sim.add_scalar(1.0e-6)
    sim.add_scalar(1.0e-6)
    with pytest.raises(ValueError, match="scalar_bc must be one of .*'flux', 'robin'"):
        sim.set_boundary("y-", "wall", scalar=1.0, scalar_bc="convective")
    with pytest.raises(ValueError, match="one of .*'robin'.*got 'fluxx'"):
        sim.set_boundary("y-", "wall", scalar=[1.0, 2.0], scalar_bc=["flux", "fluxx"])
    with pytest.raises(ValueError, match=r"'robin' needs scalar_transfer=.*m/s"):
        sim.set_boundary("y-", "wall", scalar=280.0, scalar_bc="robin")
    with pytest.raises(ValueError, match=r"'robin' needs scalar_transfer=.*entry 1"):
        sim.set_boundary("y-", "wall", scalar=[1.0, 280.0], scalar_bc=["value", "robin"],
                         scalar_transfer=[1.0e-3, None])
    with pytest.raises(ValueError, match="'flux' needs scalar=: the flux into the fluid"):
        sim.set_boundary("y-", "wall", scalar_bc="flux")
    with pytest.raises(ValueError, match="'robin' needs scalar=: the value of the surroundings"):
        sim.set_boundary("y-", "wall", scalar_bc="robin", scalar_transfer=1.0e-3)
    with pytest.raises(ValueError, match="must not be negative.*got -0.001"):
        sim.set_boundary("y-", "wall", scalar=280.0, scalar_bc="robin", scalar_transfer=-1.0e-3)
    with pytest.raises(ValueError, match="same number in each: got 2 in scalar, 3 in scalar_bc"):
        sim.set_boundary("y-", "wall", scalar=[1.0, 2.0], scalar_bc=["flux"] * 3)
    with pytest.raises(ValueError, match="got 2 in scalar_bc, 3 in scalar_transfer"):
        sim.set_boundary("y-", "wall", scalar=280.0, scalar_bc=["robin", "robin"],
                         scalar_transfer=[1.0e-3] * 3)
    assert sim._faces == {}                                   # nothing was set


# ---- source terms and sponge layers in SI units ----

def _channel(**kw):
    """2 m x 1 m, inlet and outlet in x, walls in y, 32 cells across the height."""
    sim = Simulation((2.0, 1.0), length=1.0, cells=32, velocity=0.1, viscosity=1.0e-3,
                     density=1000.0, periodic=(False, False), device="cpu", **kw)
    sim.set_boundary("x-", "inlet", velocity=(0.1, 0.0))
    sim.set_boundary("x+", "outlet")
    return sim


def test_uniform_source_raises_the_scalar_at_that_rate():
    """Periodic box at rest with Q = 0.5 K/s: C rises by 0.5 K per second."""
    sim = Simulation((1.0, 1.0), length=1.0, cells=16, velocity=1.0, viscosity=0.05,
                     density=1.0, periodic=(True, True), device="cpu")
    sim.add_scalar(1.0e-3, initial=300.0)
    sim.set_scalar_source(0, rate=0.5)
    sim.run(time=0.2)
    assert np.abs(sim.scalar() - (300.0 + 0.5 * sim.time)).max() <= 1e-11


def test_source_equals_the_solver_with_converted_values():
    """rate, the gradient term and a field, against a Solver given the
    lattice values: bit for bit."""
    def build():
        sim = _channel()
        sim.add_scalar(2.0e-3)
        sim.set_boundary("x-", "inlet", velocity=(0.1, 0.0), scalar=0.0)
        sim.set_boundary("x+", "outlet")
        return sim
    a, b = build(), build()
    x, y = a.coordinates()
    q = 0.3 * np.exp(-((x[:, None] - 0.5) ** 2 + (y[None, :] - 0.5) ** 2) / 0.01)
    a.set_scalar_source(0, rate=0.02, velocity=(0.0, -1.5), field=q)
    un = b.units
    pad = np.pad(q, [(o, o) for o in b.origin], mode="edge")
    b.solver.set_scalar_source(0, rate=0.02 * un.dt, velocity=[0.0, -1.5 * un.dx],
                               field=pad * un.dt)
    for s in (a, b):
        s.run(steps=200)
    assert np.abs(a.scalar()).max() > 0
    assert np.array_equal(a.scalar(), b.scalar())
    assert np.array_equal(a.velocity(), b.velocity())
    a.set_scalar_source(0)                       # the defaults remove the source
    b.solver.set_scalar_source(0)
    for s in (a, b):
        s.run(steps=20)
    assert np.array_equal(a.scalar(), b.scalar())


def test_sponge_pulls_velocity_and_scalar_to_the_target_at_the_rate():
    """Uniform rate r in a periodic box: the differences to the targets
    shrink by (1 - r dt/2) / (1 + r dt/2) per step, which is exp(-r t) with a
    relative error (r dt)^2 / 12 in the rate."""
    sim = Simulation((1.0, 1.0), length=1.0, cells=16, velocity=1.0, viscosity=0.05,
                     density=1.0, periodic=(True, True), device="cpu")
    sim.add_scalar(1.0e-3, initial=2.0)
    sim.set_velocity((0.5, 0.0))
    r = 4.0                                            # 1/s
    sim.set_sponge(np.full(sim.shape, r), velocity=(0.1, 0.0), scalars=[5.0])
    n = 64
    sim.run(steps=n)
    h = r * sim.units.dt
    factor = ((1 - h / 2) / (1 + h / 2)) ** n
    assert 0.2 < factor < 0.8                          # the test sees the decay
    du1 = sim.velocity()[0] - 0.1
    dc = sim.scalar() - 5.0
    assert np.abs(dc / (2.0 - 5.0) - factor).max() <= 1e-12
    assert abs(np.log(factor) / (-r * sim.time) - 1) <= h * h / 10
    # the velocity between two times (a force that starts after the initial state adds
    # half a step once, known issue 22)
    sim.run(steps=n)
    du2 = sim.velocity()[0] - 0.1
    assert np.abs(du2 / du1 - factor).max() <= 1e-10


def test_sponge_equals_the_solver_with_converted_values():
    """A ramp layer in metres, a target velocity profile and a scalar target
    profile, against a Solver given the lattice values: bit for bit."""
    def build():
        sim = _channel()
        sim.add_scalar(2.0e-3, initial=1.0)
        sim.set_boundary("x-", "inlet", velocity=(0.1, 0.0), scalar=1.0)
        sim.set_boundary("x+", "outlet")
        return sim
    a, b = build(), build()
    x, y = a.coordinates()
    rate = a.sponge_ramp({"x+": 0.5}, 6.0)             # 0.5 m thick, 6 per second at the face
    assert rate.shape == a.shape and rate.max() <= 6.0 and rate[x < 1.5].max() == 0.0
    assert np.array_equal(rate, lattiflow.sponge_ramp(a.shape, {"x+": 16}, 6.0))
    target_u = np.stack([0.1 * np.ones(a.shape), np.zeros(a.shape)])
    target_c = 1.0 + 0.2 * y[None, :] * np.ones(a.shape)
    a.set_sponge(rate, velocity=target_u, scalars=[target_c])
    un = b.units
    width = [(o, o) for o in b.origin]
    b.solver.set_sponge(np.pad(rate, width, mode="edge") * un.dt,
                        velocity=un.to_lattice(np.pad(target_u, [(0, 0)] + width, mode="edge"),
                                               "velocity"),
                        scalars=[np.pad(target_c, width, mode="edge")])
    for s in (a, b):
        s.run(steps=200)
    assert np.array_equal(a.scalar(), b.scalar())
    assert np.array_equal(a.velocity(), b.velocity())
    plain = build()
    plain.run(steps=200)
    assert not np.array_equal(plain.scalar(), a.scalar())   # the sponge acts
    a.set_sponge(None)                                       # removed again
    b.solver.set_sponge(None)
    for s in (a, b):
        s.run(steps=20)
    assert np.array_equal(a.velocity(), b.velocity())


def test_source_and_sponge_errors():
    sim = _channel()
    with pytest.raises(IndexError, match="no scalar"):
        sim.set_scalar_source(0, rate=1.0)
    sim.add_scalar(1.0e-3)
    with pytest.raises(ValueError, match=r"source field must have shape \(64, 32\)"):
        sim.set_scalar_source(0, field=np.zeros((66, 34)))
    with pytest.raises(ValueError, match="one per axis"):
        sim.set_scalar_source(0, velocity=(1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match=r"sponge rate must have shape \(64, 32\)"):
        sim.set_sponge(np.zeros((66, 34)))
    with pytest.raises(ValueError, match="profile of shape"):
        sim.set_sponge(np.zeros(sim.shape), velocity=(1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="scalar target profile"):
        sim.set_sponge(np.zeros(sim.shape), scalars=[np.zeros((3, 3))])
    with pytest.raises(ValueError, match="unknown face"):
        sim.sponge_ramp({"z+": 0.5}, 1.0)

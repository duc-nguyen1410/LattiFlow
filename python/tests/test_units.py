"""Physical-units front end (lattiflow.units, docs/units-guide.md): conversion
round trips, the worked example of docs/lbm-guide.md section 6.3, the limits
on lattice velocity and relaxation time, Poiseuille flow of water in SI units,
and a Simulation against the same case set up on Solver in lattice units."""
import warnings

import numpy as np
import pytest

import lattiflow
from lattiflow.units import _QUANTITIES, Simulation, Units, UnitsWarning

# water in a channel of height 1 mm at about 1 cm/s: Re = 10
NU, RHO, H, U = 1.0e-6, 1000.0, 1.0e-3, 0.01


def test_conversions_round_trip():
    un = Units(dx=2.5e-4, dt=1.25e-3, rho0=1.2e3)
    v = np.array([0.3, -1.7, 4.0e3])
    for q in _QUANTITIES:
        assert np.allclose(un.to_physical(un.to_lattice(v, q), q), v, rtol=1e-14, atol=0)
        assert np.allclose(un.to_lattice(un.to_physical(v, q), q), v, rtol=1e-14, atol=0)
        assert un.to_physical(1.0, q) == un.factor(q)
    assert np.allclose(un.pressure(un.lattice_density(v)), v, rtol=1e-12, atol=0)
    assert un.steps(un.to_physical(1234, "time")) == 1234
    with pytest.raises(ValueError, match="unknown quantity"):
        un.factor("speed")
    with pytest.raises(ValueError, match="needs viscosity"):
        un.tau


def test_worked_example_of_the_lbm_guide():
    # docs/lbm-guide.md section 6.3 (printed by docs/lbm/units.py) and the table of 6.1
    un = Units.from_flow(length=0.01, cells=64, velocity=0.01, viscosity=1.0e-6, density=1000.0)
    assert f"{un.dx:.4e}" == "1.5625e-04"
    assert f"{un.dt:.4e}" == "7.8125e-04"
    assert f"{un.lattice_viscosity:.5f}" == "0.03200"
    assert f"{un.tau:.5f}" == "0.59600"
    assert f"{un.mach:.4f}" == "0.0866"
    assert un.reynolds == pytest.approx(100.0, rel=1e-14)
    assert un.lattice_velocity == pytest.approx(0.05, rel=1e-14)
    G = 8 * 1.0e-6 * 1000.0 * 0.01 / 0.01 ** 2                  # 0.8 Pa/m
    assert f"{un.to_lattice(G, 'force_density'):.4e}" == "3.1250e-06"
    assert un.steps(10.0) == 12800
    assert f"{un.pressure(2.0):.4g}" == "13.33"                 # one unit of lattice density
    assert un.factor("velocity") == pytest.approx(0.2, rel=1e-14)
    assert un.factor("viscosity") == pytest.approx(3.125e-5, rel=1e-14)
    assert un.factor("force_density") == pytest.approx(2.56e5, rel=1e-14)
    assert un.factor("pressure") == pytest.approx(40.0, rel=1e-14)
    assert un.factor("force") == pytest.approx(un.factor("pressure") * un.dx ** 2, rel=1e-14)
    assert un.factor("force_per_length") == pytest.approx(un.factor("pressure") * un.dx, rel=1e-14)


def _flow(**kw):
    a = dict(length=H, cells=16, velocity=U, viscosity=NU, density=RHO)
    a.update(kw)
    return Units.from_flow(**a)


def test_limits():
    with warnings.catch_warnings():
        warnings.simplefilter("error")                           # inside the limits: silent
        _flow()
        _flow(lattice_velocity=0.099)
        Units(1e-3, 1e-3, 1000.0)
    with pytest.warns(UnitsWarning, match="lattice velocity 0.11 is above 0.1"):
        _flow(lattice_velocity=0.11)
    with pytest.warns(UnitsWarning, match="above 0.1"):
        assert _flow(lattice_velocity=0.299).lattice_velocity == pytest.approx(0.299)
    with pytest.raises(ValueError, match="above 0.3.*Lower lattice_velocity"):
        _flow(lattice_velocity=0.301)
    with pytest.raises(ValueError, match="above 0.3"):          # 1 m/s taken as lattice units
        Units(dx=1.0, dt=1.0, rho0=1.0, velocity=1.0)
    # tau = 1/2 + 3 lattice_velocity cells / Re = 0.74 for _flow()
    with pytest.warns(UnitsWarning, match="closer to 0.5 than 0.51.*more cells"):
        assert _flow(viscosity=NU / 100).tau < 0.51              # 0.5024
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert 0.51 < _flow(viscosity=NU / 20).tau < 0.52        # 0.512
        assert 1.9 < _flow(viscosity=NU * 6).tau < 2.0           # 1.94
    with pytest.warns(UnitsWarning, match="above 2.*Lower lattice_velocity"):
        assert _flow(viscosity=NU * 7).tau > 2.0                 # 2.18
    with pytest.raises(ValueError, match="viscosity must be positive"):
        _flow(viscosity=0.0)
    with pytest.raises(ValueError, match="above 0.3"):          # the front end checks too
        Simulation((4 * H, H), H, 16, U, NU, RHO, lattice_velocity=0.5)


def test_solver_warns_about_velocities_above_0p3():
    s = lattiflow.Solver((8, 8), device="cpu")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        b = s.add_boundary("velocity", velocity=(0.2, 0.2))      # magnitude 0.283
        s.update_boundary(b, "velocity", velocity=(0.29, 0.0))
        s.set_uniform(1.0, (0.0, 0.29))
        s.set_fields(1.0, np.full((2, 8, 8), 0.2))
    msg = "almost always a unit mistake.*lattiflow.units"
    with pytest.warns(UserWarning, match=msg):
        s.add_boundary("velocity", velocity=(1.0, 0.0))          # "1 m/s"
    with pytest.warns(UserWarning, match=msg):
        s.update_boundary(b, "wall", velocity=(0.25, 0.25))      # magnitude 0.354
    with pytest.warns(UserWarning, match=msg):
        s.add_boundary("velocity", velocity=lambda x, y: (0.31 + 0 * x, 0 * y))
    with pytest.warns(UserWarning, match=msg):
        s.set_uniform(1.0, (0.0, -0.31))
    with pytest.warns(UserWarning, match=msg):
        s.set_fields(1.0, (0.31, 0.0))


def _exact(y, G):
    """Plane Poiseuille velocity (m/s) for the pressure gradient G (Pa/m)."""
    return G / (2 * RHO * NU) * y * (H - y)


def test_poiseuille_periodic_in_si_units():
    # driven by a body force given as a pressure gradient; TRT walls are exact
    G = 8 * RHO * NU * U / H ** 2                                # 80 Pa/m for u_max = U
    sim = Simulation(size=(H / 4, H), length=H, cells=16, velocity=U, viscosity=NU, density=RHO,
                     periodic=(True, False), device="cpu", collision="trt")
    assert sim.shape == (4, 16) and sim.solver.shape == (4, 18)
    sim.set_body_force(pressure_gradient=(G, 0.0))
    sim.run(time=3.0)                                            # 3 diffusion times h^2 / nu
    assert sim.time == pytest.approx(3.0, abs=sim.units.dt)
    x, y = sim.coordinates()
    u = sim.velocity()
    assert u.shape == (2, 4, 16)
    assert np.abs(u[0, 1] - _exact(y, G)).max() < 1e-6 * U       # m/s
    assert abs(u[0].max() / U - 1) < 4e-3                        # cell centres miss the peak
    assert np.abs(sim.pressure()).max() < 1e-9                   # Pa: no pressure variation
    assert np.allclose(sim.density(), RHO, rtol=1e-12)
    # the same force as an acceleration (m/s^2)
    sim.set_body_force(acceleration=(G / RHO, 0.0))
    assert sim.solver.body_force == pytest.approx(
        (sim.units.to_lattice(G, "force_density"), 0.0), rel=1e-14)


def test_poiseuille_pressure_drop_in_pascal():
    # driven by a pressure difference between inlet and outlet, 8 mm apart. The
    # tolerance of 1 % covers the disturbance where the open faces meet the
    # walls (0.5 % of the drop) and the compressibility error (density varies
    # by 0.8 % along the channel at lattice velocity 0.02).
    L, dp = 8.0e-3, 0.64                                         # 80 Pa/m
    sim = Simulation(size=(L, H), length=H, cells=16, velocity=U, viscosity=NU, density=RHO,
                     lattice_velocity=0.02, periodic=(False, False), device="cpu",
                     collision="trt")
    sim.set_boundary("x-", "pressure", pressure=dp)
    sim.set_boundary("x+", "pressure", pressure=0.0)
    sim.run(time=4.0)
    x, y = sim.coordinates()
    p = sim.pressure().mean(axis=1)                              # Pa, along the channel
    drop = (1.5 * p[0] - 0.5 * p[1]) - (1.5 * p[-1] - 0.5 * p[-2])   # extrapolated to the faces
    assert abs(drop / dp - 1) < 0.01
    slope = np.polyfit(x[2:-2], p[2:-2], 1)[0]                   # Pa/m
    assert abs(-slope * L / dp - 1) < 0.01
    u = sim.velocity()[0, sim.shape[0] // 2]                     # m/s, mid-channel
    assert np.abs(u - _exact(y, dp / L)).max() < 0.01 * U


def test_simulation_is_bit_identical_to_solver():
    # channel with inlet, outlet and a cylinder: front end against plain Solver
    r, c = 2.0e-4, (1.0e-3, 0.52e-3)
    sim = Simulation(size=(4 * H, H), length=H, cells=32, velocity=U, viscosity=NU, density=RHO,
                     periodic=(False, False), device="cpu")
    sim.set_boundary("x-", "velocity", velocity=(U, 0.0))
    sim.set_boundary("x+", "pressure", pressure=0.02)
    sim.set_velocity((U, 0.0))
    body = sim.add_geometry(lattiflow.circle(c, r))
    assert lattiflow.Simulation.add_body is lattiflow.Simulation.add_geometry  # the earlier name
    sim.run(steps=400)

    un = sim.units
    dx, dt = H / 32, 0.05 * (H / 32) / U
    assert un.dx == pytest.approx(dx, rel=1e-14) and un.dt == pytest.approx(dt, rel=1e-14)
    u_lat = un.to_lattice(U, "velocity")
    assert u_lat == pytest.approx(0.05, rel=1e-14)
    rho_out = float(un.lattice_density(0.02))
    assert rho_out == pytest.approx(1 + 3 * 0.02 * dt ** 2 / (RHO * dx ** 2), rel=1e-14)
    ref = lattiflow.Solver((130, 34), tau=0.5 + 3 * un.lattice_viscosity, device="cpu")
    assert ref.tau == pytest.approx(0.5 + 3 * NU * dt / dx ** 2, rel=1e-14)
    wall = ref.add_boundary("wall")
    inlet = ref.add_boundary("velocity", velocity=(u_lat, 0.0))
    outlet = ref.add_boundary("pressure", density=rho_out)
    ids = np.zeros(ref.shape, np.uint8)
    ids[0, :], ids[-1, :] = inlet, outlet
    ids[:, 0] = ids[:, -1] = wall
    ref.geometry = ids
    ref.set_uniform(1.0, (u_lat, 0.0))
    ref_body = ref.add_geometry(lattiflow.circle(c, r), scale=1 / un.dx, offset=[1.0, 1.0])
    ref.run(400)

    assert np.array_equal(sim.solver.geometry, ref.geometry)
    assert np.array_equal(sim.solver.velocity(), ref.velocity())
    assert np.array_equal(sim.solver.density(), ref.density())
    inner = (slice(1, -1), slice(1, -1))
    assert np.array_equal(sim.velocity(), ref.velocity()[(slice(None),) + inner] * (dx / dt))
    assert np.allclose(sim.pressure(), (ref.density()[inner] - 1) / 3 * RHO * (dx / dt) ** 2,
                       rtol=1e-13, atol=0)
    f_ref, _ = ref.boundary_force(ref_body)
    f = sim.force(body)                                          # N per metre of depth
    assert np.allclose(f, f_ref * RHO * dx ** 3 / dt ** 2, rtol=1e-13, atol=0)
    assert f[0] > 0
    cd = f[0] / (0.5 * RHO * U ** 2 * 2 * r)                     # drag coefficient
    assert 1 < cd < 100
    assert sim.time == pytest.approx(400 * dt, rel=1e-14)
    with pytest.raises(RuntimeError, match="before adding bodies"):
        sim.set_boundary("y+", "free_slip")


def test_three_dimensions_smoke():
    # square duct, periodic along x, driven by gravity; a moving lid on z+
    sim = Simulation(size=(H / 2, H, H), length=H, cells=8, velocity=U, viscosity=NU, density=RHO,
                     periodic=(True, False, False), device="cpu")
    assert sim.dim == 3 and sim.shape == (4, 8, 8) and sim.solver.shape == (4, 10, 10)
    assert sim.solver.lattice == "D3Q19"
    lid = sim.set_boundary("z+", "wall", velocity=(U / 2, 0.0, 0.0))
    sim.set_body_force(acceleration=(0.05, 0.0, 0.0))            # m/s^2
    sim.run(steps=200)
    u, p, rho = sim.velocity(), sim.pressure(), sim.density()
    assert u.shape == (3, 4, 8, 8) and p.shape == rho.shape == (4, 8, 8)
    assert np.isfinite(u).all() and u[0].min() > 0 and u[0].max() < U
    assert u[0, :, :, -1].mean() > u[0, :, :, 0].mean()          # faster next to the lid
    f = sim.force(lid)                                           # N
    assert f.shape == (3,) and f[0] != 0
    assert np.isfinite(f).all()


def test_setup_errors_say_what_to_change():
    with pytest.raises(ValueError, match="not a whole number of cells.*Nearest sizes"):
        Simulation((3.3e-3, H), H, 16, U, NU, RHO)
    with pytest.raises(TypeError, match="give viscosity"):
        Simulation((4 * H, H), H, 16, U, NU, RHO, tau=0.6)
    sim = Simulation((4 * H, H), H, 16, U, NU, RHO, periodic=(True, False), device="cpu")
    with pytest.raises(ValueError, match="axis x is periodic"):
        sim.set_boundary("x-", "velocity", velocity=(U, 0))
    with pytest.raises(ValueError, match="face must be one of"):
        sim.set_boundary("z+")
    with pytest.raises(ValueError, match="exactly one"):
        sim.run()
    with pytest.raises(ValueError, match="exactly one"):
        sim.set_body_force()
    assert lattiflow.Simulation is Simulation and lattiflow.Units is Units


def test_domain_by_extent_is_the_same_flow_in_shifted_coordinates():
    """x=(min, max), y=(min, max): same result as size=, with positions shifted by the minima."""
    c, r = np.array([H, H / 2]), H / 8
    kw = dict(length=H, cells=16, velocity=U, viscosity=NU, density=RHO,
              periodic=(True, False), device="cpu")
    a = Simulation(size=(2 * H, H), **kw)
    b = Simulation(x=(-H, H), y=(-H / 2, H / 2), **kw)
    assert b.lower == (-H, -H / 2) and b.size == a.size and b.shape == a.shape
    ia = a.add_geometry(lattiflow.circle(c, r))
    ib = b.add_geometry(lattiflow.circle(c + np.array(b.lower), r))
    for s in (a, b):
        s.set_velocity((U, 0.0))
        s.solver.run(50)
    assert np.array_equal(a.velocity(), b.velocity())
    assert np.array_equal(a.force(ia), b.force(ib))
    for xa, xb, lo in zip(a.coordinates(), b.coordinates(), b.lower):
        assert np.allclose(xb, xa + lo, rtol=0, atol=1e-15)
    for bad in (dict(), dict(size=(2 * H, H), x=(0, 2 * H)), dict(x=(0, 2 * H)),
                dict(x=(H, 0), y=(0, H))):
        with pytest.raises((TypeError, ValueError)):
            Simulation(**bad, **kw)


# ---- equations made dimensionless ----

def test_dimensionless_is_the_same_simulation_without_unit_labels():
    """Simulation.dimensionless(reynolds=...) is the constructor with
    length 1, speed 1, density 1 and viscosity 1 / Re: same numbers, same
    run, and no metres or kilograms in what is printed."""
    kw = dict(x=(-2.0, 6.0), y=(-2.0, 2.0), cells=8, periodic=(False, False), device="cpu")
    a = lattiflow.Simulation.dimensionless(reynolds=100.0, **kw)
    b = lattiflow.Simulation(length=1.0, velocity=1.0, viscosity=0.01, density=1.0, **kw)
    assert a.units.reynolds == pytest.approx(100.0, rel=1e-14)
    assert (a.units.dx, a.units.dt, a.units.tau) == (b.units.dx, b.units.dt, b.units.tau)
    for s in (a, b):
        s.set_boundary("x-", "inlet", velocity=(1.0, 0.0))
        s.set_boundary("x+", "outlet")
        s.set_velocity((1.0, 0.02))
        s.run(time=1.0)
    assert np.array_equal(a.velocity(), b.velocity())
    assert np.array_equal(a.pressure(), b.pressure())
    text = repr(a)
    assert "dimensionless" in text and "Re=100" in text
    assert " m," not in text and "kg/m" not in text and " s," not in text
    assert " m," in repr(b) and "kg/m^3" in repr(b)       # SI printing is unchanged


def test_dimensionless_with_a_viscosity_and_a_speed_scale():
    """Thermal-diffusion units: viscosity Pr, speeds of order sqrt(Ra Pr)."""
    Ra, Pr = 1.0e4, 0.71
    sim = lattiflow.Simulation.dimensionless((2.0, 1.0), cells=16, viscosity=Pr,
                                             velocity=(Ra * Pr) ** 0.5, device="cpu")
    assert sim.units.viscosity == Pr and sim.units.rho0 == 1.0
    assert sim.units.lattice_velocity == pytest.approx(0.05)
    i = sim.add_scalar(prandtl=Pr, buoyancy=(0.0, Ra * Pr))
    kappa = sim.solver.scalar_diffusivity(i) * sim.units.dx ** 2 / sim.units.dt
    assert kappa == pytest.approx(1.0, rel=1e-13)          # viscosity / Pr


def test_dimensionless_and_prandtl_errors():
    D = lattiflow.Simulation.dimensionless
    with pytest.raises(TypeError, match="exactly one of reynolds or viscosity"):
        D((1.0, 1.0), cells=8)
    with pytest.raises(TypeError, match="exactly one of reynolds or viscosity"):
        D((1.0, 1.0), cells=8, reynolds=10.0, viscosity=0.1)
    with pytest.raises(TypeError, match="needs cells"):
        D((1.0, 1.0), reynolds=10.0)
    with pytest.raises(ValueError, match="reynolds must be positive"):
        D((1.0, 1.0), cells=8, reynolds=-1.0)
    sim = D((1.0, 1.0), cells=8, reynolds=10.0, device="cpu")
    with pytest.raises(TypeError, match="exactly one of diffusivity or prandtl"):
        sim.add_scalar()
    with pytest.raises(TypeError, match="exactly one of diffusivity or prandtl"):
        sim.add_scalar(0.1, prandtl=1.0)
    with pytest.raises(ValueError, match="prandtl must be positive"):
        sim.add_scalar(prandtl=0.0)
    assert sim.solver.num_scalars == 0

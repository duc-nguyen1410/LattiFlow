"""The add-ons (lattiflow.bio, chemistry, ...): every law against an exact or known result, in short 2D runs."""
import numpy as np
import pytest

import lattiflow as lf
from lattiflow import (atmosphere, bio, chemistry, ecology, energy, geo, materials, microfluidics, ocean, patterns,
                       porous, rheology)


def box(**changes):
    """A periodic box with fluid at rest."""
    return lf.Simulation(**{**dict(size=(1.0, 1.0), ref_length=1.0, cells=16, ref_velocity=1.0, viscosity=0.05,
                                   periodic=(True, True), device="cpu"), **changes})


def ode(rates, start, time, steps=4000):
    """Runge-Kutta solution of the rates {name: function} of a mixed vessel."""
    names, y, h = list(rates), np.array(list(start.values()), dtype=float), time / steps
    f = lambda y: np.array([rates[n](**dict(zip(names, y))) for n in names])
    for _ in range(steps):
        a = f(y); b = f(y + h / 2 * a); c = f(y + h / 2 * b); d = f(y + h * c)
        y = y + h / 6 * (a + 2 * b + 2 * c + d)
    return dict(zip(names, y))


def mixed(rates, start, time):
    """The same with the solver: scalars that are the same everywhere."""
    sim = box()
    for name in rates:
        sim.add_scalar(1e-3, initial=start[name], name=name)
    for name, rate in rates.items():
        sim.set_reaction(name, rate)
    sim.run(time=time)
    return {name: float(sim.scalar(name).mean()) for name in rates}, sim


# ---- viscosity: a channel against the profile of the law

@pytest.mark.parametrize("name, law, height, push, speed, nu", [
    ("carreau", bio.carreau(), 1e-3, 3.0, 0.16, 4e-6),
    ("casson", bio.casson(smallest_shear=2.0), 1e-3, 3.0, 0.16, 4e-6),
    ("power_law", rheology.power_law(0.02, 0.6, 1.0, smallest_shear=0.05), 1.0, 0.1, 1.0, 0.02),
    ("cross", rheology.cross(0.05, 0.01, 1.0, 0.8, 1.0), 1.0, 0.1, 1.0, 0.02),
    ("bingham", rheology.bingham(0.01, 0.01, 1.0, smoothing=5.0), 1.0, 0.1, 1.0, 0.02)])
def test_channel_with_a_law(name, law, height, push, speed, nu):
    n = 32
    sim = lf.Simulation((4 * height / n, height), ref_length=height, cells=n, ref_velocity=speed, viscosity=nu,
                        periodic=(True, False), device="cpu")
    sim.set_viscosity(law)
    sim.set_boundary("y-", "wall")
    sim.set_boundary("y+", "wall")
    sim.set_body_force(acceleration=(push, 0.0))
    sim.run(time=2.0 * height**2 / nu)
    y, u = rheology.channel_flow(law, height, push, points=2 * n + 1)
    got = sim.velocity()[0].mean(axis=0)
    error = np.abs(got - u[1::2]).max() / u.max()
    print(name, "largest error over the largest velocity", error)
    assert error < 0.01


def test_channel_flow_is_exact():
    y, u = rheology.channel_flow(rheology.power_law(0.1, 0.5, 1000.0, 1e-9), 0.02, 0.2)
    assert u.max() == pytest.approx(4.0 / 3.0, rel=1e-5)  # n/(n+1) (G/K)^(1/n) h^(1+1/n)
    y, u = rheology.channel_flow(rheology.bingham(1.0, 0.1, 1000.0, 1000.0), 0.02, 0.2)
    assert u.max() == pytest.approx(0.2 / 2e-4 * (0.01 - 0.005) ** 2, rel=1e-3)
    assert rheology.herschel_bulkley(0.0, 0.1, 0.5, 1000.0, 1.0)(4.0) == pytest.approx(0.05 / 1000.0)


def test_bio_pulse():
    f = bio.pulse(mean=(0.2, 0.0), period=0.8, amplitude=0.5)
    assert f(0.2) == pytest.approx((0.3, 0.0)) and f(0.8) == pytest.approx((0.2, 0.0))
    g = bio.pulse(0.2, 0.8, harmonics=[(0.1, 0.0), (0.0, 0.3)])
    t = np.linspace(0, 0.8, 1000, endpoint=False)
    assert np.mean(g(t)) == pytest.approx(0.2) and g(0.1) == pytest.approx(0.2 * (1 + 0.1 * 0.5**0.5 + 0.3))
    assert bio.womersley(0.01, 2 * np.pi, 1e-4) == pytest.approx(1.0)


# ---- materials

def test_materials():
    w = materials.water(298.15)  # the check values of the IAPWS release, table 8
    assert w.density == pytest.approx(997.047013, rel=1e-9)
    assert w.heat_capacity == pytest.approx(4181.44618, rel=1e-8)
    assert w.dynamic_viscosity == pytest.approx(889.996774e-6, rel=1e-8)
    assert w.conductivity == pytest.approx(0.606502308, rel=1e-8)
    assert w.expansion == pytest.approx(2.58054178e-7 * w.density, rel=1e-7)
    a = materials.air(273.0)
    assert (a.dynamic_viscosity, a.conductivity) == pytest.approx((1.716e-5, 0.0241))
    assert materials.oil(313.15, 46.0, 6.8, 870.0).viscosity == pytest.approx(46e-6)
    assert materials.oil(373.15, 46.0, 6.8, 870.0).viscosity == pytest.approx(6.8e-6)
    assert materials.glycerine(273.15).dynamic_viscosity == pytest.approx(12.1)
    with pytest.raises(ValueError, match="in|between"):
        materials.water(20.0)  # degrees Celsius by mistake


# ---- reactions

def test_chemistry():
    got, _ = mixed(chemistry.combine(3.0), dict(a=1.0, b=0.6, product=0.0), 1.0)
    x = np.exp(3.0 * 0.4)  # exact: b / a = (b0 / a0) exp(-k (a0 - b0) t)
    p = 0.6 * (x - 1) / (x - 0.6)
    assert got["product"] == pytest.approx(p, rel=1e-4)
    assert got["a"] + got["product"] == pytest.approx(1.0) and got["b"] + got["product"] == pytest.approx(0.6)

    rates = {"c": chemistry.arrhenius(-1e4, 2.5e4, "c"), "T": chemistry.arrhenius(50 * 1e4, 2.5e4, "c")}
    start = dict(c=1.0, T=300.0)
    want, (got, _) = ode({n: f for n, f in rates.items()}, start, 1.0), mixed(rates, start, 1.0)
    assert 0.2 < want["c"] < 0.8
    assert got["c"] == pytest.approx(want["c"], rel=1e-3) and got["T"] == pytest.approx(want["T"], rel=1e-4)


def test_ecology():
    rates = ecology.predator_prey(1.0, 1.0, 2.0, 0.4, 0.5, 0.4)
    start = dict(prey=0.6, predator=0.2)
    want, (got, _) = ode(rates, start, 8.0), mixed(rates, start, 8.0)
    assert got == pytest.approx(want, rel=2e-3)
    N = 0.4 * 0.4 / (0.5 * 2.0 - 0.4)  # both live together
    P = (1 - N) * (0.4 + N) / 2.0
    assert rates["prey"](N, P) == pytest.approx(0, abs=1e-14) and rates["predator"](N, P) == pytest.approx(0, abs=1e-14)


def test_plankton_and_light():
    rates = ecology.plankton(2.0, 0.5, 0.1, attenuation=3.0, surface=1.0, axis="y")
    got, sim = mixed(rates, dict(nutrient=1.0, plankton=0.1), 1.0)
    N, P = sim.scalar("nutrient"), sim.scalar("plankton")
    assert N.mean() + P.mean() == pytest.approx(1.1, rel=1e-9)
    assert P[0, -2] > 1.5 * P[0, 7] > 1.5 * 0.1  # grows faster in the light
    y = np.linspace(0, 1, 5)
    assert rates["plankton"](1.0, 0.1, y) == pytest.approx(0.1 * (2.0 * np.exp(-3 * (1 - y)) / 1.5 - 0.1))


def test_patterns():
    rates = patterns.brusselator(1.0, 2.5)
    want, (got, _) = ode(rates, dict(U=1.2, V=2.0), 5.0), mixed(rates, dict(U=1.2, V=2.0), 5.0)
    assert got == pytest.approx(want, rel=5e-3)
    rates = patterns.gray_scott(0.02, 0.059)
    assert rates["U"](1.0, 0.0) == 0.0 and rates["V"](1.0, 0.0) == 0.0
    assert rates["U"](0.5, 0.25) == pytest.approx(-0.5 * 0.0625 + 0.01)
    assert rates["V"](0.5, 0.25) == pytest.approx(0.5 * 0.0625 - 0.079 * 0.25)


def test_fisher_front():
    r, D, length = 8.0, 0.125, 8.0
    sim = lf.Simulation((length, 4 / 32), ref_length=1.0, cells=32, ref_velocity=2.0, viscosity=0.05,
                        periodic=(False, True), device="cpu")
    sim.add_scalar(D, name="c")
    sim.set_boundary("x-", "free_slip")
    sim.set_boundary("x+", "free_slip")
    sim.set_scalar(lambda x, y: np.where(x < 0.5, 1.0, 0.0), "c")
    sim.set_reaction("c", patterns.fisher(r))
    where = []
    for _ in range(2):
        sim.run(time=1.25)
        where.append(float(sim.scalar("c").mean()) * length)
    speed, limit = (where[1] - where[0]) / 1.25, patterns.fisher_speed(r, D)
    late = limit - 1.5 * (D / r) ** 0.5 * np.log(2.5 / 1.25) / 1.25  # the slow approach to the limit
    print("speed", speed, "expected", late, "limit", limit)
    assert speed == pytest.approx(late, rel=0.02)


# ---- ocean, earth, atmosphere

def test_ocean():
    drift = ocean.stokes_drift(0.8, 60.0, surface=0.0, direction=90.0)
    k = 2 * np.pi / 60
    u, v = drift(np.array([0.0, -10.0]))
    assert v == pytest.approx(0.64 * (9.81 * k) ** 0.5 * k * np.exp([0.0, -20 * k])) and abs(u).max() < 1e-15
    assert ocean.wind_stress(10.0) == pytest.approx(1.22 * 1.2e-3 * 100)
    assert ocean.wind_stress(20.0) == pytest.approx(1.22 * 1.79e-3 * 400)
    with pytest.raises(ValueError, match="4 to 25"):
        ocean.wind_stress(40.0)
    assert ocean.surface_flux(-200.0) == pytest.approx(-200 / (1026 * 3991.87))
    assert ocean.seawater_density(10.0, 35.0) == 1026.0
    for state in ((10.0, 35.0, 0.0), (25.0, 30.0, 500.0)):
        rho, h = ocean.seawater_density(*state), 1e-3
        slope = [(ocean.seawater_density(*(np.array(state) + d)) - ocean.seawater_density(*(np.array(state) - d)))
                 / (2 * h) for d in (np.array([h, 0, 0]), np.array([0, h, 0]))]
        assert ocean.seawater_expansion(*state) == pytest.approx((-slope[0] / rho, -slope[1] / rho), rel=1e-6)


def test_density_of_fresh_water():
    """Largest at 4 °C, and the density of water at 0 and 8 °C (999.84 and 999.85 kg/m³ in tables, 999.97 at 4 °C)."""
    T = np.linspace(0.0, 10.0, 101)
    assert T[np.argmax(ocean.freshwater_density(T))] == pytest.approx(4.0)
    assert ocean.freshwater_density(4.0) - ocean.freshwater_density(np.array([0.0, 8.0])) == pytest.approx([0.13, 0.12], abs=0.02)


def test_numbers_of_double_diffusion():
    a, b = ocean.seawater_expansion(10.0, 35.0)
    at = (10.0, 35.0)
    assert ocean.density_ratio(2.0, 0.5, *at) == pytest.approx(2.0 * a / (-0.5 * b))
    equal = -a / b                                          # g/kg that balance 1 K
    assert ocean.turner_angle(1.0, equal, *at) == pytest.approx(90.0)
    assert ocean.turner_angle(1.0, 0.0, *at) == pytest.approx(45.0)
    assert ocean.turner_angle(1.0, -equal, *at) == pytest.approx(0.0, abs=1e-12)
    assert ocean.turner_angle(np.array([0.0, -1.0]), np.array([-1.0, -equal]), *at) == pytest.approx([-45.0, -90.0])
    assert ocean.density_ratio(1.0, equal / 2, *at) == pytest.approx(2.0)
    Le = 100.0                                              # no flow: the fluxes of diffusion
    assert ocean.flux_ratio(-1.0, -equal / 2 / Le, *at) == pytest.approx(1 / (Le * 2.0))


@pytest.mark.parametrize("precision", ["double", "single"])
@pytest.mark.parametrize("salinity", [None, 34.0])
def test_buoyancy_of_water(salinity, precision):
    """One step from rest with uniform scalars: the acceleration of the density itself. Near the reference state
    it is the straight line of seawater_expansion()."""
    T = 1.0
    for change in (3.0, 1e-3) if precision == "double" else (3.0, 0.1, 1e-2):
        sim = box(ref_velocity=1e-3, viscosity=1e-5, precision=precision)
        sim.add_scalar(1e-6, name="heat", initial=T + change, reference=T)
        names = ["heat"]
        if salinity:
            sim.add_scalar(1e-6, name="salt", initial=salinity + change, reference=salinity, scheme="weno5")
            names.append("salt")
        sim.set_body_force_field(acceleration=ocean.buoyancy((0.0, -9.81), T, salinity, names=names))
        sim.run(steps=4)
        if salinity:
            rho = ocean.seawater_density(np.array([T, T + change]), np.array([salinity, salinity + change]))
        else:
            rho = ocean.freshwater_density(np.array([T, T + change]))
        expected = -9.81 * (rho[1] / rho[0] - 1) * sim.time
        assert sim.velocity()[1] == pytest.approx(expected, rel=(
            1e-6 if change > 1 else 1e-3) if precision == "double" else 1e-3 / min(change, 1))
        assert abs(sim.velocity()[0]).max() < 1e-15
    if salinity and precision == "double":
        a, b = ocean.seawater_expansion(T, salinity)
        assert expected == pytest.approx(9.81 * (a + b) * change * sim.time, rel=1e-3)


def test_ocean_calls_3d():
    sim = lf.Simulation((40.0, 40.0, 40.0), ref_length=40.0, cells=16, ref_velocity=1.0, viscosity=0.5,
                        periodic=(True, True, False), device="cpu")
    sim.set_boundary("z-", "free_slip")
    sim.set_boundary("z+", "free_slip", stress=(ocean.wind_stress(10.0), 0.0))
    sim.set_stokes_drift(ocean.stokes_drift(0.8, 60.0, surface=40.0))
    sim.run(steps=5)
    z = (np.arange(16) + 0.5) * 2.5
    assert sim.stokes_drift()[0][0, 0] == pytest.approx(ocean.stokes_drift(0.8, 60.0, surface=40.0)(z)[0], rel=1e-6)


def test_geo():
    law = geo.viscosity(0.05, contrast=10.0, cold=0.0, hot=1.0, temperature="heat")
    assert law(np.array([0.0, 0.5, 1.0])) == pytest.approx([0.05, 0.05 / 10**0.5, 0.005])
    sim = box()
    sim.add_scalar(1e-3, name="heat", buoyancy=geo.radial_buoyancy(1.0, (0.5, 0.5), power=1.0, radius=0.5))
    sim.set_scalar(lambda x, y: 0.5 + 0.25 * np.sin(2 * np.pi * x), "heat")
    sim.set_viscosity(law)
    sim.run(steps=1)
    assert sim.viscosity_field() == pytest.approx(law(sim.scalar("heat")), rel=2e-2)
    x, y = np.array([0.5, 0.9, 0.5]), np.array([0.5, 0.5, 0.2])
    f = geo.radial_buoyancy(2.0, (0.5, 0.5), power=-2.0, radius=0.2)(x, y)
    assert f[0] == pytest.approx([0, 0.5, 0]) and f[1] == pytest.approx([0, 0, -2 * (0.2 / 0.3) ** 2])


def test_atmosphere():
    u, v = atmosphere.log_wind(5.0, height=10.0, roughness=0.03, dim=2)(np.zeros(2), np.array([0.0, 10.0]))
    assert u == pytest.approx([0.0, 5.0]) and not v.any()
    u, v, w = atmosphere.power_wind(5.0, 10.0, 1 / 7, ground=1.0)(0.0, 0.0, np.array([1.0, 6.0]))
    assert u == pytest.approx([0.0, 5 * 0.5 ** (1 / 7)])
    sim = box(cells=32)
    sim.add_scalar(1e-3, name="smoke")
    sim.set_scalar_source("smoke", field=atmosphere.smoke_source(3.0, (0.5, 0.5), 0.08))
    sim.run(time=0.5)
    assert sim.scalar("smoke").mean() * 1.0 == pytest.approx(3.0 * 0.5, rel=1e-2)


# ---- energy, porous beds, small channels

def test_energy_channel():
    water = materials.water(300.0)
    assert energy.wall_flux(500.0, water) == pytest.approx(500 / (water.density * water.heat_capacity))
    with pytest.raises(ValueError, match="heat capacity"):
        energy.heating(1.0, materials.glycerine(300.0))
    n, U, nu = 24, 1.0, 0.05
    sim = lf.Simulation((8.0, 1.0), ref_length=1.0, cells=n, ref_velocity=1.5 * U, viscosity=nu,
                        periodic=(False, False), device="cpu")
    sim.add_scalar(nu, name="T")
    parabola = lambda x, y: (6 * U * y * (1 - y), 0 * y)
    for face in ("y-", "y+"):
        sim.set_boundary(face, "wall", scalar=1.0)
    sim.set_boundary("x-", "velocity", velocity=parabola, scalar=0.0)
    sim.set_boundary("x+", "pressure_extrapolated")
    sim.set_velocity(parabola)
    sim.run(time=20.0)
    nusselt = energy.channel_nusselt(sim.velocity(), sim.scalar("T"), 1.0, 1.0)
    print("Nusselt number", nusselt[::24])
    assert nusselt[5 * n] == pytest.approx(energy.NUSSELT_CHANNEL["temperature"], rel=0.01)
    assert nusselt[2] > 1.5 * nusselt[5 * n]


def test_porous_bed():
    bed = porous.ergun(0.4, 0.5)
    assert bed["permeability"] == pytest.approx(0.4**3 * 0.25 / (150 * 0.36))
    assert porous.kozeny_carman(0.4, 0.5)["permeability"] == pytest.approx(bed["permeability"] * 150 / 180)
    nu, G = 0.05, 2.0
    sim = box(viscosity=nu, ref_velocity=0.1)
    sim.set_geometry(np.full((16, 16), sim.add_porous(**bed)))
    sim.set_body_force(acceleration=(G, 0.0))
    sim.run(time=0.5)
    K, F = bed["permeability"], bed["forchheimer"]
    u = 2 * G / (nu / K + ((nu / K) ** 2 + 4 * F * G / K**0.5) ** 0.5)  # nu u / K + F u² / sqrt(K) = G
    assert sim.velocity()[0].mean() == pytest.approx(u, rel=5e-3)


def test_slope_of_the_pressure_in_a_bed():
    n, u, nu, bed = 32, 0.02, 1e-3, porous.ergun(0.4, 0.2)
    sim = lf.Simulation((1.0, 0.5), ref_length=1.0, cells=n, ref_velocity=u, viscosity=nu, lattice_velocity=0.002,
                        periodic=(False, True), device="cpu")
    sim.set_boundary("x-", "velocity", velocity=(u, 0.0))
    sim.set_boundary("x+", "pressure_extrapolated")
    sim.add_geometry(np.array([(0.25, -0.1), (0.75, -0.1), (0.75, 0.6), (0.25, 0.6)]), **bed)
    sim.set_velocity((u, 0.0))
    sim.run(time=50.0)
    p = sim.pressure()[:, 0] / 0.4                     # pressure() is porosity x pressure in the bed
    K, F = bed["permeability"], bed["forchheimer"]
    assert (p[12] - p[19]) * n / 7 == pytest.approx(nu / K * u + F / K**0.5 * u * u, rel=0.01)


def test_reaction_in_a_bed():
    rate = porous.in_bed(lambda c: -2.0 * c, x=(0.1, 0.9))
    assert rate(1.0, np.array([0.05, 0.1, 0.5, 0.95])) == pytest.approx([0, -2, -2, 0])
    sim = box(cells=64)
    sim.add_scalar(1e-2, initial=1.0, name="c")
    sim.set_reaction("c", rate)
    sim.run(time=0.5)
    c = sim.scalar("c")[:, 0]
    assert c[31:33] == pytest.approx(np.exp(-1.0), rel=1e-3) and c[0] > 1.3 * c[32]


def test_microfluidics():
    assert microfluidics.slip_length(68e-9, 0.8) == pytest.approx(1.5 * 68e-9)
    assert microfluidics.pressure_drop(1.0, 1.0, 1000.0, 1.0, 1.0) == pytest.approx(12 / 999.37, rel=1e-5)
    assert microfluidics.pressure_drop(1.0, 1.0, 1.0, 1.0, 1.0) == pytest.approx(28.454, rel=1e-4)
    assert microfluidics.mixing_index(np.array([[1.0, 0.0], [0.5, 0.5]])) == pytest.approx([0.0, 1.0])
    y = np.linspace(0, 1, 9)
    assert microfluidics.two_streams(y, 50.0, 1.0, 1.0, 0.1) == pytest.approx(0.5, abs=1e-6)
    near = microfluidics.two_streams(y, 0.01, 1.0, 1.0, 1e-3)
    assert near[:3] == pytest.approx(1.0, abs=1e-3) and near[-3:] == pytest.approx(0.0, abs=1e-3)


def test_slip_channel():
    n, Ls = 16, microfluidics.slip_length(0.05)
    sim = lf.Simulation((4 / n, 1.0), ref_length=1.0, cells=n, ref_velocity=1.0, viscosity=0.1,
                        periodic=(True, False), device="cpu")
    for face in ("y-", "y+"):
        sim.set_boundary(face, "partial_slip", slip_length=Ls)
    sim.set_body_force(acceleration=(0.5, 0.0))
    sim.run(time=20.0)
    assert sim.velocity()[0].mean() == pytest.approx(0.5 / 0.1 * (1 / 12 + Ls / 2), rel=0.01)


# ---- names and errors

def test_names_of_the_scalars():
    rates = patterns.gray_scott(0.02, 0.06, u="fuel", v="spots")
    got, _ = mixed(rates, dict(fuel=1.0, spots=0.0), 0.1)
    assert got == pytest.approx(dict(fuel=1.0, spots=0.0), abs=1e-12)
    with pytest.raises(ValueError, match="differ"):
        patterns.gray_scott(0.02, 0.06, u="a", v="a")

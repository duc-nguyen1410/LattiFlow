"""Flat ice (Simulation.add_ice with the name of a face, melting_rate): the exact 1D solution, heat and salt budgets, errors."""
import math

import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
SLOPE = 0.057


def exact(water, salinity, latent, lewis, slope=SLOPE):
    """lam, T_b, S_b beside a wall that stays, water at rest and uniform at t = 0, melting point -slope S:
    melting rate lam sqrt(kappa / t), (T_inf - T_b) / L = sqrt(pi) lam, S_inf / S_b - 1 = sqrt(pi) lam sqrt(Le)."""
    def salt(lam):
        return salinity / (1 + math.sqrt(math.pi * lewis) * lam)
    drive = water + slope * salinity
    a, b = (0.0, 10.0) if drive > 0 else (-(1 - 1e-12) / math.sqrt(math.pi * lewis), 0.0)
    for _ in range(200):
        c = 0.5 * (a + b)
        a, b = (c, b) if water + slope * salt(c) - latent * math.sqrt(math.pi) * c > 0 else (a, c)
    return a, -slope * salt(a), salt(a)


def box(n, water=2.0, salinity=35.0, latent=8.0, lewis=10.0, slope=SLOPE, face="y-", dim=2, finer=1, width=4, scheme="weno5", **options):
    """Water beside flat ice, n cells high, at the time t0 of the exact solution; the far end is insulated."""
    lam, tb, sb = exact(water, salinity, latent, lewis, slope)
    axis = "xyz".index(face[0])
    sim = lf.Simulation(tuple(1.0 if a == axis else width / n for a in range(dim)), ref_length=1.0, cells=n, ref_velocity=1.0,
                        viscosity=1.0, lattice_velocity=0.1 / n, periodic=tuple(a != axis for a in range(dim)), **options)
    t0 = 0.005
    from_ice = (lambda x: 1 - x[axis]) if face[1] == "+" else (lambda x: x[axis])
    near = np.vectorize(math.erfc, otypes=[float])
    sim.add_scalar(1.0, name="T", reference=water)
    sim.set_scalar(lambda *x: water - (water - tb) * near(from_ice(x) / math.sqrt(4 * t0)), "T")
    if salinity:
        sim.add_scalar(1.0 / lewis, name="S", scheme=scheme, finer=finer, reference=salinity)
        sim.set_scalar(lambda *x: salinity - (salinity - sb) * near(from_ice(x) / math.sqrt(4 * t0 / lewis)), "S")
    sim.add_ice(face, temperature="T", salt="S" if salinity else None, latent_heat=latent,
                melting_point=(lambda s: -slope * s) if salinity else 0.0)
    return sim, lam, t0


CASES = {  # limits: 1.5 times the errors on 32 and 64 cells, CPU, double: 4.1e-3, 5.8e-4; 2.3e-2, 2.5e-3; 1.7e-3, 4.2e-4; 1.8e-3, 1.4e-4
    "melting": (dict(), 6.2e-3, 8.7e-4),
    "freezing": (dict(water=-3.0), 3.4e-2, 3.8e-3),
    "fresh": (dict(salinity=0.0), 2.5e-3, 6.3e-4),
    "finer": (dict(latent=80.0, lewis=100.0, finer=4), 2.7e-3, 2.1e-4),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", CASES)
def test_the_exact_melting_rate(name, device):
    options, first, second = CASES[name]
    off = []
    for n in (32, 64):
        sim, lam, t0 = box(n, device=device, precision="double", **options)
        sim.run(time=0.015)
        rate = sim.melting_rate("y-")
        assert rate.shape == (4,) and np.ptp(rate) <= 1e-12 * abs(rate).max()
        off.append(abs(rate[0] / (lam / math.sqrt(sim.time + t0)) - 1))
    print(f"{name} {device}: error of the melting rate {off[0]:.2e}, {off[1]:.2e}")
    assert off[0] < first and off[1] < second


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("face, dim, finer", [("y+", 2, 1), ("y+", 2, 2), ("z-", 3, 1), ("x-", 3, 1)])
def test_heat_and_salt_go_where_the_ice_melts(face, dim, finer, device):
    """Along the wall the water differs and flows. What the ice takes is the latent heat of what melts, and -S_b of it in salt."""
    n = 16
    sim, _, _ = box(n, face=face, dim=dim, finer=finer, width=n, device=device, precision="double")
    axis = "xyz".index(face[0])
    along = (axis + 1) % dim
    sim.set_scalar(lambda *x: 2.0 + np.cos(2 * np.pi * x[along]), "T")
    sim.set_velocity(lambda *x: tuple(0.1 * np.cos(2 * np.pi * x[along]) if a == axis else 0 * x[0] for a in range(dim)))
    wall = sim._faces[face][0]
    cell = (1.0 / n) ** dim
    total = [sim.solver.total_scalar(i) * cell for i in (0, 1)]
    rate = sim.melting_rate(face)
    assert rate.shape == (n,) * (dim - 1)
    assert np.ptp(rate) > 0.2 * rate.mean() > 0
    # the first step takes the flux of the present values
    assert sim.scalar_flux(wall, "T") == pytest.approx(-8.0 * rate.mean(), rel=1e-12)
    sim.scalar_flux(wall, "S")
    given = np.zeros(2)
    for _ in range(40):
        sim.run(steps=1)
        given += [sim.scalar_flux(wall, s) * sim.units.dt for s in "TS"]
    gained = [sim.solver.total_scalar(i) * cell - total[i] for i in (0, 1)]
    print(f"{face} {dim}D finer {finer} {device}: heat {gained[0]:.6e} off by {gained[0] / given[0] - 1:.1e}, "
          f"salt {gained[1]:.6e} off by {gained[1] / given[1] - 1:.1e}")
    assert given[0] < 0 and given[1] < 0
    assert gained == pytest.approx(given, rel=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_a_window_of_the_salt_keeps_the_budget(device):
    """Several steps per step of the salt: the salt goes with the melting of all of them."""
    sim, lam, t0 = box(32, lewis=100.0, device=device, precision="double")
    wall = sim._faces["y-"][0]
    before = [sim.solver.total_scalar(i) for i in (0, 1)]
    for s in "TS":
        sim.scalar_flux(wall, s)
    given = np.zeros(2)
    m = 8
    sim.solver.fv_window = m
    for _ in range(10):
        sim.run(steps=m)
        given[1] += m * sim.scalar_flux(wall, "S")
    gained = sim.solver.total_scalar(1) - before[1]
    given *= sim.units.dt / sim.units.dx**2
    assert gained == pytest.approx(given[1], rel=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_fresh_water_is_the_wall_of_a_fixed_temperature(device):
    """Without salt the surface is at the melting point, whatever the latent heat is."""
    fields = []
    for ice in (True, False):
        sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=24, ref_velocity=1.0, viscosity=0.05, periodic=(True, False),
                            device=device, precision="double")
        sim.add_scalar(0.05, name="T", buoyancy=(0.0, 1.0))
        sim.set_boundary("y-", "wall", scalar=1.0)
        sim.set_scalar(lambda x, y: 0.5 + 0.2 * np.cos(2 * np.pi * x) * y)
        if ice:
            sim.add_ice("y+", temperature="T", latent_heat=3.0, melting_point=-0.25)
        else:
            sim.set_boundary("y+", "wall", scalar=-0.25)
        sim.run(steps=200)
        fields.append((sim["T"], sim["u"]))
    for a, b in zip(*fields):
        assert abs(a - b).max() < 1e-12


@pytest.mark.parametrize("device", DEVICES)
def test_a_restart_gives_the_same_bits(tmp_path, device):
    def start():
        sim, _, _ = box(16, salinity=0.0, device=device)
        return sim
    whole, first, second = start(), start(), start()
    whole.run(steps=60)
    first.run(steps=25)
    first.save_checkpoint(str(tmp_path / "ice.chk"))
    second.load_checkpoint(str(tmp_path / "ice.chk"))
    second.run(steps=35)
    assert (whole["T"] == second["T"]).all() and (whole.melting_rate("y-") == second.melting_rate("y-")).all()


def test_what_flat_ice_does_not_take():
    def water(**options):
        sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=16, ref_velocity=1.0, viscosity=0.05, periodic=(True, False),
                            device="cpu", **options)
        sim.add_scalar(0.05, name="T")
        sim.add_scalar(0.01, name="S", scheme="weno5")
        return sim
    ice = dict(temperature="T", salt="S", latent_heat=80.0, melting_point=lambda s: -0.057 * s)

    for face, change, message in [
            ("x-", {}, "periodic"), ("top", {}, "face"), ("y+", dict(latent_heat=0.0), "latent_heat"),
            ("y+", dict(conductivity=2.0), "conductivity"), ("y+", dict(heat_capacity=0.5), "conductivity"),
            ("y+", dict(melting_point=0.0), "falls"), ("y+", dict(temperature="S", salt="T"), "Lattice"),
            ("y+", dict(salt=None), "melting_point"), ("y+", dict(salt="T"), "salt")]:
        with pytest.raises((ValueError, RuntimeError, NotImplementedError), match=message):
            water().add_ice(face, **{**ice, **change})
    for wall in (dict(kind="free_slip"), dict(velocity=(1.0, 0.0)), dict(scalar={"T": 1.0})):
        sim = water()
        sim.set_boundary("y+", **wall)
        with pytest.raises((ValueError, RuntimeError), match="wall"):
            sim.add_ice("y+", **ice)
        sim = water()  # the same after add_ice: the run says it
        sim.add_ice("y+", **ice)
        sim.set_boundary("y+", **wall)
        with pytest.raises(RuntimeError, match="wall"):
            sim.run(steps=1)
    sim = water()
    sim.add_ice("y+", **ice)
    with pytest.raises((ValueError, RuntimeError), match="already"):
        sim.add_ice("y+", **ice)
    with pytest.raises((ValueError, RuntimeError), match="flat ice"):
        sim.add_ice(lambda x, y: y > 0.8, **ice)
    with pytest.raises(ValueError, match="add_ice"):
        sim.melting_rate("y-")
    sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=16, ref_velocity=1.0, viscosity=0.05, periodic=(True, False),
                        device="cpu", smagorinsky=0.1)
    sim.add_scalar(0.05, name="T")
    sim.add_scalar(0.01, name="S", scheme="weno5", turbulent_prandtl=0.7)
    with pytest.raises((ValueError, RuntimeError), match="turbulent_prandtl"):
        sim.add_ice("y+", **ice)
    sim = water()
    sim.add_ice(lambda x, y: y > 0.8, **ice)
    with pytest.raises((ValueError, RuntimeError), match="region"):
        sim.add_ice("y-", **ice)

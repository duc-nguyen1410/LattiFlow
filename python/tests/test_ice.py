"""Ice that melts and freezes (Simulation.add_ice): exact fronts in 1D, heat kept, ice as a wall, restart, errors."""
import gc
import math
import subprocess
import sys
import weakref

import numpy as np
import pytest

import lattiflow as lf
from lattiflow.adjoint import Objective

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])


def front_factor(latent, wall, far, k, c):
    """lam of the exact front h = 2 lam sqrt(D t) of Neumann's problem, melting point 0: the material at the plate
    has diffusivity D, conductivity and heat capacity 1, the one beyond k and c."""
    a = k / c

    def f(x):
        return (wall * math.exp(-x * x) / (math.sqrt(math.pi) * math.erf(x))
                + math.sqrt(k * c) * far * math.exp(-x * x / a) / (math.sqrt(math.pi) * math.erfc(x / math.sqrt(a)))
                - latent * x)
    lo, hi = 1e-6, 4.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return lo


def front(freezing, conductivity=1.0, capacity=1.0, cells=16, melting_point=0.0, dim=2, **options):
    """A plate at x = 0 melts ice, or freezes water. Height of the front minus the exact one, in cells, at 40 times while the
    exact front moves over the last four of `cells` cells (within a cell it moves in jerks: one time alone says nothing)."""
    latent, plate, far = (2.0, -1.0, 0.5) if freezing else (2.0, 1.0, -1.0)
    if freezing:  # the ice is at the plate
        x = front_factor(latent / capacity, -plate, -far, 1 / conductivity, 1 / capacity)
        fast = conductivity / capacity
        beyond = 1.0
    else:
        x, fast, beyond = front_factor(latent, plate, far, conductivity, capacity), 1.0, conductivity / capacity
    length = 1 + 3 * math.sqrt(beyond / fast) / x  # the far end feels nothing
    n = math.ceil(length * cells)
    sim = lf.Simulation((n / cells,) + (4 / cells,) * (dim - 1), ref_length=1.0, cells=cells, ref_velocity=1.0, viscosity=0.1,
                        lattice_velocity=0.05, periodic=(False,) + (True,) * (dim - 1), **options)
    T = sim.add_scalar(0.1)
    sim.set_boundary("x-", "wall", scalar=plate + melting_point, scalar_bc="value")
    sim.set_boundary("x+", "wall")
    sim.set_scalar(far + melting_point)
    sim.add_ice(lambda *p: np.full_like(p[0], 0.0 if freezing else 1.0), temperature=T, latent_heat=latent,
                melting_point=melting_point, conductivity=conductivity, heat_capacity=capacity)
    off = []
    for exact in np.linspace(cells - 4, cells, 41)[1:]:
        sim.run(time=(exact / cells / (2 * x)) ** 2 / (0.1 * fast) - sim.time)
        exact = 2 * x * math.sqrt(0.1 * fast * sim.time) * cells
        water = sim.liquid_fraction()
        assert np.ptp(water, axis=1).max() == 0  # flat
        line = water.reshape(n, -1)[:, 0]
        off.append((1 - line).sum() - exact if freezing else line.sum() - exact)
    print(f"front minus exact, in cells of {cells}: mean {np.mean(off):.4f}, from {min(off):.4f} to {max(off):.4f}")
    return np.array(off)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("freezing", [False, True])
def test_front_moves_as_the_exact_solution(freezing, device):
    off = front(freezing, device=device)
    assert abs(off.mean()) < 0.1 and np.abs(off).max() < 0.5


@pytest.mark.parametrize("case", [dict(melting_point=5.0), dict(precision="single"), dict(dim=3), dict(capacity=0.51)])
def test_front_in_other_cases(case):
    off = front(False, cells=8, device="cpu", **case)
    assert abs(off.mean()) < 0.1 and np.abs(off).max() < 0.5


@pytest.mark.parametrize("freezing", [False, True])
def test_front_of_ice_that_conducts_as_real_ice(freezing):
    """First-order accurate: the error stays the same part of a cell."""
    off = [front(freezing, 2.76, 0.51, cells=n, device="cpu").mean() for n in (8, 16)]
    assert np.abs(off).max() < 0.5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim, capacity", [(2, 0.5), (3, 0.5), (2, 1.0), (2, 1.5)])
def test_steady_layer_of_ice(dim, capacity, device):
    """Ice of conductivity 2 between water and a cold plate: the front at a third of the height, the same heat through both plates in every step."""
    sim = lf.Simulation((4 / 24,) * (dim - 1) + (1.0,), ref_length=1.0, cells=24, ref_velocity=1.0, viscosity=0.03, lattice_velocity=0.05,
                        periodic=(True,) * (dim - 1) + (False,), device=device)
    T, face = sim.add_scalar(0.03), "xyz"[dim - 1]
    low = sim.set_boundary(face + "-", "wall", scalar=1.0, scalar_bc="value")
    top = sim.set_boundary(face + "+", "wall", scalar=-1.0, scalar_bc="value")
    sim.set_scalar(lambda *p: np.where(p[-1] > 0.5, -0.5, 0.5))
    sim.add_ice(lambda *p: p[-1] > 0.5, temperature=T, latent_heat=0.5, conductivity=2.0, heat_capacity=capacity)
    sim.scalar_flux(low, T), sim.scalar_flux(top, T)
    sim.run(time=60.0)
    exact, flux = 0.03 * 3 * (4 / 24) ** (dim - 1), []
    for _ in range(4):
        sim.run(steps=1)
        flux.append((sim.scalar_flux(low, T) / exact, -sim.scalar_flux(top, T) / exact))
    front = sim.liquid_fraction()[(0,) * (dim - 1)].sum() / 24
    print("flux over the exact one", flux, "front", front, "exact", 1 / 3, "T", sim.scalar(T).min(), sim.scalar(T).max())
    assert np.ptp(flux, axis=0).max() < 1e-3 and np.abs(np.array(flux) - 1).max() < 0.05
    assert abs(front - 1 / 3) < 1 / 24
    assert sim.scalar(T).min() > -1 and sim.scalar(T).max() < 1


LEWIS = 10.0


def root(f, lo, hi):
    """Zero of f, which falls."""
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return lo


def salt_front(freezing, slope, cells=16, latent=8.4, device="cpu", finer=1, **options):
    """Salt water, melting point -slope S, heat 10 times as fast as salt, ice as water else. Freezing: plate at T = -1, water at T = 0, S = 1.
    Melting: plate at T = 1, S = 1, fresh ice at the temperature of its surface. As front(); also the salinity at the ice."""
    pi, exp, erf, erfc, sqrt = math.pi, math.exp, math.erf, math.erfc, math.sqrt

    def at_ice(x):
        q = x * sqrt(LEWIS)
        if freezing:
            return 1 / (1 - sqrt(pi) * q * exp(q * q) * erfc(q))
        return 1 - erf(q) / (exp(-q * q) / (sqrt(pi) * q) + erf(q))

    def balance(x):
        Ti = -slope * at_ice(x)
        if freezing:
            return exp(-x * x) * ((Ti + 1) / erf(x) + Ti / erfc(x)) - sqrt(pi) * x * latent
        return exp(-x * x) * (1 - Ti) / erf(x) - sqrt(pi) * x * latent

    x = root(balance, 1e-6, 1.0)
    surface = at_ice(x)
    n = cells if not freezing else int(3.2 * cells)
    sim = lf.Simulation((n / cells, 4 / cells), ref_length=1.0, cells=cells, ref_velocity=1.0, viscosity=0.1, lattice_velocity=0.05,
                        periodic=(False, True), device=device, **options)
    T = sim.add_scalar(0.1, name="T")
    S = sim.add_scalar(0.1 / LEWIS, name="S", scheme="weno5", finer=finer)
    sim.set_boundary("x-", "wall", scalar={"T": -1.0} if freezing else {"T": 1.0, "S": 1.0}, scalar_bc={"T": "value"} if freezing else {"T": "value", "S": "value"})
    sim.set_boundary("x+", "wall")
    sim.set_scalar(1.0 if freezing else 0.0, S)
    sim.set_scalar(0.0 if freezing else -slope * surface, T)
    sim.add_ice(lambda a, b: np.full_like(a, 0.0 if freezing else 1.0), temperature=T, salt=S, latent_heat=latent, melting_point=lambda s: -slope * s)
    height = cells * (0.8 if not freezing else 0.8)
    off, salt = [], []
    for exact in np.linspace(height - 4, height, 41)[1:]:
        sim.run(time=(exact / cells / (2 * x)) ** 2 / 0.1 - sim.time)
        exact = 2 * x * math.sqrt(0.1 * sim.time) * cells
        line = sim.liquid_fraction()[:, 0]
        off.append((1 - line).sum() - exact if freezing else line.sum() - exact)
        wet = np.flatnonzero(line > 0.55)
        salt.append(sim.scalar("S", finer=finer > 1)[finer * wet[0] if freezing else finer * wet[-1] + finer - 1, 0])
    print(f"salt, front minus exact, in cells of {cells}: mean {np.mean(off):.4f}, from {min(off):.4f} to {max(off):.4f}; salinity in the last wet cell "
          f"{min(salt):.3f} to {max(salt):.3f}, exact at the ice {surface:.3f}")
    return np.array(off), np.array(salt), surface


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("freezing, slope", [(False, 0.0), (False, 0.5), (True, 0.05)])
def test_front_in_salt_water(freezing, slope, device):
    off, salt, surface = salt_front(freezing, slope, device=device)
    assert abs(off.mean()) < 0.1 and np.abs(off).max() < 0.5
    assert abs(salt.mean() - surface) < 0.15


@pytest.mark.parametrize("device", DEVICES)
def test_finer_cells_for_the_salt_help_the_front(device, monkeypatch):
    """Salt 100 times slower than heat: with cells 2 times finer for the salt alone the freezing front is nearer to the exact one."""
    monkeypatch.setattr(sys.modules[__name__], "LEWIS", 100.0)
    off = [salt_front(True, 0.05, cells=12, device=device, finer=r)[0].mean() for r in (1, 2)]
    print("front minus exact, in cells of the flow:", off)
    assert 0 < off[1] < 0.9 * off[0]


def salty(device, dim=2, plate=2.0, seconds=6.0, precision="double", finer=1, scheme="weno5", cells=None, lift=1.0, **options):
    """Salt water between a plate and ice, insulated for salt: a flow melts or freezes."""
    n = cells or (32 if dim == 2 else 16)
    sim = lf.Simulation((2.0, 1.0) if dim == 2 else (1.0, 1.0, 1.0), ref_length=1.0, cells=n, ref_velocity=1.0, viscosity=0.003, lattice_velocity=0.05,
                        periodic=(True,) * (dim - 1) + (False,), device=device, precision=precision, **options)
    up = (0.0,) * (dim - 1)
    T = sim.add_scalar(0.003, name="T", buoyancy=up + (lift,))
    S = sim.add_scalar(0.0003, name="S", buoyancy=up + (-0.5 * lift,), scheme=scheme, finer=finer)
    face = "xyz"[dim - 1]
    sim.set_boundary(face + "-", "wall")
    sim.set_boundary(face + "+", "wall")
    ice = lambda *p: p[-1] > 0.7 + 0.05 * np.cos(2 * np.pi * p[0])
    sim.set_scalar(1.0, S)
    sim.set_scalar(lambda *p: np.where(ice(*p), -0.5, np.where(p[-1] < 0.4 + 0.1 * np.cos(2 * np.pi * p[0]), plate, -0.1)), T)
    sim.add_ice(ice, temperature=T, salt=S, latent_heat=0.5, melting_point=lambda s: -0.1 * s, heat_capacity=0.5, conductivity=2.0)
    return sim


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("options", [{}, dict(refine=[((0.0, 0.5), (1.0, 1.0), 1)])])
def test_a_salinity_just_below_zero_makes_no_salt(options, device):
    """The finite volumes leave such values beside a sharp front. The exchange with freezing ice once took their ratio for salt."""
    sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=32, ref_velocity=1.0, viscosity=0.05, lattice_velocity=0.05,
                        periodic=(True, False), device=device, **options)
    T = sim.add_scalar(0.05, name="T")
    S = sim.add_scalar(0.005, name="S", scheme="weno5")
    sim.set_boundary("y-", "wall")
    sim.set_boundary("y+", "wall", scalar={"T": -1.0})
    sim.set_scalar(-1e-12, S)
    sim.set_scalar(0.1, T)
    sim.add_ice(lambda x, y: y > 0.9, temperature=T, salt=S, latent_heat=2.0, melting_point=lambda s: -0.1 * s)
    sim.run(steps=1)
    water = sim.liquid_fraction().sum()
    sim.run(steps=200)
    assert sim.liquid_fraction().sum() < water - 32  # more than a layer froze
    assert np.abs(sim.scalar(S)).max() < 1e-10 and abs(sim.solver.total_scalar(1)) < 1e-8


@pytest.mark.parametrize("device", DEVICES)
def test_ice_that_grows_from_a_thin_start_without_walls(device):
    """No cell is ice at the start (share 0.45) and the box is periodic: the cells that freeze must still stop the flow."""
    sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=32, ref_velocity=1.0, viscosity=0.05, lattice_velocity=0.05,
                        periodic=(True, True), device=device)
    T = sim.add_scalar(0.05, name="T")
    S = sim.add_scalar(0.005, name="S", scheme="weno5")
    sim.set_scalar(-0.5, T)
    sim.set_scalar(1.0, S)
    sim.add_ice(lambda x, y: 0.45 * ((abs(x - 0.5) < 0.13) & (abs(y - 0.5) < 0.13)), temperature=T, salt=S, latent_heat=2.0,
                melting_point=lambda s: -0.1 * s)
    sim.set_velocity(lambda x, y: (np.ones_like(x), np.zeros_like(x)))
    salt = sim.solver.total_scalar(1)
    sim.run(steps=400)
    assert (np.asarray(sim.solver.geometry) != 0).sum() > 100
    assert abs(sim.solver.total_scalar(1) / salt - 1) < 1e-12
    assert np.nanmin(sim.scalar(S)) > 0 and np.abs(np.nanmean(sim.velocity()[..., 0])) < 0.05


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("plate, dim, finer, scheme", [
    (2.0, 2, 1, "weno5"), (2.0, 3, 1, "weno5"), (-0.4, 2, 1, "weno5"), (-0.4, 3, 1, "weno5"), (2.0, 2, 4, "weno5"),
    (2.0, 3, 2, "weno5"), (-0.4, 2, 2, "weno5"), (-0.4, 3, 2, "weno5"), (2.0, 2, 1, "fv"), (-0.4, 3, 1, "fv")])
def test_heat_and_salt_are_kept_in_a_flow(plate, dim, finer, scheme, device):
    """finer: the salt on finer cells than the flow and the ice (add_scalar)."""
    sim = salty(device, dim, plate, finer=finer, scheme=scheme)
    heat, salt, water = sim.solver.total_scalar(0), sim.solver.total_scalar(1), sim.liquid_fraction().sum()
    sim.run(time=6.0)
    more = sim.liquid_fraction().sum() / water - 1
    speed, S = np.abs(sim.velocity()).max(), sim.scalar("S")
    print("heat", sim.solver.total_scalar(0) / heat - 1, "salt", sim.solver.total_scalar(1) / salt - 1, "water", more, "speed", speed, "S", S.min(), S.max())
    assert sim.solver.total_scalar(0) == pytest.approx(heat, rel=1e-11)
    assert sim.solver.total_scalar(1) == pytest.approx(salt, rel=1e-11)
    assert more > 0.02 if plate > 0 else more < -0.01
    assert speed < 2.0 and S.min() > -0.01 and S.max() < 5.0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("salt", [False, True])
def test_a_wall_gives_what_the_total_gains(salt, device):
    """scalar_flux() at a warm plate below water and at a cold one above ice: together the change of the heat in two steps."""
    sim = salty(device) if salt else convection(device)
    low = sim.set_boundary("y-", "wall", scalar={0: 2.0}, scalar_bc={0: "value"})
    top = sim.set_boundary("y+", "wall", scalar={0: -1.0}, scalar_bc={0: "value"})
    sim.run(steps=1500)
    sim.scalar_flux(low, 0), sim.scalar_flux(top, 0)
    unit, steps = sim.units.dx**2 / sim.units.dt, []
    for _ in range(3):
        before = sim.solver.total_scalar(0)
        sim.run(steps=2)
        warm, cold = 2 * sim.scalar_flux(low, 0) / unit, 2 * sim.scalar_flux(top, 0) / unit
        print("warm plate", warm, "cold plate", cold, "change", sim.solver.total_scalar(0) - before)
        steps.append((warm, cold))
        assert warm > 0 > cold
        assert warm + cold == pytest.approx(sim.solver.total_scalar(0) - before, abs=1e-10)
    assert np.ptp(steps, axis=0).max() < 0.1 * np.abs(steps).min()  # no jumps from step to step


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("refine", [None, [], [((0.0, 0.4), (1.0, 1.0), 1)]], ids=["regular", "adaptive", "box"])
def test_the_walls_of_a_refined_grid_beside_ice(refine, device):
    """Conduction at rest through water and ice of another heat capacity: the flux through both plates is known."""
    sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=32, ref_velocity=1.0, viscosity=1e-2, lattice_velocity=0.1,
                        periodic=(True, False), device=device, precision="double", refine=refine)
    if refine == []:
        sim.set_adaptive_refinement(max_level=1)
    T = sim.add_scalar(1e-2, name="T")
    low, top = (sim.set_boundary(f, "wall", scalar={"T": v}, scalar_bc={"T": "value"}) for f, v in (("y-", 1.0), ("y+", -1.0)))
    sim.set_scalar(lambda x, y: 1 - 2 * y, T)
    sim.add_ice(lambda x, y: y > 0.5, temperature=T, latent_heat=1.0, heat_capacity=0.5)
    sim.run(steps=2000)
    warm, cold = sim.scalar_flux(low, T) / 2e-2, sim.scalar_flux(top, T) / 2e-2
    print("warm plate", warm, "cold plate", cold)
    assert (warm, cold) == (pytest.approx(1.0, rel=0.01), pytest.approx(-1.0, rel=0.01))


def test_strong_freezing_warns():
    sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=32, ref_velocity=1.0, viscosity=0.01, lattice_velocity=0.05, periodic=(True, False), device="cpu")
    T, S = sim.add_scalar(0.01, name="T"), sim.add_scalar(0.001, name="S", scheme="weno5")
    sim.set_boundary("y-", "wall", scalar={"T": -2.0}, scalar_bc={"T": "value"})
    sim.set_boundary("y+", "wall")
    sim.set_scalar(1.0, S)
    sim.set_scalar(-0.2, T)
    sim.add_ice(lambda x, y: y < 0.15 + 0.05 * np.cos(6 * np.pi * x), temperature=T, salt=S, latent_heat=1.0, melting_point=lambda s: -0.2 * s)
    salt = sim.solver.total_scalar(1)
    with pytest.warns(UserWarning, match="needles"):
        for _ in range(20):
            sim.run(time=1.0)
    assert sim.solver.total_scalar(1) == pytest.approx(salt, rel=1e-11)


def convection(device, dim=2, precision="double", **options):
    """A warm plate below ice, all other walls insulated: the water convects and melts the ice."""
    sim = lf.Simulation((2.0, 1.0) if dim == 2 else (1.0, 1.0, 1.0), ref_length=1.0, ref_velocity=1.0,
                        cells=options.pop("cells", 32 if dim == 2 else 16), viscosity=0.003, lattice_velocity=0.05, periodic=(True,) * (dim - 1) + (False,), device=device, precision=precision, **options)
    T = sim.add_scalar(0.003, buoyancy=(0.0,) * (dim - 1) + (1.0,))
    up = "xyz"[dim - 1]
    sim.set_boundary(up + "-", "wall")
    sim.set_boundary(up + "+", "wall")
    ice = lambda *p: p[-1] > 0.7 + 0.05 * np.cos(2 * np.pi * p[0])
    sim.set_scalar(lambda *p: np.where(ice(*p), 0.0, np.where(p[-1] < 0.4 + 0.1 * np.cos(2 * np.pi * p[0]), 2.0, 0.0)))
    sim.add_ice(ice, temperature=T, latent_heat=0.5, heat_capacity=0.5, conductivity=2.0)
    return sim


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim", [2, 3])
def test_heat_is_kept_while_a_flow_melts_the_ice(dim, device):
    sim = convection(device, dim)
    heat, water = sim.solver.total_scalar(0), sim.liquid_fraction().sum()
    sim.run(time=6.0)
    more = sim.liquid_fraction().sum() / water - 1
    speed = np.abs(sim.velocity()).max()
    print("heat", sim.solver.total_scalar(0) / heat - 1, "water", more, "speed", speed)
    assert sim.solver.total_scalar(0) == pytest.approx(heat, rel=1e-11)
    assert more > 0.02 and 0.05 < speed < 2.0
    assert sim.scalar(0).min() > -0.05 and sim.scalar(0).max() < 2.05
    u, ice = sim.velocity(), sim.liquid_fraction() < 0.45
    assert ice.any() and np.abs(u[:, ice]).max() == 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("refine", [None, [((0.0, 0.25), (1.0, 0.75), 1)]], ids=["regular", "box"])
def test_a_velocity_set_after_the_ice_keeps_the_heat(refine, device):
    more = {} if refine is None else dict(refine=refine)
    sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=32, ref_velocity=1.0, viscosity=0.01, periodic=(True, False), device=device, **more)
    sim.add_scalar(0.01, name="T")
    sim.set_boundary("y-", "wall")
    sim.set_boundary("y+", "wall")
    sim.set_scalar(lambda x, y: np.where(y > 0.5, -0.5, 1.0), "T")
    sim.add_ice(lambda x, y: y > 0.5, "T", latent_heat=4.0)
    heat, water, T = sim.solver.total_scalar(0), sim.liquid_fraction(), sim["T"]
    sim.set_velocity(lambda x, y: (np.where(y < 0.5, 0.1, 0.0), 0.0 * y))
    assert sim.solver.total_scalar(0) == pytest.approx(heat, rel=1e-12)
    np.testing.assert_allclose(sim["T"], T, atol=1e-12)
    sim.run(steps=1)
    np.testing.assert_allclose(sim.liquid_fraction(), water, atol=1e-2)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("finer", [1, 2])
def test_a_formula_of_temperature_and_salt_drives_the_flow(finer, device):
    """The buoyancy of the scalars, written as a formula: nearly the same flow and melting (the formula takes the values of the step
    before, the buoyancy those of this step), and heat and salt are kept."""
    seen = []
    for formula in (False, True):
        sim = salty(device, finer=finer, lift=0.0 if formula else 1.0)
        if formula:
            sim.set_body_force_field(acceleration=lf.formula(lambda T, S: (0.0, T - 0.5 * S)))
        heat, salt, water = sim.solver.total_scalar(0), sim.solver.total_scalar(1), sim.liquid_fraction().sum()
        sim.run(time=3.0)
        assert sim.solver.total_scalar(0) == pytest.approx(heat, rel=1e-11)
        assert sim.solver.total_scalar(1) == pytest.approx(salt, rel=1e-11)
        seen.append((sim.velocity(), sim["T"], sim.liquid_fraction().sum() - water))
    print("speed", np.abs(seen[0][0]).max(), "differences", np.abs(seen[1][0] - seen[0][0]).max(), np.abs(seen[1][1] - seen[0][1]).max(), "melted", seen[0][2], seen[1][2])
    assert np.abs(seen[0][0]).max() > 0.1 and seen[0][2] > 5
    np.testing.assert_allclose(seen[1][0], seen[0][0], atol=0.02 * np.abs(seen[0][0]).max())
    assert seen[1][2] == pytest.approx(seen[0][2], rel=0.01)


def test_ice_at_rest_is_a_wall():
    """Ice at the melting point beside water at the melting point: nothing melts, and the flow is that of a channel with a wall."""
    speeds = []
    for ice in (True, False):
        sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=32, ref_velocity=1.0, viscosity=0.05, periodic=(True, False), device="cpu")
        sim.set_boundary("y-", "wall")
        sim.set_boundary("y+", "wall")
        T = sim.add_scalar(0.05)
        if ice:
            sim.add_ice(lambda x, y: y > 0.75, temperature=T, latent_heat=1.0)
        else:
            y = sim.coordinates()[1]
            wall = sim.add_boundary("wall")
            sim.set_geometry(np.where(np.broadcast_to(y > 0.75, sim.shape), wall, 0))
        sim.set_body_force(acceleration=(0.5, 0.0))
        sim.run(time=1.0)
        speeds.append(sim.velocity())
    assert np.abs(speeds[0]).max() > 0.1
    np.testing.assert_array_equal(*speeds)


@pytest.mark.parametrize("device", DEVICES)
def test_restart_goes_on_exactly(tmp_path, device):
    sims = [convection(device) for _ in range(2)]
    sims[0].run(steps=700)
    sims[0].save_checkpoint(tmp_path / "ice.chk")
    sims[1].load_checkpoint(tmp_path / "ice.chk")
    for sim in sims:
        sim.run(steps=700)
    assert (sims[0].liquid_fraction() < 0.5).any()
    for name in ("liquid_fraction", "velocity", "scalar"):
        np.testing.assert_array_equal(getattr(sims[0], name)(), getattr(sims[1], name)())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim, capacity", [(2, 1.0), (2, 0.5), (2, 2.0), (3, 0.5)])
def test_steady_layer_on_a_refined_grid(dim, capacity, device):
    """As test_steady_layer_of_ice, the front at half the height in the only refined blocks: one edge of them lies in water, one in ice."""
    sim = lf.Simulation((16 / 48,) * (dim - 1) + (1.0,), ref_length=1.0, cells=48, ref_velocity=1.0, viscosity=0.06, lattice_velocity=0.1,
                        periodic=(True,) * (dim - 1) + (False,), device=device,
                        refine=[((0.0,) * (dim - 1) + (0.4,), (16 / 48,) * (dim - 1) + (0.6,), 1)])
    T, face = sim.add_scalar(0.06), "xyz"[dim - 1]
    sim.set_boundary(face + "-", "wall", scalar=1.0, scalar_bc="value")
    sim.set_boundary(face + "+", "wall", scalar=-0.5, scalar_bc="value")
    start = 0.55 if dim == 2 else 0.52  # nearer in 3D, for a short run
    sim.set_scalar(lambda *p: np.where(p[-1] > start, (start - p[-1]) / (1 - start) / 2, 1 - p[-1] / start))
    sim.add_ice(lambda *p: p[-1] > start, temperature=T, latent_heat=0.5, conductivity=2.0, heat_capacity=capacity)
    sim.run(time=25.0 if dim == 2 else 4.0)
    front = sim.liquid_fraction()[(0,) * (dim - 1)].sum() / 96
    y, line = sim.coordinates()[-1], sim.scalar(T)[(0,) * (dim - 1)]
    exact = np.where(y < 0.5, 1 - 2 * y, 0.5 - y)
    print("front", front, "largest error of T", np.abs(line - exact).max())
    assert abs(front - 0.5) < 1 / 96
    assert np.abs(line - exact).max() < 0.02


@pytest.mark.parametrize("device", DEVICES)
def test_melting_above_convection_on_a_refined_grid(device):
    """The same water and speed as with fine cells everywhere. The heat changes a little where levels meet, as for every scalar."""
    found = []
    for options in (dict(cells=64), dict(refine=[((0.0, 0.51), (2.0, 1.0), 1)])):
        sim = convection(device, **options)
        heat, water = sim.solver.total_scalar(0), sim.liquid_fraction().sum()
        sim.run(time=6.0)
        found.append((sim.liquid_fraction().sum() / water - 1, np.sqrt((sim.velocity()**2).sum(0).mean()),
                      sim.solver.total_scalar(0) / heat - 1))
    print("water, speed, heat", found)
    assert found[0][0] > 0.02
    assert found[1][:2] == pytest.approx(found[0][:2], rel=0.05)
    assert abs(found[0][2]) < 1e-11 and abs(found[1][2]) < 0.01


@pytest.mark.parametrize("device", DEVICES)
def test_restart_on_a_refined_grid(tmp_path, device):
    sims = [convection(device, refine=[((0.0, 0.51), (2.0, 1.0), 1)]) for _ in range(2)]
    sims[0].run(steps=700)
    sims[0].save_checkpoint(tmp_path / "ice.chk")
    sims[1].load_checkpoint(tmp_path / "ice.chk")
    for sim in sims:
        sim.run(steps=700)
    for name in ("liquid_fraction", "velocity", "scalar"):
        np.testing.assert_array_equal(getattr(sims[0], name)(), getattr(sims[1], name)())


def thick_layer(device, dim, fine, salt=False):
    """Ice that a warm plate melts, without flow: the front goes from one block of the finest level into the next ones.
    salt: salty water, and ice that holds a tenth of that salt."""
    sim = lf.Simulation((0.25,) * (dim - 1) + (1.0,), ref_length=1.0, cells=128 if fine else 64, ref_velocity=1.0, viscosity=0.05,
                        lattice_velocity=0.1, periodic=(True,) * (dim - 1) + (False,), device=device, **({} if fine else {"refine": []}))
    T, up = sim.add_scalar(0.05), "xyz"[dim - 1]
    if not fine:
        sim.set_adaptive_refinement(max_level=1)
    sim.set_boundary(up + "-", "wall", scalar=1.0, scalar_bc="value")
    sim.set_boundary(up + "+", "wall")
    sim.set_scalar(lambda *p: np.where(p[-1] < 0.05, 1 - p[-1] / 0.05, 0.0))
    more = {}
    if salt:
        S = sim.add_scalar(0.002, name="S", scheme="weno5")
        sim.set_scalar(lambda *p: np.where(p[-1] < 0.05, 1.0, 0.1), S)
        more = dict(salt=S, melting_point=lambda s: -0.2 * s)
    sim.add_ice(lambda *p: p[-1] > 0.05, temperature=T, latent_heat=0.5, heat_capacity=0.5, conductivity=2.0, **more)
    return sim


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim, salt", [(2, False), (3, False), (2, True), (3, True)])
def test_blocks_follow_a_front(dim, salt, device):
    """The same front as with fine cells everywhere, while the fine blocks go with it."""
    found, levels = [], []
    for fine in (True, False):
        sim, fronts = thick_layer(device, dim, fine, salt), []
        heat, salts = sim.solver.total_scalar(0), sim.solver.total_scalar(1) if salt else 0
        for _ in range(4):
            sim.run(time=0.5 if dim == 2 else 0.1)
            fronts.append(sim.liquid_fraction()[(0,) * (dim - 1)].sum() / 128)
            if not fine:
                levels.append(sim.solver.level_map()[(0,) * (dim - 1)])
        T = sim.scalar(0)[(0,) * (dim - 1)]  # two equal values where the cells are coarse
        if salt:
            S = sim.scalar("S")[(0,) * (dim - 1)]
            print("salt", sim.solver.total_scalar(1) / salts - 1, "S", S.min(), S.max())
            assert sim.solver.total_scalar(1) == pytest.approx(salts, rel=1e-11)
        found.append((fronts, sim.solver.total_scalar(0) / heat, 0.5 * (T[::2] + T[1::2])))
    print("fronts", found[0][0], found[1][0], "heat", found[0][1], found[1][1], "T", np.abs(found[0][2] - found[1][2]).max())
    print("fine cells at the first and the last look", (levels[0] == 1).mean(), (levels[-1] == 1).mean())
    assert (levels[0] != levels[-1]).any() and all(0 < (l == 1).mean() < 1 for l in levels)
    assert found[1][0] == pytest.approx(found[0][0], abs=0.5 / 128)
    assert found[1][1] == pytest.approx(found[0][1], rel=0.01)
    assert np.abs(found[0][2] - found[1][2]).max() < 0.01


@pytest.mark.parametrize("device", DEVICES)
def test_blocks_follow_the_ice_above_convection(device):
    """The same water and speed as with fine cells everywhere."""
    found = []
    for options in (dict(cells=64), dict(refine=[])):
        sim = convection(device, **options)
        if "refine" in options:
            sim.set_adaptive_refinement(vorticity=1.0, max_level=1)  # fine only at the ice
        water, heat = sim.liquid_fraction().sum(), sim.solver.total_scalar(0)
        sim.run(time=6.0)
        found.append((sim.liquid_fraction().sum() / water - 1, np.sqrt((sim.velocity()**2).sum(0).mean()),
                      sim.solver.total_scalar(0) / heat - 1))
    print("water, speed, heat", found, "fine cells", (sim.solver.level_map() == 1).mean())
    assert (sim.solver.level_map() == 0).any()
    assert found[0][0] > 0.02
    assert found[1][:2] == pytest.approx(found[0][:2], rel=0.05)
    assert abs(found[1][2]) < 0.01


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("plate, dim, refine, seconds", [
    (2.0, 2, [((0.0, 0.51), (2.0, 1.0), 1)], 6.0), (2.0, 2, [], 3.0), (-0.4, 2, [], 3.0), (2.0, 3, [], 1.0)])
def test_salt_water_and_ice_on_a_refined_grid(plate, dim, refine, seconds, device):
    """The same water and speed as with fine cells everywhere. The salt changes as the mass of the flow does where levels meet,
    1.1e-4 at the box and up to 9e-7 with adaptive refinement: the same without melting (docs/algorithms/weno_scalar.md)."""
    found, cells, finest = [], 32 if dim == 2 else 16, 1 if refine else 2
    for more in (dict(cells=2**finest * cells), dict(refine=refine)):
        sim = salty(device, dim, plate, **more)
        if more.get("refine") == []:
            sim.set_adaptive_refinement(max_level=finest)
        water, heat, salt = sim.liquid_fraction().mean(), sim.solver.total_scalar(0), sim.solver.total_scalar(1)
        sim.run(time=seconds)
        S = sim.scalar("S")
        found.append((sim.liquid_fraction().mean() / water - 1, np.sqrt((sim.velocity()**2).sum(0).mean()),
                      sim.solver.total_scalar(0) / heat - 1, sim.solver.total_scalar(1) / salt - 1, S.min(), S.max()))
    level = sim.solver.level_map()
    print("water, speed, heat, salt, S", *(" ".join(f"{float(v):.6g}" for v in one) + ";" for one in found), "finest cells", (level == finest).mean())
    assert (level < finest).any() and (level == finest).any()
    assert found[1][:2] == pytest.approx(found[0][:2], rel=0.1)
    assert abs(found[1][2]) < 0.01 and abs(found[1][3]) < (2e-4 if refine else 1e-5)
    assert found[1][4] > -0.01 and found[1][5] < 5.0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("refine", [[((0.0, 0.51), (2.0, 1.0), 1)], "adaptive"])
def test_restart_with_salt_on_a_refined_grid(tmp_path, refine, device):
    sims = [salty(device, refine=refine) for _ in range(2)]
    sims[0].run(steps=700)
    sims[0].save_checkpoint(tmp_path / "ice.chk")
    sims[1].load_checkpoint(tmp_path / "ice.chk")
    for sim in sims:
        sim.run(steps=700)
        assert sim.liquid_fraction().min() < 0.5
    for name in ("liquid_fraction", "velocity"):
        np.testing.assert_array_equal(getattr(sims[0], name)(), getattr(sims[1], name)())
    for s in ("T", "S"):
        np.testing.assert_array_equal(sims[0].scalar(s), sims[1].scalar(s))


def test_adaptive_blocks_find_thin_ice():
    """A plate of ice between two cell centres of level 0 is there on the finest level."""
    sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=32, ref_velocity=1.0, viscosity=0.01, device="cpu", refine=[])
    T = sim.add_scalar(0.01)
    sim.set_adaptive_refinement(max_level=2)
    sim.set_scalar(0.0)
    sim.add_ice(lambda x, y: np.abs(y - 0.5) < 0.6 / 64, temperature=T, latent_heat=1.0)
    ice = 1 - sim.liquid_fraction()
    assert ice.sum(1).mean() == pytest.approx(2)  # cells of level 2


@pytest.mark.parametrize("device", DEVICES)
def test_restart_with_blocks_that_follow_the_ice(tmp_path, device):
    sims = [convection(device, refine="adaptive") for _ in range(2)]
    sims[0].run(steps=700)
    sims[0].save_checkpoint(tmp_path / "ice.chk")
    sims[1].load_checkpoint(tmp_path / "ice.chk")
    for sim in sims:
        sim.run(steps=700)
    for name in ("liquid_fraction", "velocity", "scalar"):
        np.testing.assert_array_equal(getattr(sims[0], name)(), getattr(sims[1], name)())


def test_the_surface_must_stay_on_the_finest_level():
    sim = convection("cpu", refine=[((0.0, 0.0), (2.0, 0.49), 1)])
    with pytest.raises(RuntimeError, match="finest level"):
        sim.run(time=1.0)


def test_errors():
    def box(**options):
        sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=16, ref_velocity=1.0, viscosity=0.01, device="cpu", **options)
        sim.add_scalar(0.01, name="T")
        return sim
    ice = lambda x, y: y > 0.5
    fine = box(refine=[((0.0, 0.0), (0.5, 0.5), 1)])
    fine.add_scalar(0.01, name="S", scheme="weno5")
    with pytest.raises(RuntimeError, match="other scalars"):
        fine.add_ice(ice, "T", latent_heat=1.0)
        fine.run(steps=1)  # the blocks are built here
    with pytest.raises(ValueError, match="latent_heat"):
        box().add_ice(ice, "T", latent_heat=0.0)
    with pytest.raises(ValueError, match="between 0 and 1"):
        box().add_ice(lambda x, y: 2 * y, "T", latent_heat=1.0)
    sim = box()
    sim.add_scalar(0.01)
    with pytest.raises(RuntimeError, match="other scalars"):
        sim.add_ice(ice, "T", latent_heat=1.0)
    with pytest.raises(ValueError, match="finite-volume"):
        sim.add_ice(ice, "T", salt=1, latent_heat=1.0)
    sim = box()
    sim.add_scalar(0.01, name="S", scheme="weno5")
    for curve in (lambda s: 0.1 * s, lambda s: -s * s):
        with pytest.raises(ValueError, match="straight line"):
            sim.add_ice(ice, "T", salt="S", latent_heat=1.0, melting_point=curve)
    sim = box(periodic=(True, False))
    sim.add_ice(ice, "T", latent_heat=1.0)
    with pytest.raises(ValueError, match="already"):
        sim.add_ice(ice, "T", latent_heat=1.0)
    with pytest.raises(NotImplementedError, match="source"):
        sim.set_scalar_source("T", rate=1.0)
    with pytest.raises(NotImplementedError, match="particles"):
        sim.add_particles([(0.5, 0.2)])
    with pytest.raises(RuntimeError, match="before add_ice"):  # it would remove the ids of the ice cells
        sim.set_boundary("y-", "wall")
    with pytest.raises(RuntimeError, match="before add_ice"):
        sim.solver.geometry = np.zeros(sim.solver.shape, dtype=np.uint8)
    flat = box(periodic=(True, False))
    flat.add_ice("y+", "T", latent_heat=1.0)
    for one in (sim, flat):  # the adjoint once ran as if there was no ice
        with pytest.raises(RuntimeError, match="ice"):
            one.solver.adjoint(Objective(scalar=np.ones((1,) + one.solver.shape)))
    with pytest.raises(RuntimeError, match="add_ice"):
        box().liquid_fraction()


def test_the_simulation_is_freed():
    """The solver of a refined grid keeps the function of the ice. It once held the Simulation, which holds the solver."""
    sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=32, ref_velocity=1.0, viscosity=0.02, periodic=(True, False), device="cpu", refine="adaptive")
    sim.add_scalar(0.02, name="T")
    sim.set_scalar(lambda x, y: y < 0.7, "T")
    sim.add_ice(lambda x, y: y > 0.7, "T", latent_heat=1.0)
    sim.run(steps=1)
    solver = weakref.ref(sim.solver)
    del sim
    gc.collect()
    assert solver() is None


def test_python_ends_with_a_function_that_holds_its_simulation(tmp_path):
    """At the end of Python every solver is released. A function that holds the last hold on its own solver once broke the loop
    over them: Python ended with a segmentation fault."""
    code = """
import lattiflow as lf
def make():
    sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=32, ref_velocity=1.0, viscosity=0.02, periodic=(True, False), device="cpu", refine="adaptive")
    sim.add_scalar(0.02, name="T")
    sim.set_scalar(lambda x, y: y < 0.7, "T")
    sim.add_ice(lambda x, y: (y > 0.7) & (sim is not None), "T", latent_heat=1.0)
    return sim
def restart():
    a = make()
    a.run(steps=40)
    a.save_checkpoint("state")
    a.run(steps=40)
    b = make()
    b.load_checkpoint("state")
    b.run(steps=40)
restart()
print("done", flush=True)
"""
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, cwd=tmp_path)
    assert run.returncode == 0 and "done" in run.stdout, (run.returncode, run.stderr[-2000:])

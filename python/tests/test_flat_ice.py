"""Flat ice (Simulation.add_ice with the name of a face, melting_rate): the exact 1D solution, heat and salt budgets, errors."""
import math

import numpy as np
import pytest

import lattiflow as lf
from lattiflow import ocean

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


def box(n, water=2.0, salinity=35.0, latent=8.0, lewis=10.0, slope=SLOPE, face="y-", dim=2, finer=1, width=4, scheme="weno5", per_step=0.1, **options):
    """Water beside flat ice, n cells high, at the time t0 of the exact solution; the far end is insulated.
    per_step: the diffusivity of the heat in cells^2 per step."""
    lam, tb, sb = exact(water, salinity, latent, lewis, slope)
    axis = "xyz".index(face[0])
    sim = lf.Simulation(tuple(1.0 if a == axis else width / n for a in range(dim)), ref_length=1.0, cells=n, ref_velocity=1.0,
                        viscosity=1.0, lattice_velocity=per_step / n, periodic=tuple(a != axis for a in range(dim)), **options)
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


CASES = {  # limits: 1.5 times the errors on 32 and 64 cells, CPU, double: 1.9e-3, 5.2e-4; 6.0e-3, 1.5e-3; 4.5e-4, 1.1e-4; 5.3e-4, 1.5e-4
    "melting": (dict(), 2.9e-3, 7.8e-4),
    "freezing": (dict(water=-3.0), 9.0e-3, 2.3e-3),
    "fresh": (dict(salinity=0.0), 6.8e-4, 1.7e-4),
    "finer": (dict(latent=80.0, lewis=100.0, finer=4), 8.0e-4, 2.3e-4),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", CASES)
def test_the_exact_melting_rate(name, device):
    options, first, second = CASES[name]
    off = []
    for n in (32, 64):
        sim, lam, t0 = box(n, device=device, precision="double", **options)
        if "salinity" not in options:
            sim.solver.fv_window = 2
        sim.run(time=0.015)
        sim.run(steps=2)
        rate = sim.melting_rate("y-")
        assert rate.shape == (4,) and np.ptp(rate) <= 1e-12 * abs(rate).max()
        off.append(abs(rate[0] / (lam / math.sqrt(sim.time - sim.units.dt + t0)) - 1))  # the mean of these two steps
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
    for step in range(40):  # the flux of the heat is the mean of two steps
        sim.run(steps=1)
        given += [sim.scalar_flux(wall, "T") * sim.units.dt * 2 * (step % 2), sim.scalar_flux(wall, "S") * sim.units.dt]
    gained = [sim.solver.total_scalar(i) * cell - total[i] for i in (0, 1)]
    print(f"{face} {dim}D finer {finer} {device}: heat {gained[0]:.6e} off by {gained[0] / given[0] - 1:.1e}, "
          f"salt {gained[1]:.6e} off by {gained[1] / given[1] - 1:.1e}")
    assert given[0] < 0 and given[1] < 0
    assert gained == pytest.approx(given, rel=1e-10)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("refine", [None, [((0.0, 0.05), (1.0, 0.1), 1)]], ids=["regular", "refined"])
@pytest.mark.parametrize("ice", [True, False], ids=["ice", "wall"])
def test_the_rate_with_gravity(ice, refine, device):
    """Sea water at rest, the same all along the ice. Gravity on the thin fresh layer starts a velocity that changes its
    sign in every step, and with it the flux of one step jumps. melting_rate() and scalar_flux() give what the water loses,
    also at their first call, and it is that of the exact solution."""
    height, kappa, haline, melt = 0.1, 1.3e-7, 7e-10, 80.0
    n, width = (64, 4) if refine is None else (32, 16)
    lam, tb, sb = exact(1.0 - SLOPE * 35.0, 35.0, melt, kappa / haline)
    expansion = ocean.seawater_expansion(-1.0, 35.0)
    sim = lf.Simulation((width * height / n, height), ref_length=height, cells=n, ref_velocity=0.002, viscosity=1.8e-6, density=1027.0,
                        periodic=(True, False), device=device, precision="double", refine=refine)
    sim.set_gravity((0.0, -9.81))
    warm = 1.0 - SLOPE * 35.0
    sim.add_scalar(kappa, name="T", expansion=expansion[0], reference=warm)
    sim.add_scalar(haline, name="S", expansion=expansion[1], reference=35.0, scheme="weno5", finer=4 if refine is None else 2)
    sim.set_scalar(warm, "T")
    sim.set_scalar(35.0, "S")
    sim.set_boundary("y-", "wall")
    wall = sim.set_boundary("y+", "wall", scalar=None if ice else {"T": tb, "S": sb})
    if ice:
        sim.add_ice("y+", temperature="T", salt="S", latent_heat=melt, melting_point=lambda s: -SLOPE * s)
    sim.run(time=300.0)
    area, cell = width * height / n, sim.units.dx**2
    first = sim.scalar_flux(wall, "T")  # no run has kept it
    rate = sim.melting_rate("y+").mean() if ice else 0.0
    loss, read = [sim.solver.total_scalar(0)], []
    for _ in range(4):
        sim.run(steps=1)
        loss.append(sim.solver.total_scalar(0))
        read.append(sim.scalar_flux(wall, "T"))
    loss = np.diff(loss) * cell / sim.units.dt
    given = read[-1]
    print(f"ice {ice} refine {refine} {device}: exact {lam * math.sqrt(kappa / sim.time) * melt * area:.4e}, lost in single steps {-loss}, "
          f"read {-first:.4e} {-given:.4e}, from the rate {rate * melt * area:.4e}")
    if refine is None:  # the case has the jumps; on level 1 they cancel in one step of level 0
        assert abs(loss[0] - loss[1]) > 0.2 * abs(loss.mean())
    assert given == pytest.approx(loss[2:].mean(), rel=1e-6 if refine is None else 0.01)  # known issue 66: where levels meet
    assert first == pytest.approx(loss.mean(), rel=0.01) and read == pytest.approx([loss.mean()] * 4, rel=0.01)
    if ice:
        assert rate * melt * area == pytest.approx(-loss.mean(), rel=0.01)
        assert rate == pytest.approx(lam * math.sqrt(kappa / sim.time), rel=0.05)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("window, options", [(1, dict()), (16, dict()), (128, dict()), (None, dict(width=32, refine=[((0.0, 0.0), (1.0, 0.5), 1)]))],
                         ids=["1 step", "16 steps", "128 steps", "refined"])
def test_small_steps_and_long_windows(window, options, device):
    """A small time step, as every flow of sea water has it: the heat of a step then says little about the temperature of the
    water, and the salinity on the ice must follow all the same, also when the salt moves once in many steps."""
    sim, lam, t0 = box(32, latent=80.0, lewis=100.0, finer=2, per_step=2e-3, device=device, precision="double", **options)
    if window:
        sim.solver.fv_window = window
    cell, area, off = sim.units.dx**2, options.get("width", 4) / 32, []
    for _ in range(3):
        start, heat = sim.time, sim.solver.total_scalar(0)
        sim.run(time=0.005)
        melted = (heat - sim.solver.total_scalar(0)) * cell / area / 80.0
        off.append(melted / (2 * lam * (math.sqrt(sim.time + t0) - math.sqrt(start + t0))) - 1)
    rate = sim.melting_rate("y-").mean() / (lam / math.sqrt(sim.time + t0)) - 1
    print(f"window {window} {device}: melted beside the exact amount {[f'{o:+.1e}' for o in off]}, rate {rate:+.1e}")
    assert max(map(abs, off)) < 0.02 and abs(rate) < 0.01


@pytest.mark.parametrize("device", DEVICES)
def test_a_window_of_the_salt_keeps_the_budget(device):
    """Several steps per step of the salt: the salt goes with the melting of all of them, and the readings are their mean."""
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
        given += [m * sim.scalar_flux(wall, s) for s in "TS"]
        assert -8.0 * sim.melting_rate("y-").mean() * 4 / 32 == pytest.approx(sim.scalar_flux(wall, "T"), rel=1e-10)
    gained = [sim.solver.total_scalar(i) - before[i] for i in (0, 1)]
    given *= sim.units.dt / sim.units.dx**2
    assert gained == pytest.approx(given, rel=1e-10)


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
@pytest.mark.parametrize("options", [dict(), dict(width=32, refine=[((0.0, 0.0), (1.0, 0.5), 1)])], ids=["regular", "refined"])
def test_a_restart_gives_the_same_bits(options, tmp_path, device):
    def start():
        return box(32, salinity=0.0, device=device, **options)[0]
    whole, first, second = start(), start(), start()
    whole.run(steps=60)
    first.run(steps=25)
    first.save_checkpoint(str(tmp_path / "ice.chk"))
    second.load_checkpoint(str(tmp_path / "ice.chk"))
    second.run(steps=35)
    assert (whole["T"] == second["T"]).all() and (whole.melting_rate("y-") == second.melting_rate("y-")).all()


REFINED = {  # the box beside the ice on level 1; limits: 1.5 times the errors on 32 and 64 cells of level 0, CPU, double:
    # 1.0e-3, 2.5e-4; 1.5e-3, 3.7e-4; 5.1e-4, 1.3e-4
    "level 1": (dict(), 1.6e-3, 3.8e-4),
    "level 1, finer": (dict(latent=80.0, lewis=100.0, finer=2), 2.3e-3, 5.5e-4),
    "fresh": (dict(salinity=0.0), 7.7e-4, 1.9e-4),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", REFINED)
def test_the_exact_melting_rate_on_a_refined_grid(name, device):
    options, first, second = REFINED[name]
    back = 0.5 if "salinity" in options else 1.0  # the rate is the mean of two steps of level 1, with salt of a window of four
    off = []
    for n in (32, 64):
        sim, lam, t0 = box(n, device=device, precision="double", width=32, refine=[((0.0, 0.0), (32 / n, 0.5), 1)], **options)
        sim.run(time=0.015)
        rate = sim.melting_rate("y-")
        assert rate.shape == (64,) and np.ptp(rate) <= 1e-11 * abs(rate).max()
        off.append(abs(rate[0] / (lam / math.sqrt(sim.time - back * sim.units.dt + t0)) - 1))
    print(f"{name} {device}: error of the melting rate {off[0]:.2e}, {off[1]:.2e}")
    assert off[0] < first and off[1] < second


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim, finer, everywhere", [(2, 1, False), (2, 2, False), (3, 1, False), (2, 1, True)])
def test_heat_and_salt_on_a_refined_grid(dim, finer, everywhere, device):
    """As on one grid, with half of the ice on level 1 (so the levels meet at the wall), or all of the box."""
    n = 32
    corner = (1.0,) * dim if everywhere else (0.5,) + (1.0,) * (dim - 2) + (0.5,)
    face = "xyz"[dim - 1] + "-"
    cell = (1.0 / n) ** dim
    sim, _, t0 = box(n, face=face, dim=dim, finer=finer, width=n, device=device, precision="double",
                     refine=[((0.0,) * dim, corner, 1)])

    def start(s):  # the layer beside the ice is not the same everywhere
        s.set_scalar(lambda *x: (2.0 + 0.5 * np.cos(2 * np.pi * x[0])) * np.vectorize(math.erf, otypes=[float])(x[-1] / math.sqrt(4 * t0)), "T")
    start(sim)
    wall = sim._faces[face][0]
    assert sim.scalar_flux(wall, "T") == pytest.approx(-8.0 * sim.melting_rate(face).mean(), rel=1e-12)
    sim.run(steps=10)  # without the first steps, where the start does not yet know the wall
    total = [sim.solver.total_scalar(i) * cell for i in (0, 1)]
    rate = sim.melting_rate(face)
    assert rate.shape == (2 * n,) * (dim - 1) and rate.min() > 0
    sim.scalar_flux(wall, "S")
    given = np.zeros(2)
    for step in range(40):  # the flux of the heat is the mean of two steps
        sim.run(steps=1)
        given += [sim.scalar_flux(wall, "T") * sim.units.dt * 2 * (step % 2), sim.scalar_flux(wall, "S") * sim.units.dt]
    gained = [sim.solver.total_scalar(i) * cell - total[i] for i in (0, 1)]
    print(f"refined {dim}D finer {finer} {everywhere} {device}: heat {gained[0]:.6e} off by {gained[0] / given[0] - 1:.1e}, "
          f"salt {gained[1]:.6e} off by {gained[1] / given[1] - 1:.1e}")
    assert given[0] < 0 and given[1] < 0
    assert gained[1] == pytest.approx(given[1], rel=1e-10)
    # Where levels meet, a lattice scalar keeps its total only nearly, also without ice (the test below). Here
    # 0.15 % of the heat that the ice takes; a wall at 0 in its place: half of that (T_b then has no step between the levels).
    assert gained[0] == pytest.approx(given[0], rel=1e-10 if everywhere else 2.3e-3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim", [2, 3])
def test_where_levels_meet_the_ice_loses_what_a_wall_loses(dim, device):
    """Fresh water: the same temperature, and the same small change of its total, as with a wall at the melting point."""
    n, face, fields, lost = 32, "xyz"[dim - 1] + "-", [], []
    for ice in (True, False):
        sim = lf.Simulation((1.0,) * dim, ref_length=1.0, cells=n, ref_velocity=1.0, viscosity=1.0, lattice_velocity=0.1 / n,
                            periodic=(True,) * (dim - 1) + (False,), device=device, precision="double",
                            refine=[((0.0,) * dim, (0.5,) + (1.0,) * (dim - 2) + (0.5,), 1)])
        sim.add_scalar(1.0, name="T")
        wall = sim.set_boundary(face, "wall", scalar=None if ice else 0.0)
        if ice:
            sim.add_ice(face, temperature="T", latent_heat=8.0, melting_point=0.0)
        sim.set_scalar(lambda *x: (2.0 + 0.5 * np.cos(2 * np.pi * x[0])) * np.vectorize(math.erf, otypes=[float])(x[-1] / 0.14))
        sim.run(steps=30)  # the values of the start do not know the ice
        sim.scalar_flux(wall)
        change = -sim.solver.total_scalar(0) / n**dim
        for _ in range(20):
            sim.run(steps=2)
            change -= sim.scalar_flux(wall) * 2 * sim.units.dt
        lost.append(change + sim.solver.total_scalar(0) / n**dim)
        fields.append(sim["T"])
    off = abs(fields[0] - fields[1]).max()
    print(f"{dim}D {device}: heat gained where levels meet {lost[0]:.3e}, wall {lost[1]:.3e}; largest difference of T {off:.1e}")
    assert lost[0] == pytest.approx(lost[1], rel=2e-4) and off < 4e-5  # measured: 9e-5, 2.3e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("finer", [1, 2])
def test_blocks_that_follow_the_heat_at_the_ice(finer, device):
    """The fine blocks grow with the cold layer: the melting rate is that with fine cells everywhere. And without
    any fine block it is that of the coarse grid, in the cells of the finest level all the same."""
    def run(limit=None, **grid):
        sim, _, _ = box(64, device=device, precision="double", width=64, finer=finer, **grid)
        if limit:
            sim.set_adaptive_refinement(scalars={"T": limit}, max_level=1, every=20 * sim.units.dt)
        seen = []
        for _ in range(3):
            sim.run(time=0.005)
            seen.append(sum(b[0] == 1 for b in sim.blocks))
        return sim.melting_rate("y-"), seen

    follow, seen = run(0.05, refine=[])
    fine, _ = run(refine=[((0.0, 0.0), (1.0, 1.0), 1)])
    none, no_blocks = run(1000.0, refine=[])
    coarse, _ = run()
    off = abs(follow / fine - 1).max(), abs(none / coarse.mean() - 1).max()
    print(f"adaptive finer {finer} {device}: melting rate off by {off[0]:.2e}, without fine blocks {off[1]:.2e}; blocks {seen}")
    assert 0 < seen[0] < seen[2] and no_blocks[2] == 0
    assert follow.shape == none.shape == (128,)
    assert off[0] < 1.5e-5  # measured: 9.5e-6
    assert off[1] < 3.5e-4  # measured: 2.4e-4, probably because the salt has other windows there; fresh water: the same bits


@pytest.mark.parametrize("device", DEVICES)
def test_a_linear_shear_over_the_ice(device):
    """Warm salty water with u = y above the ice, from an inlet. Without diffusion along x (Leveque) the flux to the ice is
    k (C - C_ice), k = D^(2/3) (9 x)^(-1/3) / Gamma(4/3), so the ice has the same S_b everywhere. `more`: the rate at x = 0.75, 1, 1.25
    with diffusion along x over that formula, from finite differences on a stretched grid (140 x 280 cells; half of them: 1e-4 less)."""
    kappa, lewis, water, salinity, latent, more = 2e-3, 10.0, 2.0, 35.0, 80.0, (1.0198, 1.0145, 1.0114)
    lo, hi = 0.0, salinity
    for _ in range(200):
        sb = 0.5 * (lo + hi)
        lo, hi = (sb, hi) if (water + SLOPE * sb) * lewis ** (2 / 3) * sb < latent * (salinity - sb) else (lo, sb)
    s = np.linspace(0, 4, 2001)
    curve = np.concatenate([[0], np.cumsum(np.exp(-0.5 * (s[1:] ** 3 + s[:-1] ** 3)))])
    layer = lambda x, y, d: np.interp(y * (9 * d * x) ** (-1 / 3), s, curve / curve[-1])
    sim = lf.Simulation((1.5, 1.0), ref_length=1.0, cells=48, ref_velocity=1.0, viscosity=0.02, periodic=(False, False), device=device)
    sim.add_scalar(kappa, name="T", reference=water)
    sim.add_scalar(kappa / lewis, name="S", scheme="weno5", reference=salinity)
    far = dict(scalar={"T": water, "S": salinity}, scalar_bc={"T": "value", "S": "value"})
    sim.set_boundary("x-", "velocity", velocity=lambda x, y: (y, 0 * y), **far)
    sim.set_boundary("x+", "pressure_extrapolated")
    sim.set_boundary("y+", "wall", velocity=(1.0, 0.0), **far)
    sim.set_velocity(lambda x, y: (y, 0 * y))
    sim.set_scalar(lambda x, y: water - (water + SLOPE * sb) * (1 - layer(x, y, kappa)), "T")
    sim.set_scalar(lambda x, y: salinity - (salinity - sb) * (1 - layer(x, y, kappa / lewis)), "S")
    sim.add_ice("y-", temperature="T", salt="S", latent_heat=latent, melting_point=lambda S: -SLOPE * S)
    sim.run(time=15.0)
    x = sim.coordinates()[0].ravel()
    exact = kappa ** (2 / 3) * (9 * x) ** (-1 / 3) / math.gamma(4 / 3) * (water + SLOPE * sb) / latent
    off = [np.interp(at, x, sim.melting_rate("y-") / exact) / m - 1 for at, m in zip((0.75, 1.0, 1.25), more)]
    print(f"{device}: rate off", *(f"{v:+.2%}" for v in off))
    assert np.abs(off).max() < 0.005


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
    with pytest.raises((ValueError, RuntimeError), match="flat ice"):
        sim.add_ice("y-", **ice)
    sim = water(refine=[((0.0, 0.0), (1.0, 1.0), 1)])  # the refined solver has its own list
    sim.add_ice("y+", **ice)
    with pytest.raises((ValueError, RuntimeError), match="flat ice"):
        sim.add_ice(lambda x, y: y < 0.5, **ice)
        sim.run(steps=1)
    with pytest.raises(ValueError, match="add_ice"):
        sim.melting_rate("y-")

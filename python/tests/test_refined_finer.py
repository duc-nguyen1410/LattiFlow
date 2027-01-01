"""A scalar on finer cells, add_scalar(..., finer=r), on refined grids (docs/algorithms/fine_scalar.md, "Refined grids")."""
import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
CASES = [(2, 2), (2, 4), (3, 2)]  # dim, finer


def coarse(a, r):
    """The mean over r cells along each axis."""
    return a.reshape([v for n in a.shape for v in (n // r, r)]).mean(axis=tuple(range(1, 2 * a.ndim, 2)))


def same_mean(sim, finer, name="S"):
    """Largest difference between the means of the finer cells and the cells of the flow, both over the cells of level 0."""
    k = 2 ** (sim.levels - 1)
    return np.abs(coarse(sim.scalar(name, finer=True), k * finer) - coarse(sim.scalar(name), k)).max()


def box(dim, lo=0.25, hi=0.75):
    return ((lo,) * dim, (hi,) * dim, 1)


def convection(dim, finer, device, refine, cells=32, **scalar):
    """Hot plate below, cold plate above, a cylinder or a sphere between them; the scalar S is passive."""
    sim = lf.Simulation((1.0,) * dim, ref_length=1.0, cells=cells, ref_velocity=1.0, viscosity=0.005,
                        periodic=(True,) * (dim - 1) + (False,), device=device, refine=refine)
    T = sim.add_scalar(0.005, name="T", buoyancy=(0.0,) * (dim - 1) + (1.0,))
    sim.add_scalar(5e-5, name="S", scheme="weno5", finer=finer, **scalar)
    face = "xyz"[dim - 1]
    sim.set_boundary(face + "-", "wall", scalar={"T": 1.0})
    sim.set_boundary(face + "+", "wall", scalar={"T": 0.0})
    sim.set_scalar(lambda *p: 1 - p[-1] + 0.1 * np.sin(2 * np.pi * p[0]) * np.sin(np.pi * p[-1]), T)
    return sim


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim, finer", CASES)
def test_a_constant_stays(dim, finer, device):
    """Across the edges of the levels, beside walls and a shape. The total follows the mass of the flow, which changes a
    little where levels meet, as for every finite-volume scalar (docs/algorithms/weno_scalar.md)."""
    sim = convection(dim, finer, device, [box(dim)])
    sim.add_geometry(lf.circle((0.5, 0.5), 0.1) if dim == 2 else lf.sphere((0.5, 0.5, 0.5), 0.1), method="staircase")
    sim.set_scalar(1.0, "S")
    sim.run(time=1.0)
    wet = np.abs(sim.velocity()).sum(0) > 0
    assert np.abs(sim.velocity()).max() > 0.05
    assert np.abs(sim.scalar("S")[wet] - 1).max() < 1e-12
    sim.set_scalar(lambda *p: (p[-1] > 0.5) * 1.0, "S")
    total = sim.solver.total_scalar(1)
    sim.run(time=1.0)
    print("change of the total", sim.solver.total_scalar(1) / total - 1)
    assert sim.solver.total_scalar(1) == pytest.approx(total, rel=1e-5)
    assert sim.scalar("S", finer=True).shape == tuple(2 * finer * n for n in sim.shape)
    assert same_mean(sim, finer) < 1e-13 and np.ptp(sim.scalar("S")[wet]) > 0.1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim, finer", CASES)
def test_a_wave_in_a_uniform_flow(dim, finer, device):
    """Exact: it moves with the flow and decays; the total is kept."""
    def error(finer, refine):
        sim = lf.Simulation((1.0,) * dim, ref_length=1.0, cells=32, ref_velocity=1.0, viscosity=0.01, lattice_velocity=0.05,
                            periodic=(True,) * dim, device=device, refine=refine)
        S = sim.add_scalar(1e-4, name="S", scheme="weno5", finer=finer)
        sim.set_velocity((1.0, 0.5, 0.0)[:dim])
        wave = lambda x, y, *z: np.sin(4 * np.pi * (x + y))  # noqa: E731
        sim.set_scalar(lambda *p: 1 + wave(*p), S)
        total = sim.solver.total_scalar(0)
        sim.run(time=0.25)
        assert sim.solver.total_scalar(0) == pytest.approx(total, rel=1e-12)
        t, x = sim.time, np.meshgrid(*sim.coordinates(0, finer=finer), indexing="ij")
        exact = 1 + np.exp(-1e-4 * 2 * 16 * np.pi**2 * t) * wave(x[0] - t, x[1] - 0.5 * t)
        return np.abs(sim.scalar(S, level=0, finer=finer > 1) - exact).max()

    alone, fine, regular = error(1, [box(dim)]), error(finer, [box(dim)]), error(finer, None)
    print("largest error: finer=1", alone, "finer", fine, "finer on a regular grid", regular)
    assert fine < alone / 3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim, finer", CASES)
def test_the_walls_give_what_the_total_gains(dim, finer, device):
    """A given flux at one plate, a given value at the other; the box touches the lower plate."""
    sim = lf.Simulation((1.0,) * dim, ref_length=1.0, cells=32, ref_velocity=1.0, viscosity=0.005,
                        periodic=(True,) * (dim - 1) + (False,), device=device, refine=[((0.25,) * (dim - 1) + (0.0,), (0.75,) * dim, 1)])
    S, face = sim.add_scalar(2e-3, name="S", scheme="weno5", finer=finer), "xyz"[dim - 1]
    low = sim.set_boundary(face + "-", "wall", scalar={"S": 0.03}, scalar_bc={"S": "flux"})
    top = sim.set_boundary(face + "+", "wall", scalar={"S": 1.0}, scalar_bc={"S": "value"})
    sim.set_velocity(lambda *p: (0.3 * np.sin(np.pi * p[-1]),) + (0.0 * p[0],) * (dim - 1))
    sim.scalar_flux(low, S), sim.scalar_flux(top, S)
    sim.run(time=1.0)
    before, start = sim.solver.total_scalar(0), sim.time
    given = []
    for _ in range(8):
        sim.run(steps=1)
        given.append(sim.scalar_flux(low, S) + sim.scalar_flux(top, S))
    unit = sim.units.dx**dim / (sim.time - start)
    assert sim.scalar_flux(low, S) == pytest.approx(0.03, rel=1e-6)
    assert np.mean(given) == pytest.approx((sim.solver.total_scalar(0) - before) * unit, rel=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_sources_reaction_and_sponge(device):
    """Each alone in a uniform flow, for a scalar that starts uniform: the exact values."""
    def run():
        sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=32, ref_velocity=1.0, viscosity=0.01, periodic=(True, True),
                            device=device, refine=[box(2)])
        S = sim.add_scalar(1e-3, initial=1.0, name="S", scheme="weno5", finer=2)
        sim.set_velocity((0.3, 0.1))
        sim.set_scalar(1.0, S)
        return sim, S

    sim, S = run()
    sim.set_scalar_source(S, rate=0.5)
    sim.run(time=1.0)
    assert sim.scalar(S) == pytest.approx(1 + 0.5 * sim.time, rel=1e-9)
    sim, S = run()
    sim.set_scalar_source(S, field=lambda x, y: 1 + np.sin(2 * np.pi * x))
    sim.run(time=1.0)
    assert sim.scalar(S).mean() == pytest.approx(1 + sim.time, rel=1e-3) and np.ptp(sim.scalar(S)) > 0.1
    sim, S = run()
    sim.set_reaction(S, lambda S: -0.5 * S)
    sim.run(time=1.0)
    assert sim.scalar(S) == pytest.approx(np.exp(-0.5 * sim.time), rel=1e-4)
    sim, S = run()
    sim.set_sponge(np.full(sim.shape, 0.7), scalars={"S": 0.0})
    sim.run(time=1.0)
    assert sim.scalar(S) == pytest.approx(np.exp(-0.7 * sim.time), rel=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_a_run_goes_on_from_a_file(device, tmp_path):
    def case():
        return convection(2, 2, device, [box(2)])

    sim = case()
    sim.set_scalar(lambda x, y: (y > 0.5) * 1.0, "S")
    sim.run(steps=40)
    sim.solver.save_checkpoint(tmp_path / "a")
    sim.run(steps=40)
    other = case()
    other.solver.load_checkpoint(tmp_path / "a")
    other.run(steps=40)
    assert np.array_equal(other.scalar("S", finer=True), sim.scalar("S", finer=True))
    assert np.array_equal(other.scalar("S"), sim.scalar("S"))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim, finer", CASES)
def test_levels_that_follow_the_salt(dim, finer, device):
    """A layer of salt that a uniform flow carries along: the blocks change, a constant and the total stay."""
    sim = lf.Simulation((8.0,) + (1.0,) * (dim - 1), ref_length=1.0, cells=16, ref_velocity=1.0, viscosity=0.01,
                        lattice_velocity=0.05, periodic=(True,) * dim, device=device, refine=[])
    S = sim.add_scalar(1e-3, name="S", scheme="weno5", finer=finer)
    sim.set_adaptive_refinement(scalars={"S": 0.1}, max_level=1)
    sim.set_velocity((1.0,) + (0.0,) * (dim - 1))
    sim.set_scalar(lambda *p: 0.5 * (np.tanh((p[0] - 1.0) / 0.05) - np.tanh((p[0] - 2.0) / 0.05)), S)
    total, blocks, seen = sim.solver.total_scalar(0), [], 0
    for _ in range(4):
        sim.run(time=0.4)
        seen += sim.blocks != blocks
        blocks = sim.blocks
        assert {b[0] for b in blocks} == {0, 1}
        assert sim.solver.total_scalar(0) == pytest.approx(total, rel=1e-12)
        assert same_mean(sim, finer) < 1e-13
    assert seen > 2
    x = np.meshgrid(*sim.coordinates(finer=finer), indexing="ij")[0]
    width = np.sqrt(0.05**2 + 4 * 1e-3 * sim.time)  # nearly: the sides spread
    assert np.abs(sim.scalar(S, finer=True) - 0.5 * (np.tanh((x - 1.0 - sim.time) / width) - np.tanh((x - 2.0 - sim.time) / width))).max() < 0.05
    sim.set_scalar(1.0, S)
    sim.run(time=0.4)
    assert np.abs(sim.scalar(S) - 1).max() < 1e-12


@pytest.mark.parametrize("device", DEVICES)
def test_values_of_the_start(device):
    sim = convection(2, 4, device, [box(2)])
    f = lambda x, y: np.sin(40 * x) * y  # noqa: E731
    sim.set_scalar(f, "S")
    x = np.meshgrid(*sim.coordinates(1, finer=4), indexing="ij")
    fine, inside = sim.scalar("S", finer=True), (slice(64, 192),) * 2
    assert np.abs(fine - f(*x))[inside].max() < 1e-13
    assert same_mean(sim, 4) < 1e-13
    sim.add_noise(scalars={"S": 0.1})
    more = sim.scalar("S", finer=True) - fine
    assert 0.05 < more.std() < 0.2
    sim.set_scalar(np.full(sim.shape, 0.5), "S")
    assert np.abs(sim.scalar("S", finer=True) - 0.5).max() < 1e-15
    with pytest.raises(ValueError, match="cells of the flow"):
        sim.scalar("T", finer=True)


def test_what_it_does_not_take():
    def sim(**options):
        return lf.Simulation((1.0, 1.0), ref_length=1.0, cells=32, ref_velocity=1.0, viscosity=0.01, device="cpu", refine=[box(2)],
                             **{"periodic": (True, True), **options})
    with pytest.raises(ValueError, match="finer must be 1, 2 or 4"):
        sim().add_scalar(1e-3, scheme="fv", finer=2)
    s = sim()
    s.add_scalar(1e-3, scheme="weno5", finer=2)
    with pytest.raises(ValueError, match="the same finer"):
        s.add_scalar(1e-3, scheme="weno5", finer=4)
    s = sim(periodic=(False, True))
    s.add_scalar(1e-3, scheme="weno5", finer=2)
    with pytest.raises(lf.combinations.NotTogether, match="finer cells"):
        s.set_boundary("x-", "velocity", velocity=(1.0, 0.0))
    s = sim()
    T = s.add_scalar(1e-3, name="T")
    s.add_scalar(1e-4, name="S", scheme="weno5", finer=2)
    s.add_ice(lambda x, y: np.hypot(x - 0.5, y - 0.5) < 0.1, T, salt="S", latent_heat=1.0)
    with pytest.raises(lf.combinations.NotTogether, match="finer cells"):
        s.run(steps=1)

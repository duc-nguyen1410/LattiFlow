"""A scalar on cells 2 or 4 times finer than those of the flow, add_scalar(..., finer=r) (docs/algorithms/fine_scalar.md)."""
import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
CASES = [(2, 2), (2, 4), (3, 2)]  # dim, finer


def coarse(a, r):
    """The mean over r cells along each axis."""
    return a.reshape([v for n in a.shape for v in (n // r, r)]).mean(axis=tuple(range(1, 2 * a.ndim, 2)))


def convection(dim, finer, device, precision="double", **scalar):
    """Hot plate below, cold plate above, a cylinder or a sphere between them; the scalar S is passive."""
    sim = lf.Simulation((1.0,) * dim, ref_length=1.0, cells=16, ref_velocity=1.0, viscosity=0.005,
                        periodic=(True,) * (dim - 1) + (False,), device=device, precision=precision)
    T = sim.add_scalar(0.005, name="T", buoyancy=(0.0,) * (dim - 1) + (1.0,))
    sim.add_scalar(5e-5, name="S", scheme="weno5", finer=finer, **scalar)
    face = "xyz"[dim - 1]
    sim.set_boundary(face + "-", "wall", scalar={"T": 1.0})
    sim.set_boundary(face + "+", "wall", scalar={"T": 0.0})
    sim.add_geometry(lf.circle((0.5, 0.5), 0.15) if dim == 2 else lf.sphere((0.5, 0.5, 0.5), 0.15), method="staircase")
    sim.set_scalar(lambda *p: 1 - p[-1] + 0.1 * np.sin(2 * np.pi * p[0]) * np.sin(np.pi * p[-1]), T)
    return sim


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim, finer", CASES)
def test_a_constant_stays_and_the_total_is_kept(dim, finer, device):
    sim = convection(dim, finer, device)
    sim.set_scalar(1.0, "S")
    sim.run(time=2.0)
    wet = np.abs(sim.velocity()).sum(0) > 0
    assert np.abs(sim.velocity()).max() > 0.1
    assert np.abs(sim.scalar("S")[wet] - 1).max() < 1e-12
    sim.set_scalar(lambda *p: (p[-1] > 0.5) * 1.0, "S")
    total = sim.solver.total_scalar(1)
    sim.run(time=1.5)
    assert sim.solver.total_scalar(1) == pytest.approx(total, rel=1e-11)
    fine, mean = sim.scalar("S", finer=True), sim.scalar("S")
    assert fine.shape == tuple(finer * n for n in sim.shape)
    assert np.abs(coarse(fine, finer) - mean)[wet].max() < 1e-13
    assert np.ptp(mean[wet]) > 0.1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim, finer", CASES)
def test_a_wave_in_a_uniform_flow(dim, finer, device):
    """Exact: it moves with the flow and decays. The error is about that of cells for everything as fine."""
    def error(cells, finer):
        sim = lf.Simulation((1.0, 1.0) if dim == 2 else (1.0, 1.0, 0.5), ref_length=1.0, cells=cells, ref_velocity=1.0, viscosity=0.01,
                            lattice_velocity=0.05, periodic=(True,) * dim, device=device)
        S = sim.add_scalar(1e-4, name="S", scheme="weno5", finer=finer)
        sim.set_velocity((1.0, 0.5, 0.0)[:dim])
        wave = lambda x, y, *z: np.sin(2 * np.pi * (x + 2 * y))  # noqa: E731
        sim.set_scalar(wave, S)
        sim.run(time=0.5)
        t, x = sim.time, np.meshgrid(*sim.coordinates(finer=finer), indexing="ij")
        exact = np.exp(-1e-4 * 5 * 4 * np.pi**2 * t) * wave(x[0] - t, x[1] - 0.5 * t)
        return np.abs(sim.scalar(S, finer=finer > 1) - exact).max()

    alone, fine, all_fine = error(16, 1), error(16, finer), error(16 * finer, 1)
    print("largest error", alone, "finer scalar", fine, "finer cells for all", all_fine)
    assert fine < alone / 8 and fine < 2 * all_fine + 1e-3 * alone


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim, finer", CASES)
def test_sources_reaction_sponge_and_background(dim, finer, device):
    """Each alone in a uniform flow, for a scalar that starts uniform: the exact values."""
    def run(finer, **scalar):
        sim = lf.Simulation((1.0,) * dim, ref_length=1.0, cells=16, ref_velocity=1.0, viscosity=0.01,
                            periodic=(True,) * dim, device=device)
        S = sim.add_scalar(1e-3, initial=1.0, name="S", scheme="weno5", finer=finer, **scalar)
        sim.set_velocity((0.3, 0.1, 0.0)[:dim])
        sim.set_scalar(1.0, S)
        return sim, S

    sim, S = run(finer, source=0.5)
    sim.run(time=1.0)
    assert sim.scalar(S) == pytest.approx(1 + 0.5 * sim.time, rel=1e-11)
    sim, S = run(finer, background_gradient=(2.0, 0.0, 0.0)[:dim])
    sim.run(time=1.0)
    assert sim.scalar(S) == pytest.approx(1 - 2.0 * 0.3 * sim.time, rel=1e-9)
    sim, S = run(finer, source=lambda x, *y: 1 + np.sin(2 * np.pi * x))
    sim.run(time=1.0)
    assert sim.scalar(S).mean() == pytest.approx(1 + sim.time, rel=1e-9)
    assert np.ptp(sim.scalar(S)) > 0.1
    sim, S = run(finer)
    sim.set_reaction(S, lambda S: -0.5 * S)
    sim.run(time=1.0)
    assert sim.scalar(S) == pytest.approx(np.exp(-0.5 * sim.time), rel=1e-5)
    sim, S = run(finer)
    sim.set_sponge(np.full(sim.shape, 0.7), scalars={"S": 0.0})
    sim.run(time=1.0)
    assert sim.scalar(S) == pytest.approx(np.exp(-0.7 * sim.time), rel=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim, finer", CASES)
def test_the_walls_give_what_the_total_gains(dim, finer, device):
    """A given flux at one plate, a given value at the other: the change of the total in one step, and the flux itself."""
    sim = lf.Simulation((1.0,) * dim, ref_length=1.0, cells=16, ref_velocity=1.0, viscosity=0.005,
                        periodic=(True,) * (dim - 1) + (False,), device=device)
    S, face = sim.add_scalar(5e-3, name="S", scheme="weno5", finer=finer), "xyz"[dim - 1]
    low = sim.set_boundary(face + "-", "wall", scalar={"S": 0.03}, scalar_bc={"S": "flux"})
    top = sim.set_boundary(face + "+", "wall", scalar={"S": 1.0}, scalar_bc={"S": "value"})
    sim.set_velocity(lambda *p: (0.3 * np.sin(np.pi * p[-1]),) + (0.0 * p[0],) * (dim - 1))
    sim.scalar_flux(low, S), sim.scalar_flux(top, S)
    sim.run(time=2.0)
    before = sim.solver.total_scalar(0)
    sim.run(steps=1)
    unit = sim.units.dx**dim / sim.units.dt
    assert sim.scalar_flux(low, S) == pytest.approx(0.03, rel=1e-6)
    assert sim.scalar_flux(low, S) + sim.scalar_flux(top, S) == pytest.approx((sim.solver.total_scalar(0) - before) * unit, rel=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim, finer", CASES)
def test_a_shape_with_a_given_flux(dim, finer, device):
    """The flux per area of a round shape: of the salt (the same as with finer=1), or of the heat alone. At rest:
    a flow past an interpolated wall loses a little fluid, with its salt."""
    heat = {}
    for r in (1, finer):
        for given in ("S", "T"):
            sim = lf.Simulation((1.0,) * dim, ref_length=1.0, cells=16, ref_velocity=1.0, viscosity=0.005,
                                periodic=(True,) * dim, device=device)
            sim.add_scalar(5e-3, name="T")
            sim.add_scalar(5e-3, name="S", scheme="weno5", finer=r)
            shape = lf.circle((0.5, 0.5), 0.27) if dim == 2 else lf.sphere((0.5, 0.5, 0.5), 0.27)
            body = sim.add_geometry(shape, scalar={given: 0.03}, scalar_bc="flux")
            sim.set_scalar(lambda *p: 1.0 + 0.2 * np.sin(2 * np.pi * p[0]), "S")
            sim.scalar_flux(body, "S")
            sim.run(time=0.5)
            before = sim.solver.total_scalar(1)
            sim.run(steps=1)
            gain = (sim.solver.total_scalar(1) - before) * sim.units.dx**dim / sim.units.dt
            heat[r, given] = sim.scalar_flux(body, "S")
            assert gain == pytest.approx(heat[r, given], rel=1e-6, abs=1e-9)
    area = 2 * np.pi * 0.27 if dim == 2 else 4 * np.pi * 0.27**2
    assert heat[finer, "S"] == pytest.approx(heat[1, "S"], rel=1e-9) == pytest.approx(0.03 * area, rel=0.05)
    assert abs(heat[finer, "T"]) < 1e-12


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim, finer", CASES)
def test_the_flux_of_a_shape_enters_at_its_surface(dim, finer, device):
    """While the layer is much thinner than a cell of the flow, no fine cell falls below the start value 0."""
    n = 32 if dim == 2 else 16
    sim = lf.Simulation((1.0,) * dim, ref_length=1.0, cells=n, ref_velocity=1.0, viscosity=0.005,
                        periodic=(True,) * dim, device=device)
    sim.add_scalar(1e-5, name="S", scheme="weno5", finer=finer)
    shape = lf.circle((0.5, 0.5), 0.25) if dim == 2 else lf.sphere((0.5, 0.5, 0.5), 0.25)
    sim.add_geometry(shape, scalar={"S": 1.0}, scalar_bc="flux")
    sim.run(time=1.0)
    wet = np.asarray(sim.solver.geometry[sim._inner] == 0)
    for a in range(dim):
        wet = np.repeat(wet, finer, a)
    S = sim.scalar("S", finer=True)[wet]
    assert S.min() > -1e-9 and S.max() > 10


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision", ["double", "single"])
def test_values_of_the_start(precision, device):
    """A function and an array on the finer cells, an array on those of the flow, and noise on top of fine values."""
    sim = convection(2, 4, device, precision)
    f = lambda x, y: np.sin(40 * x) * y  # noqa: E731
    fine = f(*np.meshgrid(*sim.coordinates(finer=4), indexing="ij"))
    wet = sim.solver.geometry[sim._inner] == 0
    near = lambda a, b, w: np.abs(np.asarray(a) - b)[w].max() < 1e-6  # noqa: E731
    wide = np.repeat(np.repeat(wet, 4, 0), 4, 1)
    sim.set_scalar(f, "S")
    assert near(sim.scalar("S", finer=True), fine, wide) and near(sim.scalar("S"), coarse(fine, 4), wet)
    sim.set_scalar(2 * fine, "S")
    assert near(sim.scalar("S", finer=True), 2 * fine, wide)
    sim.add_noise(scalars={"S": 0.1})
    more = sim.scalar("S", finer=True) - 2 * fine
    assert 0.05 < more[wide].std() < 0.2 and np.abs(more - np.repeat(np.repeat(coarse(more, 4), 4, 0), 4, 1))[wide].max() < 1e-5
    sim.set_scalar(np.full(sim.shape, 0.5), "S")
    assert near(sim.scalar("S", finer=True), 0.5, wide)
    with pytest.raises(ValueError, match="shape"):
        sim.set_scalar(np.zeros((3, 3)), "S")
    with pytest.raises(ValueError, match="cells of the flow"):
        sim.scalar("T", finer=True)


def test_what_it_does_not_take():
    def sim(**options):
        return lf.Simulation((1.0, 1.0), ref_length=1.0, cells=16, ref_velocity=1.0, viscosity=0.01, device="cpu",
                             **{"periodic": (True, True), **options})
    for wrong in (dict(finer=3), dict(finer=2, scheme="lattice"), dict(finer=2, scheme="fv"), dict(finer=2, bounds=(0, 1)),
                  dict(finer=2, turbulent_prandtl=0.7)):
        with pytest.raises(ValueError, match="finer must be 1, 2 or 4"):
            sim(smagorinsky=0.1).add_scalar(1e-3, **{"scheme": "weno5", **wrong})
    s = sim()
    s.add_scalar(1e-3, scheme="weno5", finer=2)
    s.add_scalar(1e-3, scheme="weno5")
    with pytest.raises(ValueError, match="the same finer"):
        s.add_scalar(1e-3, scheme="weno5", finer=4)
    with pytest.raises(NotImplementedError, match="regular grid"):
        sim(refine=[]).add_scalar(1e-3, scheme="weno5", finer=2)
    s = sim(periodic=(False, True))
    s.add_scalar(1e-3, scheme="weno5", finer=2)
    with pytest.raises(lf.combinations.NotTogether, match="finer cells"):
        s.set_boundary("x-", "velocity", velocity=(1.0, 0.0))
    with pytest.raises(RuntimeError, match="finer cells"):
        s.solver.fv_state(0)

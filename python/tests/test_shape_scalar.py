"""Scalars on the surface of shapes at rest: add_geometry(scalar=, scalar_bc=) and scalar_flux()."""
import numpy as np
import pytest

import lattiflow as lf

D = 0.02                                                 # m^2/s
INNER, OUTER = 0.25, 1.0                                 # m, radii
SIZE = 2.2                                               # m
LEVEL = [((0.8, 0.8), (1.4, 1.4), 1)]                    # finer cells around the inner circle only


def _circle(radius, n=400):
    a = 2 * np.pi * np.arange(n) / n
    return SIZE / 2 + radius * np.c_[np.cos(a), np.sin(a)]


def _between_circles(cells, refine=None, scheme="lattice", value=1.0, bc="auto", device="cpu", **kw):
    """Fluid at rest between a circle with the value or flux and one that holds 0; the ids of both."""
    dx = SIZE / cells
    sim = lf.Simulation((SIZE, SIZE), ref_length=SIZE, cells=cells, ref_velocity=0.1 * dx / (0.06 * dx**2 / D),
                        lattice_velocity=0.1, viscosity=D, density=1.0, periodic=(True, True), refine=refine,
                        device=device, precision="double")
    sim.add_scalar(D, name="T", scheme=scheme)
    body = sim.add_geometry(_circle(INNER), scalar={"T": value}, scalar_bc=bc, **kw)
    shell = sim.add_geometry(_circle(OUTER), fluid="inside", scalar={"T": 0.0}, **kw)
    return sim, body, shell


def _run_from(sim, exact):
    """To the steady state of the grid, from the exact one."""
    sim.set_scalar(lambda x, y: exact(np.clip(np.hypot(x - SIZE / 2, y - SIZE / 2), INNER, OUTER)), "T")
    sim.run(time=0.12 / D)


def _errors(sim, exact):
    """Largest and mean error of T more than one cell of level 0 away from both circles."""
    level = 0 if isinstance(sim.solver, lf.RefinedSolver) else None
    r = np.hypot(*(x - SIZE / 2 for x in np.meshgrid(*sim.coordinates(level), indexing="ij")))
    dx = sim.units.dx
    here = (r > INNER + dx) & (r < OUTER - dx)
    e = np.abs(sim.scalar("T", level)[here] - exact(r[here]))
    return e.max(), e.mean()


def _fixed_value(r):
    return np.log(OUTER / r) / np.log(OUTER / INNER)


DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
every_device = pytest.mark.parametrize("device", DEVICES)
# regular grid, blocks without a finer level, two levels
every_grid = pytest.mark.parametrize("refine", [None, [], LEVEL], ids=["regular", "blocks", "two levels"])
# cells of level 0, levels, largest error allowed: a radius of 7.3 and 14.5 cells of the finest level
steady_grids = pytest.mark.parametrize("cells, refine, limit", [(64, None, 0.023), (64, LEVEL, 0.015)],
                                       ids=["regular", "two levels"])
both_kinds = pytest.mark.parametrize("scheme", ["lattice", "weno5"])


def _given_flux(r):
    return np.log(OUTER / r)                             # for q = D / INNER


@steady_grids
@both_kinds
def test_value_between_two_circles(cells, refine, limit, scheme):
    """Steady conduction, T = 1 and 0 on the circles: the error of the temperature and of the heat."""
    sim, body, shell = _between_circles(cells, refine, scheme)
    sim.scalar_flux(body, "T")
    sim.scalar_flux(shell, "T")
    _run_from(sim, _fixed_value)
    largest, mean = _errors(sim, _fixed_value)
    exact = 2 * np.pi * D / np.log(OUTER / INNER)
    heat = [sim.scalar_flux(k, "T") / exact for k in (body, shell)]
    print(f"{cells} cells of level 0: largest error {largest:.4f}, mean {mean:.4f}, heat over the exact one {heat}")
    assert largest < limit
    assert abs(heat[0] - 1) < 0.03 and abs(heat[1] + 1) < 0.03


@steady_grids
@both_kinds
def test_flux_between_two_circles(cells, refine, limit, scheme):
    """The inner circle gives the flux q = D / r per area of the circle, not of the cell faces."""
    sim, body, shell = _between_circles(cells, refine, scheme, D / INNER, "flux")
    _run_from(sim, _given_flux)
    largest, mean = (e / np.log(OUTER / INNER) for e in _errors(sim, _given_flux))
    heat = [sim.scalar_flux(k, "T") / (2 * np.pi * D) for k in (body, shell)]
    print(f"{cells} cells of level 0: largest error {largest:.4f}, mean {mean:.4f}, heat over the given one {heat}")
    assert largest < limit
    assert abs(heat[0] - 1) < 0.015 and abs(heat[1] + 1) < 0.015


def _balance(sim, walls, runs):
    """Largest difference between what the walls gave and the change of the total, over the total exchange;
    runs: the numbers of steps, 2 for a lattice scalar, else at most one window of the finite volumes; 0: the next window."""
    s, cells = sim.solver, sim.units.dx**sim.dim
    for w in walls:
        sim.scalar_flux(w, "T")
    worst = exchanged = 0.0
    for steps in runs:
        steps, before = steps or s.fv_adaptive_window(), s.total_scalar()
        sim.run(steps=steps)
        given = [sim.scalar_flux(w, "T") * steps * sim.units.dt / cells for w in walls]
        worst = max(worst, abs(s.total_scalar() - before - sum(given)))
        exchanged += sum(map(abs, given))
    print(f"difference {worst:.1e}, exchanged {exchanged:.1e}, total {s.total_scalar():.1e}")
    assert exchanged > 0.1
    return worst / s.total_scalar()


@every_device
@pytest.mark.parametrize("refine", [None, [], [((0.2, 0.2), (2.0, 2.0), 1)], LEVEL],
                         ids=["regular", "blocks", "all blocks finer", "two levels"])
@pytest.mark.parametrize("bc", ["value", "flux"])
@pytest.mark.parametrize("scheme", ["lattice", "weno5", lf.FiniteVolume()], ids=["lattice", "weno5", "muscl"])
def test_flux_is_the_change_of_the_total(scheme, bc, refine, device):
    """In the first steps after the start, in a closed space: to rounding. At a level face the grid
    itself loses a little of a lattice scalar, 4e-4 of all in one step at the start; finite volumes lose nothing."""
    sim, *walls = _between_circles(48, refine, scheme, 1.0 if bc == "value" else 0.4, bc, device)
    assert _balance(sim, walls, [2] * 6 if scheme == "lattice" else [1] * 12) < (1e-3 if refine is LEVEL and scheme == "lattice" else 1e-12)


@every_device
@every_grid
@pytest.mark.parametrize("scheme", ["lattice", "weno5", lf.FiniteVolume(bounds=(0, 0.3))],
                         ids=["lattice", "weno5", "bounds"])
def test_total_with_a_flow_past_the_body(scheme, refine, device):
    """A staircase body in a periodic flow, which loses no fluid: the total changes by what the body gives. With
    limits for the values the update holds back a part of the flux at the wall, and this is counted."""
    sim = lf.Simulation((2.0, 1.0), ref_length=1.0, cells=32, ref_velocity=0.5, lattice_velocity=0.05, viscosity=2e-3,
                        density=1.0, periodic=(True, True), refine=[((0.2, 0.2), (0.9, 0.8), 1)] if refine else refine,
                        device=device, precision="double")
    sim.add_scalar(5e-4, name="T", scheme=scheme)
    body = sim.add_geometry(np.array([(0.4, 0.4), (0.6, 0.4), (0.6, 0.6), (0.4, 0.6)]), method="staircase",
                            scalar={"T": 1.0})
    if not refine:                                       # the mass of a flow is not exact at a level face
        sim.set_velocity((0.5, 0.0))
    windows = [2] * 3 if scheme == "lattice" else [1] * 5 + ([0] * 5 if refine is None else [])
    assert _balance(sim, [body], windows) < 1e-12


@every_device
@pytest.mark.parametrize("scheme", ["weno5", "fv"])
def test_windows_of_several_steps_on_two_levels(scheme, device):
    """A body on the edge between two levels, windows of 1, 2 and 4 steps of level 0."""
    s = lf.RefinedSolver((64, 64), tau=0.6, device=device, precision="double")
    s.add_scalar(0.004, scheme=scheme)
    body = s.add_geometry(np.array([(28, 26), (36, 26), (36, 38), (28, 38.0)]), method="staircase")
    s.update_boundary(body, "wall", scalar=1.0)
    s.build(refine=[((30, 18), (46, 46), 1)])
    start = 0.5 * np.random.default_rng(1).random((64, 64))
    s.set_scalar(lambda x, y: start[x.astype(int) % 64, y.astype(int) % 64])
    s.scalar_flux(body)
    for steps in (1, 2, 4):
        before = s.total_scalar()
        s.run(steps)
        given = s.scalar_flux(body) * steps
        assert given > 0.4 and abs(s.total_scalar() - before - given) < 1e-12 * before


@every_device
@pytest.mark.parametrize("refine", [None, []], ids=["regular", "blocks"])
@both_kinds
def test_sphere_in_three_dimensions(scheme, refine, device):
    """Steady conduction between two spheres, value inside (T = 1) or flux inside (q = D / r)."""
    inner, outer, size, cells = 0.4, 1.0, 2.2, 48
    dx = size / cells
    for bc, value, scale in (("value", 1.0, 1.0), ("flux", D / inner, 1 - inner / outer)):
        sim = lf.Simulation((size,) * 3, ref_length=size, cells=cells, ref_velocity=0.1 * dx / (0.08 * dx**2 / D),
                            lattice_velocity=0.1, viscosity=D, density=1.0, periodic=(True,) * 3, refine=refine,
                            device=device, precision="double")
        sim.add_scalar(D, name="T", scheme=scheme)
        x, y, z = np.meshgrid(*sim.coordinates(), indexing="ij")
        r = np.sqrt(sum((a - size / 2) ** 2 for a in (x, y, z)))
        exact = (inner / r - inner / outer) / ((1 - inner / outer) if bc == "value" else 1.0)
        ball = sim.add_geometry(lf.sphere((size / 2,) * 3, inner), scalar={"T": value}, scalar_bc=bc)
        shell = sim.add_geometry(lf.sphere((size / 2,) * 3, outer), fluid="inside", scalar={"T": 0.0})
        sim.set_scalar(np.clip(exact, 0, 2), "T")
        for w in (ball, shell):
            sim.scalar_flux(w, "T")
        sim.run(time=0.15 / D)
        here = (r > inner + dx) & (r < outer - dx)
        error = np.abs(sim["T"] - exact)[here].max() / scale
        heat = 4 * np.pi * D * inner / ((1 - inner / outer) if bc == "value" else 1.0)
        ratio = [sim.scalar_flux(w, "T") / heat for w in (ball, shell)]
        print(f"{bc}: largest error {error:.4f}, heat over the exact one {ratio}")
        assert error < 0.03 and abs(ratio[0] - 1) < 0.04 and abs(ratio[1] + 1) < 0.04


@every_grid
@both_kinds
def test_same_as_update_boundary(scheme, refine):
    """The value gives what solver.update_boundary() gave, and scalar_flux() changes nothing."""
    results = []
    for old in (False, True):
        sim, body, _ = _between_circles(32, refine, scheme, None if old else 1.0)
        if old:
            sim.solver.update_boundary(body, "wall", scalar=1.0)
        else:
            sim.scalar_flux(body, "T")
        sim.run(steps=30)
        results.append(sim["T"])
    np.testing.assert_array_equal(*results)
    assert results[0].max() > 0.1


def test_flux_of_a_wall_of_the_box_and_after_a_checkpoint(tmp_path):
    sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=16, ref_velocity=1.0, lattice_velocity=0.05, viscosity=0.1,
                        periodic=(True, False), device="cpu", precision="double")
    sim.add_scalar(0.1, name="T")
    low = sim.set_boundary("y-", "wall", scalar={"T": 2.0}, scalar_bc="flux")
    high = sim.set_boundary("y+", "wall", scalar={"T": 0.0})
    assert sim.scalar_flux(low, "T") == pytest.approx(2.0, rel=1e-12)          # 2 per m^2 on 1 m
    sim.run(steps=2000)
    assert sim.scalar_flux(low, "T") == pytest.approx(2.0, rel=1e-12)
    top_flux = sim.scalar_flux(high, "T")
    sim.save_checkpoint(tmp_path / "state")
    sim.run(steps=40)
    sim.load_checkpoint(tmp_path / "state")
    assert sim.scalar_flux(high, "T") == pytest.approx(top_flux, rel=0.05) and top_flux < -0.01


def test_what_is_refused():
    def new(**kw):
        sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=16, ref_velocity=1.0, lattice_velocity=0.05,
                            viscosity=0.1, device="cpu", **kw)
        sim.add_scalar(0.1, name="T")
        return sim
    square = np.array([(0.3, 0.3), (0.7, 0.3), (0.7, 0.7), (0.3, 0.7)])
    for refine in (None, []):
        for kw in ({"velocity": (0.1, 0.0)}, {"angular_velocity": 1.0}, {"method": "ibm"},
                   {"spring": {"mass": 1.0, "stiffness": 1.0}}):
            with pytest.raises(NotImplementedError, match="at rest"):
                new(refine=refine).add_geometry(square, scalar={"T": 1.0}, **kw)
        with pytest.raises(NotImplementedError, match="porous"):
            new(refine=refine).add_geometry(square, scalar={"T": 1.0}, porosity=0.5, permeability=1e-3)
        with pytest.raises((KeyError, ValueError), match="S"):
            new(refine=refine).add_geometry(square, scalar={"S": 1.0})
        with pytest.raises(ValueError, match="scalar_bc"):
            new(refine=refine).add_geometry(square, scalar={"T": 1.0}, scalar_bc="robin")
        with pytest.raises(TypeError, match="constant in time"):
            new(refine=refine).add_geometry(square, scalar={"T": lambda t: 1.0})
        with pytest.raises(NotImplementedError, match="staircase"):
            new(refine=refine).add_geometry(square, scalar={"T": 1.0}, scalar_bc="flux", method="staircase")
        sim = new(refine=refine)
        moving = sim.add_geometry(square, method="ibm")
        with pytest.raises(NotImplementedError, match="at rest"):
            sim.scalar_flux(moving, "T")
        sim = new(refine=refine)
        porous = sim.add_geometry(square, porosity=0.5, permeability=1e-3)
        with pytest.raises(ValueError, match="not a registered boundary"):
            sim.scalar_flux(porous, "T")
        with pytest.raises((KeyError, ValueError), match="S"):
            sim.scalar_flux(porous, "S")

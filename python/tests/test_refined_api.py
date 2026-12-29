"""RefinedSolver calls that match Solver: arrays for a scalar and an inlet
profile, pressure and viscosity, the grid check of lattiflow.check, a porous
shape in 3D, the HRR error, and the flux and Robin scalar walls."""
import numpy as np
import pytest

import lattiflow
from lattiflow import geometry


def cell(*pts):
    """Index of the level-0 cell that holds each point."""
    return tuple(np.floor(p).astype(int) for p in pts)


# ---- arrays on the level-0 grid --------------------------------------------------------
@pytest.mark.parametrize("shape, box", [((32, 32), ((0, 0), (16, 16), 1)),
                                         ((32, 16, 16), ((0, 0, 0), (16, 16, 16), 1))])
def test_scalar_array_equals_the_function(shape, box):
    values = np.random.default_rng(1).uniform(0.5, 1.5, shape)

    def make(initial):
        s = lattiflow.RefinedSolver(shape, tau=0.8, device="cpu")
        s.build(refine=[box])
        s.add_scalar(0.1)
        s.set_scalar(initial)
        return s

    a, b = make(values), make(lambda *pts: values[cell(*pts)])
    assert a.num_levels == 2
    for level in (0, 1):
        np.testing.assert_array_equal(a.scalar(0, level), b.scalar(0, level))
    # the level-0 grid holds the array (fine cells: the mean of equal values)
    # measured 4.4e-16
    np.testing.assert_allclose(a.scalar(0, level=0), values, rtol=4e-15, atol=0)
    fine = values                                    # a fine cell has its level-0 cell's value
    for axis in range(len(shape)):
        fine = fine.repeat(2, axis=axis)
    np.testing.assert_allclose(a.scalar(), fine, rtol=4e-15, atol=0)
    for s in (a, b):
        s.body_force = (1e-5,) + (0,) * (len(shape) - 1)
        s.run(5)
    np.testing.assert_array_equal(a.scalar(), b.scalar())
    a.set_scalar(2.0)                                # a number as before
    np.testing.assert_allclose(a.scalar(), 2.0, rtol=1e-15)       # measured 1.1e-16
    with pytest.raises(ValueError, match="level-0 grid"):
        a.set_scalar(np.ones(tuple(2 * n for n in shape)))


def parabola(y, H):
    return 0.05 * 4 * y * (H - y) / H**2


def duct(cls, velocity, refine=()):
    nx, H = 48, 14
    s = cls((nx, H + 2), tau=0.8, device="cpu", precision="double")
    wall, inlet = s.add_boundary("wall"), s.add_boundary("velocity", velocity=velocity)
    outlet = s.add_boundary("zero_gradient")

    def ids(x, y):
        return np.where((y < 1) | (y > H + 1), wall,
                        np.where(x < 1, inlet, np.where(x > nx - 1, outlet, 0)))

    if cls is lattiflow.Solver:
        x, y = np.indices(s.shape) + 0.5
        s.geometry = ids(x, y).astype(np.uint8)
    else:
        s.build(geometry=ids, refine=refine)
    return s


def test_inlet_profile_array_equals_the_function():
    nx, H = 48, 14
    profile = np.zeros((2, nx, H + 2))
    profile[0] = parabola(np.arange(H + 2) - 0.5, H)       # centre j + 0.5, wall at y = 1
    boxes = [((0, 0), (16, 16), 1)]                        # the inlet cells are on level 1
    a = duct(lattiflow.RefinedSolver, profile, boxes)
    b = duct(lattiflow.RefinedSolver, lambda x, y: profile[(slice(None),) + cell(x, y)], boxes)
    assert a.num_levels == 2 and a.level_map()[0, 16] == 1
    for s in (a, b):
        s.run(200)
    for level in (0, 1):
        np.testing.assert_array_equal(a.velocity(level), b.velocity(level))
    assert a.velocity()[0].max() > 0.03                    # the inlet drives the flow
    # without refinement: the Solver with the same array
    r, u = duct(lattiflow.RefinedSolver, profile), duct(lattiflow.Solver, profile)
    r.run(200)
    u.run(200)
    np.testing.assert_array_equal(r.velocity(0), u.velocity())
    with pytest.raises(ValueError, match=r"must have shape \(2, 48, 16\)"):
        r.update_boundary(2, "velocity", velocity=np.zeros((2, 2 * nx, 2 * (H + 2))))


# ---- getters ---------------------------------------------------------------------------
def test_pressure_and_viscosity():
    s = lattiflow.RefinedSolver((64, 48), tau=0.8, device="cpu")
    wall = s.add_boundary("wall")
    s.build(geometry=lambda x, y: np.where((y < 1) | (y > 47), wall, 0),
            refine=[((16, 16), (32, 32), 1)])
    s.body_force = (1e-5, 0)
    s.set_uniform(1.02, (0.01, 0))
    s.run(20)
    assert s.shape == (64, 48)
    assert s.pressure().shape == (128, 96) and s.pressure(0).shape == (64, 48)
    for level in (None, 0, 1):
        np.testing.assert_array_equal(s.pressure(level), s.density(level) / 3)
    assert np.ptp(s.pressure()) > 0
    assert s.viscosity == (0.8 - 0.5) / 3                  # tau_L = 2^L (tau - 1/2) + 1/2
    assert s.viscosity == lattiflow.Solver((8, 8), tau=0.8, device="cpu").viscosity
    one = lattiflow.Solver((8, 8), tau=0.8, device="cpu")  # the Solver's definition
    np.testing.assert_array_equal(one.pressure(), one.density() / 3)


# ---- lattiflow.check: cells across a non-periodic axis ---------------------------------
def gap(refine=(), cls=lattiflow.RefinedSolver):
    s = cls((32, 16), tau=0.8, device="cpu")               # 6 level-0 cells between the walls
    wall = s.add_boundary("wall")

    def ids(x, y):
        return np.where((y < 5) | (y > 11), wall, 0)

    if cls is lattiflow.Solver:
        x, y = np.indices(s.shape) + 0.5
        s.geometry = ids(x, y).astype(np.uint8)
    else:
        s.build(geometry=ids, refine=refine)
    return s


def grid_findings(sim):
    return [f for f in lattiflow.check(sim) if f.check == "grid"]


def test_check_counts_the_cells_across_a_refined_grid():
    f, = grid_findings(gap())                              # one level: as the Solver
    g, = grid_findings(gap(cls=lattiflow.Solver))
    assert f == g and f.value == 6 and "axis y" in f.message
    fine = gap(refine=[((0, 0), (32, 16), 1)])             # every block on level 1: 12 cells
    assert fine.num_levels == 2 and grid_findings(fine) == []
    part = gap(refine=[((0, 0), (16, 16), 1)])             # level 1 in half of the channel
    assert set(np.unique(part.level_map())) == {0, 1} and grid_findings(part) == []
    assert grid_findings(lattiflow.RefinedSolver((32, 16), device="cpu")) == []   # not built

    # the ids behind it: the fluid cells of every level are the solver's count
    for s in (gap(), fine, part):
        ids, owner = s._cell_ids(), s.level_map()
        last = s.num_levels - 1
        n = sum(((ids == 0) & (owner == level)).sum() / 4 ** (last - level)
                for level in range(s.num_levels))
        assert n == s.num_fluid_cells
    np.testing.assert_array_equal(gap()._cell_ids(), gap(cls=lattiflow.Solver).geometry)


# ---- a porous shape in 3D --------------------------------------------------------------
BALL = dict(scale=5.0, offset=(16.3, 8.1, 7.9))            # a sphere of radius 5 cells


def test_porous_shape_3d_equals_the_uniform_solver():
    def make(cls):
        s = cls((32, 16, 16), tau=0.8, device="cpu", precision="double")
        zone = s.add_geometry(lattiflow.sphere(), porosity=0.5, permeability=4.0, **BALL)
        if cls is lattiflow.RefinedSolver:
            s.build()
        s.body_force = (1e-5, 0, 0)
        s.run(100)
        return s, zone

    (r, zone), (u, same) = make(lattiflow.RefinedSolver), make(lattiflow.Solver)
    assert zone == same >= 128
    np.testing.assert_array_equal(r._cell_ids(), u.geometry)
    assert abs((u.geometry == zone).sum() / (4 / 3 * np.pi * 5**3) - 1) < 0.02
    # equal to round-off: CPU-only builds differ by up to 1.4e-16, GPU builds not at all
    np.testing.assert_allclose(r.velocity(0), u.velocity(), rtol=0, atol=1e-14)
    inside = u.geometry == zone                            # the zone slows the flow
    assert u.velocity()[0][inside].mean() < 0.9 * u.velocity()[0][~inside].mean()


def test_porous_shape_3d_on_a_fine_level():
    s = lattiflow.RefinedSolver((32, 16, 16), tau=0.8, device="cpu")
    zone = s.add_geometry(lattiflow.sphere(), porosity=0.5, permeability=4.0, **BALL)
    s.build(refine=[((0, 0, 0), (32, 16, 16), 1)])         # every block on level 1
    assert s.num_levels == 2
    # the cells of level 1 whose centre is inside: the voxelizer on the level-1 grid
    mask = geometry.from_stl((64, 32, 32), lattiflow.sphere(), scale=10.0,
                             offset=[2 * o for o in BALL["offset"]])
    np.testing.assert_array_equal(s._cell_ids() == zone, mask)
    assert abs(mask.sum() / (4 / 3 * np.pi * 10**3) - 1) < 0.02
    s.body_force = (1e-5, 0, 0)
    s.run(10)
    assert np.isfinite(s.velocity()).all()


# ---- HRR -------------------------------------------------------------------------------
@pytest.mark.parametrize("shape, lattice", [((32, 32), "D2Q9"), ((32, 16, 16), "D3Q19"),
                                            ((32, 16, 16), "D3Q27")])
def test_hrr_equals_solver_without_refinement(shape, lattice):
    k = [2 * np.pi / n for n in shape]

    def u0(x, y, z=0.0):
        a = 0.04 * np.sin(k[0] * x) * np.cos(k[1] * y)
        b = -0.04 * np.cos(k[0] * x) * np.sin(k[1] * y)
        return np.stack([a, b] + [0 * a] * (len(shape) - 2))

    runs = []
    for extra in ({}, {"refine": []}):
        s = lattiflow.Solver(shape, lattice=lattice, tau=0.51, device="cpu", collision="hrr",
                             hrr_sigma=0.9, **extra)
        assert (s.collision, s.hrr_sigma) == ("hrr", 0.9)
        s.set_fields(1.0, u0(*(np.indices(shape) + 0.5)))
        s.run(50)
        runs.append(s.velocity())
    assert np.abs(runs[0] - runs[1]).max() < 1e-14


def test_hrr_with_les_is_refused_with_a_clear_message():
    with pytest.raises(ValueError, match="the HRR collision has no LES model"):
        lattiflow.RefinedSolver((32, 32), device="cpu", collision="hrr", smagorinsky=0.1)
    with pytest.raises(ValueError, match="hrr_sigma must be in"):
        lattiflow.RefinedSolver((32, 32), device="cpu", collision="hrr", hrr_sigma=1.5)


# ---- flux and Robin scalar walls -------------------------------------------------------
# A slab of H = 14 level-0 cells between a wall with a flux or Robin rule at
# y = Y0 and a wall held at C1 at y = Y1: the steady profile is linear,
# C = C1 + q / D (Y1 - y). The level interface is at x = 16 or at y = 16.
Y0, Y1 = 9, 23
LAYOUTS = {"band": [((16, 0), (32, 32), 1)],     # interface across both walls
           "lower": [((0, 0), (32, 16), 1)],     # the flux wall on level 1, the profile crosses
           "upper": [((0, 16), (32, 32), 1)]}    # the flux wall on level 0


def slab_error(bc, layout):
    H, D, C1 = Y1 - Y0, 0.25, 1.0
    s = lattiflow.RefinedSolver((32, 32), tau=0.8, device="cpu", precision="double")
    if bc == "flux":
        q = 2e-3
        bottom = s.add_boundary("wall", scalar=q, scalar_bc="flux")
    else:
        h, cinf = 0.05, 3.0
        q = h * (cinf - C1) / (1 + h * H / D)
        bottom = s.add_boundary("wall", scalar=cinf, scalar_bc="robin", scalar_transfer=h)
    top = s.add_boundary("wall", scalar=C1)
    s.build(geometry=lambda x, y: np.where(y < Y0, bottom, np.where(y > Y1, top, 0)),
            refine=LAYOUTS[layout])
    assert s.num_levels == 2
    s.add_scalar(D)
    s.run(int(10 * H * H / D))
    worst = 0.0
    for level in (0, 1):                         # each cell on its own level
        c, owner = s.scalar(0, level=level), s.level_map(level)
        y = (np.arange(c.shape[1]) + 0.5) / 2**level
        mine = (owner == level) & ((y > Y0) & (y < Y1))[None, :]
        assert mine.any()
        exact = np.broadcast_to(C1 + q / D * (Y1 - y), c.shape)
        worst = np.maximum(worst, np.abs(c - exact)[mine].max() / (q * H / D))
    return worst


@pytest.mark.parametrize("layout", list(LAYOUTS))
@pytest.mark.parametrize("bc", ["flux", "robin"])
def test_scalar_flux_and_robin_walls_on_a_refined_grid(bc, layout):
    # error / (C(Y0) - C1), measured: flux 3.8e-10 (the slowest mode has decayed to
    # that after 10 H^2 / D steps), Robin 3.4e-14
    assert slab_error(bc, layout) < {"flux": 2e-9, "robin": 3e-13}[bc]


# ---- a build without the 3D refined solver (-DLATTIFLOW_REFINED_3D=OFF) ----------------
@pytest.mark.skipif(getattr(lattiflow._core, "refined_3d_available", lambda: True)(),
                    reason="this build has the 3D refined solver")
def test_refined_3d_off_names_the_option():
    with pytest.raises(RuntimeError, match="-DLATTIFLOW_REFINED_3D=OFF"):
        lattiflow.RefinedSolver((32, 32, 32), tau=0.8, device="cpu").build()

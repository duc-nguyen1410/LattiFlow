"""lattiflow.geometry: masks and id arrays on the grid (docs/geometry-guide.md)."""
import doctest

import numpy as np
import pytest

import lattiflow
from lattiflow import geometry


def boundary_cells(mask):
    """Number of cells of the mask with a neighbour outside it: the cells the
    outline passes through, the scale of the staircase error of an area."""
    inner = mask.copy()
    for axis in range(mask.ndim):
        inner &= np.roll(mask, 1, axis) & np.roll(mask, -1, axis)
    return int((mask & ~inner).sum())


def test_rectangle_and_box_are_exact():
    assert geometry.rectangle((40, 20), (10, 5), (30, 15)).sum() == 20 * 10
    assert geometry.box((40, 20, 10), (10, 5, 2), (30, 15, 8)).sum() == 20 * 10 * 6
    mask = geometry.rectangle((40, 20), (10, 5), (30, 15))
    assert mask[10, 5] and mask[29, 14] and not mask[30, 14] and not mask[9, 5]
    assert geometry.rectangle((40, 20), (-5, -5), (100, 100)).all()   # cut at the grid
    with pytest.raises(ValueError):
        geometry.rectangle((40, 20, 10), (0, 0), (1, 1))
    with pytest.raises(ValueError):
        geometry.box((40, 20, 10), (0, 0), (1, 1))


@pytest.mark.parametrize("radius", [6.0, 12.3, 25.0])
def test_circle_area(radius):
    mask = geometry.circle((80, 70), (40.2, 34.7), radius)
    assert mask.dtype == bool and mask.shape == (80, 70)
    # staircase error: well below half of the cells on the outline
    assert abs(mask.sum() - np.pi * radius**2) < 0.5 * boundary_cells(mask)
    assert abs(mask.sum() / (np.pi * radius**2) - 1) < 0.02


@pytest.mark.parametrize("radius", [6.0, 12.3])
def test_sphere_volume(radius):
    mask = geometry.sphere((40, 36, 32), (20.2, 17.7, 16.1), radius)
    volume = 4 / 3 * np.pi * radius**3
    assert abs(mask.sum() - volume) < 0.5 * boundary_cells(mask)
    assert abs(mask.sum() / volume - 1) < 0.02


def test_ellipse_area_and_orientation():
    mask = geometry.ellipse((120, 80), (60, 40), (30, 12))
    assert abs(mask.sum() - np.pi * 30 * 12) < 0.5 * boundary_cells(mask)
    assert mask[60 + 25, 40] and not mask[60, 40 + 25]            # long axis along x
    turned = geometry.ellipse((120, 80), (60, 40), (30, 12), angle=np.pi / 2)
    assert turned[60, 40 + 25] and not turned[60 + 25, 40]        # now along y
    assert abs(turned.sum() - np.pi * 30 * 12) < 0.5 * boundary_cells(turned)
    ellipsoid = geometry.ellipse((50, 40, 30), (25, 20, 15), (20, 12, 8))
    assert abs(ellipsoid.sum() - 4 / 3 * np.pi * 20 * 12 * 8) < 0.5 * boundary_cells(ellipsoid)
    with pytest.raises(ValueError):
        geometry.ellipse((50, 40, 30), (25, 20, 15), (20, 12, 8), angle=0.3)


def test_polygon_area_and_agreement_with_circle():
    assert geometry.polygon((60, 50), [(10, 10), (50, 10), (10, 40)]).sum() == 600
    square = [(10, 5), (30, 5), (30, 15), (10, 15)]
    assert (geometry.polygon((40, 20), square) == geometry.rectangle((40, 20), (10, 5), (30, 15))).all()
    assert (geometry.polygon((40, 20), square[::-1]) == geometry.polygon((40, 20), square)).all()
    # a polygon with many corners is the circle, up to a few cells on the outline
    outline = lattiflow.circle((40.2, 34.7), 20.0, points=720)
    assert (geometry.polygon((80, 70), outline) ^ geometry.circle((80, 70), (40.2, 34.7), 20.0)).sum() <= 4
    # concave: an L of area 20*10 + 10*20
    ell = [(0, 0), (20, 0), (20, 10), (10, 10), (10, 30), (0, 30)]
    assert geometry.polygon((40, 40), ell).sum() == 400


def test_masks_follow_the_solver_rule():
    """Same cells as Solver.add_geometry(method='staircase'): centre (i + 0.5) inside."""
    sim = lattiflow.Solver((60, 40), tau=0.8)
    sim.geometry = np.zeros(sim.shape, dtype=np.uint8)
    body = sim.add_geometry(lattiflow.circle((30.3, 19.6), 9.0, points=720), method="staircase")
    assert ((sim.geometry == body) ^ geometry.circle(sim.shape, (30.3, 19.6), 9.0)).sum() <= 2


def test_channel_ids():
    ids = geometry.channel((30, 12), 1, 2, 3)
    assert ids.dtype == np.uint8 and ids.shape == (30, 12)
    assert (ids[:, 0] == 1).all() and (ids[:, -1] == 1).all()
    assert (ids[0, 1:-1] == 2).all() and (ids[-1, 1:-1] == 3).all()
    assert (ids[1:-1, 1:-1] == 0).all()
    along_y = geometry.channel((12, 30), 1, 2, 3, axis=1)
    assert (along_y == ids.T).all()
    duct = geometry.channel((20, 10, 8), 4, 5, 6)
    assert (duct[0, 1:-1, 1:-1] == 5).all() and (duct[-1, 1:-1, 1:-1] == 6).all()
    assert (duct[:, 0] == 4).all() and (duct[:, -1] == 4).all()
    assert (duct[:, :, 0] == 4).all() and (duct[:, :, -1] == 4).all()
    assert (duct[1:-1, 1:-1, 1:-1] == 0).all()


def grain_volume(dim, radius):
    return np.pi * radius**2 if dim == 2 else 4 / 3 * np.pi * radius**3


@pytest.mark.parametrize("shape, radius, overlap, target", [
    ((200, 100), 4, True, 0.3), ((200, 100), 4, True, 0.5), ((200, 100), 4, True, 0.8),
    ((200, 100), 4, False, 0.5), ((200, 100), 4, False, 0.7), ((200, 100), 4.5, False, 0.9),
    ((64, 64, 64), 5, True, 0.3), ((64, 64, 64), 5, True, 0.8),
    ((64, 64, 64), 5, False, 0.65), ((48, 40, 32), 3.5, False, 0.8),
])
def test_porous_media_reaches_the_porosity(shape, radius, overlap, target):
    solid = geometry.porous_media(shape, target, radius, overlap=overlap, seed=7)
    assert solid.dtype == bool and solid.shape == shape
    # the tolerance stated in the docstring: one grain volume over the grid volume
    tolerance = grain_volume(len(shape), radius) / np.prod(shape)
    assert abs(geometry.porosity(solid) - target) <= tolerance
    assert tolerance < 0.004


def test_porous_media_seed():
    a = geometry.porous_media((120, 80), 0.6, 4, seed=11)
    assert (a == geometry.porous_media((120, 80), 0.6, 4, seed=11)).all()
    assert (a != geometry.porous_media((120, 80), 0.6, 4, seed=12)).any()
    b = geometry.porous_media((40, 40, 40), 0.8, 4, overlap=False, seed=11)
    assert (b == geometry.porous_media((40, 40, 40), 0.8, 4, overlap=False, seed=11)).all()


def test_packed_grains_do_not_overlap():
    """Without overlap every grain is whole: the solid is a number of full discs."""
    radius, shape = 5.0, (200, 100)
    solid = geometry.porous_media(shape, 0.7, radius, overlap=False, seed=3)
    grains = solid.sum() / (np.pi * radius**2)
    assert abs(grains - round(grains)) < 0.05 * round(grains) ** 0.5 + 0.05
    # with overlap, the same number of grains would cover clearly less
    covered = 1 - np.exp(-round(grains) * np.pi * radius**2 / solid.size)
    assert solid.mean() > 1.1 * covered


def test_porous_media_errors():
    with pytest.raises(ValueError, match="porosity"):
        geometry.porous_media((50, 50), 1.2, 3)
    with pytest.raises(ValueError, match="overlap=True"):
        geometry.porous_media((50, 50), 0.3, 3, overlap=False)
    with pytest.raises(ValueError, match="fit"):
        geometry.porous_media((20, 20), 0.5, 15)


def test_porosity_and_as_ids():
    mask = geometry.rectangle((10, 10), (0, 0), (5, 10))
    assert geometry.porosity(mask) == 0.5
    ids = geometry.as_ids(mask, 7)
    assert ids.dtype == np.uint8 and set(np.unique(ids)) == {0, 7}
    assert geometry.porosity(ids) == 0.5
    with pytest.raises(ValueError):
        geometry.as_ids(mask, 300)


def test_from_stl_is_the_sphere():
    mesh = lattiflow.sphere(centre=(0.0, 0.0, 0.0), radius=1.0, subdivisions=4)
    mask = geometry.from_stl((32, 28, 24), mesh, scale=9.0, offset=(16.2, 14.0, 12.4))
    ball = geometry.sphere((32, 28, 24), (16.2, 14.0, 12.4), 9.0)
    assert mask.dtype == bool and mask.shape == (32, 28, 24)
    assert (mask ^ ball).sum() < 0.02 * ball.sum()     # the mesh is a polyhedron inside the sphere
    assert abs(mask.sum() / (4 / 3 * np.pi * 9.0**3) - 1) < 0.03


def test_from_stl_reads_a_file(tmp_path):
    mesh = lattiflow.sphere(centre=(10.0, 10.0, 10.0), radius=6.0)
    lattiflow.save_stl(mesh, tmp_path / "ball.stl")
    assert (geometry.from_stl((20, 20, 20), tmp_path / "ball.stl")
            == geometry.from_stl((20, 20, 20), mesh)).all()


def test_flow_through_generated_medium():
    """End to end: a channel with a bed of grains, run with the solver."""
    speed = 0.01
    sim = lattiflow.Solver((120, 48), tau=0.8)
    wall = sim.add_boundary("wall")
    inlet = sim.add_boundary("velocity", velocity=(speed, 0.0))
    outlet = sim.add_boundary("pressure", density=1.0)
    ids = geometry.channel(sim.shape, wall, inlet, outlet)
    grains = geometry.porous_media(sim.shape, 0.8, 4, overlap=False, seed=1)
    bed = geometry.rectangle(sim.shape, (30, 1), (90, 47))
    ids[grains & bed] = wall
    sim.geometry = ids
    assert (sim.geometry == ids).all()
    sim.run(4000)
    u, rho = sim.velocity(), sim.density()
    assert np.isfinite(u).all() and np.isfinite(rho).all()
    assert np.abs(u[:, ids == wall]).max() == 0.0          # no flow inside the grains
    mass_flux = (rho * u[0])[:, 1:-1].sum(axis=1)
    assert 0.9 * speed * 46 < mass_flux[10] < 1.1 * speed * 46
    assert mass_flux[110] == pytest.approx(mass_flux[10], rel=5e-3)   # what enters leaves
    # the bed resists: the pressure falls along it, and the gaps run faster than the inlet
    assert rho[25, 1:-1].mean() > rho[95, 1:-1].mean() + 1e-3
    assert np.hypot(*u)[30:90].max() > 2 * speed


def test_docstring_examples():
    result = doctest.testmod(geometry)
    assert result.attempted > 20 and result.failed == 0

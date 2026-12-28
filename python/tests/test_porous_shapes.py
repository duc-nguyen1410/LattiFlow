"""Porous shapes: ``add_geometry(shape, porosity=..., permeability=...)``."""
import numpy as np
import pytest

import lattiflow
from lattiflow import geometry

SLAB = [(0, 0), (32, 0), (32, 16), (0, 16)]  # covers the whole (32, 16) grid


def channel(shape=(48, 32)):
    s = lattiflow.Solver(shape, tau=0.8, device="cpu")
    wall = s.add_boundary("wall")
    ids = np.zeros(s.shape, np.uint8)
    ids[:, [0, -1]] = wall
    return s, wall, ids


def test_cells_of_a_circle():
    s, wall, ids = channel()
    s.geometry = ids
    disc = lattiflow.circle((0.0, 0.0), 1.0)
    zone = s.add_geometry(disc, scale=7.3, offset=(20.2, 15.6), porosity=0.4, permeability=50.0)
    assert 128 <= zone <= 255
    mask = geometry.polygon(s.shape, 7.3 * disc + (20.2, 15.6))
    assert mask.sum() > 150
    assert np.count_nonzero((s.geometry == zone) != mask) == 0
    # the same cells as a solid body marked with method="staircase"
    t = lattiflow.Solver(s.shape, device="cpu")
    body = t.add_geometry(disc, scale=7.3, offset=(20.2, 15.6), method="staircase")
    assert np.count_nonzero((t.geometry == body) != mask) == 0
    assert s.num_fluid_cells == 48 * 30  # porous cells hold fluid


def test_cells_of_an_stl_sphere(tmp_path):
    path = tmp_path / "ball.stl"
    lattiflow.save_stl(lattiflow.sphere(radius=1.0, subdivisions=2), path)
    s = lattiflow.Solver((20, 18, 16), device="cpu")
    zone = s.add_geometry(path, scale=5.2, offset=(10.1, 9.0, 8.3), porosity=0.6,
                          permeability=10.0, forchheimer=0)
    mask = geometry.from_stl(s.shape, path, scale=5.2, offset=(10.1, 9.0, 8.3))
    assert mask.sum() > 400
    assert np.count_nonzero((s.geometry == zone) != mask) == 0


def test_two_shapes_equal_the_id_array_route():
    discs = [(lattiflow.circle((14.0, 16.0), 6.0), 0.4, 50.0),
             (lattiflow.circle((33.0, 15.0), 8.0), 0.7, 5.0)]
    a, wall, ids = channel()
    a.geometry = ids
    zones = [a.add_geometry(p, porosity=eps, permeability=K) for p, eps, K in discs]
    assert zones[0] != zones[1] and all(z >= 128 for z in zones)

    b, wall, ids = channel()
    for p, eps, K in discs:  # the existing route: register, then write the ids by hand
        ids[geometry.polygon(b.shape, p)] = b.add_porous(eps, K)
    b.geometry = ids

    assert np.array_equal(a.geometry, b.geometry)
    for z, (p, _, _) in zip(zones, discs):
        assert np.array_equal(a.geometry == z, geometry.polygon(a.shape, p))
    for s in (a, b):
        s.body_force = (1e-5, 0)
        s.run(300)
    assert np.array_equal(a.velocity(), b.velocity())  # bit for bit
    assert np.array_equal(a.density(), b.density())
    assert abs(a.velocity()[0]).max() > 1e-4


def test_boundaries_and_staircase_bodies_stay():
    s, wall, ids = channel()
    s.geometry = ids
    body = s.add_geometry(lattiflow.circle((24.0, 16.0), 5.0), method="staircase")
    solid = s.geometry == body
    before = s.geometry
    # a square over the body, the lower wall and fluid
    zone = s.add_geometry([(15, -2), (33, -2), (33, 22), (15, 22)], porosity=0.5,
                          permeability=20.0)
    after = s.geometry
    assert solid.sum() > 60 and np.array_equal(after == body, solid)
    assert np.array_equal(after == wall, before == wall)
    assert np.array_equal(after == zone, (before == 0) & geometry.rectangle(s.shape, (15, 0),
                                                                            (33, 22)))
    assert s.boundary_force(body)[0].shape == (2,)  # still a registered wall


def test_sharp_bodies_and_porous_shapes_in_any_order():
    square = [(10, 8), (40, 8), (40, 24), (10, 24)]
    disc = lattiflow.circle((24.3, 16.2), 4.5)
    for method in ("auto", "interpolated", "ibm", "staircase"):  # the body first or last: the same run
        runs = []
        for body_first in (True, False):
            s, wall, ids = channel()
            s.geometry = ids
            if body_first:
                body = s.add_geometry(disc, method=method)
            zone = s.add_geometry(square, porosity=0.5, permeability=20.0)
            if not body_first:
                body = s.add_geometry(disc, method=method)
            s.body_force = (1e-5, 0)
            s.run(200)
            runs.append((s.geometry == zone, s.velocity(), s.boundary_force(body)[0],
                         s.boundary_force(zone)[0]))
        assert runs[0][0].sum() > 300 and abs(runs[0][2][0]) > 1e-6
        for first, last in zip(*runs):  # the same bits; IBM: its sums over markers differ in round-off
            if method == "ibm":
                np.testing.assert_allclose(first, last, rtol=1e-9, atol=1e-13)
            else:
                assert np.array_equal(first, last)
    # porous first, then the interpolated body: the same as the id-array route
    a, wall, ids = channel()
    a.geometry = ids
    zone = a.add_geometry(square, porosity=0.5, permeability=20.0)
    body = a.add_geometry(disc)
    b, wall, ids = channel()
    ids[geometry.polygon(b.shape, square)] = b.add_porous(0.5, 20.0)
    b.geometry = ids
    b.add_geometry(disc)
    assert np.array_equal(a.geometry, b.geometry)
    assert (a.geometry == body).sum() > 50 and (a.geometry == zone).sum() > 300
    for s in (a, b):
        s.body_force = (1e-5, 0)
        s.run(200)
    assert np.array_equal(a.velocity(), b.velocity())
    # setting geometry removes the bodies: porous shapes can be added again
    a.geometry = ids
    a.add_geometry(square, porosity=0.5, permeability=20.0)


def test_overlap_later_shape_wins():
    s = lattiflow.Solver((32, 16), device="cpu")
    first = s.add_geometry([(4, 2), (20, 2), (20, 14), (4, 14)], porosity=0.4, permeability=50.0)
    second = s.add_geometry([(12, 2), (28, 2), (28, 14), (12, 14)], porosity=0.8,
                            permeability=5.0)
    ids = s.geometry
    assert np.array_equal(ids == second, geometry.rectangle(s.shape, (12, 2), (28, 14)))
    assert np.array_equal(ids == first, geometry.rectangle(s.shape, (4, 2), (12, 14)))


def test_errors():
    s = lattiflow.Solver((32, 16), device="cpu")
    disc = lattiflow.circle((16.0, 8.0), 4.0)
    with pytest.raises(ValueError, match="needs permeability"):
        s.add_geometry(disc, porosity=0.4)
    with pytest.raises(ValueError, match="give porosity too"):
        s.add_geometry(disc, permeability=50.0)
    with pytest.raises(ValueError, match="give porosity too"):
        s.add_geometry(disc, forchheimer=0)
    for method in ("ibm", "interpolated"):
        with pytest.raises(ValueError, match="no sharp wall"):
            s.add_geometry(disc, method=method, porosity=0.4, permeability=50.0)
    with pytest.raises(ValueError, match="covers no cell centre"):
        s.add_geometry(disc, offset=100, porosity=0.4, permeability=50.0)
    with pytest.raises(ValueError, match="array of shape"):
        s.add_geometry(np.zeros((5, 3)), porosity=0.4, permeability=50.0)
    with pytest.raises(ValueError):  # porosity > 1, as add_porous
        s.add_geometry(disc, porosity=1.5, permeability=50.0)
    with pytest.raises(ValueError):  # permeability must be > 0
        s.add_geometry(disc, porosity=0.4, permeability=0.0)
    assert not s.geometry.any()  # nothing was marked by the failed calls
    assert s.add_geometry(disc, porosity=0.4, permeability=50.0) >= 128


def test_errors_refined():
    s = lattiflow.RefinedSolver((32, 16), device="cpu")
    disc = lattiflow.circle((16.0, 8.0), 4.0)
    with pytest.raises(ValueError, match="needs permeability"):
        s.add_geometry(disc, porosity=0.4)
    with pytest.raises(ValueError, match="give porosity too"):
        s.add_geometry(disc, permeability=50.0)
    s.build()
    with pytest.raises(RuntimeError, match="before build"):
        s.add_geometry(disc, porosity=0.4, permeability=50.0)
    s3 = lattiflow.RefinedSolver((16, 16, 16), device="cpu")
    with pytest.raises(ValueError, match="3D shapes"):   # a polygon is not a 3D shape
        s3.add_geometry(disc, porosity=0.4, permeability=50.0)
    assert s3.add_geometry(lattiflow.sphere(), scale=4, offset=8, porosity=0.4,
                           permeability=50.0) >= 128    # test_refined_api.py runs it


@pytest.mark.parametrize("cls", ["Solver", "RefinedSolver"])
def test_darcy_flow_through_a_filled_slab(cls):
    # the slab filled by the shortcut, body force G: superficial velocity G K / nu
    eps, K, G, tau = 0.5, 4.0, 1e-5, 0.8
    nu = (tau - 0.5) / 3
    s = getattr(lattiflow, cls)((32, 16), tau=tau, device="cpu")
    z = s.add_geometry(SLAB, porosity=eps, permeability=K, forchheimer=0)
    if cls == "RefinedSolver":
        s.build()
    s.body_force = (G, 0)
    s.run(2000)
    np.testing.assert_allclose(s.velocity()[0], G * K / nu, rtol=1e-6)
    s.update_porous(z, eps, K / 2, forchheimer=0)  # the returned id is the zone
    s.run(2000)
    np.testing.assert_allclose(s.velocity()[0], G * K / 2 / nu, rtol=1e-6)


def test_refined_equals_the_geometry_function():
    # two overlapping squares with different porosity between walls, inside a refined block
    squares = [((18, 6), (26, 20), 0.4, 50.0), ((22, 12), (30, 26), 0.7, 5.0)]
    boxes = [((20, 4), (28, 28), 1)]

    def walls(wall):
        return lambda x, y: np.where((y < 1) | (y > 31), wall, 0)

    a = lattiflow.RefinedSolver((64, 32), tau=0.8, device="cpu")
    wall = a.add_boundary("wall")
    for (x0, y0), (x1, y1), eps, K in squares:
        a.add_geometry([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], porosity=eps, permeability=K)
    a.build(geometry=walls(wall), refine=boxes)

    b = lattiflow.RefinedSolver((64, 32), tau=0.8, device="cpu")
    wall = b.add_boundary("wall")
    zones = [b.add_porous(eps, K) for _, _, eps, K in squares]

    def by_hand(x, y):
        ids = walls(wall)(x, y)
        for zone, ((x0, y0), (x1, y1), _, _) in zip(zones, squares):  # the later square wins
            ids = np.where((x > x0) & (x < x1) & (y > y0) & (y < y1), zone, ids)
        return ids

    b.build(geometry=by_hand, refine=boxes)
    for s in (a, b):
        s.body_force = (1e-5, 0)
        s.run(100)
    assert a.num_levels == 2
    assert np.array_equal(a.velocity(), b.velocity())  # bit for bit
    assert abs(a.velocity()[0]).max() > 1e-4


# ---- the force of the fluid on a porous shape --------------------------------------------

def _pressure_on_solid(ids, f, zone, eps, K, forchheimer, nu, centre, boundary=(), h=1.0, G=(0.0, 0.0)):
    """The pressure on the solid part of a zone in 2D: per link c_i from a cell of plain fluid into the zone
    2 E_i (1 - eps) / (1 + eps) c_i at the middle of the link, E_i as in flow_cell.hpp from the
    populations f (nx, ny, 9) of both cells. h: the cell size, G: the body force of level 0."""
    from lattiflow.shape import D2Q9_C

    solid = ids == zone
    porosity = np.where(solid, eps, 1.0)
    rho, js = f.sum(axis=2), f @ D2Q9_C                           # js: momentum + force / 2
    j = js - 0.5 * h * porosity[..., None] * np.array(G)
    speed = np.sqrt((j * j).sum(axis=2)) / rho
    g = np.where(solid, 0.5 * eps * (nu / K * h**2 + forchheimer / np.sqrt(K) * h * speed), 0.0)
    assert g.max() < 0.5
    j = j / (1 - g)[..., None]
    F = 2 * (js - j)
    x, force, torque = np.indices(ids.shape) + 0.5, np.zeros(2), 0.0
    for i, c in enumerate(D2Q9_C):
        if not c.any():
            continue
        w = 1 / 9 if abs(c).sum() == 1 else 1 / 36
        flux = (4.5 * (j @ c)**2 - 1.5 * (j * j).sum(axis=2)) / (rho * porosity)
        shift = lambda a: np.roll(a, tuple(c), (0, 1))            # the cell x - c
        ids_n = shift(ids)
        opposite = int(np.flatnonzero((D2Q9_C == -c).all(axis=1))[0])
        E = (shift(f[..., i]) + f[..., opposite] - 2 * w - w * (flux + shift(flux))
             + 18 * w * nu * (j @ c - shift(j @ c))
             + 27 / 8 * w * (c @ c - 4 / 3) * (F @ c - shift(F @ c)))
        link = solid & (ids_n != zone) & ~np.isin(ids_n, boundary)
        k = np.where(link, 2 * E * (1 - eps) / (1 + eps), 0.0)
        force += k.sum() * c
        torque += (k * ((x[0] - c[0] / 2 - centre[0]) * c[1] - (x[1] - c[1] / 2 - centre[1]) * c[0])).sum()
    return force, torque


def _force_from_fields(s, zone, eps, K, forchheimer, centre, boundary=(), G=(0.0, 0.0)):
    """The definition of boundary_force(zone): the sum over the cells of the zone of
    rho eps (nu / K + F_eps |u| / sqrt(K)) u and the pressure on the solid part, and the moment about ``centre``."""
    u, rho = s.velocity(), s.density()
    speed = np.sqrt((u * u).sum(axis=0))
    d = np.where(s.geometry == zone,
                 rho * eps * (s.viscosity / K + forchheimer / np.sqrt(K) * speed), 0.0) * u
    x = np.indices(s.shape) + 0.5
    torque = ((x[0] - centre[0]) * d[1] - (x[1] - centre[1]) * d[0]).sum()
    force, moment = _pressure_on_solid(s.geometry, s.populations(), zone, eps, K, forchheimer, s.viscosity, centre, boundary, G=G)
    return d.sum(axis=(1, 2)) + force, torque + moment


def test_force_is_the_momentum_of_the_last_step():
    # a periodic box without walls: the momentum of the fluid changes in a step by the body
    # force minus the drag that the medium took in that step and the pressure on its solid part,
    # which boundary_force() gives at the end of the step, to round-off
    from lattiflow.shape import D2Q9_C

    eps, K, fe, G = 0.6, 3.0, 0.4, np.array([2e-5, 6e-6])
    s = lattiflow.Solver((48, 32), tau=0.8, device="cpu")
    z = s.add_geometry(lattiflow.circle((20.3, 15.6), 7.2), porosity=eps, permeability=K,
                       forchheimer=fe)
    inside = (s.geometry == z).sum()
    assert inside > 150
    s.body_force = tuple(G)
    s.run(300)
    before = s.populations().sum(axis=(0, 1)) @ D2Q9_C
    push = _pressure_on_solid(s.geometry, s.populations(), z, eps, K, fe, s.viscosity, (0, 0), G=G)[0]
    s.run(1)
    after = s.populations().sum(axis=(0, 1)) @ D2Q9_C
    force, torque = s.boundary_force(z, centre=(20.3, 15.6))
    assert force.shape == (2,) and np.ndim(torque) == 0
    body_force = (s.num_cells - inside + eps * inside) * G   # eps G in the medium
    assert abs(force).min() > 1e-4
    push -= _pressure_on_solid(s.geometry, s.populations(), z, eps, K, fe, s.viscosity, (0, 0), G=G)[0]
    np.testing.assert_allclose(force + push, body_force - (after - before), rtol=2e-9)   # 2e-10 measured
    expected, moment = _force_from_fields(s, z, eps, K, fe, (20.3, 15.6), G=G)
    np.testing.assert_allclose(force, expected, rtol=1e-12)
    np.testing.assert_allclose(torque, moment, rtol=1e-9, atol=1e-14)
    # the torque about another point: T' = T + (c - c') x F
    _, shifted = s.boundary_force(z, centre=(0.0, 0.0))
    np.testing.assert_allclose(shifted, torque + 20.3 * force[1] - 15.6 * force[0], rtol=1e-9)


def test_force_of_a_zone_marked_by_hand_and_errors():
    s, wall, ids = channel()
    a = s.add_porous(0.5, 4.0)
    ids[10:20, 8:20] = a
    s.geometry = ids
    other = s.add_geometry(lattiflow.circle((34.0, 16.0), 5.0), porosity=0.8, permeability=20.0)
    s.body_force = (1e-5, 0)
    s.run(200)
    fa, fb = s.boundary_force(a)[0], s.boundary_force(other)[0]
    assert fa[0] > 0 and fb[0] > 0 and fa[0] != fb[0]   # every zone has its own force
    np.testing.assert_allclose(fa, _force_from_fields(s, a, 0.5, 4.0, 1.75 / np.sqrt(150 * 0.5**3),
                                                      (0, 0), (wall,), (1e-5, 0))[0], rtol=1e-12)
    with pytest.raises(ValueError, match="not a registered"):
        s.boundary_force(200)   # no such zone


def test_force_with_refine_equals_the_regular_grid():
    # without refinement (refine=[]) the same force as the regular solver, to round-off
    disc = lattiflow.circle((21.4, 17.7), 6.3)
    out = []
    for options in ({}, {"refine": []}):
        s = lattiflow.Solver((48, 32), tau=0.8, device="cpu", **options)
        wall = s.add_boundary("wall")
        ids = np.zeros(s.shape, np.uint8)
        ids[:, [0, -1]] = wall
        s.geometry = ids
        z = s.add_geometry(disc, porosity=0.5, permeability=2.0)
        s.body_force = (1e-5, 0)
        s.run(400)
        out.append(s.boundary_force(z, centre=(21.4, 17.7)))
    (f0, t0), (f1, t1) = out
    assert f0[0] > 1e-4
    np.testing.assert_allclose(f1, f0, rtol=1e-12, atol=1e-12 * f0[0])
    np.testing.assert_allclose(t1, t0, rtol=1e-10, atol=1e-13 * f0[0])


def test_force_on_a_refined_level():
    # a zone inside level 1: the sum over its cells with their volume (a quarter of a level-0
    # cell), from the fields of that level; K and F_eps are given in level-0 units
    eps, K, fe = 0.5, 3.0, 0.3
    s = lattiflow.RefinedSolver((64, 32), tau=0.8, device="cpu")
    wall = s.add_boundary("wall")
    z = s.add_geometry(lattiflow.circle((24.3, 15.7), 5.2), porosity=eps, permeability=K,
                       forchheimer=fe)
    s.build(geometry=lambda x, y: np.where((y < 1) | (y > 31), wall, 0),
            refine=[((16, 6), (34, 26), 1)])
    s.body_force = (1e-5, 0)
    s.run(300)
    force, torque = s.boundary_force(z, centre=(24.3, 15.7))
    u, rho, ids = s.velocity(level=1), s.density(level=1), s._cell_ids()
    assert s.num_levels == 2 and (ids == z).sum() > 250
    assert np.array_equal(s.level_map(level=1)[ids == z], np.ones((ids == z).sum()))
    speed = np.sqrt((u * u).sum(axis=0))
    nu = (0.8 - 0.5) / 3
    d = np.where(ids == z, rho * eps * (nu / K + fe / np.sqrt(K) * speed), 0.0) * u / 4
    x = (np.indices(ids.shape) + 0.5) / 2
    assert force[0] > 1e-4
    push, moment = _pressure_on_solid(ids, s.populations(), z, eps, K, fe, 2 * nu, (48.6, 31.4), h=0.5, G=(1e-5, 0))  # in cells of level 1
    np.testing.assert_allclose(force, d.sum(axis=(1, 2)) + push / 2, rtol=1e-12)
    np.testing.assert_allclose(torque, ((x[0] - 24.3) * d[1] - (x[1] - 15.7) * d[0]).sum() + moment / 4,
                               rtol=1e-9, atol=1e-14)


def test_force_in_the_two_limits():
    # a channel between a resting and a moving wall, a square block in the stream
    def run(**porous):
        s = lattiflow.Solver((64, 34), tau=0.8, device="cpu")
        low, top = s.add_boundary("wall"), s.add_boundary("wall", velocity=(0.04, 0))
        ids = np.zeros(s.shape, np.uint8)
        ids[:, 0], ids[:, -1] = low, top
        s.geometry = ids
        square = [(24, 9), (36, 9), (36, 21), (24, 21)]
        body = s.add_geometry(square, **(porous or {"method": "staircase"}))
        s.run(3000)
        return s, s.boundary_force(body, centre=(30, 15))

    _, (solid, solid_torque) = run()
    # very small permeability: the force and the torque of the solid body with the same cells
    _, (tight, tight_torque) = run(porosity=1.0, permeability=1e-4, forchheimer=0)
    assert solid[0] > 1e-2 and solid[1] > 1e-3 and solid_torque < -1e-2
    np.testing.assert_allclose(tight, solid, rtol=0.03)   # measured: -1.7 % and -2.2 %
    np.testing.assert_allclose(tight_torque, solid_torque, rtol=0.04)   # measured: -2.6 %
    # very large permeability and porosity 1: no force, the flow of the empty channel
    loose, (none, _) = run(porosity=1.0, permeability=1e30, forchheimer=0)
    empty = lattiflow.Solver((64, 34), tau=0.8, device="cpu")
    low, top = empty.add_boundary("wall"), empty.add_boundary("wall", velocity=(0.04, 0))
    ids = np.zeros(empty.shape, np.uint8)
    ids[:, 0], ids[:, -1] = low, top
    empty.geometry = ids
    empty.run(3000)
    assert abs(none).max() < 1e-25
    np.testing.assert_allclose(loose.velocity(), empty.velocity(), rtol=0, atol=1e-13)

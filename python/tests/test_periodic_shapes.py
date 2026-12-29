"""Shapes across a periodic side of the domain, and shapes with faces that go through cell centres."""
import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
GRIDS = {"regular": {}, "one level": dict(refine=[])}


def rectangle(x0, y0, x1, y1):
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], dtype=float)


def cylinder(radius, x, y, z0, z1, m=64):
    """A closed cylinder along z as a mesh."""
    t = 2 * np.pi * np.arange(m) / m
    ring = np.c_[x + radius * np.cos(t), y + radius * np.sin(t)]
    V = np.r_[np.c_[ring, np.full(m, z0)], np.c_[ring, np.full(m, z1)], [[x, y, z0]], [[x, y, z1]]]
    T = []
    for k in range(m):
        n = (k + 1) % m
        T += [(k, n, m + n), (k, m + n, m + k), (2 * m, n, k), (2 * m + 1, m + k, m + n)]
    return lf.Mesh(V, np.array(T))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("ends", [(-1.0, 17.0), (0.0, 16.0)])
def test_a_cylinder_along_a_periodic_axis_changes_nothing_along_it(device, grid, ends):
    s = lf.Solver((48, 32, 16), tau=0.6, device=device, precision="double", **GRIDS[grid])
    s.add_geometry(cylinder(5.3, 16.0, 16.0, *ends))
    s.set_uniform(1.0, (0.05, 0.0, 0.0))
    s.run(100)
    u = s.velocity()
    assert np.abs(u).max() > 0.01
    assert np.abs(u - u[..., :1]).max() < 1e-13


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("centre", [(0.3, 16.2), (32.3, 0.4), (0.3, 0.4)])
def test_a_circle_across_a_side_is_the_circle_in_the_middle(device, grid, centre):
    """The shape is given once per side that it crosses; the flow and the force are those of one circle."""
    def case(centres):
        s = lf.Solver((64, 32), tau=0.7, device=device, precision="double", **GRIDS[grid])
        ids = [s.add_geometry(lf.circle(centre=c, radius=5.0)) for c in centres]
        s.body_force = (1e-5, 3e-6)
        s.set_uniform(1.0, (0.02, 0.01))
        s.run(200)
        return s.velocity(), sum(np.asarray(s.boundary_force(i)[0]) for i in ids)

    n = np.array((64.0, 32.0))
    copies = [np.array(centre) + n * (i, j) for i in (0, 1) for j in (0, 1)
              if (i == 0 or centre[0] < 6) and (j == 0 or centre[1] < 6)]
    u, force = case(copies)
    middle = np.array(centre) + (32 * (centre[0] < 6), 16 * (centre[1] < 6))
    v, right = case([middle])
    v = np.roll(v, [-32 * (centre[0] < 6), -16 * (centre[1] < 6)], axis=(1, 2))
    assert np.abs(u - v).max() < 1e-13
    assert np.allclose(force, right, rtol=0, atol=1e-13)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("faces", [(4.5, 20.5), (4.3, 20.1)])
def test_a_channel_between_two_rectangles(device, grid, faces):
    """Poiseuille flow with the walls at the faces, also where a face goes through cell centres (y = j + 1/2)."""
    y0, y1 = faces
    s = lf.Solver((16, 32), tau=0.9, device=device, precision="double", collision="trt", trt_lambda=3 / 16,
                  **GRIDS[grid])
    s.add_geometry(rectangle(-1, -1, 17, y0))
    s.add_geometry(rectangle(-1, y1, 17, 33))
    g = 1e-6
    s.body_force = (g, 0.0)
    s.set_uniform()
    s.run(12000)
    y = np.arange(32) + 0.5
    fluid = (y > y0) & (y < y1)
    right = g / (2 * s.viscosity) * (y - y0) * (y1 - y)
    u = s.velocity()[0]
    assert np.abs(u - u[:1]).max() < 1e-14  # the same all along x, the sides included
    assert np.abs(u[0, fluid] - right[fluid]).max() < 0.012 * right.max()  # measured 0.0094, 0.0071


@pytest.mark.parametrize("grid", GRIDS)
def test_walls_that_jump_at_a_periodic_side(grid):
    """A channel that is wider at one end than at the other: the same as two solid wedges and as the vessel between
    them."""
    low, high = np.array([(-3, 4.1), (35, 6.9)]), np.array([(35, 25.2), (-3, 27.8)])
    wedges = [np.vstack([low, [(35, -3), (-3, -3)]]), np.vstack([high, [(-3, 35), (35, 35)]])]
    out = []
    for shapes, fluid in ((wedges, "outside"), ([np.vstack([low, high])], "inside")):
        s = lf.Solver((32, 32), tau=0.7, device="cpu", precision="double", **GRIDS[grid])
        ids = [s.add_geometry(shape, fluid=fluid) for shape in shapes]
        s.body_force = (1e-5, 0.0)
        s.set_uniform()
        s.run(300)
        out.append((s.velocity(), sum(np.asarray(s.boundary_force(i)[0]) for i in ids)))
    assert np.abs(out[0][0]).max() > 1e-3
    assert np.abs(out[0][0] - out[1][0]).max() < 1e-14
    assert np.allclose(out[0][1], out[1][1], rtol=0, atol=1e-13)


def test_a_square_with_faces_through_cell_centres():
    """The same square with exact corners and with corners that round when they are scaled."""
    out = []
    for scale, a, b in ((1.0, 22.5, 27.5), (50.0, 0.45, 0.55)):
        s = lf.Solver((100, 50), tau=0.8, device="cpu")
        body = s.add_geometry(rectangle(a, a, b, b), scale=scale)
        s.set_uniform(1.0, (0.02, 0.0))
        s.run(300)
        out.append((s.velocity(), np.hstack(s.boundary_force(body))))
    assert np.abs(out[0][0] - out[1][0]).max() < 1e-12
    assert np.abs(out[0][1] - out[1][1]).max() < 1e-12


@pytest.mark.parametrize("scale, lower, upper", [
    (1.0, (10.5, 10.5, 10.5), (20.5, 20.5, 20.5)), (50.0, (0.35,) * 3, (0.65,) * 3),
    (50.0, (0.37, 0.31, 0.33), (0.61, 0.59, 0.57))])
def test_cells_of_a_box_with_faces_through_cell_centres(scale, lower, upper):
    """The two triangles of a face take the same cells, so the box has a whole number of rows."""
    x = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    V = np.array(lower) + x * (np.array(upper) - lower)
    T = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4),
         (1, 5, 7), (1, 7, 3)]
    s = lf.Solver((48, 48, 48), tau=0.8, device="cpu")
    s.add_geometry(lf.Mesh(V, np.array(T)), scale=scale)
    solid = s.geometry > 0
    rows = [int(solid.any(axis=tuple(b for b in range(3) if b != a)).sum()) for a in range(3)]
    assert solid.sum() == np.prod(rows)
    assert all(abs(n - scale * (h - l)) <= 0.5 + 1e-9 for n, l, h in zip(rows, lower, upper))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("longer", [0.0, 5.0, 20.0])
def test_a_moving_porous_bed_as_long_as_the_box(device, grid, longer):
    """A bed over the whole length of the box, whose ends lie beyond the sides: the drag and the flow of
    the zone at rest that fills the same rows."""
    nx, ny = 64, 32
    medium = dict(porosity=0.6, permeability=5.0)

    def case(moves):
        s = lf.Solver((nx, ny), tau=0.8, device=device, precision="double", **GRIDS[grid])
        z = s.add_geometry(rectangle(-longer, 8, nx + longer, 24), **medium,
                           **dict(velocity=(0.0, 0.0)) if moves else {})
        s.body_force = (1e-5, 0.0)
        s.set_uniform()
        s.run(3000)
        return s.velocity()[0], np.asarray(s.boundary_force(z)[0])[0]

    u, force = case(True)
    v, right = case(False)
    assert right > 1e-4
    assert np.abs(u - u[:1]).max() < 1e-13
    assert abs(force / right - 1) < 0.02 and np.abs(u - v).max() < 0.02 * v.max()


@pytest.mark.parametrize("grid", GRIDS)
def test_a_marked_cell_cannot_have_the_id_of_a_moving_porous_shape(grid):
    s = lf.Solver((64, 64), tau=0.8, device="cpu", **GRIDS[grid])
    z = s.add_geometry(lf.circle(centre=(32, 32), radius=6), porosity=0.5, permeability=10.0, velocity=(0.0, 0.0))
    ids = np.zeros((64, 64), dtype=np.uint8)
    ids[:8] = z
    with pytest.raises((ValueError, RuntimeError), match=f"{z}"):
        s.geometry = ids
        s.run(1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grid", GRIDS)
def test_boundary_force_of_faces_that_are_not_walls(device, grid):
    """A slip face or an outflow has no force of this kind: an error. A pressure outlet has the pressure
    and the momentum of the fluid that leaves: with an inlet, walls and the outlet nothing is lost."""
    s = lf.Solver((64, 32), tau=0.8, device=device, precision="double", **GRIDS[grid])
    inlet = s.add_boundary("velocity", velocity=(0.02, 0.0))
    outlet = s.add_boundary("pressure")
    slip = s.add_boundary("free_slip")
    ids = np.zeros((64, 32), dtype=np.uint8)
    ids[:, 0] = ids[:, -1] = slip
    ids[0], ids[-1] = inlet, outlet
    s.geometry = ids
    body = s.add_geometry(lf.circle(centre=(24.2, 16.0), radius=4.0))
    s.set_uniform(1.0, (0.02, 0.0))
    s.run(20000)
    with pytest.raises(ValueError, match="not a wall"):
        s.boundary_force(slip)
    force = {i: np.asarray(s.boundary_force(i)[0])[0] for i in (inlet, outlet, body)}
    assert force[body] > 1e-4
    assert abs(sum(force.values())) < 1e-3 * force[body]

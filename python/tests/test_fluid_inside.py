"""add_geometry(..., fluid="inside"): the shape is the vessel, every cell outside it is solid."""
import numpy as np
import pytest

import lattiflow as lf

J_ZERO, J_PEAK = 3.8317059702075125, 0.5818652242815963     # first zero of J1, and its largest value


def bessel_j1(x):
    """J1 for x up to 4, from its integral over half a turn (exact to rounding)."""
    t = (np.arange(64) + 0.5) * np.pi / 64
    return np.cos(t - np.multiply.outer(x, np.sin(t))).mean(axis=-1)


def tube(radius, x0, x1, centre, n=96):
    """A closed tube along x: (vertices, triangles)."""
    a = 2 * np.pi * np.arange(n) / n
    ring = np.column_stack([centre[0] + radius * np.cos(a), centre[1] + radius * np.sin(a)])
    v = np.vstack([np.column_stack([np.full(n, x), ring]) for x in (x0, x1)]
                  + [[[x0, *centre], [x1, *centre]]])
    t = []
    for i in range(n):
        j = (i + 1) % n
        t += [(i, j, n + i), (j, n + j, n + i), (2 * n, j, i), (2 * n + 1, n + i, n + j)]
    return v, np.array(t)


def box(lo, hi):
    v = np.array([[(lo, hi)[(i >> k) & 1][k] for k in range(3)] for i in range(8)], float)
    q = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    return v, np.array([t for a, b, c, d in q for t in ((a, b, c), (a, c, d))])


def pipe(cells, shape, **kw):
    """A pipe along x with a force, on 4 x n x n cells: velocity at the end, the solver, the body's id."""
    n = int(np.ceil(cells / 8) * 8 + 8)
    s = lf.Solver((4, n, n), tau=0.8, device="cpu", collision="trt")
    id = s.add_geometry(shape(cells / 2, n), **kw)
    s.body_force = (1e-5, 0, 0)
    s.run(int(4 * cells**2))
    return s, id, n


def test_same_numbers_as_a_solid_box_with_the_pipe_as_a_hole():
    vessel = lambda r, n: tube(r, -4, 8, (n / 2, n / 2))                                # noqa: E731

    def block(r, n):
        (v1, t1), (v2, t2) = box((-6, -6, -6), (10, n + 6, n + 6)), vessel(r, n)
        return np.vstack([v1, v2]), np.vstack([t1, t2 + len(v1)])

    a, _, _ = pipe(12, vessel, fluid="inside")
    b, _, _ = pipe(12, block)
    assert np.array_equal(a.geometry, b.geometry)
    assert np.array_equal(a.velocity(), b.velocity())


@pytest.mark.parametrize("cells, limit", [(12, 0.05), (24, 0.03)])
def test_pipe_flow(cells, limit):
    s, id, n = pipe(cells, lambda r, n: tube(r, -4, 8, (n / 2, n / 2)), fluid="inside")
    y, z = np.meshgrid(np.arange(n) + 0.5 - n / 2, np.arange(n) + 0.5 - n / 2, indexing="ij")
    r, peak = np.hypot(y, z), 1e-5 * (cells / 2)**2 / (4 * 0.1)
    u = s.velocity()[0][1]
    wall = s.geometry[1] == id
    assert np.array_equal(wall, r > cells / 2) or (wall != (r > cells / 2)).mean() < 0.01   # polygon of 96 edges
    assert np.abs(u - peak * (1 - (2 * r / cells)**2))[~wall].max() < limit * peak
    assert np.all(u[wall] == 0)
    fluid = (~wall).sum() * 4
    assert s.boundary_force(id)[0][0] == pytest.approx(1e-5 * fluid, rel=1e-3)                 # the wall carries the force


def decay(cells, levels=None, method="auto", steps_per=0.05):
    """A vortex in a circle that slows down: u = J1(k r) exp(-nu k^2 t), exact. Largest error over the peak, each cell
    compared on its own level. levels: on blocks, with this level at the wall (None: the regular grid).
    Peak 1e-4: the pressure is not set at the start, and the sound that this makes is u/c of the flow."""
    n = int(np.ceil(1.25 * cells / 16) * 16)
    nu, R, k, peak = 0.05, cells / 2, 2 * J_ZERO / cells, 1e-4
    grid = dict(tau=3 * nu + 0.5, device="cpu", collision="trt")
    s = lf.Solver((n, n), **grid) if levels is None else lf.RefinedSolver((n, n), **grid)
    id = s.add_geometry(lf.circle((n / 2 + 0.3, n / 2 - 0.2), R, 720), method=method, fluid="inside")
    if levels is not None:
        s.build(refine_near={id: levels})

    def flow(x, y):
        x, y = x - n / 2 - 0.3, y - n / 2 + 0.2
        r = np.hypot(x, y)
        swirl = peak * bessel_j1(np.minimum(k * r, J_ZERO)) / J_PEAK / np.maximum(r, 1e-9)
        return np.stack([-swirl * y, swirl * x])

    def centres(level):
        c = (np.arange(n << level) + 0.5) / (1 << level)
        return np.meshgrid(c, c, indexing="ij")

    s.set_fields(1.0, flow(*centres(0)) if levels is None else flow)
    steps = int(steps_per * R**2 / nu)
    s.run(steps)
    decayed, worst = np.exp(-nu * k**2 * steps), 0.0
    for level in range(1 if levels is None else s.num_levels):
        x, y = centres(level)
        own = np.full(x.shape, levels is None)
        for lv, lo, size in ([] if levels is None else s.blocks):
            if lv == level:
                own |= (x > lo[0]) & (x < lo[0] + size) & (y > lo[1]) & (y < lo[1] + size)
        u = s.velocity() if levels is None else s.velocity(level=level)
        e = np.hypot(*(u - decayed * flow(x, y)))
        worst = np.maximum(worst, e[own & (np.hypot(x - n / 2 - 0.3, y - n / 2 + 0.2) < R)].max())
    return worst / (peak * decayed), s, id


def test_vortex_in_a_circle_gets_better_with_the_cells():
    e = [decay(c)[0] for c in (16, 32, 64)]
    assert e[2] < 0.01 and e[2] < e[1] / 2 < e[0] / 4


def test_staircase_wall():
    e, s, id = decay(64, method="staircase")
    assert e < 0.1
    assert (s.geometry == id).any()


def test_refined_grid_gives_the_same_flow():
    a, b = decay(32), decay(32, levels=0)
    assert np.array_equal(a[1].geometry, b[1].geometry)
    assert np.abs(a[1].velocity() - b[1].velocity(level=0)).max() < 1e-15


def test_refined_grid_with_fine_blocks_at_the_wall():
    """The wall in fine cells and the middle in coarse ones: better than coarse cells everywhere."""
    e, s, _ = decay(32, levels=1)
    assert {level for level, _, _ in s.blocks} == {0, 1}
    assert e < 0.6 * decay(32)[0]


def test_the_shape_may_leave_the_box():
    """Fluid where the shape and the box overlap; the faces of the box keep their own conditions."""
    s = lf.Solver((20, 16), device="cpu")
    id = s.add_geometry([(-5, 4), (30, 4), (30, 12), (-5, 12)], fluid="inside")
    assert np.array_equal(s.geometry == id, np.broadcast_to((np.arange(16) < 4) | (np.arange(16) >= 12), (20, 16)))


def test_inlet_and_outlet_at_the_faces():
    """A straight vessel from face to face of a Simulation: what flows in flows out, and nothing outside."""
    sim = lf.Simulation(x=(0, 4), y=(0, 2), periodic=(False, False), ref_length=1.0, cells=16, ref_velocity=1.0, viscosity=0.05, device="cpu")
    sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0))
    sim.set_boundary("x+", "pressure")
    sim.add_geometry([(-1, 0.5), (5, 0.5), (5, 1.5), (-1, 1.5)], fluid="inside")
    sim.run(time=6.0)
    y, u = sim.coordinates()[1], sim.velocity()[0]
    inside = (y > 0.5) & (y < 1.5)
    assert np.all(u[:, ~inside] == 0)
    flux = u[4:-4].sum(axis=1) / 16
    assert np.ptp(flux) < 0.01 * flux.mean()
    profile = 1.5 * flux.mean() * (1 - (2 * (y - 1))**2)
    assert np.abs(u[-8] - profile)[inside].max() < 0.02


@pytest.mark.parametrize("more, message", [
    (dict(velocity=(0.1, 0.0)), "does not move"), (dict(method="ibm"), "does not move"),
    (dict(spring=dict(mass=1.0, stiffness=1.0)), "does not move"),
    (dict(porosity=0.5, permeability=1.0), "porous"), (dict(fluid="within"), '"outside" or "inside"')])
@pytest.mark.parametrize("refine", [None, []])
def test_what_does_not_go_together_is_an_error(more, message, refine):
    s = lf.Solver((32, 32), device="cpu", refine=refine)
    with pytest.raises(ValueError, match=message):
        s.add_geometry(lf.circle((16, 16), 8), **{"fluid": "inside", **more})


@pytest.mark.parametrize("refine", [None, []])
def test_a_mesh_with_a_hole_is_an_error(refine):
    """A flat end may be open (test_openings.py); a hole in the side of a tube is not flat."""
    v, t = tube(4, 2, 14, (8, 8))
    s = lf.Solver((16, 16, 16), device="cpu", refine=refine)
    with pytest.raises(ValueError, match="hole with .* not flat"):
        s.add_geometry((v, t[80:]), fluid="inside")


@pytest.mark.parametrize("refine", [None, []])
def test_a_shape_without_a_cell_is_an_error(refine):
    s = lf.Solver((32, 32), device="cpu", refine=refine)
    with pytest.raises(ValueError, match="holds no cell centre"):
        s.add_geometry(lf.circle((16, 16), 0.2), fluid="inside")
        s.run(1)


def slanted(x0, x1, n):
    """A tube along x that climbs in y and z."""
    v, t = tube(5.3, x0, x1, (0.0, 0.0), n)
    return v + np.column_stack([np.zeros(len(v)), 10.2 + 0.25 * v[:, 0], 11.7 + 0.1 * v[:, 0]]), t


def in_vessel(vessel, near, tmp_path=None):
    """Flow and two scalars in the slanted tube on 48^3 cells in blocks. vessel: fluid="inside", else the same solid as
    a box with a hole, for which every block is made."""
    v, t = slanted(-6, 54, 64)
    if not vessel:
        w, q = box((-9, -9, -9), (57, 57, 57))
        v, t = np.vstack([w, v]), np.vstack([q, t + len(w)])
    s = lf.RefinedSolver((48, 48, 48), tau=0.6, device="cpu", collision="trt")
    id = s.add_geometry((v, t), fluid="inside" if vessel else "outside")
    s.add_scalar(0.02, expansion=1e-3)
    s.add_scalar(1e-3, scheme="weno5")
    s.build(refine_near={id: 1} if near else None)
    s.body_force = (1e-5, 0, 0)
    for i in (0, 1):
        s.set_scalar(lambda x, y, z: 0.5 + 0.5 * np.sin(2 * np.pi * x / 48), i)
    s.start_averaging(("velocity",), every=2)
    s.run(20)
    return s, id


@pytest.mark.parametrize("near", [False, True])
def test_blocks_without_fluid_are_left_out(near, tmp_path):
    """The same numbers as with all blocks, in every output."""
    (a, i), (b, j) = in_vessel(True, near), in_vessel(False, near)
    solid = b.geometry != 0
    if not near:
        fluid = (~solid).reshape(3, 16, 3, 16, 3, 16).any(axis=(1, 3, 5)).sum()
        assert len(a.blocks) == fluid + 1 < len(b.blocks) == 27
    assert len(a.blocks) < 0.7 * len(b.blocks) and a.num_fluid_cells == b.num_fluid_cells
    assert a.memory_bytes < 0.7 * b.memory_bytes
    assert np.array_equal(a.geometry, b.geometry)
    for f in ("velocity", "density"):
        assert np.array_equal(getattr(a, f)(), getattr(b, f)()), f
    assert np.array_equal(a.scalar(0), b.scalar(0)) and np.array_equal(a.scalar(1), b.scalar(1))
    assert np.array_equal(a.time_average(), b.time_average())
    assert np.allclose(a.boundary_force(i)[0], b.boundary_force(j)[0], rtol=1e-12)
    cells = [(3, 11, 12), (40, 40, 2)]                                                # one far in the solid
    p, q = a.probe(cells, level=0), b.probe(cells, level=0)
    assert all(np.array_equal(p[k], q[k]) for k in p)
    a.save_checkpoint(tmp_path / "state")
    c = in_vessel(True, near)[0]
    c.load_checkpoint(tmp_path / "state")
    a.run(4), c.run(4)
    assert np.array_equal(a.velocity(), c.velocity())


def wavy(vessel):
    """A 2D channel from beyond x = 0 to beyond x = 96: the polygon of the vessel, or of the solid with it as a hole."""
    x = np.linspace(-8, 104, 113)
    loop = np.vstack([np.column_stack([x, 12 + 2 * np.sin(x / 9)]), np.column_stack([x, 30.6 + 0.4 * np.sin(x / 7)])[::-1]])
    if vessel:
        return loop
    outer = np.array([(-12, -12), (108, -12), (108, 76), (-12, 76), (-12, -12)], float)
    return np.vstack([outer, loop, loop[:1]])                                         # the way in and out is beyond x = 0


def test_a_moving_body_beside_blocks_that_are_left_out():
    """The immersed body asks for blocks within 3 cells: those outside the vessel count as there."""
    def run(vessel):
        s = lf.RefinedSolver((96, 64), tau=0.7, device="cpu")
        s.add_geometry(wavy(vessel), fluid="inside" if vessel else "outside")
        body = s.add_geometry(lf.circle((30, 26), 3, 48), velocity=(0.02, 0.0))
        s.build()
        s.run(50)
        return s, body
    (a, i), (b, j) = run(True), run(False)
    assert len(a.blocks) == 13 and len(b.blocks) == 24                                # the rows of y < 32, and one for the rest
    # to rounding: the threads add the forces of the markers in any order
    assert np.abs(a.velocity() - b.velocity()).max() < 1e-14 and np.abs(a.velocity()).max() > 0.01
    assert np.allclose(a.boundary_force(i)[0], b.boundary_force(j)[0], rtol=1e-9)


def test_adaptive_refinement_in_a_vessel():
    """The same flow; the solid far from the wall stays coarse."""
    def run(vessel):
        s = lf.Solver((96, 64), tau=0.52, device="cpu", refine=[])
        s.add_geometry(wavy(vessel), fluid="inside" if vessel else "outside")
        s.set_adaptive_refinement(vorticity=0.05, velocity=0.05, max_level=1, every=10)
        s.body_force = (2e-5, 0)
        s.run(60)
        return s
    a, b = run(True), run(False)
    assert np.array_equal(a.velocity(), b.velocity()) and np.abs(a.velocity()).max() > 1e-4
    assert len(a.blocks) < len(b.blocks)

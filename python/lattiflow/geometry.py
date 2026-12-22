"""Shapes on the grid: boolean masks and cell-id arrays for ``Solver.geometry``.

Every function takes the grid ``shape`` first, ``(nx, ny)`` or ``(nx, ny, nz)``,
and returns a NumPy array of that shape, indexed ``a[x, y]`` or ``a[x, y, z]``
like every array of :class:`lattiflow.Solver`. Lengths are in cells. Cell
``(i, j)`` spans ``[i, i+1) x [j, j+1)`` and has its centre at
``(i + 0.5, j + 0.5)``: a cell belongs to a shape if its centre is inside,
the rule of ``Solver.add_geometry(..., method="staircase")``.

* Masks (``rectangle``, ``box``, ``circle``, ``sphere``, ``ellipse``,
  ``polygon``, ``porous_media``, ``from_stl``) are boolean, True inside the
  shape. Combine them with ``|``, ``&`` and ``~``.
* Id arrays (``channel``, ``as_ids``) are ``uint8`` with the convention of
  ``Solver.geometry``: 0 = fluid, 1..127 = an id returned by
  ``Solver.add_boundary``. ``Solver.geometry`` takes ids, not masks: write
  ``ids[mask] = wall`` or ``as_ids(mask, wall)``.

Example (flow through a random bed of discs in a channel)::

    import lattiflow as lf
    from lattiflow import geometry

    sim = lf.Solver((200, 80), tau=0.8)
    wall = sim.add_boundary("wall")
    inlet = sim.add_boundary("velocity", velocity=(0.02, 0.0))
    outlet = sim.add_boundary("pressure_extrapolated", density=1.0)

    ids = geometry.channel(sim.shape, wall, inlet, outlet)
    grains = geometry.porous_media(sim.shape, porosity=0.7, radius=5, overlap=False, seed=1)
    bed = geometry.rectangle(sim.shape, (40, 1), (160, 79))
    ids[grains & bed] = wall
    sim.geometry = ids
    sim.run(2000)

``lattiflow.circle`` and ``lattiflow.sphere`` are different things: a polygon
and a triangle mesh in continuous coordinates for ``Solver.add_geometry``,
which can place the wall between cells and move the body.
"""
from __future__ import annotations

import numpy as np

__all__ = ["rectangle", "box", "circle", "sphere", "ellipse", "polygon", "channel",
           "porous_media", "porosity", "as_ids", "from_stl"]


def _grid(shape, dim=None):
    """The shape as a tuple of ints, checked against the dimension ``dim``."""
    shape = tuple(int(n) for n in shape)
    if len(shape) not in (2, 3) or (dim is not None and len(shape) != dim):
        want = {None: "(nx, ny) or (nx, ny, nz)", 2: "(nx, ny)", 3: "(nx, ny, nz)"}[dim]
        raise ValueError(f"shape must be {want}, got {shape}")
    return shape


def _centres(shape):
    """Cell-centre coordinates along each axis, shaped to broadcast to ``shape``."""
    return np.meshgrid(*[np.arange(n) + 0.5 for n in shape], indexing="ij", sparse=True)


def _vector(v, shape, name):
    v = [float(c) for c in v]
    if len(v) != len(shape):
        raise ValueError(f"{name} needs {len(shape)} entries for a grid of shape {shape}")
    return v


def _block(shape, lo, hi):
    lo, hi = _vector(lo, shape, "lo"), _vector(hi, shape, "hi")
    mask = np.ones(shape, dtype=bool)
    for x, a, b in zip(_centres(shape), lo, hi):
        mask &= (x >= a) & (x < b)
    return mask


def rectangle(shape, lo, hi) -> np.ndarray:
    """Mask of the rectangle ``lo[0] <= x < hi[0]``, ``lo[1] <= y < hi[1]`` (2D).

    With whole numbers these are the cells ``lo[0] .. hi[0] - 1`` by
    ``lo[1] .. hi[1] - 1``. Parts outside the grid are cut off.

    Example
    -------
    >>> from lattiflow import geometry
    >>> mask = geometry.rectangle((40, 20), (10, 5), (30, 15))
    >>> mask.shape, int(mask.sum())
    ((40, 20), 200)
    """
    return _block(_grid(shape, 2), lo, hi)


def box(shape, lo, hi) -> np.ndarray:
    """Mask of the box ``lo[k] <= x_k < hi[k]`` on the three axes (3D).

    Example
    -------
    >>> from lattiflow import geometry
    >>> mask = geometry.box((40, 20, 10), (10, 5, 0), (30, 15, 10))
    >>> mask.shape, int(mask.sum())
    ((40, 20, 10), 2000)
    """
    return _block(_grid(shape, 3), lo, hi)


def ellipse(shape, centre, radii, angle: float = 0.0) -> np.ndarray:
    """Mask of an ellipse (2D) or of an ellipsoid with its axes along the grid (3D).

    Parameters
    ----------
    shape : (nx, ny) or (nx, ny, nz)
    centre : sequence of float
        Centre in cells, one entry per axis.
    radii : sequence of float
        Half-axes in cells, one entry per axis.
    angle : float
        2D only: turns the ellipse anticlockwise by this angle (radians).

    Example
    -------
    >>> import numpy as np
    >>> from lattiflow import geometry
    >>> mask = geometry.ellipse((120, 80), (60, 40), (30, 15), angle=np.pi / 6)
    >>> bool(abs(mask.sum() / (np.pi * 30 * 15) - 1) < 0.01)
    True
    """
    shape = _grid(shape)
    centre, radii = _vector(centre, shape, "centre"), _vector(radii, shape, "radii")
    d = [x - c for x, c in zip(_centres(shape), centre)]
    if angle:
        if len(shape) != 2:
            raise ValueError("angle turns a 2D ellipse; a 3D ellipsoid has its axes along the grid")
        c, s = np.cos(angle), np.sin(angle)
        d = [c * d[0] + s * d[1], -s * d[0] + c * d[1]]
    return sum((di / r) ** 2 for di, r in zip(d, radii)) < 1.0


def circle(shape, centre, radius: float) -> np.ndarray:
    """Mask of the disc of ``radius`` cells around ``centre`` (2D).

    Example
    -------
    >>> import numpy as np
    >>> from lattiflow import geometry
    >>> mask = geometry.circle((100, 100), (50, 50), 20)
    >>> bool(abs(mask.sum() / (np.pi * 20**2) - 1) < 0.01)
    True
    """
    return ellipse(_grid(shape, 2), centre, (radius, radius))


def sphere(shape, centre, radius: float) -> np.ndarray:
    """Mask of the ball of ``radius`` cells around ``centre`` (3D).

    Example
    -------
    >>> import numpy as np
    >>> from lattiflow import geometry
    >>> mask = geometry.sphere((64, 64, 64), (32, 32, 32), 20)
    >>> bool(abs(mask.sum() / (4 / 3 * np.pi * 20**3) - 1) < 0.01)
    True
    """
    return ellipse(_grid(shape, 3), centre, (radius,) * 3)


def polygon(shape, vertices) -> np.ndarray:
    """Mask of a polygon (2D): the cells whose centre is inside.

    vertices: array of shape (n, 2), the corners in cells, in order (either
    sense); the last corner joins the first. Where the outline crosses itself
    the even-odd rule decides.

    Example
    -------
    >>> from lattiflow import geometry
    >>> triangle = [(10, 10), (50, 10), (10, 40)]
    >>> mask = geometry.polygon((60, 50), triangle)
    >>> int(mask.sum())           # area 40 * 30 / 2 = 600
    600
    """
    shape = _grid(shape, 2)
    p = np.asarray(vertices, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3:
        raise ValueError("vertices must have shape (n, 2) with n >= 3")
    return _inside_polygon(p, *_centres(shape))


def _inside_polygon(p, x, y):
    """True where the points ``(x, y)`` (arrays that broadcast) are inside polygon ``p``."""
    mask = np.zeros(np.broadcast(x, y).shape, dtype=bool)
    for (x0, y0), (x1, y1) in zip(p, np.roll(p, -1, axis=0)):
        if y0 != y1:  # count the edges that a ray towards +x from the point crosses
            mask ^= ((y0 <= y) != (y1 <= y)) & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0))
    return mask


def channel(shape, wall: int, inlet: int, outlet: int, axis: int = 0) -> np.ndarray:
    """Id array of a channel: walls on the sides, inlet and outlet at the ends.

    The flow runs along ``axis`` (0 = x). The first and last layer of cells
    on every other axis get the id ``wall`` (two plates in 2D, a rectangular
    duct in 3D); the first layer along ``axis`` gets ``inlet`` and the last
    ``outlet``, except on the walls. All other cells are 0 (fluid).

    wall, inlet, outlet: ids returned by ``Solver.add_boundary``.

    Example
    -------
    >>> import lattiflow as lf
    >>> from lattiflow import geometry
    >>> sim = lf.Solver((60, 20), tau=0.8)
    >>> wall = sim.add_boundary("wall")
    >>> inlet = sim.add_boundary("velocity", velocity=(0.02, 0.0))
    >>> outlet = sim.add_boundary("pressure_extrapolated", density=1.0)
    >>> sim.geometry = geometry.channel(sim.shape, wall, inlet, outlet)
    >>> u = sim.run(200).velocity()
    >>> bool(u[0, 30, 10] > 0.02)   # faster in the middle than at the inlet
    True
    """
    shape = _grid(shape)
    if axis not in range(len(shape)):
        raise ValueError(f"axis must be one of {list(range(len(shape)))}")
    ids = np.zeros(shape, dtype=np.uint8)
    ends = (slice(None),) * axis
    ids[ends + (0,)] = inlet
    ids[ends + (-1,)] = outlet
    for a in range(len(shape)):
        if a != axis:
            ids[(slice(None),) * a + ([0, -1],)] = wall
    return ids


def porous_media(shape, porosity: float, radius: float, overlap: bool = True,
                 seed: int = 0) -> np.ndarray:
    """Mask of a random porous medium made of discs (2D) or spheres (3D).

    Grains of one ``radius`` are placed at random positions, one after the
    other, until the fluid fraction has come down to ``porosity``. The medium
    is periodic: a grain that leaves the grid on one side enters on the other.
    The same arguments always give the same array.

    Parameters
    ----------
    shape : (nx, ny) or (nx, ny, nz)
    porosity : float
        Target fraction of fluid cells, between 0 and 1. The result is within
        ``V / N`` of it, with ``V`` the volume of one grain (``pi r^2`` or
        ``4/3 pi r^3``) and ``N`` the number of cells: smaller grains or a
        larger grid come closer. :func:`porosity` gives the value reached.
    radius : float
        Grain radius in cells.
    overlap : bool
        True (default): the grains may overlap, any porosity can be reached.
        False: a packing, no two grains overlap (centres at least ``2 radius``
        apart; grains can still touch). Random placement cannot pack densely:
        the porosity must be at least 0.5 in 2D and 0.65 in 3D, and close to
        these limits the search for free places takes seconds.
    seed : int
        Seed of the random numbers.

    Returns the mask of the solid cells. Nothing checks that the pores connect
    one side to the other; at low porosity, or in 2D, look at the result.

    Example
    -------
    >>> from lattiflow import geometry
    >>> solid = geometry.porous_media((200, 100), porosity=0.6, radius=4, seed=3)
    >>> bool(abs(geometry.porosity(solid) - 0.6) < 0.01)
    True
    >>> bool((solid == geometry.porous_media((200, 100), 0.6, 4, seed=3)).all())
    True
    """
    shape = _grid(shape)
    dim = len(shape)
    if not 0.0 < porosity < 1.0:
        raise ValueError("porosity must be between 0 and 1")
    reach = int(np.ceil(radius)) + 1
    if radius <= 0 or 2 * reach + 1 > min(shape):
        raise ValueError(f"radius must be positive and the grain must fit in the grid {shape}")
    densest = {2: 0.5, 3: 0.65}[dim]
    if not overlap and porosity < densest:
        raise ValueError(f"grains placed at random without overlap reach a porosity of {densest} "
                         f"at best in {dim}D; ask for more, or use overlap=True")
    rng = np.random.default_rng(seed)
    solid = np.zeros(shape, dtype=bool)
    target = (1.0 - porosity) * solid.size   # number of solid cells wanted
    count = 0
    size = np.array(shape, dtype=np.float64)
    centres = np.empty((0, dim))
    rejected = 0
    while count < target:
        c = rng.random(dim) * size
        if not overlap:
            d = np.abs(centres - c)
            d = np.minimum(d, size - d)   # periodic distance
            if ((d * d).sum(axis=1) < (2 * radius) ** 2).any():
                rejected += 1
                if rejected > 200_000:
                    raise RuntimeError("no room for another grain; ask for a higher porosity")
                continue
            rejected = 0
            centres = np.vstack([centres, c])
        index = [np.arange(int(ci) - reach, int(ci) + reach + 1) for ci in c]
        grain = sum((x - ci) ** 2 for x, ci in
                    zip(np.meshgrid(*[i + 0.5 for i in index], indexing="ij", sparse=True), c)
                    ) < radius ** 2
        window = np.ix_(*[i % n for i, n in zip(index, shape)])
        new = int((grain & ~solid[window]).sum())
        if count + new - target > target - count:   # stopping here is closer to the target
            break
        solid[window] |= grain
        count += new
    return solid


def porosity(solid) -> float:
    """Fraction of fluid cells of a solid mask or of an id array (cells equal to 0).

    Example
    -------
    >>> from lattiflow import geometry
    >>> geometry.porosity(geometry.rectangle((10, 10), (0, 0), (5, 10)))
    0.5
    """
    return float(np.mean(np.asarray(solid) == 0))


def as_ids(mask, id: int) -> np.ndarray:
    """Id array for ``Solver.geometry`` from a mask: ``id`` where the mask is
    True, 0 (fluid) elsewhere, ``uint8``.

    Example
    -------
    >>> from lattiflow import geometry
    >>> ids = geometry.as_ids(geometry.circle((8, 8), (4, 4), 2), 5)
    >>> ids.dtype, sorted(set(ids.ravel().tolist()))
    (dtype('uint8'), [0, 5])
    """
    if not 0 <= int(id) <= 255:
        raise ValueError("id must be in 0..255")
    return np.where(np.asarray(mask, dtype=bool), np.uint8(id), np.uint8(0))


def from_stl(shape, mesh, scale: float = 1.0, offset=0.0) -> np.ndarray:
    """Mask of a closed triangle surface (3D): the cells whose centre is inside.

    This calls the voxelizer of the library, the one behind
    ``Solver.add_geometry(..., method="staircase")``. It builds a temporary
    CPU solver of the grid's size to do so (about 160 bytes per cell), so it
    is meant for set-up, not for use inside a loop.

    Parameters
    ----------
    shape : (nx, ny, nz)
    mesh : path, Mesh or (vertices, triangles)
        An STL file (binary or ASCII), a :class:`lattiflow.Mesh` or its two
        arrays.
    scale : float
        Cells per unit of the mesh coordinates.
    offset : float or sequence of float
        Shift in cells: ``x_cells = scale * x + offset``.

    Example
    -------
    >>> import numpy as np
    >>> import lattiflow as lf
    >>> from lattiflow import geometry
    >>> ball = lf.sphere(centre=(0, 0, 0), radius=1.0)
    >>> mask = geometry.from_stl((32, 32, 32), ball, scale=10, offset=16)
    >>> bool(abs(mask.sum() / (4 / 3 * np.pi * 10**3) - 1) < 0.02)
    True
    """
    from . import Solver  # noqa: PLC0415  (this module needs the compiled code only here)

    shape = _grid(shape, 3)
    sim = Solver(shape, tau=1.0, device="cpu")
    sim.geometry = np.zeros(shape, dtype=np.uint8)
    body = sim.add_geometry(mesh, scale=scale, offset=offset, method="staircase")
    return sim.geometry == body

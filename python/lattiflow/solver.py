"""The solver on a regular grid (:class:`Solver`), meshes and shapes, and the helpers that
:class:`Solver` and :class:`~lattiflow.RefinedSolver` share. Everything here is used as
``lattiflow.<name>``."""
from __future__ import annotations

import atexit as _atexit
import os as _os
import struct as _struct
import sys as _sys
import warnings as _warnings

import numpy as _np

from . import _core
from . import combinations as _combinations
from .schemes import scalar_bounds, scheme_name

FLUID = 0
_LATTICES_2D = ("D2Q9",)
_LATTICES_3D = ("D3Q19", "D3Q27")
_STATUS_URL = "https://duc-nguyen1410.github.io/LattiFlow/feature-status.html"


class ExperimentalWarning(UserWarning):
    """An experimental feature is used for the first time in this session.

    To silence: ``warnings.simplefilter("ignore", lattiflow.ExperimentalWarning)``.
    """


_experimental_seen = set()  # features that have given their notice


def _experimental(feature: str, stacklevel: int = 3) -> None:
    """Give the one-time notice for an experimental feature."""
    if feature in _experimental_seen:
        return
    _experimental_seen.add(feature)
    _warnings.warn(
        f"{feature} is experimental in LattiFlow: its validation is incomplete, and its results "
        f"and interface may change. The status of every feature is at {_STATUS_URL} . "
        'To silence this notice: warnings.simplefilter("ignore", lattiflow.ExperimentalWarning).',
        ExperimentalWarning, stacklevel=stacklevel)


def _real_cores() -> int | None:
    """Processor cores that this program may use; the two hardware threads of a core count once."""
    if _sys.platform == "win32":
        import ctypes
        get, size = ctypes.WinDLL("kernel32").GetLogicalProcessorInformationEx, ctypes.c_ulong(0)
        get(0, None, ctypes.byref(size))  # 0: one record per core; the record's length is its second number
        records = ctypes.create_string_buffer(size.value)
        if not get(0, records, ctypes.byref(size)):
            return None
        cores = at = 0
        while at < size.value:
            at += _struct.unpack_from("I", records, at + 4)[0]
            cores += 1
        return cores or None
    try:
        siblings = set()
        for cpu in _os.sched_getaffinity(0):
            with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as f:
                siblings.add(f.read())
        return len(siblings) or None
    except (AttributeError, OSError):
        return None


def initialize(num_threads: int | None = None, device_id: int | None = None,
               args: tuple[str, ...] | list[str] = ()) -> None:
    """Start the compute backend. Optional: it starts automatically.

    num_threads: CPU threads. The default is one thread per processor core (two hardware
        threads of a core count once), or the number in the environment variable
        ``LATTIFLOW_NUM_THREADS`` or, on Linux, ``OMP_NUM_THREADS``. The threads wait for each
        other in every time step: if a small grid runs slowly while other programs are busy,
        give fewer threads, e.g. ``num_threads=6``.

    device_id: which GPU to use.
    args: extra Kokkos options, e.g. ``["--kokkos-print-configuration"]``.
    Has no effect once the backend is running.
    """
    a = list(args)
    if num_threads is None and _os.environ.get("LATTIFLOW_NUM_THREADS"):
        num_threads = int(_os.environ["LATTIFLOW_NUM_THREADS"])
    windows = _sys.platform == "win32"
    given = ("KOKKOS_NUM_THREADS",) if windows else ("KOKKOS_NUM_THREADS", "OMP_NUM_THREADS")
    if num_threads is None and not any(_os.environ.get(k) for k in given) \
            and not any("threads" in x for x in a):
        num_threads = _real_cores()
    if num_threads:
        a.append(f"--kokkos-num-threads={int(num_threads)}")
    if device_id is not None:
        a.append(f"--kokkos-device-id={int(device_id)}")
    _core.initialize(a)
    if windows:  # a waiting thread sleeps for microseconds, which Windows rounds up to 15 ms without this
        import ctypes
        ctypes.WinDLL("winmm").timeBeginPeriod(1)


def finalize() -> None:
    """Release every solver and shut the backend down (also runs at exit).

    LattiFlow cannot be restarted in the same process afterwards.
    """
    _core.finalize()


_atexit.register(_core.finalize)


def gpu_available() -> bool:
    """True if this build of LattiFlow includes a GPU backend."""
    return bool(_core.gpu_available())


class Mesh:
    """Closed triangle surface: ``vertices`` (n, 3) and ``triangles`` (m, 3)."""

    def __init__(self, vertices, triangles):
        self.vertices = _np.asarray(vertices, dtype=_np.float64).reshape(-1, 3)
        self.triangles = _np.asarray(triangles, dtype=_np.int32).reshape(-1, 3)

    def __repr__(self) -> str:
        lo, hi = self.vertices.min(0), self.vertices.max(0)
        return f"lattiflow.Mesh({len(self.triangles)} triangles, bounds {lo} .. {hi})"


def load_stl(path) -> Mesh:
    """Read an STL file (binary or ASCII)."""
    v, t = _core.load_stl(str(path))
    return Mesh(v, t)


def save_stl(mesh: Mesh, path) -> None:
    """Write a binary STL file. Raises ``RuntimeError`` if it cannot be written
    completely; an earlier file at ``path`` then stays as it was."""
    _core.save_stl(_np.ascontiguousarray(mesh.vertices).ravel(),
                   _np.ascontiguousarray(mesh.triangles).ravel(), str(path))


def sphere(centre=(0.0, 0.0, 0.0), radius: float = 1.0, subdivisions: int = 4) -> Mesh:
    """Triangulated sphere (subdivided icosahedron, 20 * 4^subdivisions triangles)."""
    v, t = _core.sphere_mesh([float(c) for c in centre], float(radius), int(subdivisions))
    return Mesh(v, t)


def sponge_ramp(shape, widths, rate: float) -> _np.ndarray:
    """Rate field for :meth:`Solver.set_sponge`: layers next to faces of the grid.

    shape: the grid shape. widths: layer thickness in cells per face, e.g.
    ``{"x+": 60, "y-": 30, "y+": 30}`` (faces ``x-``, ``x+``, ``y-``, ``y+``,
    ``z-``, ``z+``). rate: the peak rate per time step, reached at the face.
    In a layer the rate is ``rate * (1 - d / width)**2`` with d the distance of
    the cell centre from the face: zero at the inner edge, so that waves enter
    without reflection. Where layers overlap the larger value is taken.
    """
    shape = tuple(int(n) for n in shape)
    faces = [a + side for a in "xyz"[:len(shape)] for side in "-+"]
    w = [0.0] * 6
    for face, width in dict(widths).items():
        if face not in faces:
            raise ValueError(f"unknown face '{face}' for a {len(shape)}D grid (use one of {faces})")
        w[faces.index(face)] = float(width)
    full = shape + (1,) * (3 - len(shape))
    return _core.sponge_ramp(full, w, float(rate)).reshape(shape)


def circle(centre=(0.0, 0.0), radius: float = 1.0, points: int = 256) -> _np.ndarray:
    """Circle as a polygon, shape (points, 2)."""
    a = 2 * _np.pi * _np.arange(points) / points
    return _np.stack([centre[0] + radius * _np.cos(a), centre[1] + radius * _np.sin(a)], 1)


def _damping_parts(drag, rotation, dim: int):
    """(rate, directions, rotation) of the C++ Sponge for set_drag and set_rotation: the
    largest coefficient, and the coefficients divided by it."""
    d = _np.zeros(3) if drag is None else _np.append(drag, [0.0] * (3 - dim))
    f = _np.zeros(3) if rotation is None else _np.asarray(rotation)
    rate = float(max(d.max(), _np.abs(f).max()))
    if rate == 0.0:
        return 0.0, [1.0] * 3, [0.0] * 3
    if dim == 2:
        d[2] = rate
    return rate, list(d / rate), list(f / rate)


def _drag_rates(rate, dim: int):
    """The argument of set_drag as one rate per velocity component."""
    r = _np.array(rate, dtype=_np.float64)  # a copy: the solver keeps it
    if r.ndim == 0:
        r = _np.full(dim, float(r))
    if r.shape != (dim,) or not (r >= 0).all():
        raise ValueError(f"the drag rate must be {dim} numbers >= 0, one per velocity component, "
                         f"or one number, got {rate!r}")
    return r


def _rotation_vector(f, dim: int):
    """The argument of set_rotation as a vector (2D: about z)."""
    v = _np.array(f, dtype=_np.float64)  # a copy: the solver keeps it
    if v.ndim == 0:
        v = _np.array([0.0, 0.0, float(v)])
    if v.shape != (3,) or not _np.isfinite(v).all() or (dim == 2 and v[:2].any()):
        raise ValueError("the Coriolis parameter must be one number (rotation about z)"
                         + ("" if dim == 2 else " or three, the rotation vector")
                         + f", got {f!r}")
    return v


def _vec3(v, dim: int) -> list[float]:
    v = [float(c) for c in v]
    if len(v) not in (dim, 3):
        raise ValueError(f"expected {dim} components, got {len(v)}")
    if dim == 2 and len(v) == 3 and v[2] != 0.0:
        raise ValueError(f"in 2D a vector has the components x and y, got {tuple(v)}")
    if not _np.isfinite(v).all():
        raise ValueError(f"a vector must have finite components, got {tuple(v)}")
    return (v + [0.0, 0.0, 0.0])[:3]


def _finite(value, what: str) -> float:
    """``value`` as a number; an error if it is NaN or infinite."""
    if not _np.isfinite(float(value)):
        raise ValueError(f"{what} must be a finite number, got {value}")
    return float(value)


def _finite_in_fluid(sim, values, what: str) -> None:
    """An error if ``values``, an array whose last axes are the grid, is NaN or infinite in a fluid cell.
    Inside walls and bodies it may be: there the value is not used."""
    bad = ~_np.isfinite(values)
    if not bad.any():
        return
    bad = bad.reshape((-1,) + values.shape[-sim.dim:]).any(axis=0)
    if bad.shape == sim.shape:  # not a scalar on a finer grid
        bad &= (sim.geometry == 0) | (sim.geometry >= 128)
    if bad.any():
        raise ValueError(f"{what} is NaN or infinite in {int(bad.sum())} fluid cells, "
                         f"the first is {tuple(int(k) for k in _np.argwhere(bad)[0])}")


def _warn_fast(u, what, stacklevel=3):
    """Warn when a velocity the user gave is above 0.3 in lattice units."""
    u = _np.asarray(u, dtype=_np.float64)
    speed = float(_np.sqrt((u * u).sum(axis=0)).max()) if u.size else 0.0
    if speed > 0.3:
        _warnings.warn(
            f"{what} has magnitude {speed:.3g} in lattice units (cells per time step), above "
            "0.3: this is almost always a unit mistake. Solver takes lattice units, where "
            "velocities stay below about 0.1; lattiflow.units (Simulation, Units) takes and "
            "converts physical values.", stacklevel=stacklevel)


def _check_porous_shape(method, permeability):
    """Arguments of ``add_geometry(..., porosity=...)``."""
    if permeability is None:
        raise ValueError("add_geometry: a porous shape needs permeability (lattice units, "
                         "cells squared) together with porosity")
    if method.lower() not in ("auto", "staircase"):
        raise ValueError(f"add_geometry: method={method!r} cannot be used with porosity: a "
                         "porous zone has no sharp wall (its cells are those whose centre is "
                         "inside the shape)")


def _polygon_area(pts):
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(_np.dot(x, _np.roll(y, -1)) - _np.dot(y, _np.roll(x, -1)))


def _mesh_volume(mesh):
    """Enclosed volume (divergence theorem)."""
    t = _np.asarray(mesh.vertices, dtype=_np.float64)[_np.asarray(mesh.triangles)]
    return abs(_np.einsum("ij,ij->i", t[:, 0], _np.cross(t[:, 1], t[:, 2])).sum()) / 6


def _porous_coverage(dim, shape, scale, off, cells=1):
    """The part of a unit cell that a shape fills, on a grid fixed to the shape, for a porous
    shape that moves: ``(n, spacing, origin, centre, values, volume)`` of C++ ``PorousCoverage``.
    The cell is sampled at 8 x 8 points (2D; 3D: 2 x 2 x 2) and the grid has 4 (3D: 2) points
    per cell; the solver interpolates in it. ``cells``: the cells of the shape's refinement
    level per level-0 cell (the unit cell is one of them); the result is in level-0 units."""
    if cells != 1:
        n, spacing, origin, centre, values, volume = _porous_coverage(
            dim, shape, float(scale) * cells, [o * cells for o in off])
        return (n, spacing / cells, [o / cells for o in origin], [c / cells for c in centre], values,
                volume / cells**dim)
    from . import geometry as _geometry  # noqa: PLC0415  (it imports this module)

    sub, stride = (8, 2) if dim == 2 else (2, 1)
    if dim == 2:
        pts = float(scale) * _np.asarray(shape, dtype=_np.float64) + off[:2]
        lo = _np.floor(pts.min(axis=0)) - 1
        n = ((_np.ceil(pts.max(axis=0)) + 1 - lo) * sub).astype(int)
        fine = _geometry.polygon(tuple(n), (pts - lo) * sub)
    else:
        mesh = load_stl(shape) if isinstance(shape, (str, _os.PathLike)) else shape
        mesh = Mesh(*mesh) if isinstance(mesh, tuple) else mesh
        v = float(scale) * _np.asarray(mesh.vertices, dtype=_np.float64) + off
        lo = _np.floor(v.min(axis=0)) - 1
        n = ((_np.ceil(v.max(axis=0)) + 1 - lo) * sub).astype(int)
        fine = _geometry.from_stl(tuple(n), mesh, scale=float(scale) * sub,
                                  offset=(_np.asarray(off) - lo) * sub)
    if not fine.any():
        raise ValueError("add_geometry: the shape covers no cell centre (check its placement and size)")
    centre = _np.array([((_np.arange(k) + 0.5) / sub * fine.sum(axis=tuple(b for b in range(dim) if b != a))).sum()
                        for a, k in enumerate(n)]) / fine.sum() + lo
    part = fine.astype(_np.float64)
    for a in range(dim):  # sums over windows of one cell along each axis
        c = _np.cumsum(part, axis=a)
        c = _np.concatenate([_np.zeros_like(c.take([0], axis=a)), c], axis=a)
        part = (c.take(range(sub, c.shape[a]), axis=a) - c.take(range(c.shape[a] - sub), axis=a)) / sub
        part = part.take(range(0, part.shape[a], stride), axis=a)
    origin = list(lo + 0.5 - centre) + [0.0] * (3 - dim)
    return (list(part.shape) + [1] * (3 - dim), stride / sub, origin, list(centre) + [0.0] * (3 - dim),
            _np.ascontiguousarray(part.ravel(order="F")), fine.sum() / sub**dim)


def _forchheimer(value) -> float:
    """The coefficient F_eps for _core, where -1 is Ergun's value."""
    if value is None:
        return -1.0
    if not value >= 0:
        raise ValueError("forchheimer must be >= 0 (0: Darcy and Brinkman terms only), or None for "
                         f"Ergun's value, got {value!r}")
    return float(value)


def _spring_args(spring, volume, dim):
    """(mass, stiffness, damping, inertia, torsion, density) and the free axes from a ``spring`` dict,
    or from that of a free body (:func:`_free_body`)."""
    if spring is None:
        return [0.0] * 6, [False, True, False]
    sp = dict(spring)
    if set(sp) == {"density"}:
        return [0.0] * 5 + [sp["density"]], [False] * 3
    shift = {"mass", "mass_ratio", "stiffness", "reduced_velocity", "U", "D", "dof"}
    known = shift | {"damping", "inertia", "torsion"}
    if set(sp) - known:
        raise ValueError(f"unknown spring keys {sorted(set(sp) - known)} (use {sorted(known)})")
    c = float(sp.get("damping", 0.0))
    if "torsion" in sp and "inertia" not in sp:
        raise ValueError("spring: 'torsion', the spring against turning, needs 'inertia', the moment of inertia")
    turn = [0.0, 0.0]
    if "inertia" in sp:
        if dim == 3:
            raise NotImplementedError("spring: 'inertia', a body that the flow turns, is for 2D so far")
        turn = [float(sp["inertia"]), float(sp.get("torsion", 0.0))]
        if not 0 < turn[0] < _np.inf:
            raise ValueError(f"spring: the moment of inertia must be > 0, got {turn[0]:g}")
        if not (0 <= turn[1] < _np.inf and 0 <= c < _np.inf):
            raise ValueError(f"spring: torsion and damping must be >= 0, got {turn[1]:g} and {c:g}")
        if not shift & set(sp):  # it only turns
            return [0.0, 0.0, c, *turn, 0.0], [False] * 3
    if ("mass" in sp) == ("mass_ratio" in sp):
        raise ValueError("spring: give exactly one of 'mass' or 'mass_ratio'")
    m = float(sp["mass"]) if "mass" in sp else float(sp["mass_ratio"]) * volume
    if ("stiffness" in sp) == ("reduced_velocity" in sp):
        raise ValueError("spring: give exactly one of 'stiffness' or 'reduced_velocity'")
    if "stiffness" in sp:
        k = float(sp["stiffness"])
    else:
        if "U" not in sp or "D" not in sp:
            raise ValueError("spring: 'reduced_velocity' needs the flow speed 'U' and size 'D'")
        fn = float(sp["U"]) / (float(sp["reduced_velocity"]) * float(sp["D"]))
        k = m * (2 * _np.pi * fn) ** 2
    if not 0 < m < _np.inf:
        raise ValueError(f"spring: the mass must be > 0, got {m:g}")
    if not (0 <= k < _np.inf and 0 <= c < _np.inf):
        raise ValueError(f"spring: stiffness and damping must be >= 0, got {k:g} and {c:g}")
    dof = sp.get("dof", "y").lower()
    if not dof or set(dof) - set("xyz"[:dim]):
        raise ValueError(f"spring: 'dof' is a string of free axes ({', '.join('xyz'[:dim])}), "
                         f"e.g. 'y' or 'xy', got {dof!r}")
    return [m, k, c, *turn, 0.0], [a in dof for a in "xyz"]


def _free_body(density, spring, porosity):
    """The ``spring`` of a body with ``density``: the flow moves it, as one on a spring."""
    if density is None:
        return spring
    if spring is not None:
        raise ValueError("add_geometry: a body has a spring or falls and rises freely (density), not both")
    if porosity is not None:
        raise NotImplementedError("add_geometry: a porous shape does not fall or rise freely (density) yet; give "
                                  "spring or velocity")
    if not 0 < density < _np.inf:
        raise ValueError(f"add_geometry: the density must be > 0, got {density!r}")
    return {"density": float(density)}


_VTK_DEFAULT = ("density", "velocity", "cell_id", "scalar")  # scalar only if enabled
_SCALAR_BCS = ("auto", "value", "zero_flux", "outflow", "flux", "robin")
# boundary kinds that mass flows through (inlets and outlets)
_OPEN_KINDS = ("velocity", "inlet", "pressure", "outlet", "outflow", "zero_gradient",
               "pressure_extrapolated")


def _check_finer(finer, scheme, bounds, turbulent_prandtl):
    if finer != 1 and (finer not in (2, 4) or scheme != "weno5" or bounds or turbulent_prandtl is not None):
        raise ValueError(f"finer must be 1, 2 or 4, with scheme=\"weno5\" and without bounds= and "
                         f"turbulent_prandtl=; got finer={finer!r}, scheme={scheme!r}")


def _prandtl(turbulent_prandtl) -> float:
    """The argument of add_scalar for _core, where 0 is no eddy diffusivity."""
    if turbulent_prandtl is None:
        return 0.0
    if not turbulent_prandtl > 0:
        raise ValueError("add_scalar: turbulent_prandtl must be > 0, or None for no eddy "
                         f"diffusivity, got {turbulent_prandtl!r}")
    return float(turbulent_prandtl)


def _scalar_args(kind, scalar, scalar_bc):
    """Per-scalar lists (index 0, 1, ...) from one value or a sequence."""
    def seq(a):
        return isinstance(a, (list, tuple, _np.ndarray))
    n = max(len(scalar) if seq(scalar) else 1, len(scalar_bc) if seq(scalar_bc) else 1)
    values = list(scalar) if seq(scalar) else [scalar] * n
    bcs = list(scalar_bc) if seq(scalar_bc) else [scalar_bc] * n
    if len(values) != n or len(bcs) != n:
        raise ValueError("scalar and scalar_bc must have the same number of entries")
    out_bc, out_val = [], []
    for v, bc in zip(values, bcs):
        if bc not in _SCALAR_BCS:
            raise ValueError(f"scalar_bc must be one of {_SCALAR_BCS}")
        # A wall, slip walls included, holds the scalar value it is given (e.g. a heated wall).
        if v is not None and bc == "auto" and kind.lower() not in _OPEN_KINDS:
            bc = "value"
        out_bc.append(bc)
        out_val.append(0.0 if v is None else float(v))
    return out_bc, out_val


def _set_boundary(sim, id, kind, velocity, density, scalar, scalar_bc, slip_length, amplitude,
                  scalar_transfer, stress, contact_angle, flux_by_area=False):
    """add_boundary (id None) and update_boundary of both solvers; returns the id.
    flux_by_area: a "flux" at a body with an interpolated wall is per area of the
    body, not of the cell faces (only with an id).

    A velocity field (Solver: shape (dim, *shape)) or a callable of the cell
    centres becomes the inlet's cell profile; a callable amplitude(t) is
    applied before every step by run()."""
    sbc, sval = _scalar_args(kind, scalar, scalar_bc)
    seq = isinstance(scalar_transfer, (list, tuple, _np.ndarray))
    transfer = [float(h) for h in scalar_transfer] if seq else [float(scalar_transfer)] * len(sbc)
    profile = None
    if callable(velocity) or _np.ndim(velocity) > 1:
        profile, velocity = velocity, (0.0, 0.0, 0.0)
        if not callable(profile) and _np.shape(profile) != (sim.dim,) + sim.shape:
            raise ValueError(f"a velocity profile must have shape {(sim.dim,) + sim.shape}, the "
                             f"components first; got {_np.shape(profile)}")
    _combinations.adding(sim, *_combinations.boundary_keys(kind, profile is not None))
    a0 = amplitude(sim.time_step) if callable(amplitude) else amplitude
    args = [kind.lower(), _vec3(velocity, sim.dim), float(density), sbc, sval,
            float(slip_length), float(a0), transfer]
    if not _np.isfinite(stress).all():
        raise ValueError(f"the stress must be finite, got {stress!r}")
    args += [_vec3(stress, sim.dim), float(contact_angle)]
    if id is None:
        id = sim._c.add_boundary(*args)
    else:
        sim._c.update_boundary(int(id), *args, flux_by_area)
    id = int(id)
    sim._contact_angles[id] = args[-1]
    sim._amplitudes.pop(id, None)
    if callable(amplitude):
        sim._amplitudes[id] = (amplitude, args)
    if profile is not None:
        sim._set_profile(id, profile)
        sim._in_use.add("profile")
    return id


def _check_wetted(contact_angle, method, porosity):
    if contact_angle != 90 and (method.lower() != "staircase" or porosity is not None):
        raise ValueError('add_geometry: contact_angle is for a solid body with method="staircase", '
                         "the only one that works with two fluids")


def _check_vessel(fluid, method, velocity, angular_velocity, spring, porosity) -> bool:
    """Whether a shape of add_geometry has the fluid inside; what does not go with it is an error."""
    if fluid not in ("outside", "inside"):
        raise ValueError(f'add_geometry: fluid is "outside" or "inside" of the shape, got {fluid!r}')
    if fluid == "inside" and porosity is not None:
        raise ValueError('add_geometry: a shape with fluid="inside" is not porous; add the porous part as '
                         "a shape of its own")
    if fluid == "inside" and (str(method).lower() == "ibm" or any(
            a is not None for a in (velocity, angular_velocity, spring))):
        raise ValueError('add_geometry: a shape with fluid="inside" does not move: no velocity, '
                         'angular_velocity, spring or method="ibm"')
    return fluid == "inside"


_NO_VESSEL = ('mark_opening: an opening is cut into a vessel: add that first, add_geometry(shape, fluid="inside") '
              "(on a regular grid after setting geometry, which removes it)")


def _behind_opening(centre, normal, radius, x, y, z, wall=False):
    """The cells of an opening as the solver marks them (geometry.hpp, opening_cell). ``wall``: those and
    the layer around and behind them, where fluid becomes wall."""
    d = [p - c for p, c in zip((x, y, z), centre)]
    s = sum(a * b for a, b in zip(d, normal))
    more = 2.0 if wall else 0.0
    return (s <= 1e-3) & (s >= -2.0 - more) & (sum(a * a for a in d) - s * s <= (radius + more)**2)


def _wetted(sim, id, contact_angle):
    """The body ``id`` of add_geometry with its contact angle."""
    if contact_angle != 90:
        sim.update_boundary(id, contact_angle=contact_angle)
    return id


def _run_steps(sim, steps):
    """run(): one call, or in pieces while an inlet amplitude (every step) or a
    term of :class:`Simulation` (``_timed``) depends on time."""
    sim._run_seconds = updates = 0.0
    sim._mlups = None
    if not (sim._amplitudes or sim._timed):
        sim._c.run(int(steps))
        sim._run_seconds, sim._mlups = sim._c.last_run_seconds, sim._c.last_mlups
        return
    t = sim.time_step
    end = t + int(steps)
    while t < end:
        for id, (fn, args) in sim._amplitudes.items():
            args[6] = float(fn(t))
            sim._c.update_boundary(id, *args, False)
        stop = min(t + 1 if sim._amplitudes else end, _update_timed(sim, t))
        sim._c.run(stop - t)
        t = stop
        sim._run_seconds += sim._c.last_run_seconds
        updates += sim._c.last_run_seconds * sim._c.last_mlups
        sim._mlups = updates / sim._run_seconds if sim._run_seconds > 0 else 0.0


def _update_timed(sim, step):
    """Give the terms that depend on time their values for the step after
    ``step``; returns the step until which they hold."""
    until = _np.inf
    for term in sim._timed.values():
        every, update, start = term
        if start != step // every * every:
            term[2] = step // every * every
            update(term[2], every)
        until = min(until, term[2] + every)
    return until


def _set_timed(sim, name, every, update):
    """Register the term ``name``: ``update(step, k)`` is called every ``every`` steps."""
    sim._timed[name] = [every, update, None]


def _drop_timed(sim, name):
    """The term ``name`` no longer depends on time."""
    sim._timed.pop(name, None)


def _reset_timed(sim):
    """Give every term its value at t = 0 and forget when it was last updated."""
    for term in sim._timed.values():
        term[1](0, 0)
        term[2] = None


def _checkpoint_viscosity(path):
    """The viscosity (lattice units) that a checkpoint ends with, or None: a file of a version
    before 0.4.0. The last 33 bytes: the text "viscosity", the number, the end mark
    (detail/output/checkpoint.hpp)."""
    tag = _struct.pack("=Q", 9) + b"viscosity"
    with open(path, "rb") as f:
        f.seek(-33, 2)
        end = f.read()
    return _struct.unpack("=d", end[17:25])[0] if end[:17] == tag else None


def _load_checkpoint(sim, path):
    """load_checkpoint(): the state, then the inlet amplitudes of its last step."""
    sim._c.load_checkpoint(str(path))
    t = sim.time_step - 1
    if t >= 0 and sim._timed:  # the file holds the state with the terms of its last step
        _update_timed(sim, t)
        sim._c.load_checkpoint(str(path))
    if t >= 0:
        for id, (fn, args) in sim._amplitudes.items():
            args[6] = float(fn(t))
            sim._c.update_boundary(id, *args, False)
    nu = _checkpoint_viscosity(path)
    if nu is not None and abs(nu - sim.viscosity) > 1e-9 * nu:
        _warnings.warn(
            f"load_checkpoint: the run that wrote {path} had the viscosity {nu:.6g} in lattice units, "
            f"this solver has {sim.viscosity:.6g}. That is right after a change of the viscosity. With "
            "another time step (lattice_velocity, ref_velocity) it is not: the file holds lattice "
            "units, so the velocity in m/s and the time would change", stacklevel=3)


def _start_points(start, dim):
    """The points of add_particles() as (n, 3), z = 0 in 2D."""
    x = _np.asarray(start, dtype=_np.float64)
    if x.ndim != 2 or x.shape[1] != dim or len(x) == 0:
        raise ValueError(f"start must hold the {dim} coordinates of at least one point per row, shape (n, {dim}), "
                         f"got shape {x.shape}")
    return _np.pad(x, ((0, 0), (0, 3 - dim)))


def _grain(diameter, density, cell):
    """diameter= and density= of add_particles() as two numbers, 0 for tracers. cell: the smallest cell, in cells."""
    if diameter is None and density is None:
        return 0.0, 0.0
    if diameter is None or density is None or not (0 < float(diameter) < _np.inf and 0 < float(density) < _np.inf):
        raise ValueError("add_particles: give both diameter= and density=, each above 0, for particles with a weight, "
                         f"or none of them, got diameter={diameter!r}, density={density!r}")
    if diameter > 0.5 * cell:
        _warnings.warn(f"add_particles: a diameter of {diameter / cell:.2g} cells; the drag is that of a sphere much "
                       "smaller than a cell (up to about half a cell). Use larger cells, or a body (add_geometry).",
                       stacklevel=4)
    return float(diameter), float(density)


def _check_ice(solver) -> None:
    if solver._c.ice_needles() > 0.1:
        _warnings.warn("strong freezing: the surface of the ice has needles one cell thin, which the grid does not "
                       "resolve. Use averages over them only, and compare with finer cells.", stacklevel=4)


def _check_grains(sim):
    """After a run: one warning for each group of particles that leaves the range of its equation."""
    for id in sorted(sim._grains):
        reynolds, speed = sim._c.particle_limits(id)
        if reynolds > 800:
            text = (f"a Reynolds number of {reynolds:.3g} (slip times diameter over viscosity); their drag "
                    "(Schiller and Naumann) holds up to 800")
        elif speed > 1:
            text = (f"a speed of {speed:.3g} cells per time step; above 1 they can pass through a thin wall. "
                    "Use a smaller lattice_velocity (smaller time steps)")
        else:
            continue
        sim._grains.discard(id)
        _warnings.warn(f"the particles {id} (add_particles) reach {text}.", stacklevel=4)


def _profile_values(fn, dim, x, y, z):
    """A profile callable's velocity at the points, as a flat (dim * n) array."""
    pts = (x, y) if dim == 2 else (x, y, z)
    u = fn(*pts)
    n = len(u) if _np.iterable(u) else 1
    if n != dim:
        raise ValueError(f"a velocity profile must return its {dim} components, e.g. "
                         f"lambda x, y: (0.1 * y, 0.0); got {n}")
    return _np.concatenate([_np.broadcast_to(_np.asarray(c, dtype=_np.float64), len(x)) for c in u])


def _level0_cell(pts):
    """Index of the level-0 cell that holds each point (level-0 units)."""
    return tuple(_np.floor(p).astype(_np.intp) for p in pts)


def _inside_mesh(mesh, scale, offset, cache, x, y, z):
    """True where the points are inside the closed surface ``mesh`` placed by
    ``scale`` and ``offset`` (level-0 cells). The points are cell centres of
    one refinement level; the library's voxelizer (geometry.from_stl) runs
    once per level, on the bounding box of the surface in cells of that level
    (``cache``: level -> lower corner and mask)."""
    from .geometry import from_stl  # noqa: PLC0415  (it imports this module)

    level = 0
    while (x[0] * 2.0**level) % 1.0 != 0.5:  # centres are (i + 1/2) / 2^level
        level += 1
    f = 2.0**level
    v = (scale * _np.asarray(mesh.vertices, dtype=_np.float64).reshape(-1, 3) + offset) * f
    lo = _np.floor(v.min(axis=0)).astype(_np.intp) - 1
    n = _np.ceil(v.max(axis=0)).astype(_np.intp) + 1 - lo
    idx = _np.stack([_np.floor(p * f).astype(_np.intp) for p in (x, y, z)], axis=1) - lo
    near = ((idx >= 0) & (idx < n)).all(axis=1)
    inside = _np.zeros(len(x), dtype=bool)
    if near.any():
        if level not in cache:
            cache[level] = from_stl(tuple(int(m) for m in n), mesh, scale=scale * f,
                                    offset=[o * f - c for o, c in zip(offset, lo)])
        inside[near] = cache[level][tuple(idx[near].T)]
    return inside


def _vtk_args(fields, precision, spacing, origin, extra=()):
    if isinstance(fields, str):
        fields = (fields,)
    if isinstance(extra, str):
        extra = (extra,)
    fields = [str(f) for f in fields]
    for f in fields:
        if f not in ("density", "velocity", "pressure", "cell_id", "scalar"):
            raise ValueError(f"unknown VTK field '{f}' (use density, velocity, pressure, "
                             "cell_id, scalar; derived fields such as 'vorticity' go in extra=)")
    fields += [str(e) for e in extra]
    if precision not in ("single", "double"):
        raise ValueError("precision must be 'single' or 'double'")
    sp = [float(spacing)] * 3 if _np.isscalar(spacing) else [float(s) for s in spacing]
    og = [float(origin)] * 3 if _np.isscalar(origin) else [float(o) for o in origin]
    sp, og = (sp + [1.0] * 3)[:3], (og + [0.0] * 3)[:3]
    return fields, precision == "single", sp, og


class VtkSeries:
    """A time series of VTK files for ParaView: ``prefix_<step>.vti`` + ``prefix.pvd``.

    Open the .pvd file in ParaView to get every snapshot on one time axis::

        out = lf.VtkSeries("results/cavity")
        for _ in range(100):
            sim.run(500)
            out.write(sim)

    fields: any of "density", "velocity", "pressure" (= (rho - 1) / 3; with two
        fluids the values of :meth:`Solver.pressure`), "cell_id", "scalar" (written
        only when the solver has a scalar).

    extra: derived fields by name (:meth:`Solver.write_vtk`).
    precision: "single" (Float32, default) or "double".
    spacing, origin: grid placement (scalar or per axis); dt: time per lattice step.
    """

    def __init__(self, prefix, fields=_VTK_DEFAULT, precision: str = "single",
                 spacing=1.0, origin=0.0, dt: float = 1.0, extra=(), _units=()):
        f, single, sp, og = _vtk_args(fields, precision, spacing, origin, extra)
        self._c = _core.VtkSeries(str(prefix), f, single, sp, og, float(dt), _units)

    def write(self, solver) -> str:
        """Write the current state of ``solver``; returns the .vti path (a
        :class:`RefinedSolver` writes a .vtm, see :meth:`RefinedSolver.write_vtk`).
        ``solver`` can be a :class:`Simulation`: the file is in SI units if the series
        comes from :meth:`Simulation.vtk_series`, else in lattice units."""
        return self._c.write(getattr(solver, "solver", solver)._c)

    @property
    def pvd_path(self) -> str:
        return self._c.pvd_path

    def __len__(self) -> int:
        return len(self._c)


class Solver:
    """A lattice Boltzmann simulation on a regular grid.

    Parameters
    ----------
    shape : (nx, ny) or (nx, ny, nz)
        Grid size in lattice cells. Two entries give a 2D simulation.
    lattice : str, optional
        "D2Q9" (2D), "D3Q19" (3D default) or "D3Q27" (3D, for strongly
        turbulent flows).
    tau : float
        Relaxation time (> 0.5). Viscosity is ``(tau - 0.5) / 3``.
    device : "auto", "cpu" or "gpu"
    precision : "double" or "single"
        A build from source has "single" only if configured with
        ``-DLATTIFLOW_SINGLE_PRECISION=ON``.
        Single is several times faster on GeForce / workstation GPUs.
    collision : "bgk", "trt", "mrt" or "hrr"
        Collision operator (docs/methods.md section 4.1). "bgk" (default):
        single relaxation time. "trt": two relaxation times; with
        ``trt_lambda=3/16`` bounce-back walls sit exactly half-way for every
        tau >= 0.6 (BGK walls move with tau). "mrt": multiple relaxation times,
        D2Q9 and D3Q19 only. "hrr": hybrid recursive regularized BGK, stable
        at high Reynolds number (docs/collision-guide.md section 6).
    trt_lambda : float
        TRT magic parameter Lambda (> 0), default 3/16; also sets the odd
        moments of MRT. For stability the solver uses at most
        ``s (1/10 + 20 s)`` with ``s = tau - 1/2``: the default is unchanged
        for tau >= 0.6; below, the walls are no longer exactly half-way. Not
        limited for two-phase flow.
    smagorinsky : float
        Smagorinsky constant Cs of the LES model (typically 0.1 - 0.2, filter
        width one cell); the relaxation time becomes local. 0 (default) = off.
        Works with BGK, TRT and MRT (not HRR).
    hrr_sigma : float
        HRR blending parameter in [0, 1], default 0.995: weight of the
        projected non-equilibrium stress; ``1 - hrr_sigma`` goes to the
        finite-difference strain rate.
    equilibrium : "standard" or "corrected"
        "standard" (default): the second-order equilibrium. "corrected":
        D3Q19 only. On D3Q19 the standard equilibrium has a term
        ``-rho u_g**2 / 6`` in the fourth moment ``sum_i c_a**2 c_b**2 f_i``
        (a, b, g the three axes) that the Maxwell distribution and D3Q27 do
        not have; in a shear flow it lets streaks drive rolls. "corrected"
        removes it and leaves mass, momentum and the momentum flux as they
        are (docs/methods.md section 1.1). Works with every collision model
        on a regular grid; other lattices, ``refine``, :meth:`add_phase_field`
        and the adjoint and tangent functions raise an error.
    forcing : "guo" or "first_order"
        How a force (body force, buoyancy, drag, immersed bodies) enters the
        collision. The two differ only for a force that changes from place to
        place, and the difference grows with the square of the time step: it
        matters for ``tau`` above about 1. "guo" (default) is right where the
        force speeds the flow up or slows it down (start-up, fast
        oscillation). In steady or slowly changing flow, such as convection
        and salt fingers, it leaves a false stress; "first_order" does not,
        and allows a larger time step. Use it with ``collision="trt"`` or
        "mrt": "bgk" has a larger error of its own at a large ``tau``, and
        "hrr" refuses it. Numbers: docs/methods.md section 5.1. Not for
        two-phase flow or the adjoint and tangent functions (an error says so).
    refine : list of (lower, upper, level), optional
        Grid refinement, the one extra input of a refined run: boxes in cells
        of this grid (``lower`` and ``upper`` corners) and the level wanted
        inside (1 halves the cell size, 2 halves it again, ...). Every block
        of ``block_size`` cells per edge that a box touches is refined.
        Without ``refine`` (default) the grid is uniform and this class is
        used. With ``refine``, also an empty list, the call returns a
        :class:`RefinedSolver` set up from the same inputs (``tau`` is the
        relaxation time of this grid, level 0): give boundaries, ``geometry``,
        the initial state and ``run`` as on a uniform grid; the blocks are
        created at the first run or field read. Calls that a refined grid
        does not have yet raise an error that says so
        (docs/user-guide/grid-refinement.md lists them).
    block_size : int, optional
        Only with ``refine``: cells per block edge, 16 (default), 32 or 64;
        ``shape`` must be a multiple of it. 32 and 64 need a build from
        source with ``-DLATTIFLOW_BLOCK_SIZES="16;32;64"``.
    """

    def __new__(cls, shape=None, lattice=None, tau=0.6, device="auto", precision="double",
                collision="bgk", trt_lambda=3.0 / 16.0, smagorinsky=0.0, hrr_sigma=0.995,
                refine=None, block_size=None, equilibrium="standard", forcing="guo"):
        if refine is None:
            return super().__new__(cls)
        if str(equilibrium).lower() != "standard":
            raise ValueError(f"equilibrium={equilibrium!r} is not supported on a refined grid "
                             "(refine=...); use equilibrium='standard' or a regular grid")
        # a refined grid: the same inputs, handled by RefinedSolver (not a subclass)
        from .refined import RefinedSolver  # noqa: PLC0415  (that module imports this one)
        return RefinedSolver(shape, lattice=lattice, tau=tau, device=device, precision=precision,
                             block_size=16 if block_size is None else block_size,
                             collision=collision, trt_lambda=trt_lambda,
                             smagorinsky=smagorinsky, refine=refine, hrr_sigma=hrr_sigma,
                             forcing=forcing)

    def __init__(self, shape, lattice: str | None = None, tau: float = 0.6,
                 device: str = "auto", precision: str = "double", collision: str = "bgk",
                 trt_lambda: float = 3.0 / 16.0, smagorinsky: float = 0.0,
                 hrr_sigma: float = 0.995, refine=None, block_size: int | None = None,
                 equilibrium: str = "standard", forcing: str = "guo"):
        if block_size is not None:
            raise TypeError("block_size belongs to a refined grid: give refine= too")
        shape = tuple(int(s) for s in shape)
        if len(shape) not in (2, 3):
            raise ValueError("shape must be (nx, ny) or (nx, ny, nz)")
        if lattice is None:
            lattice = "D2Q9" if len(shape) == 2 else "D3Q19"
        lattice = lattice.upper()
        if len(shape) == 2 and lattice not in _LATTICES_2D:
            raise ValueError(f"{lattice} is not a 2D lattice; use one of {_LATTICES_2D}")
        if len(shape) == 3 and lattice not in _LATTICES_3D:
            raise ValueError(f"{lattice} is not a 3D lattice; use one of {_LATTICES_3D}")
        initialize()
        nz = shape[2] if len(shape) == 3 else 1
        self._c = _core.Solver(lattice, (shape[0], shape[1], nz), float(tau), device, precision,
                               collision, float(trt_lambda), float(smagorinsky),
                               float(hrr_sigma), str(equilibrium), str(forcing))
        if smagorinsky:
            _experimental("The Smagorinsky LES model (smagorinsky > 0)")
        if self._c.equilibrium != "standard":
            _experimental("The corrected equilibrium of D3Q19 (equilibrium='corrected')")
        self._shape = shape
        self._force = (0.0,) * len(shape)
        self._force_field = False  # a force per cell is set
        self._gravity = (0.0,) * len(shape)
        self._open_ids = set()  # boundary ids of inlets and outlets (mass flows through)
        self._kinds = {}        # boundary id -> kind
        self._contact_angles = {}  # boundary id -> contact angle of two fluids
        self._in_use = set()    # features that leave no other trace here (combinations.py)
        self._grains = set()    # numbers of the particles with a weight, without those that gave a warning
        self._moving_bodies = set()
        self._timed_sources = set()  # scalars with a source formula that reads the time
        self._force_field = False  # a force per cell is set
        self._run_seconds, self._mlups = 0.0, None  # of the last run()
        self._amplitudes = {}   # id -> (amplitude(t), arguments): time-dependent inlets
        self._timed = {}  # name -> [every, update(step, every), step of the last update] (Simulation)
        self._profiles = {}     # id -> inlet profile (dim, *shape), stored with the geometry
        self._geometry_set = False
        self._vessel = False    # a shape with the fluid inside was added
        self._porous_at_rest = {}  # zone id -> (shape, scale, offset) of a porous shape at rest
        self._sources = {}      # scalar index -> it has a source term (set_scalar_source)
        self._reactions = {}    # scalar index -> its reaction (set_reaction)
        self._viscosity = None  # the formula of set_viscosity, and the message to give once
        self._viscosity_note = None
        self._force_formula = None  # the formula of set_body_force_field
        self._drag_seen = True      # its drag has been compared with the limit (reactions.py)
        self._constant_seen = True  # its constant part too
        self._reaction_seen = True  # the speed of the reactions too
        self._buoyancy_fields = set()  # scalars with a buoyancy per cell
        self._sponge = False    # a sponge layer that relaxes a scalar is set (set_sponge)
        self._sponge_args = None    # the sponge layer as passed to the C++ solver (set_sponge)
        self._drag = self._rotation = None
        self._planes = False    # the rotation is set per plane in the C++ solver

    # ---- description ------------------------------------------------------
    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def dim(self) -> int:
        return len(self._shape)

    lattice = property(lambda self: self._c.lattice, doc="Velocity set, e.g. 'D3Q19'.")
    device = property(lambda self: self._c.device, doc="'cpu' or 'gpu'.")
    precision = property(lambda self: self._c.precision, doc="'double' or 'single'.")
    backend = property(lambda self: self._c.backend, doc="Kokkos backend, e.g. 'Cuda'.")
    tau = property(lambda self: self._c.tau)
    collision = property(lambda self: self._c.collision, doc="'bgk', 'trt', 'mrt' or 'hrr'.")
    trt_lambda = property(lambda self: self._c.trt_lambda, doc="TRT / MRT magic parameter Lambda.")
    smagorinsky = property(lambda self: self._c.smagorinsky,
                           doc="Smagorinsky constant Cs (0 = no LES).")
    hrr_sigma = property(lambda self: self._c.hrr_sigma, doc="HRR blending parameter sigma.")
    equilibrium = property(lambda self: self._c.equilibrium, doc="'standard' or 'corrected' (D3Q19).")
    forcing = property(lambda self: self._c.forcing, doc="'guo' or 'first_order'.")
    viscosity = property(lambda self: self._c.viscosity,
                         doc="Kinematic viscosity (lattice units), without the LES eddy viscosity.")
    num_cells = property(lambda self: self._c.num_cells)
    num_fluid_cells = property(lambda self: self._c.num_fluid_cells)
    memory_bytes = property(lambda self: self._c.memory_bytes)
    time_step = property(lambda self: self._c.time_step, doc="Steps run since the last reset.")
    mlups = property(lambda self: self._mlups or 0.0,
                     doc="Speed of the last run() in million lattice updates per second.")
    run_seconds = property(lambda self: self._run_seconds,
                           doc="Seconds that the solver needed for the last run().")

    def __repr__(self) -> str:
        return (f"lattiflow.Solver(shape={self.shape}, lattice='{self.lattice}', tau={self.tau}, "
                f"device='{self.device}', precision='{self.precision}')")

    # ---- initial state ----------------------------------------------------
    def set_uniform(self, rho: float = 1.0, u=(0.0, 0.0, 0.0)) -> None:
        """Set every cell to equilibrium at density ``rho`` and velocity ``u``."""
        _warn_fast(u, "the initial velocity")
        self._c.set_uniform(_finite(rho, "the density"), *_vec3(u, self.dim))

    def set_fields(self, rho, u) -> None:
        """Set equilibrium from fields: ``rho`` of shape ``shape`` (or a scalar),
        ``u`` of shape ``(dim, *shape)`` (or one vector for all cells)."""
        rho = _np.broadcast_to(_np.asarray(rho, dtype=_np.float64), self.shape)
        u = _np.asarray(u, dtype=_np.float64)
        if u.shape == (self.dim,):
            u = u.reshape((self.dim,) + (1,) * self.dim)
        u = _np.broadcast_to(u, (self.dim,) + self.shape)
        _finite_in_fluid(self, rho, "the initial density")
        _finite_in_fluid(self, u, "the initial velocity")
        _warn_fast(u, "the initial velocity")
        self._c.set_fields(_np.ascontiguousarray(rho).ravel(), _np.ascontiguousarray(u).ravel())

    # ---- geometry, boundaries, forcing ------------------------------------
    def add_boundary(self, kind: str = "wall", velocity=(0.0, 0.0, 0.0),
                     density: float = 1.0, scalar=None, scalar_bc="auto",
                     slip_length: float = 0.0, amplitude=1.0, scalar_transfer=0.0,
                     stress=(0.0, 0.0, 0.0), contact_angle: float = 90.0) -> int:
        """Register a boundary behaviour and return its cell id (1..127).

        kind: "wall" (no-slip; give ``velocity`` for a moving wall),
              "velocity" (inlet with ``velocity``),
              "pressure" (outlet with ``density``; also a pressure inlet),
              "outflow" (convective outlet: reflects much less sound than
              "pressure"; held weakly at ``density``; use with an inlet),
              "free_slip" (alias "symmetry", "stress_free": u_n = 0,
              du_t/dn = 0, a symmetry plane),
              "partial_slip" (Navier slip u_t = slip_length du_t/dn),
              "zero_gradient" (Neumann outlet, du/dn = 0; only without a
              streamwise pressure gradient, e.g. free-slip sides: behind
              no-slip walls use "pressure" or "outflow") or
              "pressure_extrapolated" (as "pressure", but stable for a
              relaxation time close to 1/2; ``density`` holds half a cell
              behind the face; the usual choice, not for the adjoint and
              :meth:`set_brinkman`, which need "pressure").
              Guide: docs/boundaries/boundary-guide.md.
        velocity: one vector, or for an inlet a cell profile: an array of
              shape ``(dim, *shape)`` or a function ``f(x, y[, z])`` of the
              cell centres (cell (i, j) has its centre at (i + 0.5, j + 0.5))
              returning the dim components; used at the cells marked with
              this id once the geometry is set.
        amplitude: multiplies the inlet velocity or profile; a function
              ``amplitude(t)`` of the time step is applied before every step
              of :meth:`run` (:meth:`run_probes` raises an error).
        scalar, scalar_bc: what the boundary does to the scalars.
              "auto": walls (slip walls too) are insulated (zero flux) unless
              given a ``scalar`` value; inlets bring in ``scalar`` (default 0); outlets let it
              flow out. Or force one of "value", "zero_flux", "outflow",
              "flux" (``scalar`` = flux into the fluid per unit area and step)
              or "robin" (flux ``scalar_transfer * (scalar - C_wall)``).
              One value applies to scalar 0; with several scalars give one
              entry per scalar, e.g. ``scalar=[1.0, None]`` holds scalar 0 at
              1 and leaves scalar 1 insulated.
        stress: only for "free_slip": force on the fluid per area of the
              face, along the face (a wind stress); the face then has
              ``rho nu du_t/dn = stress`` with n pointing out of the fluid.
              Give the face the cells of its edges in ``geometry``: beside an
              edge cell of a wall the fluid lacks half of the component that
              points at the wall, and the total mass can drift
              (docs/source-sponge-guide.md section 8.1).
        contact_angle: only for "wall", with two fluids
              (:meth:`add_phase_field`): the angle in degrees, between 0 and
              180, at which the interface meets the wall at rest, measured in
              the heavy fluid. Below 90 the heavy fluid spreads on the wall.
        """
        self._check_velocity(velocity)
        id = _set_boundary(self, None, kind, velocity, density, scalar, scalar_bc, slip_length,
                           amplitude, scalar_transfer, stress, contact_angle)
        self._note_kind(id, kind)
        return id

    def update_boundary(self, id: int, kind: str = "wall", velocity=(0.0, 0.0, 0.0),
                        density: float = 1.0, scalar=None, scalar_bc="auto",
                        slip_length: float = 0.0, amplitude=1.0, scalar_transfer=0.0,
                        stress=(0.0, 0.0, 0.0), contact_angle: float = 90.0) -> None:
        """Change a registered boundary (e.g. ramp an inlet) between runs. The
        arguments are those of :meth:`add_boundary`; what is not given goes back
        to its default, also ``stress`` and ``contact_angle``. An inlet profile stays until a new one
        is given."""
        self._check_velocity(velocity)
        _set_boundary(self, id, kind, velocity, density, scalar, scalar_bc, slip_length,
                      amplitude, scalar_transfer, stress, contact_angle)
        self._note_kind(id, kind)
        self._reference_runs = {}

    def _check_velocity(self, velocity):
        if not callable(velocity) and _np.ndim(velocity) == 1:
            _warn_fast(velocity, "the boundary velocity", stacklevel=4)

    def _set_profile(self, id, profile):
        if callable(profile):
            x = _np.indices(self.shape, dtype=_np.float64) + 0.5
            profile = _profile_values(profile, self.dim, *(c.ravel() for c in x),
                                      *[None] * (3 - self.dim))
        u = _np.asarray(profile, dtype=_np.float64).reshape((self.dim,) + self.shape)
        _warn_fast(u, "the boundary velocity profile")
        self._profiles[int(id)] = u.flatten()
        if self._geometry_set:
            self._c.set_boundary_profile(int(id), self._profiles[int(id)])

    def _note_kind(self, id, kind):
        self._kinds[int(id)] = kind.lower()
        if kind.lower() not in ("velocity", "inlet"):
            self._profiles.pop(int(id), None)
        if kind.lower() in _OPEN_KINDS:
            self._open_ids.add(int(id))
        else:
            self._open_ids.discard(int(id))

    def add_geometry(self, shape, scale: float = 1.0, offset=0.0, method: str = "auto",
                     velocity=None, angular_velocity=None, spring=None,
                     porosity: float | None = None, permeability: float | None = None,
                     forchheimer: float | None = None, max_level: int | None = None,
                     contact_angle: float = 90.0, fluid: str = "outside", density: float | None = None) -> int:
        """Add a solid body and return its id; with ``porosity``, fill the
        shape with a porous zone instead and return the zone id.

        shape: 3D: an STL file path, a :class:`Mesh` or ``(vertices, triangles)``;
            2D: a polygon, array of shape (n, 2) (e.g. :func:`circle`).
        scale, offset: placement, ``x_lattice = scale * x + offset`` (level-0
            cells; cell i spans [i, i+1)).
        method: "auto" (static body: "interpolated"; moving body: "ibm"),
            "interpolated" (wall at its exact position, 2nd order),
            "staircase" (plain bounce-back on the cells inside), "ibm"
            (immersed boundary: markers on the surface force the fluid; the
            body may move, see :meth:`set_body_motion`).
        velocity, angular_velocity: prescribed motion (lattice units per
            step) of an IBM body; rotation about the body centre. 2D: the
            angular velocity is a number.
        spring: makes an IBM body spring-mounted (fluid-structure
            interaction): along its free axes it moves under the fluid force,
            ``m x'' + c x' + k x = F`` with ``c = 2 zeta sqrt(k m)`` and x the
            displacement from where it was added (lattice units, fluid density
            1; 2D: per unit length). A dict with keys

            - ``mass`` or ``mass_ratio`` (m* = m / body volume, 2D: area;
              checked in 2D for 0.5 and above, docs/methods.md §13.1),
            - ``stiffness`` k, or ``reduced_velocity`` U* = U / (f_n D) with
              the flow speed ``U`` and body size ``D`` (f_n = sqrt(k/m) / 2 pi),
            - ``damping``: damping ratio zeta (default 0),
            - ``dof``: free axes, e.g. "y" (default, transverse) or "xy";
            - ``inertia`` I (2D): the flow turns the body about its centre too,
              ``I a'' + c_t a' + k_t a = T`` with the angle ``a`` since it was
              added, the torque ``T`` and ``c_t = 2 zeta sqrt(k_t I)``;
            - ``torsion`` k_t, the torque per radian (default 0: nothing holds
              it back). With ``inertia`` and none of the keys for a shift the
              body only turns.

            On the free axes ``velocity`` (and ``angular_velocity``) is the
            value at the start. See :meth:`body_displacement`,
            :meth:`body_velocity`, :meth:`body_history`.
        density: a free body: it falls or rises by its weight less that of
            the fluid it displaces, with ``gravity`` of the solver, and shifts
            and turns by the force and torque of the fluid (2D, and all six
            motions in 3D). The density over that of the fluid, the same
            everywhere in the body. ``velocity`` and ``angular_velocity`` are
            the values at the start. Not with ``spring`` or ``porosity``. There
            is no model for a contact: the run stops when the body comes
            within about two cells of a wall or three of another body.
        porosity, permeability, forchheimer: with ``porosity`` the shape is
            not a solid body: the cells whose centre is inside it (the rule
            of ``method="staircase"`` and of :mod:`lattiflow.geometry`) become
            a new porous zone with these properties, as in :meth:`add_porous`
            (``permeability`` is required), and its id (128..255) is
            returned, for :meth:`update_porous`. Call once per shape, each
            with its own porosity. Boundary cells and the cells of bodies
            (ids 1..127) stay as they are; where two porous shapes overlap,
            the later one takes the cells. A porous shape has no sharp wall:
            ``method`` other than "auto" or "staircase" is an error.
            Porous shapes and bodies can be added in any order.

            With ``velocity``, ``angular_velocity`` or ``spring`` (also
            ``velocity=(0, 0)``) the porous shape moves like an IBM body, with
            :meth:`set_body_motion`, :meth:`body_position`,
            :meth:`body_history` and :meth:`boundary_force` under its id. No
            cell is marked then: the medium fills the part of each cell that
            the shape covers, which changes smoothly while it moves, and the
            drag acts on the velocity of the fluid relative to the body,
            ``u - (V + Omega x (x - centre))``. The body force acts on the
            fluid in the pores (``eps`` of it) and the momentum flux of the
            pores is ``u u / eps`` in the frame of the body, as in a zone at
            rest. ``spring``: ``mass`` is the mass of the solid matrix
            alone and ``mass_ratio`` its ratio to the fluid that the shape
            displaces; the fluid in the pores is carried by the drag. The
            centre is the centroid of the shape. Not together with a sponge
            layer, finite-volume scalars, a phase field, a checkpoint or the
            adjoint, and not where a porous zone at rest lies. On a refined
            grid the shape lies on one level under the rules of an IBM body:
            the blocks of that level cover its path, or go with it with
            adaptive refinement.

        max_level: the level of the blocks around the shape with adaptive
            refinement (``refine=`` and ``set_adaptive_refinement()``, see
            :meth:`RefinedSolver.add_geometry`). This grid is regular: giving
            it is an error.

        contact_angle: with two fluids (:meth:`add_phase_field`), as in
            :meth:`add_boundary`; only for ``method="staircase"``, the bodies
            that work with them.

        fluid: "outside" (default: the shape is a body in the flow) or
            "inside": the shape is a vessel, e.g. the surface of an artery.
            The fluid is inside it, and every cell whose centre is outside it
            is solid, up to the faces of the box; also cells of an earlier
            inlet or outlet there. The wall is at its exact position as for
            a body (``method`` "auto", "interpolated" or "staircase"), and
            :meth:`boundary_force` gives the force of the fluid on it. The
            surface must be closed, but its ends may be open where they are
            cut flat: they get a flat lid. Where the flow enters or leaves
            through a face of the box, let the shape reach beyond that face;
            for any other place see :meth:`mark_opening`. The vessel
            does not move and is not porous. One vessel per grid: a second
            one would make the first solid.

        Call after setting ``geometry`` (which replaces bodies too).
        """
        if max_level is not None:
            raise ValueError("add_geometry: max_level is the level of the blocks around a shape with "
                             "adaptive refinement, and this solver has a regular grid: give refine=[] "
                             "to Solver and call set_adaptive_refinement() "
                             '(lattiflow.Simulation: refine="adaptive")')
        _check_wetted(contact_angle, method, porosity)
        spring = _free_body(density, spring, porosity)
        vessel = _check_vessel(fluid, method, velocity, angular_velocity, spring, porosity)
        key = _combinations.shape_key(method, velocity, angular_velocity, spring, porosity)
        _combinations.adding(self, *[key] * (key is not None))
        off = [float(offset)] * 3 if _np.isscalar(offset) else [float(o) for o in offset]
        off = (off + [0.0] * 3)[:3]
        if porosity is not None:
            _check_porous_shape(method, permeability)
            from . import geometry as _geometry  # noqa: PLC0415  (it imports this module)

            if self.dim == 2:
                pts = _np.asarray(shape, dtype=_np.float64)
                if pts.ndim != 2 or pts.shape[1] != 2:
                    raise ValueError("2D shapes are polygons: an array of shape (n, 2)")
                mask = _geometry.polygon(self.shape, float(scale) * pts + off[:2])
                if not mask.any():
                    raise ValueError("add_geometry: the shape covers no cell centre (check its "
                                     "placement and size)")
            else:
                mask = _geometry.from_stl(self.shape, shape, scale=scale, offset=off)
            zone = self.add_porous(porosity, permeability, forchheimer)
            self._porous_at_rest[zone] = (shape, scale, off)
            if velocity is not None or angular_velocity is not None or spring is not None:
                self._move_porous(zone, velocity, angular_velocity, spring)
            else:
                self._c.mark_porous(zone, _np.ascontiguousarray(mask, dtype=_np.uint8).ravel())
            self._in_use.add(key)
            return zone
        if permeability is not None or forchheimer is not None:
            raise ValueError("add_geometry: permeability and forchheimer describe a porous zone; "
                             "give porosity too")
        v, w = self._motion(velocity, angular_velocity)
        if isinstance(shape, (str, _os.PathLike)):
            shape = load_stl(shape)
        elif isinstance(shape, tuple) and len(shape) == 2:
            shape = Mesh(*shape)
        if isinstance(shape, Mesh):
            sp, dof = _spring_args(
                spring, _mesh_volume(shape) * scale**3 if spring is not None else 0.0, 3)
            id = self._c.add_geometry_mesh(_np.ascontiguousarray(shape.vertices).ravel(),
                                           _np.ascontiguousarray(shape.triangles).ravel(),
                                           float(scale), off, method, v, w, sp, dof, vessel)
            self._vessel |= vessel
            if spring is not None:
                _experimental("A body in 3D that the flow moves")
            self._in_use |= {key} - {None}
            self._note_motion(id, v, w, spring)
            return _wetted(self, id, contact_angle)
        pts = _np.asarray(shape, dtype=_np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("2D shapes are polygons: an array of shape (n, 2)")
        sp, dof = _spring_args(spring, _polygon_area(pts) * scale**2, 2)
        id = self._c.add_geometry_polygon(_np.ascontiguousarray(pts).ravel(), float(scale),
                                          off, method, v, w, sp, dof, vessel)
        self._vessel |= vessel
        self._in_use |= {key} - {None}
        self._note_motion(id, v, w, spring)
        return _wetted(self, id, contact_angle)

    def mark_opening(self, id: int, centre, normal, radius: float) -> None:
        """Let fluid in or out of a vessel (``fluid="inside"`` of
        :meth:`add_geometry`, added before) through a flat cut in any
        direction, e.g. at the end of a branch of an artery::

            wall = sim.add_geometry("artery.stl", fluid="inside")
            inlet = sim.add_boundary("velocity", velocity=(0.03, 0.04, 0.0))
            sim.mark_opening(inlet, centre=(10, 12, 40), normal=(0.6, 0.8, 0.0), radius=8)

        ``id`` comes from :meth:`add_boundary`, of the kind "velocity" or
        "pressure". ``centre`` and ``radius``: the cut is a disc (2D: a line,
        ``radius`` is half its length), in cells; it may be larger than the
        vessel there. ``normal``: direction across the cut that points into
        the vessel, of any length.

        The cells up to 2 cells behind the cut become the inlet or outlet. The
        vessel may end at the cut or go on behind it; what lies further behind
        is closed off by a wall and stays at rest. An inlet or outlet that is not along an axis is a
        staircase of cells: its place is right to about half a cell, the
        amount of fluid through it is not affected by that.
        """
        if not self._vessel:
            raise RuntimeError(_NO_VESSEL)
        self._c.mark_opening(int(id), _vec3(centre, self.dim), _vec3(normal, self.dim), float(radius))
        if int(id) in self._profiles:  # a profile lives on the marked cells
            self._c.set_boundary_profile(int(id), self._profiles[int(id)])

    def _motion(self, velocity, angular_velocity):
        v = _vec3(velocity if velocity is not None else [0.0] * self.dim, self.dim)
        if angular_velocity is None:
            w = [0.0] * 3
        elif _np.isscalar(angular_velocity):
            w = [0.0, 0.0, float(angular_velocity)]
        else:
            w = _vec3(angular_velocity, 3)
        _warn_fast(v, "the velocity of the body", stacklevel=4)
        return v, w

    def _move_porous(self, zone, velocity, angular_velocity, spring):
        """The porous shape ``zone`` of :meth:`add_geometry` becomes a body that moves."""
        *cover, volume = _porous_coverage(self.dim, *self._porous_at_rest[zone])
        sp, dof = _spring_args(spring, volume, self.dim)
        v, w = self._motion(velocity, angular_velocity)
        self._c.move_porous(zone, *cover, v, w, sp, dof)
        del self._porous_at_rest[zone]
        self._in_use.add("moving_porous")
        self._note_motion(zone, v, w, spring)

    def _note_motion(self, id, v, w, spring=None):
        """Whether the body ``id`` moves (combinations.py)."""
        if spring is not None:
            self._moving_bodies.add(("spring", id))  # also at velocity 0
        (self._moving_bodies.add if any(v) or any(w) else self._moving_bodies.discard)(id)

    def set_body_motion(self, id: int, velocity=None, angular_velocity=None) -> None:
        """Change the prescribed motion of an IBM body or of a porous shape
        (constant until changed). The body moves by ``velocity`` each step and
        turns about its centre. A porous shape that was added without motion
        becomes a moving one at the first call, also with velocity 0: from then
        on its medium fills the covered part of every cell and the drag acts on
        the velocity relative to the body (see :meth:`add_geometry`)."""
        if int(id) in self._porous_at_rest:
            return self._move_porous(int(id), velocity, angular_velocity, None)
        v, w = self._motion(velocity, angular_velocity)
        self._c.set_body_motion(int(id), v, w)
        self._note_motion(int(id), v, w)

    def add_particles(self, start, diameter: float | None = None, density: float | None = None) -> int:
        """Particles that follow the flow from the points ``start``, shape
        ``(n, dim)``, in cells (cell ``i`` spans ``i`` to ``i + 1``), as
        :meth:`Simulation.add_particles <lattiflow.Simulation.add_particles>`,
        which has the rules at walls and outlets. With ``diameter`` (cells)
        and ``density`` (over that of the fluid) they settle or rise under
        :attr:`gravity`. Returns their number for :meth:`particle_positions`."""
        x = _start_points(start, self.dim)
        diameter, density = _grain(diameter, density, 1.0)
        _combinations.adding(self, "particles", *["grains"] * (diameter > 0))
        id = self._c.add_particles(x.ravel(), diameter, density)
        self._in_use.add("particles")
        if diameter:
            self._in_use.add("grains")
            self._grains.add(id)
        return id

    def particle_positions(self, id: int = 0):
        """Positions now of the particles ``id``, shape ``(n, dim)``, in cells.
        Crossings of periodic sides count: they are not wrapped."""
        return self._c.particle_positions(int(id)).reshape(-1, 3)[:, : self.dim]

    def body_position(self, id: int):
        """Current centre (surface centroid) of an IBM body, lattice units."""
        return _np.array(self._c.body_position(int(id)))[: self.dim]

    def body_displacement(self, id: int):
        """Centre of an IBM body minus its centre when it was added (lattice units)."""
        return _np.array(self._c.body_displacement(int(id)))[: self.dim]

    def body_velocity(self, id: int):
        """Current velocity of an IBM body (lattice units per step)."""
        return _np.array(self._c.body_velocity(int(id)))[: self.dim]

    def body_history(self, id: int, clear: bool = False) -> dict:
        """Time history of a body on a spring or a free body, one row per step since it was
        added (or since the last ``clear=True``): a dict of arrays of shape
        (steps, dim), ``displacement`` and ``velocity`` at the end of each
        step and ``force``, the hydrodynamic force during the step (minus the
        marker forces plus the inertia of the fluid inside the body); and, in
        2D one number per step, in 3D three: ``angle`` (radians, turned since
        it was added; 3D: the axis times the angle, 0 to pi),
        ``angular_velocity`` and ``torque``, that of the fluid about the centre
        of the body during the step. The force on a free body does not hold
        the lift of the fluid it displaces."""
        h = _np.asarray(self._c.body_history(int(id), bool(clear))).reshape(-1, 6, 3)
        d = self.dim
        turn = 2 if d == 2 else slice(None)
        return {"displacement": h[:, 0, :d], "velocity": h[:, 1, :d], "force": h[:, 2, :d],
                "angle": h[:, 3, turn], "angular_velocity": h[:, 4, turn], "torque": h[:, 5, turn]}

    def boundary_force(self, id: int, centre=(0.0, 0.0, 0.0)):
        """Hydrodynamic force and torque (about ``centre``) on the cells of
        boundary ``id`` (e.g. a body from :meth:`add_geometry`), lattice units
        per step. A wall, velocity or pressure boundary: momentum exchange (a
        slip, outflow or extrapolated pressure boundary raises an error). An IBM body:
        minus the marker forces plus the inertia of the enclosed fluid (in the force
        only: the torque that turns a body is in :meth:`body_history`). A
        porous shape or zone (the id of :meth:`add_geometry` with
        ``porosity=``, or of :meth:`add_porous`): the drag that the medium
        took from the fluid in the last step, the sum over its cells of
        ``rho eps (nu / K + F_eps |u| / sqrt(K)) u`` (Darcy and Forchheimer
        part) with the velocity ``u`` that :meth:`velocity` returns, and the
        pressure on the solid part, 1 - eps. With openings
        (:meth:`mark_opening`) the pressure counts from that of density 1. Not
        available with a phase field or with shape links. Returns ``(force,
        torque)``: force has ``dim`` components; torque is a number in 2D, a
        3-vector in 3D."""
        c = (list(centre) + [0.0] * 3)[:3]
        r = _np.array(self._c.boundary_force(int(id), [float(v) for v in c]))
        return r[: self.dim], (r[5] if self.dim == 2 else r[3:])

    def flow_rate(self, id: int) -> float:
        """Flow through the velocity or pressure boundary ``id`` (an inlet, an
        outlet, an opening of :meth:`mark_opening`) into the domain, below 0 out
        of it: mass per step in lattice units, the exact exchange with the
        cells beside the boundary. For another boundary: :meth:`flux_through`."""
        return self._c.boundary_flow(int(id))

    def scalar_flux(self, id: int, i: int = 0) -> float:
        """What the wall at rest ``id`` (a boundary, or a body of
        :meth:`add_geometry` that is not "ibm") gives to scalar ``i`` per time
        step, value times cells, positive into the fluid: the exact exchange
        with the cells beside the wall, summed over it, as the mean of two
        steps, because that of one step can jump up and down. The first call
        takes the last and the next step; from then on every :meth:`run` keeps
        its last two (with a finite-volume scalar in the run its last window of
        steps, and one more if their number is odd), and later calls return
        this."""
        return self._c.scalar_flux(int(id), int(i))

    def add_porous(self, porosity: float, permeability: float,
                   forchheimer: float | None = None) -> int:
        """Register a porous zone and return its cell id (128..255); mark cells
        with it like a boundary. Its cells stay fluid but feel the drag of an
        unresolved solid matrix (Guo & Zhao 2002, Brinkman-Forchheimer):

            F = -eps nu / K u - eps F_eps / sqrt(K) |u| u + eps G

        porosity: eps in (0, 1]. permeability: K in lattice units (level-0
        cells squared). forchheimer: F_eps; None = Ergun's
        1.75 / sqrt(150 eps^3), 0 = Darcy-Brinkman only. Velocities in porous
        cells are superficial (Darcy) velocities; body force and buoyancy act
        as eps * G there.
        """
        _combinations.adding(self, "porous")
        zone = self._c.add_porous(float(porosity), float(permeability), _forchheimer(forchheimer))
        self._in_use.add("porous")
        return zone

    def update_porous(self, id: int, porosity: float, permeability: float,
                      forchheimer: float | None = None) -> None:
        """Change a porous zone's properties between runs."""
        self._c.update_porous(int(id), float(porosity), float(permeability),
                              _forchheimer(forchheimer))

    # ---- scalars and buoyancy ---------------------------------------------
    def add_scalar(self, diffusivity: float, expansion: float = 0.0,
                   reference: float = 0.0, scheme="lattice", bounds=None,
                   turbulent_prandtl: float | None = None, finer: int = 1) -> int:
        """Add a scalar (temperature, salinity, concentration, dye) carried by
        the flow: dC/dt + u.grad C = D lap C, on D2Q5 (2D) / D3Q7 (3D).
        Returns its index (0, 1, ...; at most 4 scalars). Starts at 0
        everywhere; boundaries act on it via ``scalar`` / ``scalar_bc`` in
        :meth:`add_boundary`.

        expansion, reference: buoyancy (Boussinesq). With :attr:`gravity` set,
        the flow feels the force ``-gravity * expansion * (C - reference)``:
        expansion > 0 for temperature (warm fluid rises), < 0 for salinity.
        0 (default) keeps the scalar passive.
        Give ``reference`` for a passive scalar too when it has a large
        constant part (300 K, 35 g/kg): the scheme then carries the difference
        to it, and small changes of the density do not act on the constant.

        scheme: ``"lattice"`` (default), ``"fv"``, ``"weno5"`` or a
        :class:`lattiflow.FiniteVolume`. All but ``"lattice"`` store one
        value C per cell and update it by finite volumes,
        ``d(rho C)/dt = Q - sum_faces (J C_f - D dC/dn)``, with ``J`` the mass
        that the lattice links carry through a face and ``C_f`` the value at the
        face from the upwind side. A constant stays constant to round-off and
        sum(rho C) is kept. Use them for sharp scalars of very low diffusivity
        that the grid does not resolve (cell Peclet number |u| / D above about
        20, e.g. salt beside heat): the lattice scalar oscillates there. Below
        that ``"lattice"`` is accurate enough and costs less.
        ``"fv"`` (``FiniteVolume()``: MUSCL with a limiter, second order,
        SSP-RK2) keeps the bounds too: a scalar that starts in [0, 1] stays
        there; its limiter damps small waves that the flow carries through the
        grid (to lose less than 1 % per wavelength travelled it needs about 50
        cells per wavelength, ``"weno5"`` 13).
        ``"weno5"`` (``FiniteVolume(advection=WENO())``: fifth-order
        WENO-Z values, SSP-RK3) is less diffusive, with small over- and
        undershoots unless ``bounds`` are given.

        bounds: limits ``(lower, upper)`` for the values, None on one side for
        no limit there, e.g. ``(0, 1)`` for a dye or ``(0, None)`` for a
        concentration. The flow and the diffusion then take no value out of
        them (to round-off), also with ``"weno5"``, which stays as accurate at
        smooth maxima: where a window would lead outside, a part of its fluxes is
        replaced by those of the first-order upwind scheme (flux-corrected
        transport). The scalar is moved, not made or destroyed, so that nothing
        is cut off: values that start outside, or that a source (also that of a
        background gradient), a wall with a given flux (``scalar_bc="flux"``) or a
        ``scalar`` value outside the limits brings there, stay until the flow
        mixes them. ``"fv"`` keeps the bounds of the start without this.

        One Runge-Kutta step covers a window of m flow steps (:attr:`fv_window`
        fixes m). With s the largest sum of |rho u| over the axes in one cell,
        m s <= 0.5, and for the schemes other than ``"weno5"``, and with ``bounds``,
        also m (2 s + 4 dim diffusivity + rate of the sponge) <= 1; m is at least 1 and at
        most 16, 1 / (4 dim diffusivity) and the steps left in :meth:`run`.
        The flow feels the buoyancy at the middle of that window. It needs
        ``diffusivity <= 1 / (4 dim)``, whatever the flux or the transfer
        coefficient of a wall. Every ``scalar_bc`` of :meth:`add_boundary`,
        resting bodies and sponge layers work; at an outlet backflow carries
        the value of the last cell. New maxima at a wall that adds scalar
        (``scalar_bc="flux"``) are right, not an error, and so are new minima
        at one that takes scalar out; neither moves values out of the bounds
        on the other side. A wall with "robin" and a ``scalar`` inside the
        bounds keeps them. :meth:`run` raises for immersed (IBM) bodies,
        porous zones and the adjoint. It has no populations (its state is
        :meth:`fv_state`) and cannot be checkpointed.

        turbulent_prandtl: turbulent Prandtl number Pr_t of a scalar in a
        large-eddy simulation (``smagorinsky`` > 0 in :class:`Solver`); for
        salt or a dye it is the turbulent Schmidt number. The scalar then
        diffuses with ``diffusivity + nu_t / Pr_t``, ``nu_t`` the eddy viscosity
        of the Smagorinsky model in the same cell and step (the mean over the
        window, and at a face the mean of its two cells, for the schemes
        other than ``"lattice"``). Values of 0.4 to 1 are common. None
        (default): the scalar keeps its ``diffusivity`` alone, also with
        ``smagorinsky``. Not with the adjoint, :meth:`nusselt` and
        :meth:`add_phase_field`.

        finer: 2 or 4 puts the scalar on cells that many times finer in each
        direction than those of the flow, with ``scheme="weno5"``: for salt,
        whose layers are much thinner than those of heat and momentum. The
        flow, the other scalars and the output get the mean over the finer
        cells, ice the values beside it. Both grids move the same mass, so a
        constant stays constant and the total is kept, to round-off.
        :meth:`scalar` with ``finer=True`` gives the values on the finer
        cells. It needs walls, free-slip or periodic sides, no ``bounds`` and
        no ``turbulent_prandtl``; all scalars with ``finer`` have the same one.
        Method: docs/algorithms/fine_scalar.md.
        Guide: docs/scalar-porous-guide.md.
        """
        scheme, bounds = scheme_name(scheme), scalar_bounds(scheme, bounds)
        _check_finer(finer, scheme, bounds, turbulent_prandtl)
        _combinations.adding(self, "scalars", *["fv"] * (scheme != "lattice"), *["finer"] * (finer != 1))
        i = self._c.add_scalar(float(diffusivity), scheme, _prandtl(turbulent_prandtl), int(finer))
        if finer != 1:
            self._in_use.add("finer")
        if scheme != "lattice":
            self._weno_scalars = {*getattr(self, "_weno_scalars", ()), i}  # for lf.check
        if bounds:
            self._c.set_scalar_bounds(i, *bounds)
        if expansion != 0.0 or reference != 0.0:
            self.set_buoyancy(i, expansion, reference)
        return i

    def set_buoyancy(self, i: int, expansion: float, reference: float = 0.0) -> None:
        """Change how scalar ``i`` acts on the flow (see :meth:`add_scalar`)."""
        self._c.set_buoyancy(int(i), _finite(expansion, "the expansion coefficient"),
                             _finite(reference, "the reference value"))
        self._reference_runs = {}
        self._references = {**getattr(self, "_references", {}), int(i): float(reference)}  # for lf.check
        if self.dim == 3 and expansion != 0.0:
            _experimental("Buoyant convection in 3D")

    num_scalars = property(lambda self: self._c.num_scalars)

    def scalar_diffusivity(self, i: int = 0) -> float:
        return self._c.scalar_diffusivity(int(i))

    def set_scalar(self, values, i: int = 0) -> None:
        """Set scalar ``i``: a number, or an array of shape ``shape``; for a scalar with ``finer``
        also one with ``finer`` times as many values along each axis."""
        def change():
            if _np.isscalar(values):
                self._c.set_scalar_uniform(_finite(values, "the value of a scalar"), int(i))
                return
            v = _np.asarray(values, dtype=_np.float64)
            if v.shape not in (self.shape, self._finer_shape(i)):
                raise ValueError(f"scalar field must have shape {self.shape}, got {v.shape}")
            _finite_in_fluid(self, v, "the scalar field")
            self._c.set_scalar(_np.ascontiguousarray(v).ravel(), int(i))
        if self._force_formula is not None or self._buoyancy_fields:  # a force that can read the scalar
            self._keep_start(change)
        else:
            change()

    def _finer_shape(self, i):
        return tuple(self._c.scalar_finer(int(i)) * n for n in self.shape)

    def scalar(self, i: int = 0, finer: bool = False) -> _np.ndarray:
        """Scalar ``i``, shape ``shape`` (boundary cells show their boundary value). ``finer=True``: on
        its own cells, for a scalar with ``finer`` (:meth:`add_scalar`), ``finer`` times as many along
        each axis; in boundary cells the last value there."""
        if finer:
            return self._c.finer_scalar(int(i)).reshape(self._finer_shape(i))
        return self._c.scalar(int(i)).reshape(self.shape)

    def add_ice(self, share, temperature: int = 0, *, latent_heat: float, melting_point: float = 0.0,
                conductivity: float = 1.0, heat_capacity: float = 1.0, salt: int | None = None,
                melting_slope: float = 0.0) -> None:
        """Ice that melts and freezes, as :meth:`Simulation.add_ice`, here in lattice units.

        share: the share of ice in each cell at the start, 0 to 1, shape ``shape``.
        temperature: the number of the scalar that is the temperature.
        latent_heat: heat to melt over the heat capacity of the water, in units of the temperature.
        melting_point: temperature at which ice melts and water freezes.
        conductivity, heat_capacity: of the ice over those of the water.
        salt: the number of the scalar that is the salinity; None: fresh water.
        melting_slope: the melting point is ``melting_point - melting_slope * salinity``."""
        _combinations.adding(self, "ice")
        self._c.add_ice(int(temperature), _np.asarray(share, dtype=_np.float64).ravel(), float(latent_heat),
                        float(melting_point), float(conductivity), float(heat_capacity),
                        -1 if salt is None else int(salt), float(melting_slope))
        self._in_use.add("ice")

    def add_flat_ice(self, id: int, temperature: int = 0, *, latent_heat: float, melting_point: float = 0.0,
                     conductivity: float = 1.0, heat_capacity: float = 1.0, salt: int | None = None,
                     melting_slope: float = 0.0) -> None:
        """Flat ice at the wall ``id`` of :meth:`add_boundary`, as :meth:`Simulation.add_ice` with the name of a
        face, here in lattice units.

        id: of a wall at rest, with no value or flux for the two scalars; one call per wall.
        temperature: the number of the scalar that is the temperature.
        latent_heat: heat to melt over the heat capacity of the water, in units of the temperature.
        melting_point: temperature at which ice melts and water freezes.
        conductivity, heat_capacity: must stay 1, no heat goes into the ice.
        salt: the number of the scalar that is the salinity; None: fresh water.
        melting_slope: the melting point is ``melting_point - melting_slope * salinity``."""
        _combinations.adding(self, "flat_ice")
        self._c.add_flat_ice(int(id), int(temperature), float(latent_heat), float(melting_point), float(conductivity),
                             float(heat_capacity), -1 if salt is None else int(salt), float(melting_slope))
        self._in_use.add("flat_ice")

    def melting_rate(self, id: int) -> _np.ndarray:
        """How fast the flat ice at wall ``id`` (:meth:`add_flat_ice`) melts now (mean over the last steps, as
        :meth:`scalar_flux`), in cells per step, negative where water freezes: shape ``shape``, 0 in the cells that are not beside it."""
        return self._c.melting_rate(int(id)).reshape(self.shape)

    def liquid_fraction(self) -> _np.ndarray:
        """The share of water in each cell, shape ``shape``: 1 water, 0 ice (:meth:`add_ice`)."""
        return self._c.liquid_fraction().reshape(self.shape)

    def total_scalar(self, i: int = 0) -> float:
        """Sum of scalar ``i`` over the fluid cells; of rho C with a finite-volume scheme."""
        return self._c.total_scalar(int(i))

    def set_scalar_diffusivity(self, i: int, diffusivity: float) -> None:
        """Change the diffusivity of scalar ``i`` between runs."""
        self._c.set_scalar_diffusivity(int(i), float(diffusivity))
        self._reference_runs = {}

    # ---- scalar source terms and sponge layers ----------------------------
    def set_scalar_source(self, i: int = 0, rate: float = 0.0, velocity=(0.0, 0.0, 0.0),
                          field=None) -> None:
        """Source term of scalar ``i``: dC/dt + div(C u) = D lap C + Q with

            Q = rate + velocity . (rho u) + field(x)

        per time step, in lattice units. rate: a number. velocity: a vector
        g; the term g . (rho u) is the effect of a uniform background gradient
        taken out of the scalar: with C = Cb + C' and grad Cb = G, C' has
        ``velocity=-G`` (rho u is the mass flux that advects the scalar; rho is
        1 up to O(Ma^2)). field: an array of shape ``shape``, or None.

        Second order in time. Replaces the source set before; the defaults
        remove it. The value of the scalar does not jump when the source
        changes. Not stored in a checkpoint: set it again before
        :meth:`load_checkpoint`.
        """
        f = _np.zeros(0)
        if field is not None:
            f = _np.asarray(field, dtype=_np.float64)
            if f.shape != self.shape:
                raise ValueError(f"source field must have shape {self.shape}, got {f.shape}")
            _finite_in_fluid(self, f, "the source field")
            f = _np.ascontiguousarray(f).ravel()
        on = bool(rate) or any(_vec3(velocity, self.dim)) or bool(f.any())
        _combinations.adding(self, *["source"] * on)
        self._c.set_scalar_source(int(i), _finite(rate, "the source rate"), _vec3(velocity, self.dim), f)
        self._sources[int(i)] = on
        self._note_source(int(i))

    def _set_source_rate(self, i: int, rate: float) -> None:
        """Change ``rate`` of the source of scalar ``i`` alone; its velocity term and its field stay."""
        self._c.set_scalar_source_rate(int(i), _finite(rate, "the source rate"))

    def set_reaction(self, i: int, reaction) -> None:
        """Reaction of scalar ``i``: a source that follows from the scalars in each cell,

            dC_i/dt + div(C_i u) = D lap C_i + R(C_0, C_1, ..., x, y, z)

        per time step, in lattice units. :meth:`Simulation.set_reaction` takes names and SI units.

        reaction: a function whose arguments are the scalars ``c0`` to ``c3`` (by number) and the cell
        index ``x``, ``y``, ``z``, e.g. ``lambda c0: 1e-3 * c0 * (1 - c0)``; a law of
        ``lattiflow.reactions``; or None to remove the reaction. What a function can use and what is
        not possible: see :meth:`Simulation.set_reaction`. It is added to the source of
        :meth:`set_scalar_source`.
        """
        def index(j):
            j = int(j[1:]) if isinstance(j, str) and j[:1] == "c" and j[1:].isdigit() else j
            if isinstance(j, (str, bool)) or not 0 <= j < self.num_scalars:
                raise IndexError(f"there is no scalar {j!r}: this solver has {self.num_scalars}")
            return int(j)

        self._set_reaction(index(i), reaction, index, [f"c{k}" for k in range(self.num_scalars)],
                           {a: (0.0, 1.0) for a in "xyz"[:self.dim]}, 1.0)

    def _set_reaction(self, i, reaction, index, names, axes, dt):
        from .reactions import record
        _combinations.adding(self, *["reaction"] * (reaction is not None))
        op, value = ([], []) if reaction is None else record(reaction, i, index, names, axes, dt)
        self._c.set_reaction(i, op, value)
        self._reactions.pop(i, None)
        if reaction is not None:
            self._reactions[i] = reaction
        self._reaction_seen = False

    def set_viscosity(self, viscosity, lowest: float | None = None, highest: float | None = None) -> None:
        """Viscosity of each cell from a formula, in lattice units. :meth:`Simulation.set_viscosity`
        takes names and SI units and has the details.

        viscosity: a function whose arguments are the cell index ``x``, ``y``, ``z``, the scalars
        ``c0`` to ``c3`` and ``shear_rate`` (per time step), e.g.
        ``lambda shear_rate: 0.02 + 0.1 / (1 + 50 * shear_rate)``; None goes back to the viscosity of
        ``tau``. lowest, highest: limits, by default 1/600 (tau = 0.505) and 1/2 (tau = 2).
        """
        def index(j):
            return int(j[1:])

        self._set_viscosity(viscosity, lowest, highest, index, [f"c{k}" for k in range(self.num_scalars)],
                            {a: (0.0, 1.0) for a in "xyz"[:self.dim]}, 1.0, 1.0)

    def _set_viscosity(self, viscosity, lowest, highest, index, names, axes, factor, dt, top=0.5):
        from .reactions import record
        nu = self.viscosity
        low = min(1 / 600, nu) if lowest is None else float(lowest) * factor
        high = max(top, nu) if highest is None else float(highest) * factor
        _combinations.adding(self, *["viscosity"] * (viscosity is not None))
        op, value = ([], []) if viscosity is None else record(
            viscosity, None, index, names, axes, factor, "viscosity", {"shear_rate": ("ShearRate", 1.0 / dt)})
        self._c.set_viscosity(op, value, low, high)
        self._reference_runs = {}
        self._viscosity, self._viscosity_limits = viscosity, (low / factor, high / factor)
        self._viscosity_note = None if viscosity is None or None not in (lowest, highest) else (
            lowest is None, highest is None, low / factor, high / factor)

    def viscosity_field(self) -> _np.ndarray:
        """Viscosity of each cell now (lattice units), shape ``shape``: that of :meth:`set_viscosity`,
        or one value everywhere."""
        return self._c.viscosity_field().reshape(self.shape)

    def _check_viscosity(self):
        """One warning when the formula leaves limits that the user did not give."""
        n = self._c.viscosity_limited()
        if n == 0:
            return
        low, high = self._viscosity_note[2:]
        self._viscosity_note = None
        _warnings.warn(
            f"set_viscosity: in {n} of {self.num_fluid_cells} cells the formula is outside the limits "
            f"{low:.3g} to {high:.3g}, where the time step is safe; the limit is used there. Give lowest= "
            "and highest= to choose the limits, or change the time step or the cell size", stacklevel=4)

    def set_sponge(self, rate, velocity=(0.0, 0.0, 0.0), scalars=None) -> None:
        """Sponge (relaxation) layer: where ``rate`` > 0 the flow and the
        chosen scalars are relaxed towards targets,

            F = -rate rho (u - velocity),    Q_i = -rate (C_i - scalars[i]).

        rate: array of shape ``shape``, per time step, 0 <= rate < 2 (0 = no
        sponge in that cell); :func:`sponge_ramp` builds the usual layers.
        ``None`` removes the sponge.
        velocity: the target velocity, a vector, or a profile as an array of
        shape ``(dim, *shape)`` (the layout of :meth:`velocity`).
        scalars: one entry per scalar: a number, a profile of shape ``shape``,
        or None for a scalar that is not relaxed. Default: no scalar is relaxed.
        For a drag in the equations themselves use :meth:`set_drag`.

        The force is solved together with the velocity it depends on (not
        lagged), so every rate below 2 is stable; a difference to the target
        shrinks by (1 - rate/2) / (1 + rate/2) per step, which is exp(-rate t)
        with a relative error rate^2 / 12 in the rate. Adds to the body force,
        buoyancy and porous drag. Not stored in a checkpoint. Not with moving
        (IBM) bodies, a phase field or the adjoint; ``lattiflow.ecs`` takes a
        sponge that relaxes no scalar.

        In 3D it can be used together with :meth:`set_rotation` (one vector
        or one per plane): the two forces are solved together with the
        velocity, ``F = -rate rho (u - velocity) - rho f x u``, and the
        target belongs to the sponge alone. Not with :meth:`set_drag`, and in
        2D not with :meth:`set_rotation`.
        """
        empty = _np.zeros(0)
        if rate is None:
            if self._sponge_args is not None:
                self._apply_damping(None, self._drag, self._rotation)
            self._sponge = False
            return
        r = _np.asarray(rate, dtype=_np.float64)
        if r.shape != self.shape:
            raise ValueError(f"sponge rate must have shape {self.shape}, got {r.shape}")
        u, uf = _np.asarray(velocity, dtype=_np.float64), empty
        if u.ndim > 1:
            if u.shape != (self.dim,) + self.shape:
                raise ValueError(f"a target velocity profile must have shape "
                                 f"{(self.dim,) + self.shape}, got {u.shape}")
            u, uf = (0.0,) * self.dim, u.flatten()
        if scalars is None:
            scalars = []
        elif _np.isscalar(scalars):
            scalars = [scalars]
        if len(scalars) > self.num_scalars:
            raise ValueError(f"scalars needs one entry per scalar: got {len(scalars)} entries, "
                             f"the solver has {self.num_scalars} scalars")
        values, with_field, fields = [], [], []
        for i, t in enumerate(scalars):
            if t is None or _np.isscalar(t):
                values.append(float("nan") if t is None else float(t))
                continue
            t = _np.asarray(t, dtype=_np.float64)
            if t.shape != self.shape:
                raise ValueError(f"the target profile of scalar {i} must have shape {self.shape}, "
                                 f"got {t.shape}")
            values.append(float("nan"))
            with_field.append(i)
            fields.append(t.ravel())
        self._apply_damping((r.flatten(), _vec3(u, self.dim), uf, values, with_field,
                             _np.concatenate(fields) if fields else empty),
                            self._drag, self._rotation)
        self._sponge = bool(r.any()) and any(t is not None for t in scalars)

    def set_drag(self, rate) -> None:
        """Drag on the velocity in every cell, one rate per component:

            F_a = -rate[a] rho u_a.

        rate: one number per axis (or one for all), per time step, 0 <=
        rate < 2; ``None`` removes it. ``(Q nu / H^2, 0)`` is the magnetic
        force on a conducting fluid in a strong field along y in 2D (the
        quasi-static limit, Q the Chandrasekhar number for the length H).

        The force is solved together with the velocity it depends on, so it is
        stable at every rate below 2. Can be used with :meth:`set_rotation`, not
        with :meth:`set_sponge`. Set it before the initial state. Not stored in
        a checkpoint. Not with moving (IBM) bodies, a phase field or the adjoint;
        with porous zones only with the same rate for every component.
        """
        self._apply_damping(self._sponge_args,
                            None if rate is None else _drag_rates(rate, self.dim), self._rotation)

    def set_rotation(self, f) -> None:
        """Coriolis force in every cell of a frame that rotates:

            F = -rho f x u.

        f: the Coriolis parameter, twice the rotation rate, per time step:
        one number for a rotation about z (2D and 3D; F = rho f (u_y, -u_x)),
        or in 3D the vector ``(f_x, f_y, f_z)``. Each component below 2 in
        size, may be negative; ``None`` removes it. The centrifugal force is
        left to the pressure.

        In 3D also an array of shape ``(shape[2], 3)``: one vector per plane
        of the z axis, for a rotation that changes with z in size and
        direction, or a function ``f(z)`` of the height of the cell centres
        that returns such an array. The vortex force of a Stokes drift u_s(z) is the one of
        ``f = (dv_s/dz, -du_s/dz, 0)``
        (:meth:`Simulation.set_stokes_drift` sets it). With the same vector
        in every plane the result is the same as with one vector to
        round-off. Not with :meth:`set_drag`.

        The force is solved together with the velocity, so it does no work and
        is stable: it turns u by the angle 2 atan(f / 2) per step and keeps
        its size. In 2D an incompressible flow between walls or in a periodic
        box does not feel a constant f (the pressure balances it). Can be used
        with :meth:`set_drag` (one vector only), and in 3D with
        :meth:`set_sponge`; not with both. Set it before the initial state.
        Not stored in a checkpoint. Not with moving (IBM) bodies, porous
        zones, a phase field or the adjoint.
        """
        if callable(f) and self.dim == 3:   # a function of the height of the planes' centres
            f = f(_np.arange(self.shape[2]) + 0.5)
        if f is not None and _np.ndim(f) == 2:
            v = _np.array(f, dtype=_np.float64)
            if self.dim != 3:
                raise NotImplementedError("a rotation per plane of the z axis needs a 3D solver")
            if v.shape != (self.shape[2], 3) or not _np.isfinite(v).all():
                raise ValueError(f"a rotation per plane must be finite and have shape "
                                 f"{(self.shape[2], 3)}, one vector per plane of the z axis, "
                                 f"got shape {v.shape}")
            self._apply_damping(self._sponge_args, self._drag, v)
            return
        self._apply_damping(self._sponge_args, self._drag,
                            None if f is None else _rotation_vector(f, self.dim))

    def _apply_damping(self, sponge, drag, rotation) -> None:
        """Passes the sponge layer (the arguments of the C++ set_sponge up to the scalar
        fields, or None), the drag and the rotation to the solver. A rotation per plane, and a
        sponge together with any rotation (3D), go through the rotation per plane of the C++
        solver; the rest through its sponge, as before. Raises before anything is changed."""
        if drag is not None and not drag.any():
            drag = None
        if _np.ndim(rotation) == 1 and not rotation.any():
            rotation = None
        if sponge is self._sponge_args and drag is self._drag and rotation is self._rotation:
            return
        empty = _np.zeros(0)
        planes = rotation if _np.ndim(rotation) == 2 else None
        on = {"sponge": sponge is not None, "drag": drag is not None, "rotation": rotation is not None,
              "drag_per_axis": drag is not None and _np.ptp(drag[:self.dim]) > 0, "planes": planes is not None}
        _combinations.adding(self, *[k for k, v in on.items() if v], instead=_combinations.LAYER)
        if sponge is not None and rotation is not None:
            if planes is None:
                planes = _np.tile(rotation, (self.shape[2], 1))
        if planes is not None:
            if _np.abs(planes).max() >= 2.0:
                raise ValueError(f"a Coriolis parameter must be below 2 per time step, got "
                                 f"{_np.abs(planes).max():g}; use a smaller time step")
            self._c.set_sponge(*(sponge or (empty, [0.0] * 3, empty, [], [], empty)),
                               [1.0] * 3, [0.0] * 3)
            self._c.set_rotation_profile(_np.ascontiguousarray(planes).ravel())
        else:
            rate, directions, rotation_part = _damping_parts(drag, rotation, self.dim)
            if rate >= 2.0:
                raise ValueError(f"a drag rate or Coriolis parameter must be below 2 per "
                                 f"time step, got {rate:g}; use a smaller time step")
            if self._planes:
                self._c.set_rotation_profile(empty)
            if sponge is not None:
                self._c.set_sponge(*sponge, [1.0] * 3, [0.0] * 3)
            elif rate == 0.0:
                self._c.set_sponge(empty, [0.0] * 3, empty, [], [], empty, [1.0] * 3, [0.0] * 3)
            else:
                self._c.set_sponge(_np.full(int(_np.prod(self.shape)), rate), [0.0] * 3, empty,
                                   [], [], empty, directions, rotation_part)
        self._sponge_args, self._drag, self._rotation = sponge, drag, rotation
        self._planes = planes is not None
        self._reference_runs = {}

    # ---- two-phase flow (phase field) ---------------------------------------
    def add_phase_field(self, rho_light: float, rho_heavy: float, nu_light: float,
                        nu_heavy: float, sigma: float, width: float = 4.0,
                        mobility: float = 0.02, scheme="lattice") -> None:
        """Switch to two immiscible fluids tracked by a phase field ``phi``
        (0 = light fluid, 1 = heavy fluid), docs/methods.md §18.

        The interface follows the conservative Allen-Cahn equation (Geier et
        al. 2015; Fakhari et al. 2017); the flow is incompressible with a
        velocity-based lattice Boltzmann model that is stable at large density
        ratios (Fakhari et al. 2017). Density and dynamic viscosity (rho nu)
        vary linearly with ``phi``; surface tension is the force ``mu_phi grad phi``.

        rho_light, rho_heavy: densities; nu_light, nu_heavy: kinematic
        viscosities; sigma: surface tension; width: interface width W in
        cells (3 - 5); mobility: M of the Allen-Cahn equation. Lattice units.

        scheme: how the phase is moved. ``"lattice"`` (default), by populations
        of its own; ``"weno5"``, by finite volumes, for the same equation: it
        needs 26 values per cell in place of 41 in 2D (47 of 81 in 3D), keeps
        the amount of each fluid to round-off and ``phi`` between 0 and 1 at a
        small mobility too, and takes more time per step. It needs a mobility
        below 0.375 (D3Q27: 0.346). The first call chooses it.

        Call after the geometry is set, then :meth:`set_phase`. Afterwards
        :meth:`density` is ``rho(phi)``, :meth:`velocity` the fluid velocity,
        :meth:`pressure` the hydrodynamic pressure. :attr:`gravity` gives the
        force ``rho(phi) g`` and :attr:`body_force` adds a uniform force (e.g.
        ``-rho_mean g`` for a periodic direction). The interface meets a wall
        (also a moving one) at the ``contact_angle`` of :meth:`add_boundary`,
        default 90 degrees. Not combinable with scalars, porous
        zones, pressure boundaries, immersed or interpolated bodies, LES or
        probes. Calling it again changes the parameters and keeps the state.

        Example (a 2D droplet)::

            sim = lf.Solver(lattice="D2Q9", shape=(128, 128))
            sim.add_phase_field(1.0, 1000.0, 0.1, 0.1, sigma=1e-3, width=4, mobility=0.02)
            x, y = np.meshgrid(np.arange(128) + 0.5, np.arange(128) + 0.5, indexing="ij")
            r = np.hypot(x - 64, y - 64)
            sim.set_phase(0.5 - 0.5 * np.tanh(2 * (r - 25) / 4))
            sim.run(10000)
            p = sim.pressure()
        """
        _combinations.adding(self, "two_fluids")
        self._c.add_phase_field(float(rho_light), float(rho_heavy), float(nu_light),
                                float(nu_heavy), float(sigma), float(width), float(mobility),
                                scheme_name(scheme))

    has_phase_field = property(lambda self: self._c.has_phase_field,
                               doc="True after :meth:`add_phase_field`.")

    def set_phase(self, phi, pressure=None) -> None:
        """Set the order parameter ``phi`` (array of shape ``shape``, 0 light,
        1 heavy; a smooth tanh profile of width W is best). The fluid starts
        at rest with the pressure ``pressure`` (shape ``shape``; None: p = 0);
        the time-step counter is reset.

        With gravity, start from the hydrostatic pressure: from p = 0 the
        fluid first sloshes in sound waves (period: twice the domain height
        over c_s = 0.577), which the light fluid hardly damps. For layers
        stacked along y, ``p = g_y * cumsum(rho, axis=1)`` with
        ``rho = rho_light + phi * (rho_heavy - rho_light)`` is close enough.
        Subtract its value at the interface: the errors of the method grow
        with the size of p there, and at a density ratio of 1000 a large one
        gives a wrong flow. :meth:`Simulation.set_phase
        <lattiflow.units.Simulation.set_phase>` computes a better start
        pressure by itself, with surface tension."""
        v = _np.asarray(phi, dtype=_np.float64)
        if v.shape != self.shape:
            raise ValueError(f"phase field must have shape {self.shape}, got {v.shape}")
        p = _np.zeros(0) if pressure is None else _np.asarray(pressure, dtype=_np.float64)
        if pressure is not None and p.shape != self.shape:
            raise ValueError(f"pressure must have shape {self.shape}, got {p.shape}")
        self._c.set_phase(_np.ascontiguousarray(v).ravel(), _np.ascontiguousarray(p).ravel())

    def phase(self) -> _np.ndarray:
        """Order parameter ``phi``, shape ``shape`` (0 on boundary cells)."""
        return self._c.phase().reshape(self.shape)

    def pressure(self) -> _np.ndarray:
        """Hydrodynamic pressure, shape ``shape``. Two-phase: p of the
        velocity-based model (0 on boundary cells); single-phase: rho / 3."""
        return self._c.pressure().reshape(self.shape)

    # ---- full state (used by lattiflow.ecs) ---------------------------------
    def populations(self, field: int = -1) -> _np.ndarray:
        """Populations entering the next step, shape ``(*shape, q)``: ``field=-1``
        the flow, ``field=s`` scalar ``s``. A copy, in double precision. With a
        reference state (:meth:`set_reference`): their difference from it."""
        p = self._c.populations(int(field))
        p = p.reshape(*self.shape, p.size // self.num_cells)
        if self._reference and int(field) in self._reference:
            p -= self._reference_now()[int(field)]
        return p

    def set_populations(self, values, field: int = -1) -> None:
        """Set the populations of the flow (``field=-1``) or of scalar ``field``,
        shape ``(*shape, q)``. Setting all of them restores a state saved with
        :meth:`populations` (in double precision, to round-off). With a
        reference state (:meth:`set_reference`) ``values`` is the difference
        from it; set every field that has a reference."""
        v = _np.ascontiguousarray(values, dtype=_np.float64)
        if v.shape[:-1] != self.shape:
            raise ValueError(f"the populations must have shape {self.shape + ('q',)}, got {v.shape}")
        if self._reference and int(field) in self._reference:
            v = v + self._reference[int(field)]
            self._reference_age = 0
        self._c.set_populations(v.ravel(), int(field))

    # ---- reference state: populations as differences from a base flow ----------
    _reference = None      # field -> reference populations f_ref (set_reference), or None
    _reference_age = 0     # time steps since the populations were set
    _reference_runs = None  # age k -> {field: F^k(f_ref)}
    _reference_tolerance = 1e-8

    def set_reference(self, populations=None, field: int = -1, tolerance: float = 1e-8) -> None:
        """Reference state of the flow (``field=-1``) or of scalar ``field``:
        from now on :meth:`populations` returns and :meth:`set_populations`
        takes the difference h = f - f_ref from these populations (shape
        ``(*shape, q)``, e.g. what :meth:`populations` returned before). Give
        one for the flow and for every scalar.

        The solver itself keeps and advances the full populations f. After k
        time steps from a state set with :meth:`set_populations`,
        :meth:`populations` returns ``F^k(f_ref + h) - F^k(f_ref)``: the
        reference is advanced by the same k steps (once per k; the result is
        kept), so that h = 0 stays exactly 0, also where round-off keeps a
        converged f_ref from being stationary to the last bit. The reference
        must be a steady state of the solver as it is set up: if it changes
        by more than ``tolerance`` times its largest population over the k
        steps, a ``RuntimeError`` says so. Set the reference again after a
        change of the equations (viscosity, forces, boundaries).

        Every other method (density, velocity, forces, VTK output,
        checkpoints, the tangent and the adjoint) is unchanged and works on
        the total flow; a checkpoint file holds f and not the reference. The
        step counter also counts the steps of the reference.

        Meant for ``lattiflow.ecs`` on the fluctuations about a base flow:
        with the base flow as reference, the state of ``ecs.FlowMap`` is the
        fluctuation and the base flow is the state 0. Take the converged
        base flow of the solver (its populations), not the equilibrium
        distribution of its velocity: a sheared flow has a non-equilibrium
        part. Set the reference before the FlowMap is made.

        ``set_reference(None)`` removes the reference of every field. Not on
        a refined grid."""
        self._reference_runs, self._reference_age = {}, 0
        if populations is None:
            self._reference = None
            return
        v = _np.array(populations, dtype=_np.float64)
        q = self._c.populations(int(field)).size // self.num_cells
        if v.shape != self.shape + (q,):
            raise ValueError(f"the reference must have shape {self.shape + (q,)}, got {v.shape}")
        self._reference = {**(self._reference or {}), int(field): v}
        self._reference_tolerance = float(tolerance)

    def _reference_now(self):
        """F^k(f_ref) for the k steps since the populations were set."""
        k = self._reference_age
        if k == 0:
            return self._reference
        if k not in self._reference_runs:
            fields = range(-1, self.num_scalars)
            if any(f not in self._reference for f in fields):
                raise ValueError("set_reference: give a reference for the flow and for every scalar")
            now = {f: self._c.populations(f) for f in fields}
            for f in fields:
                self._c.set_populations(self._reference[f].ravel(), f)
            _run_steps(self, k)
            after = {f: self._c.populations(f).reshape(self._reference[f].shape) for f in fields}
            for f in fields:
                self._c.set_populations(now[f], f)
            size = max(float(_np.abs(v).max()) for v in self._reference.values())
            drift = max(float(_np.abs(after[f] - self._reference[f]).max()) for f in fields)
            if not drift <= self._reference_tolerance * size:
                raise RuntimeError(
                    f"the reference state is not steady: over {k} time steps its populations change "
                    f"by {drift:.3g} (largest population {size:.3g}). Bring the solver to the base "
                    f"flow before set_reference, and set it again after a change of the equations")
            self._reference_runs[k] = after
        return self._reference_runs[k]

    def scalar_scheme(self, i: int = 0) -> str:
        """Name of the scheme of scalar ``i`` (:meth:`add_scalar` takes it too): ``"lattice"``,
        ``"weno5"``, or for the other :class:`lattiflow.FiniteVolume` schemes ``"fv"`` (MUSCL with the
        limiter of van Albada), ``"fv-minmod"``, ``"fv-upwind3"``, ``"fv-upwind1"`` and
        ``"fv-centered2"``."""
        return self._c.scalar_scheme(int(i))

    def fv_state(self, i: int = 0) -> _np.ndarray:
        """State of scalar ``i`` with a finite-volume scheme, which has no
        populations: shape ``(2, *shape)``, its values now and its values one
        window ago. :meth:`run` extrapolates the buoyancy of the next window
        from the two; both are the same if no window ran since
        :meth:`set_scalar`. With :attr:`fv_last_window`, the steps of that
        window, this is all that the solver carries of the scalar from one
        :meth:`run` to the next. Boundary cells show their boundary value.
        A copy, in double precision."""
        return self._c.fv_state(int(i)).reshape((2,) + self.shape)

    def set_fv_state(self, values, i: int = 0) -> None:
        """Set the state of finite-volume scalar ``i``: ``values`` of shape
        ``(2, *shape)`` as :meth:`fv_state` returns them (boundary cells are
        ignored). With :attr:`fv_last_window` and :meth:`set_populations` of
        the flow and of every lattice scalar it restores a state (in double
        precision, to round-off): with a fixed :attr:`fv_window` the next
        :meth:`run` is then the same as the first time."""
        v = _np.ascontiguousarray(values, dtype=_np.float64)
        if v.shape != (2,) + self.shape:
            raise ValueError(f"the state must have shape {(2,) + self.shape}, got {v.shape}")
        self._c.set_fv_state(v.ravel(), int(i))

    @property
    def fv_last_window(self) -> int:
        """Steps of the last window of the finite-volume scalars (1 before the first
        run): the time between the two sets of values of :meth:`fv_state`,
        one number for all of them. Set it together with
        :meth:`set_fv_state` to restore a state."""
        return self._c.fv_last_window

    @fv_last_window.setter
    def fv_last_window(self, steps: int) -> None:
        self._c.fv_last_window = int(steps)

    @property
    def fv_window(self) -> int:
        """Steps m of a window of the finite-volume scalars, which :meth:`run` advances
        once per window. 0 (default): chosen at the start of every window from
        the fastest cell (:meth:`add_scalar`). m > 0 fixes it:
        ``run(n)`` makes whole windows of m steps and one shorter window for
        the steps left, so it is the same function of the state at every call;
        :class:`lattiflow.ecs.FlowMap` sets it. A fixed window is not adapted
        to the flow: keep m times the sum over the axes of the largest
        ``|rho u|`` at about 0.5 or below (``fv_adaptive_window(margin=True)``).
        A scheme that keeps the bounds (``"fv"``) takes a window that is too long
        for the flow in several steps; ``FlowMap`` raises an error then.
        :meth:`run` raises if m is above ``1 / (4 dim diffusivity)`` of a
        finite-volume scalar."""
        return self._c.fv_window

    @fv_window.setter
    def fv_window(self, steps: int) -> None:
        self._c.fv_window = int(steps)

    def fv_adaptive_window(self, margin: bool = False) -> int:
        """The window (steps) that :meth:`run` would choose now for the finite-volume
        scalars with ``fv_window = 0``: from the fastest cell of the present
        flow, the diffusivities and the sponge layer (:meth:`add_scalar`).
        ``margin=True``: a shorter one, to be kept while the flow changes
        (``s.fv_window = s.fv_adaptive_window(margin=True)``), with the
        largest ``|rho u|`` of each axis wherever it occurs."""
        return self._c.fv_adaptive_window(bool(margin))

    def set_tau(self, tau: float) -> None:
        """Change the relaxation time (viscosity) between runs."""
        self._c.set_tau(float(tau))
        self._reference_runs = {}  # the steps of the reference again, with the new equations

    # ---- checkpoint and restart (docs/algorithms/checkpoint.md) -------------
    def save_checkpoint(self, path) -> None:
        """Write everything that changes in time to the binary file ``path``:
        the time step, the populations of the flow, the scalars and the phase
        field, the force of the last step, immersed bodies and running
        averages. The setup (boundaries, geometry, bodies, forces) is not in
        the file. (The C++ solver with MPI on more than one rank also writes
        ``path + ".rank<r>"`` on every rank; this Python module has no MPI.)"""
        self._c.save_checkpoint(str(path))

    def load_checkpoint(self, path) -> None:
        """Continue the run that wrote ``path`` with :meth:`save_checkpoint`.
        Build the solver with the same script as before (grid, boundaries,
        geometry, bodies, scalars, forces), then call this in place of the
        initial condition: the run continues exactly as it would have (bit for
        bit on the same build and device). Raises ``RuntimeError`` that names
        what differs if the file does not fit the solver (lattice, grid size,
        precision, ...). The file holds raw numbers in the solver's precision.
        If it holds no running averages, those of this solver keep their
        settings and start again from zero samples. A warning says when the
        viscosity in lattice units is not that of the run that wrote the file
        (another viscosity, or another time step of ``Simulation``)."""
        _load_checkpoint(self, path)

    # ---- adjoint and design sensitivities (docs/algorithms/adjoint.md) ------
    def set_brinkman(self, alpha) -> None:
        """Brinkman field ``alpha >= 0``, shape ``shape`` (lattice units): a drag
        ``-alpha rho u`` on the fluid, implicit as in Guo & Zhao (2002); 0 is
        fluid, large values solid. The design variable of the adjoint. Once set,
        :meth:`run` uses the Brinkman step (BGK or TRT, walls, velocity and
        pressure boundaries, a body force, scalars with buoyancy; no IBM or
        porous zones)."""
        a = _np.asarray(alpha, dtype=_np.float64)
        if a.shape != self.shape:
            raise ValueError(f"alpha must have shape {self.shape}, got {a.shape}")
        _combinations.adding(self, "brinkman")
        self._c.set_brinkman(_np.ascontiguousarray(a).ravel())
        self._in_use.add("brinkman")
        self._reference_runs = {}

    def brinkman(self) -> _np.ndarray:
        """The Brinkman field, shape ``shape`` (zeros if never set)."""
        return self._c.brinkman().reshape(self.shape)

    def objective(self, objective) -> float:
        """J of the current state for a :class:`lattiflow.adjoint.Objective`."""
        return self._c.objective(*objective._args(self), *objective._scalar_args(self))

    def adjoint(self, objective, max_steps: int = 200000, tolerance: float = 1e-10,
                check_every: int = 100) -> dict:
        """Steady discrete adjoint around the current state, which should be a
        converged steady state. Returns a dict: ``objective`` (J), ``gradient``
        (dJ/dalpha, shape ``shape``), ``boundary_gradient`` (shape (256, 4):
        dJ/d(u_x, u_y, u_z, density) of each boundary id), ``steps``,
        ``residual``, ``converged`` and ``mass_mode`` (True when no pressure
        boundary fixes the mass; then density derivatives are not meaningful).
        With scalars also ``diffusivity_gradient`` (dJ/dD_s per cell, shape
        ``(num_scalars, *shape)``) and ``scalar_boundary_gradient`` (shape
        (256, 4): dJ/d of the scalar value of each boundary id and scalar)."""
        r = self._c.adjoint(*objective._args(self), int(max_steps), float(tolerance),
                            int(check_every), *objective._scalar_args(self))
        r["gradient"] = r["gradient"].reshape(self.shape)
        r["boundary_gradient"] = r["boundary_gradient"].reshape(256, 4)
        if self.num_scalars:
            r["diffusivity_gradient"] = r["diffusivity_gradient"].reshape(self.num_scalars, *self.shape)
            r["scalar_boundary_gradient"] = r["scalar_boundary_gradient"].reshape(256, 4)
        else:
            del r["diffusivity_gradient"], r["scalar_boundary_gradient"]
        return r

    def tangent_step(self, v, dalpha=None, dboundary=None, part: str = "step", scalars=None,
                     ddiffusivity=None, dscalar_boundary=None):
        """One step linearized at the current state (which is not changed):
        the change of the next populations for a change ``v`` of the
        populations (shape ``(*shape, q)``), ``dalpha`` of the Brinkman field
        and ``dboundary`` (256, 4) of the boundary values. ``part``: "step",
        "streaming" (streaming and boundaries) or "collision" (at the
        pre-collision populations of the state).

        With scalars (docs/adjoint-guide.md §14) also ``scalars`` (shape
        ``(num_scalars, *shape, qs)``, default zeros), ``ddiffusivity``
        ``(num_scalars, *shape)`` and ``dscalar_boundary`` (256, 4); the result
        is then ``(flow, scalars)``."""
        def flat(a):
            return _np.zeros(0) if a is None else _np.ascontiguousarray(a, dtype=_np.float64).ravel()
        v = flat(v)
        ns, n = self.num_scalars, self.num_cells
        if ns:
            hs = flat(scalars) if scalars is not None else _np.zeros(ns * n * (5 if self.dim == 2 else 7))
            v = _np.concatenate([v, hs])
        out = self._c.tangent_step(v, flat(dalpha), flat(dboundary), part, flat(ddiffusivity),
                                   flat(dscalar_boundary))
        if not ns:
            return out.reshape(*self.shape, out.size // n)
        return self._split_populations(out)

    def _split_populations(self, a):
        n, ns = self.num_cells, self.num_scalars
        qs = 5 if self.dim == 2 else 7
        q = a.size // n - ns * qs
        return (a[:n * q].reshape(*self.shape, q), a[n * q:].reshape(ns, *self.shape, qs))

    def adjoint_step(self, w, part: str = "step", scalars=None):
        """Transpose of :meth:`tangent_step`: returns ``(populations, alpha,
        boundary)``, the adjoints of the populations, of the Brinkman field and
        of the boundary values (256, 4) for an adjoint ``w`` of the output.
        With scalars, ``scalars`` is the adjoint of the scalar output (default
        zeros) and the result ``(populations, alpha, boundary, scalars,
        diffusivity, scalar_boundary)``."""
        w = _np.ascontiguousarray(w, dtype=_np.float64).ravel()
        ns, n = self.num_scalars, self.num_cells
        if ns:
            hs = (_np.zeros(ns * n * (5 if self.dim == 2 else 7)) if scalars is None
                  else _np.ascontiguousarray(scalars, dtype=_np.float64).ravel())
            w = _np.concatenate([w, hs])
        p, a, b, d, sb = self._c.adjoint_step(w, part)
        if not ns:
            return p.reshape(*self.shape, p.size // n), a.reshape(self.shape), b.reshape(256, 4)
        pf, ps = self._split_populations(p)
        return pf, a.reshape(self.shape), b.reshape(256, 4), ps, d.reshape(ns, *self.shape), sb.reshape(256, 4)

    def set_diffusivity_field(self, diffusivity, i: int = 0) -> None:
        """Diffusivity of scalar ``i`` per cell, shape ``shape`` (lattice units,
        > 0): the conduction design field of heat-transfer optimization
        (docs/adjoint-guide.md §14). It replaces the uniform diffusivity;
        :meth:`run` then uses the coupled step of the adjoint."""
        d = _np.asarray(diffusivity, dtype=_np.float64)
        if d.shape != self.shape:
            raise ValueError(f"diffusivity must have shape {self.shape}, got {d.shape}")
        self._c.set_diffusivity_field(_np.ascontiguousarray(d).ravel(), int(i))

    def diffusivity_field(self, i: int = 0) -> _np.ndarray:
        """Diffusivity of scalar ``i`` per cell (the uniform value if no field was set)."""
        return self._c.diffusivity_field(int(i)).reshape(self.shape)

    # ---- unsteady adjoint (docs/adjoint-guide.md §13) ------------------------
    def unsteady_adjoint(self, objective=None, steps: int = 1, average_from: int = 1,
                         average: bool = True, final=None, final_adjoint=None,
                         checkpoints: int = 20, gradient: bool = True) -> dict:
        """Gradient of an objective collected over ``steps`` = N time steps from
        the current state (which is not changed)::

            J = s * sum_{n=average_from}^{N} j(state n) + final(state N) + <final_adjoint, f*_N>

        ``objective`` (j) and ``final`` are :class:`lattiflow.adjoint.Objective`
        (``None``: none), evaluated as :meth:`objective` does after each step;
        s = 1/(N - average_from + 1) if ``average`` (a time average), else 1.
        ``final_adjoint``: a cotangent of the final populations, shape
        ``(*shape, q)``. ``checkpoints``: states kept in memory (binomial
        checkpointing; ``>= steps + 1`` keeps all, no recomputation).
        ``gradient=False`` computes J only.

        Returns a dict: ``objective`` (J), ``gradient`` (dJ/dalpha, shape
        ``shape``), ``boundary_gradient`` (256, 4), ``initial`` (dJ/d initial
        populations, shape ``(*shape, q)``), ``forward_steps`` (time steps run,
        recomputations included) and ``checkpoints`` (states stored)."""
        from .adjoint import Objective
        none = Objective()
        for ob in (objective, final):
            if ob is not None and (ob.scalar is not None or ob.scalar_flux is not None or ob.flux_id):
                raise ValueError(
                    "unsteady_adjoint: an objective with scalar terms (scalar, scalar_flux or a "
                    "boundary flux) is not supported: the unsteady adjoint covers the flow only. "
                    "Use Solver.adjoint (steady) for scalar objectives, or leave the scalar "
                    "terms out.")
        if self._timed or self._amplitudes:
            raise NotImplementedError("unsteady_adjoint does not update a force, a source or an "
                                      "inlet that depends on time")
        o = (objective or none)._args(self)
        f = (final or none)._args(self)
        w = _np.zeros(0) if final_adjoint is None else _np.ascontiguousarray(
            final_adjoint, dtype=_np.float64).ravel()
        r = self._c.unsteady_adjoint(*o, *f, w, int(steps), int(average_from), bool(average),
                                     int(checkpoints), bool(gradient))
        if gradient:
            r["gradient"] = r["gradient"].reshape(self.shape)
            r["boundary_gradient"] = r["boundary_gradient"].reshape(256, 4)
            r["initial"] = r["initial"].reshape(*self.shape, r["initial"].size // self.num_cells)
        return r

    def tangent_steps(self, v, steps: int, dalpha=None, dboundary=None) -> _np.ndarray:
        """The N-step tangent: the change of the populations after ``steps``
        steps from the current state (which is not changed) for a change ``v``
        of the populations (shape ``(*shape, q)``; boundary cells ignored),
        ``dalpha`` of the Brinkman field and ``dboundary`` (256, 4) of the
        boundary values. Exact (forward-mode differentiation of the step)."""
        v = _np.ascontiguousarray(v, dtype=_np.float64).ravel()
        da = _np.zeros(0) if dalpha is None else _np.ascontiguousarray(dalpha, dtype=_np.float64).ravel()
        db = _np.zeros(0) if dboundary is None else _np.ascontiguousarray(dboundary, dtype=_np.float64).ravel()
        out = self._c.tangent_steps(v, int(steps), da, db)
        return out.reshape(*self.shape, out.size // self.num_cells)

    def adjoint_steps(self, w, steps: int, checkpoints: int = 20):
        """Transpose of :meth:`tangent_steps` (a vector-Jacobian product of the
        N-step map): returns ``(populations, alpha, boundary)``, the adjoints of
        the initial populations, of the Brinkman field and of the boundary values
        (256, 4) for an adjoint ``w`` of the final populations."""
        r = self.unsteady_adjoint(None, steps, average_from=steps, final_adjoint=w,
                                  checkpoints=checkpoints)
        return r["initial"], r["gradient"], r["boundary_gradient"]

    @property
    def gravity(self) -> tuple[float, ...]:
        """Gravity vector for buoyancy, e.g. ``(0, -1e-4)``; with a phase field
        the force ``rho(phi) g``. Default 0 (none)."""
        return self._gravity

    @gravity.setter
    def gravity(self, g) -> None:
        g = _vec3(g, self.dim)
        self._c.set_gravity(*g)
        self._gravity = tuple(g[: self.dim])
        self._reference_runs = {}

    @property
    def geometry(self) -> _np.ndarray:
        """Cell ids, shape ``shape``: 0 = fluid, 1..127 a boundary, 128..255 a porous zone."""
        return self._c.geometry().reshape(self.shape)

    @geometry.setter
    def geometry(self, ids) -> None:
        ids = _np.asarray(ids)
        if ids.shape != self.shape:
            raise ValueError(f"geometry must have shape {self.shape}, got {ids.shape}")
        if ids.dtype == bool:
            raise TypeError("pass boundary ids, not a boolean mask "
                            "(e.g. ids = np.where(mask, wall, 0))")
        if ids.min(initial=0) < 0 or ids.max(initial=0) > 255:
            raise ValueError("geometry ids must be in 0..255")
        zones = bool((ids >= 128).any())
        if zones and "porous" not in self._in_use:
            _combinations.adding(self, "porous")
        self._c.set_geometry(_np.ascontiguousarray(ids, dtype=_np.uint8).ravel())
        self._in_use -= {"immersed", "interpolated", "porous", "moving_porous"}  # the shapes are gone
        self._in_use |= {"porous"} if zones else set()
        self._moving_bodies = set()
        self._geometry_set = True
        self._vessel = False
        self._porous_at_rest = {}
        for id, u in self._profiles.items():  # inlet profiles live on the marked cells
            self._c.set_boundary_profile(id, u)

    @property
    def body_force(self) -> tuple[float, ...]:
        """Uniform body force per unit volume (Guo forcing)."""
        return self._force

    @body_force.setter
    def body_force(self, f) -> None:
        f = _vec3(f, self.dim)
        self._c.set_body_force(*f)
        self._force = tuple(f[: self.dim])
        self._reference_runs = {}

    def set_body_force_field(self, field) -> None:
        """Steady body force per unit volume that varies in space, added to
        :attr:`body_force`: an array of shape ``(dim, *shape)`` (the layout of
        :meth:`velocity`), or None for no such force. Replaces the field set
        before.

        The same Guo forcing as for the uniform force (second order), with
        every collision model, scalars, buoyancy, a sponge layer, porous zones
        and immersed (IBM) bodies. Set it before the initial state, like
        :attr:`body_force`. Not stored in a checkpoint: set it again before
        :meth:`load_checkpoint`. Not with a phase field or the adjoint
        (:meth:`run` raises an error).

        ``lattiflow.formula(f)`` in place of the array: the solver evaluates the function before every
        step. Its arguments are the cell index ``x``, ``y``, ``z``, the number of the step ``t``, the
        velocity ``u``, ``v``, ``w`` and the scalars ``c0`` to ``c3``; it returns the dim components.
        A drag ``-k u`` in it must stay below k = 0.33 per time step (0.2 with tau above 1.5; BGK: at most
        2 (tau - 1/2); TRT, MRT: at most 0.2 + 40 (tau - 1/2)), or the run can blow up: :meth:`run` warns once.
        """
        from .reactions import _Formula
        _combinations.adding(self, *["force_field"] * (field is not None))
        if isinstance(field, _Formula):
            self.set_body_force_field(None)
            self._set_force_formula(field, lambda j: int(j[1:]), [f"c{k}" for k in range(self.num_scalars)],
                                    {a: (0.0, 1.0) for a in "xyz"[:self.dim]}, 1.0, 1.0, 1.0)
            return
        if self._force_formula is not None:
            self._c.set_body_force_formula([], [])
            self._force_formula = None
        self._force_field = field is not None
        self._reference_runs = {}
        if field is None:
            self._c.set_body_force_field(_np.zeros(0))
            return
        f = _np.asarray(field, dtype=_np.float64)
        if f.shape != (self.dim,) + self.shape:
            raise ValueError(f"the body force field must have shape {(self.dim,) + self.shape}, "
                             f"got {f.shape}")
        self._c.set_body_force_field(_np.ascontiguousarray(f).ravel())

    def _check_formulas(self):
        from .reactions import warn_constant_force, warn_fast_reaction, warn_strong_drag
        warn_strong_drag(self)
        warn_constant_force(self)
        warn_fast_reaction(self)

    def _set_force_formula(self, formula, index, names, axes, factor, dt, speed, largest=None):
        """A force formula next to the field set before. dt, speed: units of t and of the velocity;
        largest: the lattice velocity expected."""
        from .reactions import record
        rates = {"t": ("Time", dt), **{n: ("Velocity" + a, speed) for n, a in zip("uvw"[:self.dim], "XYZ")}}
        op, value = record(formula, None, index, names, axes, factor, "force", rates, self.dim)
        self._keep_start(lambda: self._c.set_body_force_formula(op, value))
        self._force_formula, self._drag_seen, self._constant_seen = formula, False, False
        self._force_inputs = index, names, axes, factor, dt, speed, largest

    def _set_source_formula(self, i, op, value):
        """The source of scalar i from a recorded formula, next to the rate and velocity set before."""
        self._c.set_scalar_source_formula(i, op, value)
        self._note_source(i, op)

    def _note_source(self, i, op=()):
        from .reactions import _OP
        (self._timed_sources.add if _OP["Time"] in op else self._timed_sources.discard)(i)
        self._reference_runs = {}

    def _set_buoyancy_field(self, i, field, reference):
        """Buoyancy ``field * (C_i - reference)``, field of shape (dim, *shape), or None."""
        values = _np.zeros(0) if field is None else _np.ascontiguousarray(field, dtype=_np.float64).ravel()
        self._keep_start(lambda: self._c.set_buoyancy_field(i, values, reference))
        self._buoyancy_fields.discard(i)
        if field is not None:
            self._buoyancy_fields.add(i)

    def _keep_start(self, change):
        """change() sets a force. The stored state holds half the force of the step: at the start of a
        run it is set again, so that its velocity does not depend on the order of the calls."""
        self._reference_runs = {}
        if self.time_step > 0:
            change()
            return
        rho, u = self.density(), self.velocity()
        change()
        self._c.set_fields(_np.ascontiguousarray(rho).ravel(), _np.ascontiguousarray(u).ravel())

    # ---- running and results ----------------------------------------------
    def run(self, steps: int) -> "Solver":
        """Advance ``steps`` time steps (other Python threads keep running)."""
        self._check_formulas()
        _run_steps(self, steps)
        _check_ice(self)
        _check_grains(self)
        if self._viscosity_note is not None:
            self._check_viscosity()
        if self._reference:
            self._reference_age += int(steps)
        return self

    def density(self) -> _np.ndarray:
        """Density, shape ``shape``."""
        return self._c.density().reshape(self.shape)

    def velocity(self) -> _np.ndarray:
        """Velocity, shape ``(dim, *shape)``."""
        return self._c.velocity().reshape((self.dim,) + self.shape)

    def mass(self) -> float:
        """Total mass of the fluid cells."""
        return self._c.total_mass()

    # ---- zero-copy arrays and point probes ----------------------------------
    def device_array(self, name: str, field: int | None = None):
        """Array ``name`` where the solver keeps it (GPU memory on a GPU), no copy.

        Returns an array for DLPack exchange: wrap it with ``cupy.from_dlpack``,
        ``torch.from_dlpack`` or, for a CPU solver, ``numpy.from_dlpack``.

        - ``"density"``      shape ``shape``, float64
        - ``"velocity"``     shape ``(dim, *shape)``, float64
        - ``"scalar"``       shape ``shape``, float64, scalar ``field`` (default 0)
        - ``"populations"``  shape ``(*shape, q)``, the solver's precision; flow
          (``field=-1``, default) or scalar ``field``

        Axes are those of the NumPy getters; the memory order is in the
        strides (GPU populations: x fastest). The memory belongs to the solver
        (the array keeps the solver alive; :func:`finalize` frees it).

        - ``"populations"`` shows the state until the next :meth:`run` or
          ``set_*`` call: the two population buffers swap every step. Writing
          to it changes the state (synchronise your GPU stream before
          :meth:`run`).
        - ``"density"``, ``"velocity"``, ``"scalar"`` are computed on the
          device into one buffer per quantity, equal to :meth:`density` etc.
          The next call for the same quantity overwrites it: copy to keep.
        """
        if name == "populations":
            return self._c.device_array(name, -1 if field is None else int(field))
        return self._c.device_array(name, 0 if field is None else int(field))

    def probe(self, cells) -> dict:
        """Values at a few cells, without copying whole fields.

        cells: integer cell indices, shape ``(n, dim)``, e.g. ``[(100, 50)]``
        (for a point, use its nearest cell). Returns ``{"density": (n,),
        "velocity": (dim, n), "scalar": (num_scalars, n)}``, exactly the
        values :meth:`density`, :meth:`velocity` and :meth:`scalar` give there.
        """
        c = self._cells(cells)
        v = self._c.probe(c).reshape(1, len(c) // 3, 1 + self.dim + self.num_scalars)
        return {k: a[0] for k, a in self._probe_dict(v).items()}

    def run_probes(self, steps: int, cells, every: int = 1) -> dict:
        """:meth:`run` ``steps`` steps, recording :meth:`probe` at ``cells``
        after every ``every`` steps, on the device (one copy at the end).

        Returns :meth:`probe`'s dict with a leading time axis of
        ``m = steps // every`` samples, plus ``"time_step"`` (m,): the step
        of each sample.
        """
        if self._timed or self._amplitudes:
            raise NotImplementedError("run_probes does not update a force, a source or an inlet that "
                                      "depends on time: call run and probe in turn")
        c = self._cells(cells)
        t0, steps, every = self.time_step, int(steps), int(every)
        v = self._c.run_probes(steps, c, every)
        self._run_seconds, self._mlups = self._c.last_run_seconds, self._c.last_mlups
        v = v.reshape(steps // every, len(c) // 3, 1 + self.dim + self.num_scalars)
        out = self._probe_dict(v)
        out["time_step"] = t0 + every * _np.arange(1, v.shape[0] + 1)
        return out

    def _cells(self, cells) -> _np.ndarray:
        c = _np.asarray(cells)
        if c.size and c.dtype.kind not in "iu":
            raise TypeError("cells must be integer cell indices")
        c = c.reshape(-1, self.dim)
        if self.dim == 2:
            c = _np.column_stack([c, _np.zeros(len(c), dtype=c.dtype)])
        return _np.ascontiguousarray(c, dtype=_np.int32).ravel()

    def _probe_dict(self, v: _np.ndarray) -> dict:
        # v: (samples, cells, 1 + dim + num_scalars) -> one array per quantity
        d = self.dim
        return {"density": v[:, :, 0], "velocity": v[:, :, 1:1 + d].transpose(0, 2, 1),
                "scalar": v[:, :, 1 + d:].transpose(0, 2, 1)}

    # ---- post-processing (docs/algorithms/derivatives.md, reductions.md) ---
    # A `field` argument is a name ("velocity", "density", "pressure",
    # "scalar" / "scalar:<i>", "avg:<name>", "rms:<name>", or any derived
    # quantity such as "vorticity") or an array of the grid's shape with up to
    # two leading component axes: NumPy, or CuPy / torch / any DLPack array.
    # Results are NumPy arrays; with ``device=True`` (default when the input is
    # a CuPy / torch array) they stay where the solver computes them (GPU
    # memory on a GPU) and come back in the input's framework, or as a DLPack
    # array (see :meth:`device_array`). A device result is a buffer the solver
    # reuses for the next device call of the same quantity: copy to keep.
    # Non-fluid cells are 0. Derivatives use central differences, one-sided
    # next to walls, periodic wrap where the domain is periodic; dx scales them.

    def _field(self, field):
        """(name, array or None, framework module name or None)."""
        if field is None:
            return "", None, None
        if isinstance(field, str):
            return field, None, None
        a, mod = field, None
        if isinstance(a, _np.ndarray) or not hasattr(a, "__dlpack__"):
            a = _np.asarray(a)
            if a.dtype not in (_np.float32, _np.float64):
                a = a.astype(_np.float64)
            if not a.flags.writeable:
                a = _np.array(a, order="C")
        else:
            mod = type(a).__module__.split(".")[0]
            gpu = a.__dlpack_device__()[0] == 2  # kDLCUDA
            if gpu and self.device == "cpu":  # bring it to the host
                a = _np.asarray(a.get() if hasattr(a, "get") else a.cpu().numpy())
            elif gpu:  # the solver's kernels run after the array's producer
                lib = _sys.modules[mod]
                if hasattr(lib, "cuda") and hasattr(lib.cuda, "get_current_stream"):
                    lib.cuda.get_current_stream().synchronize()
                elif hasattr(lib, "cuda") and hasattr(lib.cuda, "synchronize"):
                    lib.cuda.synchronize()
        if tuple(a.shape[a.ndim - self.dim:]) != self.shape or a.ndim > self.dim + 2:
            raise ValueError(f"field must have shape (..., {', '.join(map(str, self.shape))}) "
                             f"with at most two component axes, got {tuple(a.shape)}")
        if self.dim == 2:
            a = a[..., None]
        return "", a, mod

    def _result(self, r, mod, device):
        if not device:
            values, shape = r
            v = values.reshape(shape)
            return v[..., 0] if self.dim == 2 else v
        if mod is None or mod == "numpy":
            return r
        lib = _sys.modules[mod]
        try:
            return lib.from_dlpack(r)
        except Exception:  # CPU solver, GPU framework: copy over
            return lib.asarray(_np.from_dlpack(r))

    def derived(self, quantity: str, field=None, dx: float = 1.0, method: str = "fd",
                device: bool | None = None):
        """Any post-processing quantity by name (the methods below call this).

        quantity: "value" (the field itself), "grad", "div", "curl",
        "laplacian" (of ``field``); or a derived field of ``field`` (default
        the velocity): "vorticity", "strain_rate", "dissipation",
        "q_criterion", "lambda2", "liutex", "liutex_magnitude",
        "omega_criterion", "liutex_omega", "delta_criterion",
        "stream_function", "wall_shear_stress", "kinetic_energy_density",
        "enstrophy_density"; of a scalar: "thermal_dissipation"; and
        "buoyancy_flux", "reynolds_stress". With a phase field "dissipation",
        "wall_shear_stress" and ``method="moments"`` raise an error: the
        viscosity is not one number there.
        """
        name, a, mod = self._field(field)
        dev = (mod is not None) if device is None else bool(device)
        r = self._c.derived(str(quantity), name, a, float(dx), str(method), dev)
        return self._result(r, mod, dev)

    def grad(self, field, dx: float = 1.0, device: bool | None = None):
        """Gradient: of a scalar field shape ``(dim, *shape)``, ``g[j] = df/dx_j``;
        of a vector field ``(dim, dim, *shape)``, ``g[i, j] = du_i/dx_j``."""
        return self.derived("grad", field, dx, device=device)

    def div(self, field="velocity", dx: float = 1.0, device: bool | None = None):
        """Divergence of a vector field, shape ``shape``."""
        return self.derived("div", field, dx, device=device)

    def curl(self, field="velocity", dx: float = 1.0, device: bool | None = None):
        """Curl of a vector field: ``(3, *shape)`` in 3D, the scalar
        ``dv/dx - du/dy`` (shape ``shape``) in 2D."""
        return self.derived("curl", field, dx, device=device)

    def laplacian(self, field, dx: float = 1.0, device: bool | None = None):
        """Laplacian of a scalar or (per component) vector field."""
        return self.derived("laplacian", field, dx, device=device)

    def vorticity(self, field="velocity", dx: float = 1.0, device: bool | None = None):
        """Vorticity, :meth:`curl` of the velocity (2D: the scalar omega_z)."""
        return self.derived("vorticity", field, dx, device=device)

    def strain_rate(self, method: str = "fd", field=None, dx: float = 1.0,
                    device: bool | None = None):
        """Strain-rate tensor S_ij = (du_i/dx_j + du_j/dx_i) / 2, ``(dim, dim, *shape)``.

        method: "fd" (finite differences of the velocity) or "moments" (from
        the non-equilibrium second moment of the populations, with the
        forcing correction; local, second order, no stencil at walls). The
        moments belong to the state one step after :meth:`velocity` (see
        docs/algorithms/derivatives.md). ``field``: another velocity-like
        field (``"fd"`` only); default the solver's velocity.
        """
        return self.derived("strain_rate", field, dx, method, device)

    def dissipation(self, method: str = "fd", dx: float = 1.0, device: bool | None = None):
        """Viscous dissipation rate 2 nu S_ij S_ij per unit mass, shape ``shape``."""
        return self.derived("dissipation", None, dx, method, device)

    def q_criterion(self, field="velocity", dx: float = 1.0, device: bool | None = None):
        """Q = (|Omega|^2 - |S|^2) / 2 (Hunt et al. 1988): Q > 0 in vortices."""
        return self.derived("q_criterion", field, dx, device=device)

    def lambda2(self, field="velocity", dx: float = 1.0, device: bool | None = None):
        """Middle eigenvalue of S^2 + Omega^2 (Jeong & Hussain 1995): < 0 in
        vortices. 3D only."""
        return self.derived("lambda2", field, dx, device=device)

    def liutex(self, field="velocity", dx: float = 1.0, device: bool | None = None):
        """Liutex (Rortex) vector R r (Liu et al. 2018), ``(3, *shape)``; in 2D
        the signed scalar R. R = w.r - sqrt((w.r)^2 - 4 lambda_ci^2), 0 where
        the velocity gradient has three real eigenvalues."""
        return self.derived("liutex", field, dx, device=device)

    def liutex_magnitude(self, field="velocity", dx: float = 1.0, device: bool | None = None):
        """Liutex magnitude R >= 0 (rigid rotation strength: 2x the angular speed)."""
        return self.derived("liutex_magnitude", field, dx, device=device)

    def omega_criterion(self, field="velocity", dx: float = 1.0, device: bool | None = None):
        """Omega = |Omega|^2 / (|S|^2 + |Omega|^2 + eps) (Liu et al. 2016), in
        [0, 1]; vortices where Omega > 0.52. eps = 1e-3 max(|Omega|^2 - |S|^2)."""
        return self.derived("omega_criterion", field, dx, device=device)

    def liutex_omega(self, field="velocity", dx: float = 1.0, device: bool | None = None):
        """Omega_R = beta^2 / (alpha^2 + beta^2 + eps) (Dong et al. 2019), in
        [0, 1]; vortices where Omega_R > 0.52."""
        return self.derived("liutex_omega", field, dx, device=device)

    def delta_criterion(self, field="velocity", dx: float = 1.0, device: bool | None = None):
        """Delta = (Q/3)^3 + (R/2)^2 of the velocity gradient (Chong, Perry &
        Cantwell 1990): > 0 where it has complex eigenvalues (2D: of G padded
        with zeros, so (Q/3)^3 = lambda_ci^6 / 27 for div u = 0)."""
        return self.derived("delta_criterion", field, dx, device=device)

    def stream_function(self, dx: float = 1.0, device: bool | None = None):
        """2D stream function psi (u = dpsi/dy, v = -dpsi/dx), psi = 0 at cell
        (0, 0), by the trapezoidal rule (mean of two integration paths)."""
        return self.derived("stream_function", None, dx, device=device)

    def wall_shear_stress(self, dx: float = 1.0, device: bool | None = None):
        """Wall shear stress rho nu du_t/dn at fluid cells next to walls, ``(dim, *shape)``
        (n into the fluid: the force per area the fluid exerts on the wall);
        second order, wall half-way between cells. 0 elsewhere,
        also at slip walls and outlets."""
        return self.derived("wall_shear_stress", None, dx, device=device)

    def thermal_dissipation(self, i: int = 0, dx: float = 1.0, device: bool | None = None):
        """Scalar dissipation rate kappa |grad T|^2 of scalar ``i``."""
        return self.derived("thermal_dissipation", f"scalar:{int(i)}", dx, device=device)

    # ---- reductions (fluid cells only, double accumulation, on the device) -
    def _reduce(self, op, field, dx=1.0, axis=-1, index=0, region=None):
        name, a, _ = self._field(field)
        lo, hi, mname, m = (0, 0, 0), (-1, -1, -1), "", None
        if region is not None:
            if isinstance(region, tuple) and len(region) == 2 and not hasattr(region[0], "shape"):
                box = [slice(a, b).indices(n)[:2] for a, b, n in zip(*region, self.shape)]
                lo = tuple(a for a, _ in box) + (0,) * (3 - self.dim)
                hi = tuple(b for _, b in box) + (-1,) * (3 - self.dim)
            else:
                mname, m, _ = self._field(region)
        return self._c.reduce(op, name, a, float(dx), int(axis), int(index), lo, hi, mname, m)

    def integrate(self, field, dx: float = 1.0, region=None):
        """Integral sum(f) dx^dim over the fluid cells (per component).

        region: a box ``((x0, y0[, z0]), (x1, y1[, z1]))`` (cells x0 <= x < x1,
        None = to the end), or a mask (array or name; cells where != 0).
        Scalar fields give a float, vector fields an array.
        """
        r = self._reduce("integrate", field, dx, region=region)
        return float(r[0]) if len(r) == 1 else r

    def mean(self, field, region=None):
        """Mean over the fluid cells (per component); region as in :meth:`integrate`."""
        r = self._reduce("mean", field, region=region)
        return float(r[0]) if len(r) == 1 else r

    def norm(self, field, ord=2, dx: float = 1.0, region=None) -> float:
        """Norm over the fluid cells: ``ord=2``: sqrt(sum |f|^2 dx^dim), ``1``:
        sum |f| dx^dim, ``inf`` (or "inf"): max |f|. |f| is the magnitude of
        a vector field."""
        op = {1: "norm1", 2: "norm2"}.get(ord, "norm_inf" if str(ord) in ("inf", "Infinity") or
                                          ord == float("inf") else None)
        if op is None:
            raise ValueError("ord must be 1, 2 or inf")
        return float(self._reduce(op, field, dx, region=region)[0])

    def rms(self, field, region=None) -> float:
        """Root mean square of |f| over the fluid cells."""
        return float(self._reduce("rms", field, region=region)[0])

    def max(self, field, region=None) -> tuple[float, tuple[int, ...]]:
        """(largest value, its cell) over the fluid cells (|f| for a vector field)."""
        r = self._reduce("max", field, region=region)
        return float(r[0]), tuple(int(v) for v in r[1:1 + self.dim])

    def min(self, field, region=None) -> tuple[float, tuple[int, ...]]:
        """(smallest value, its cell) over the fluid cells (|f| for a vector field)."""
        r = self._reduce("min", field, region=region)
        return float(r[0]), tuple(int(v) for v in r[1:1 + self.dim])

    def plane_average(self, field, axis: int = -1, region=None) -> _np.ndarray:
        """Average over the fluid cells of each plane normal to ``axis``
        (default the last): shape ``(n_axis,)``, or ``(components, n_axis)``;
        NaN for planes with no fluid cell."""
        axis = axis % self.dim
        r = self._reduce("plane_average", field, axis=axis, region=region)
        n = self.shape[axis]
        return r if len(r) == n else r.reshape(-1, n)

    def surface_integral(self, field, axis: int, index: int, dx: float = 1.0, region=None):
        """Integral over the fluid cells of the plane ``index`` normal to
        ``axis``: sum(f) dx^(dim-1) (per component)."""
        r = self._reduce("surface_integral", field, dx, axis % self.dim, int(index), region)
        return float(r[0]) if len(r) == 1 else r

    def flux_through(self, axis: int, index: int, field="velocity", dx: float = 1.0,
                     region=None) -> float:
        """Flux of a vector field (default the velocity: volume flow rate)
        through the plane ``index`` normal to ``axis``: sum(f_axis) dx^(dim-1)."""
        r = self.surface_integral(field, axis, index, dx, region)
        return float(_np.atleast_1d(r)[axis % self.dim])

    # ---- diagnostics -------------------------------------------------------
    def kinetic_energy(self, dx: float = 1.0) -> float:
        """Kinetic energy (1/2) sum |u|^2 dx^dim over the fluid (per unit density)."""
        return self.integrate("kinetic_energy_density", dx)

    def enstrophy(self, dx: float = 1.0) -> float:
        """Enstrophy (1/2) sum |omega|^2 dx^dim (in a periodic box, the
        dissipation is 2 nu x enstrophy)."""
        return self.integrate("enstrophy_density", dx)

    def reynolds_number(self, length: float) -> float:
        """Re = u_rms L / nu with the rms velocity over the fluid (lattice units)."""
        return self.rms("velocity") * float(length) / self.viscosity

    def nusselt(self, i: int = 0, axis: int = -1, delta: float | None = None,
                height: float | None = None) -> dict:
        """Nusselt number of scalar ``i`` between the two walls normal to
        ``axis`` (default the last: the gravity axis), lattice units.

        Returns a dict: "wall" (mean of "wall_low" and "wall_high", the
        conductive flux at each wall), "volume" (1 + <u_z T> / (kappa dT / H)),
        "dissipation_u" (1 + <eps_u> H^4 / (nu^3 Ra Pr^-2)), "dissipation_t"
        (<eps_T> H^2 / (kappa dT^2)), and "delta" dT, "height" H, "rayleigh",
        "prandtl" (from gravity, expansion, nu, kappa). dT and H default to
        the wall temperatures (low wall minus high wall) and the fluid height.
        All forms are equal for a statistically steady state (Ahlers,
        Grossmann & Lohse 2009). With other buoyant scalars, <eps_u> is taken
        without their work. "dissipation_u" is NaN without a uniform buoyancy
        of this scalar and with a viscosity per cell, and holds only for a
        flow that buoyancy alone drives.

        Both walls need a fixed value of the scalar: a flux, transfer or
        no-flux wall, and a diffusivity per cell, raise an error.
        """
        if height is not None and not height > 0:
            raise ValueError(f"height must be > 0, got {height!r}")
        return self._c.nusselt(int(i), int(axis), float("nan") if delta is None else float(delta),
                               -1.0 if height is None else float(height))

    def sherwood(self, scalar: int = 0, axis: int = -1, delta: float | None = None,
                 height: float | None = None) -> dict:
        """Sherwood number of a concentration: :meth:`nusselt` for scalar ``scalar``."""
        return self.nusselt(scalar, axis, delta, height)

    def buoyancy_flux(self) -> float:
        """Mean buoyancy flux <-g . u (sum_i expansion_i (c_i - ref_i))>; equals
        the mean viscous dissipation in a statistically steady state."""
        return self.mean("buoyancy_flux")

    # ---- time averages (on the device, double; no cost when off) ----------
    def start_averaging(self, fields=("velocity",), every: int = 1, products: bool = True) -> None:
        """Accumulate running sums of ``fields`` ("velocity", "density",
        "pressure", "scalar:<i>", or derived names) after every ``every``
        steps of :meth:`run`, and, with ``products``, of all products of
        their components (Reynolds stresses <u_i u_j>, <u_i T>, <T^2>).
        Calling again with the same arguments resumes; other arguments start
        over. Without averaging, :meth:`run` is unchanged (bit-identical)."""
        if isinstance(fields, str):
            fields = (fields,)
        _combinations.adding(self, "averages")
        self._c.start_averaging([str(f) for f in fields], int(every), bool(products))
        self._in_use.add("averages")

    def stop_averaging(self) -> None:
        """Pause the averaging (the sums are kept; :meth:`start_averaging` resumes)."""
        self._c.stop_averaging()

    def reset_averaging(self) -> None:
        """Zero the sums and the sample count."""
        self._c.reset_averaging()

    @property
    def averaging_samples(self) -> int:
        """Number of samples in the running sums."""
        return self._c.averaging_samples()

    def time_average(self, name: str = "velocity", device: bool | None = None):
        """Time average of an averaged field (same shape as the field)."""
        return self.derived("value", f"avg:{name}", device=device)

    def time_rms(self, name: str = "velocity", device: bool | None = None):
        """Time rms fluctuation sqrt(<f^2> - <f>^2) per component (needs ``products``)."""
        return self.derived("value", f"rms:{name}", device=device)

    def time_covariance(self, a: str, b: str):
        """<a_i b_j> - <a_i><b_j> of two averaged fields, ``(ca, cb, *shape)``."""
        return self._result(self._c.time_covariance(str(a), str(b)), None, False)

    def reynolds_stress(self, device: bool | None = None):
        """Reynolds stresses <u'_i u'_j>, ``(dim, dim, *shape)`` (needs the
        velocity averaged with ``products``)."""
        return self.derived("reynolds_stress", device=device)

    # ---- statistics (lattiflow.post: FFT, spectra, PDFs; NumPy or CuPy) ---
    def _values(self, field):
        """A field as an array: names through :meth:`derived`, arrays as given."""
        return self.derived("value", field) if isinstance(field, str) else field

    def _fluid_region(self, region):
        """Fluid cells (and ``region``: a mask, or a box as in :meth:`integrate`)."""
        ids = self.geometry
        m = (ids == 0) | (ids >= 128)
        if region is None:
            return m
        if isinstance(region, tuple) and len(region) == 2 and not hasattr(region[0], "shape"):
            box = _np.zeros_like(m)
            box[tuple(slice(lo, hi) for lo, hi in zip(region[0], region[1]))] = True
            return m & box
        return m & (_np.asarray(self._values(region)) != 0)

    def fft(self, field="velocity"):
        """FFT of a field over the periodic axes (:func:`lattiflow.post.fft`):
        coefficients are means, ``mean(|f|^2) = sum(|f_k|^2)``."""
        from . import post  # noqa: PLC0415

        f = self._values(field)
        nd = f.ndim - self.dim
        return post.fft(f, axes=tuple(a + nd for a in post.periodic_axes(self)))

    def energy_spectrum(self, axis: int | None = None, dx: float = 1.0, field="velocity"):
        """Kinetic-energy spectrum ``(k, E)`` over the periodic axes, shell
        averaged (``axis=None``) or 1D along ``axis``; averaged over the
        non-periodic axes. ``sum(E) * dk = (1/2) mean(|u|^2)`` (see
        :func:`lattiflow.post.energy_spectrum`), per unit density. Non-fluid
        cells count as zero (named fields come from :meth:`derived`), so with
        walls the mean is over every cell of the grid, walls included."""
        from . import post  # noqa: PLC0415

        axes = post.periodic_axes(self)
        if not axes:
            raise ValueError("no periodic axis: a Fourier spectrum needs one")
        return post.energy_spectrum(self._values(field), dx, axes, axis)

    def scalar_spectrum(self, i: int = 0, axis: int | None = None, dx: float = 1.0):
        """Spectrum of scalar ``i`` minus its mean over the fluid; non-fluid
        cells count as zero (as in :meth:`energy_spectrum`), so with walls
        ``sum(E) * dk = (1/2) var`` holds per cell of the whole grid."""
        from . import post  # noqa: PLC0415

        c, fluid = self.scalar(i), self._fluid_region(None)
        c = _np.where(fluid, c - c[fluid].mean(), 0.0)
        return post.scalar_spectrum(c, dx, post.periodic_axes(self), axis)

    def pdf(self, field, bins=50, range=None, region=None):  # noqa: A002
        """PDF of a scalar field over the fluid cells: ``(centres, density)``,
        ``sum(density * width) = 1``. region as in :meth:`integrate`."""
        from . import post  # noqa: PLC0415

        return post.pdf(self._values(field), bins, range, self._fluid_region(region))

    def joint_pdf(self, a, b, bins=50, range=None, region=None):  # noqa: A002
        """Joint PDF of two scalar fields over the fluid cells (:func:`lattiflow.post.joint_pdf`)."""
        from . import post  # noqa: PLC0415

        return post.joint_pdf(self._values(a), self._values(b), bins, range, self._fluid_region(region))

    def skewness(self, field, region=None) -> float:
        """Skewness of a scalar field over the fluid cells."""
        from . import post  # noqa: PLC0415

        return post.skewness(self._values(field), self._fluid_region(region))

    def flatness(self, field, region=None) -> float:
        """Flatness (kurtosis) of a scalar field over the fluid cells."""
        from . import post  # noqa: PLC0415

        return post.flatness(self._values(field), self._fluid_region(region))

    def monitor(self, **quantities):
        """A :class:`lattiflow.post.TimeSeries` of this solver, e.g.
        ``sim.monitor(energy=sim.kinetic_energy).run(10000, every=100)``."""
        from . import post  # noqa: PLC0415

        return post.TimeSeries(self, **quantities)

    def write_vtk(self, path, fields=_VTK_DEFAULT, precision: str = "single",
                  spacing=1.0, origin=0.0, time: float | None = None, extra=()) -> str:
        """Write the current state as a VTK ImageData file (.vti) for ParaView.

        fields: any of "density", "velocity", "pressure", "cell_id", "scalar".
        extra: derived fields by name, e.g. ``("vorticity", "q_criterion",
        "liutex", "avg:velocity", "reynolds_stress")`` (see :meth:`derived`;
        ":" is written as "_").
        Returns the path written (".vti" is appended if missing). For time
        series use :class:`VtkSeries`.
        """
        f, single, sp, og = _vtk_args(fields, precision, spacing, origin, extra)
        return self._c.write_vtk(str(path), f, single, sp, og,
                                 -1.0 if time is None else float(time))

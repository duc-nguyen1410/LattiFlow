"""LattiFlow: a lattice Boltzmann framework for GPUs and CPUs.

Quick start::

    import numpy as np
    import lattiflow as lf

    sim = lf.Solver((400, 100), tau=0.6, device="gpu")

    wall = sim.add_boundary("wall")
    inlet = sim.add_boundary("velocity", velocity=(0.05, 0.0))
    outlet = sim.add_boundary("pressure_extrapolated", density=1.0)

    ids = np.zeros(sim.shape, dtype=np.uint8)        # 0 = fluid
    ids[:, 0] = ids[:, -1] = wall                     # channel walls
    ids[0, 1:-1] = inlet
    ids[-1, 1:-1] = outlet
    x, y = np.indices(sim.shape)
    ids[(x - 80) ** 2 + (y - 50) ** 2 < 10 ** 2] = wall   # a cylinder
    sim.geometry = ids

    sim.run(10_000)
    u = sim.velocity()          # shape (2, 400, 100)
    rho = sim.density()         # shape (400, 100)
    print(sim.mlups, "MLUPS")

Arrays use the natural (x, y) or (x, y, z) indexing: ``rho[x, y]`` and
``u[component, x, y]``. 2D lattices: D2Q9. 3D: D3Q19 (default) or D3Q27.
"""

from __future__ import annotations

import atexit as _atexit
import functools as _functools
import inspect as _inspect
import os as _os
import sys as _sys
import warnings as _warnings

# Must be set before the OpenMP runtime loads (it is loaded with _core).
_os.environ.setdefault("OMP_PROC_BIND", "spread")
_os.environ.setdefault("OMP_PLACES", "threads")

import numpy as _np  # noqa: E402

from . import _core  # noqa: E402

__all__ = ["Solver", "RefinedSolver", "VtkSeries", "Mesh", "load_stl", "save_stl", "sphere",
           "circle", "sponge_ramp", "initialize", "finalize", "gpu_available", "FLUID",
           "Units", "Simulation", "check", "ExperimentalWarning", "__version__"]
__version__ = "0.4.0.dev0"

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


def initialize(num_threads: int | None = None, device_id: int | None = None,
               args: tuple[str, ...] | list[str] = ()) -> None:
    """Start the compute backend. Optional: it starts automatically.

    num_threads: CPU (OpenMP) threads. Small grids run faster with few threads.
        Defaults to the ``LATTIFLOW_NUM_THREADS`` environment variable if set.

    device_id: which GPU to use.
    args: extra Kokkos options, e.g. ``["--kokkos-print-configuration"]``.
    Has no effect once the backend is running.
    """
    a = list(args)
    if num_threads is None and _os.environ.get("LATTIFLOW_NUM_THREADS"):
        num_threads = int(_os.environ["LATTIFLOW_NUM_THREADS"])
    if num_threads:
        a.append(f"--kokkos-num-threads={int(num_threads)}")
    if device_id is not None:
        a.append(f"--kokkos-device-id={int(device_id)}")
    _core.initialize(a)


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
    return (v + [0.0, 0.0, 0.0])[:3]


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


def _check_porous_shape(method, velocity, angular_velocity, spring, permeability):
    """Arguments of ``add_geometry(..., porosity=...)``: a porous zone is a set of cells."""
    if permeability is None:
        raise ValueError("add_geometry: a porous shape needs permeability (lattice units, "
                         "cells squared) together with porosity")
    if method.lower() not in ("auto", "staircase"):
        raise ValueError(f"add_geometry: method={method!r} cannot be used with porosity: a "
                         "porous zone has no sharp wall (its cells are those whose centre is "
                         "inside the shape)")
    if velocity is not None or angular_velocity is not None or spring is not None:
        raise ValueError("add_geometry: velocity, angular_velocity and spring cannot be used "
                         "with porosity: a porous zone does not move")


def _polygon_area(pts):
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(_np.dot(x, _np.roll(y, -1)) - _np.dot(y, _np.roll(x, -1)))


def _mesh_volume(mesh):
    """Enclosed volume (divergence theorem)."""
    t = _np.asarray(mesh.vertices, dtype=_np.float64)[_np.asarray(mesh.triangles)]
    return abs(_np.einsum("ij,ij->i", t[:, 0], _np.cross(t[:, 1], t[:, 2])).sum()) / 6


def _spring_args(spring, volume):
    """(mass, stiffness, damping, 0) and the free axes from a ``spring`` dict."""
    if spring is None:
        return [0.0] * 4, [False, True, False]
    sp = dict(spring)
    known = {"mass", "mass_ratio", "stiffness", "reduced_velocity", "U", "D", "damping", "dof"}
    if set(sp) - known:
        raise ValueError(f"unknown spring keys {sorted(set(sp) - known)} (use {sorted(known)})")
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
    dof = sp.get("dof", "y").lower()
    if not dof or set(dof) - set("xyz"):
        raise ValueError("spring: 'dof' is a string of free axes, e.g. 'y' or 'xy'")
    return [m, k, float(sp.get("damping", 0.0)), 0.0], [a in dof for a in "xyz"]


_VTK_DEFAULT = ("density", "velocity", "cell_id", "scalar")  # scalar only if enabled
_SCALAR_BCS = ("auto", "value", "zero_flux", "outflow", "flux", "robin")
# boundary kinds that mass flows through (inlets and outlets)
_OPEN_KINDS = ("velocity", "inlet", "pressure", "outlet", "outflow", "zero_gradient",
               "pressure_extrapolated")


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
                  scalar_transfer, stress=None):
    """add_boundary (id None) and update_boundary of both solvers; returns the id.
    stress: of Solver only.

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
    a0 = amplitude(sim.time_step) if callable(amplitude) else amplitude
    args = [kind.lower(), _vec3(velocity, sim.dim), float(density), sbc, sval,
            float(slip_length), float(a0), transfer]
    if stress is not None:
        if not _np.isfinite(stress).all():
            raise ValueError(f"the stress must be finite, got {stress!r}")
        args.append(_vec3(stress, sim.dim))
    if id is None:
        id = sim._c.add_boundary(*args)
    else:
        sim._c.update_boundary(int(id), *args)
    id = int(id)
    sim._amplitudes.pop(id, None)
    if callable(amplitude):
        sim._amplitudes[id] = (amplitude, args)
    if profile is not None:
        sim._set_profile(id, profile)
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
            sim._c.update_boundary(id, *args)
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
            sim._c.update_boundary(id, *args)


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

    fields: any of "density", "velocity", "pressure" (= (rho - 1) / 3), "cell_id",
        "scalar" (written only when the solver has a scalar).

    extra: derived fields by name (:meth:`Solver.write_vtk`).
    precision: "single" (Float32, default) or "double".
    spacing, origin: grid placement (scalar or per axis); dt: time per lattice step.
    """

    def __init__(self, prefix, fields=_VTK_DEFAULT, precision: str = "single",
                 spacing=1.0, origin=0.0, dt: float = 1.0, extra=()):
        f, single, sp, og = _vtk_args(fields, precision, spacing, origin, extra)
        self._c = _core.VtkSeries(str(prefix), f, single, sp, og, float(dt))

    def write(self, solver) -> str:
        """Write the solver's current state; returns the .vti path (a
        :class:`RefinedSolver` writes a .vtm, see :meth:`RefinedSolver.write_vtk`)."""
        return self._c.write(solver._c)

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
        ``shape`` must be a multiple of it. A build from source has 32 and
        64 only if configured with ``-DLATTIFLOW_BLOCK_SIZES="16;32;64"``.
    """

    def __new__(cls, shape=None, lattice=None, tau=0.6, device="auto", precision="double",
                collision="bgk", trt_lambda=3.0 / 16.0, smagorinsky=0.0, hrr_sigma=0.995,
                refine=None, block_size=None):
        if refine is None:
            return super().__new__(cls)
        # a refined grid: the same inputs, handled by RefinedSolver (not a subclass)
        return RefinedSolver(shape, lattice=lattice, tau=tau, device=device, precision=precision,
                             block_size=16 if block_size is None else block_size,
                             collision=collision, trt_lambda=trt_lambda,
                             smagorinsky=smagorinsky, refine=refine, hrr_sigma=hrr_sigma)

    def __init__(self, shape, lattice: str | None = None, tau: float = 0.6,
                 device: str = "auto", precision: str = "double", collision: str = "bgk",
                 trt_lambda: float = 3.0 / 16.0, smagorinsky: float = 0.0,
                 hrr_sigma: float = 0.995, refine=None, block_size: int | None = None):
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
                               float(hrr_sigma))
        if smagorinsky:
            _experimental("The Smagorinsky LES model (smagorinsky > 0)")
        self._shape = shape
        self._force = (0.0,) * len(shape)
        self._gravity = (0.0,) * len(shape)
        self._open_ids = set()  # boundary ids of inlets and outlets (mass flows through)
        self._kinds = {}        # boundary id -> kind
        self._run_seconds, self._mlups = 0.0, None  # of the last run()
        self._amplitudes = {}   # id -> (amplitude(t), arguments): time-dependent inlets
        self._timed = {}  # name -> [every, update(step, every), step of the last update] (Simulation)
        self._profiles = {}     # id -> inlet profile (dim, *shape), stored with the geometry
        self._geometry_set = False
        self._sources = {}      # scalar index -> it has a source term (set_scalar_source)
        self._sponge = False    # a sponge layer that relaxes a scalar is set (set_sponge)
        self._sponge_args = None    # the sponge layer as passed to the C++ solver (set_sponge)
        self._drag = self._rotation = None
        self._planes = False    # the rotation is set per plane in the C++ solver
        self._sharp_bodies = False  # interpolated or IBM bodies exist (not kept in the cell ids)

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
        self._c.set_uniform(float(rho), *_vec3(u, self.dim))

    def set_fields(self, rho, u) -> None:
        """Set equilibrium from fields: ``rho`` of shape ``shape`` (or a scalar),
        ``u`` of shape ``(dim, *shape)`` (or one vector for all cells)."""
        rho = _np.broadcast_to(_np.asarray(rho, dtype=_np.float64), self.shape)
        u = _np.asarray(u, dtype=_np.float64)
        if u.shape == (self.dim,):
            u = u.reshape((self.dim,) + (1,) * self.dim)
        u = _np.broadcast_to(u, (self.dim,) + self.shape)
        _warn_fast(u, "the initial velocity")
        self._c.set_fields(_np.ascontiguousarray(rho).ravel(), _np.ascontiguousarray(u).ravel())

    # ---- geometry, boundaries, forcing ------------------------------------
    def add_boundary(self, kind: str = "wall", velocity=(0.0, 0.0, 0.0),
                     density: float = 1.0, scalar=None, scalar_bc="auto",
                     slip_length: float = 0.0, amplitude=1.0, scalar_transfer=0.0,
                     stress=(0.0, 0.0, 0.0)) -> int:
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
        """
        self._check_velocity(velocity)
        id = _set_boundary(self, None, kind, velocity, density, scalar, scalar_bc, slip_length,
                           amplitude, scalar_transfer, stress)
        self._note_kind(id, kind)
        return id

    def update_boundary(self, id: int, kind: str = "wall", velocity=(0.0, 0.0, 0.0),
                        density: float = 1.0, scalar=None, scalar_bc="auto",
                        slip_length: float = 0.0, amplitude=1.0, scalar_transfer=0.0,
                        stress=(0.0, 0.0, 0.0)) -> None:
        """Change a registered boundary (e.g. ramp an inlet) between runs. The
        arguments are those of :meth:`add_boundary`; what is not given goes back
        to its default, also ``stress``. An inlet profile stays until a new one
        is given."""
        self._check_velocity(velocity)
        _set_boundary(self, id, kind, velocity, density, scalar, scalar_bc, slip_length,
                      amplitude, scalar_transfer, stress)
        self._note_kind(id, kind)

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
                     forchheimer: float | None = None) -> int:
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
              the coupling is explicit, see docs/methods.md §13.1 for the
              lightest stable bodies),
            - ``stiffness`` k, or ``reduced_velocity`` U* = U / (f_n D) with
              the flow speed ``U`` and body size ``D`` (f_n = sqrt(k/m) / 2 pi),
            - ``damping``: damping ratio zeta (default 0),
            - ``dof``: free axes, e.g. "y" (default, transverse) or "xy".

            On the free axes ``velocity`` is the initial velocity. See
            :meth:`body_displacement`, :meth:`body_velocity`, :meth:`body_history`.
        porosity, permeability, forchheimer: with ``porosity`` the shape is
            not a solid body: the cells whose centre is inside it (the rule
            of ``method="staircase"`` and of :mod:`lattiflow.geometry`) become
            a new porous zone with these properties, as in :meth:`add_porous`
            (``permeability`` is required), and its id (128..255) is
            returned, for :meth:`update_porous`. Call once per shape, each
            with its own porosity. Boundary cells and the cells of bodies
            (ids 1..127) stay as they are; where two porous shapes overlap,
            the later one takes the cells. A zone does not move and has no
            sharp wall: ``method`` other than "auto" or "staircase",
            ``velocity``, ``angular_velocity`` and ``spring`` are errors. Add
            porous shapes before bodies with an interpolated wall and IBM
            bodies (a RuntimeError otherwise: marking the cells would remove
            them); "staircase" bodies may come first.

        Call after setting ``geometry`` (which replaces bodies too).
        """
        off = [float(offset)] * 3 if _np.isscalar(offset) else [float(o) for o in offset]
        off = (off + [0.0] * 3)[:3]
        if porosity is not None:
            _check_porous_shape(method, velocity, angular_velocity, spring, permeability)
            if self._sharp_bodies:
                raise RuntimeError("add_geometry: add porous shapes before bodies with an "
                                   "interpolated wall and IBM bodies (marking the porous cells "
                                   "would remove these bodies), or use method='staircase' for "
                                   "the bodies")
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
            ids = self.geometry
            ids[mask & ((ids == 0) | (ids >= 128))] = zone
            self.geometry = ids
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
                spring, _mesh_volume(shape) * scale**3 if spring is not None else 0.0)
            id = self._c.add_geometry_mesh(_np.ascontiguousarray(shape.vertices).ravel(),
                                           _np.ascontiguousarray(shape.triangles).ravel(),
                                           float(scale), off, method, v, w, sp, dof)
            self._sharp_bodies |= method.lower() != "staircase"
            if spring is not None:
                _experimental("A spring-mounted body in 3D")
            return id
        pts = _np.asarray(shape, dtype=_np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("2D shapes are polygons: an array of shape (n, 2)")
        sp, dof = _spring_args(spring, _polygon_area(pts) * scale**2)
        id = self._c.add_geometry_polygon(_np.ascontiguousarray(pts).ravel(), float(scale),
                                          off, method, v, w, sp, dof)
        self._sharp_bodies |= method.lower() != "staircase"
        return id

    def _motion(self, velocity, angular_velocity):
        v = _vec3(velocity if velocity is not None else [0.0] * self.dim, self.dim)
        if angular_velocity is None:
            w = [0.0] * 3
        elif _np.isscalar(angular_velocity):
            w = [0.0, 0.0, float(angular_velocity)]
        else:
            w = _vec3(angular_velocity, 3)
        return v, w

    def set_body_motion(self, id: int, velocity=None, angular_velocity=None) -> None:
        """Change the prescribed motion of an IBM body (constant until changed).
        The body moves by ``velocity`` each step and turns about its centre."""
        v, w = self._motion(velocity, angular_velocity)
        self._c.set_body_motion(int(id), v, w)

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
        """Time history of a spring-mounted body, one row per step since it was
        added (or since the last ``clear=True``): a dict of arrays of shape
        (steps, dim), ``displacement`` and ``velocity`` at the end of each
        step and ``force``, the hydrodynamic force during the step (minus the
        marker forces plus the inertia of the fluid inside the body)."""
        h = _np.asarray(self._c.body_history(int(id), bool(clear))).reshape(-1, 3, 3)
        d = self.dim
        return {"displacement": h[:, 0, :d], "velocity": h[:, 1, :d], "force": h[:, 2, :d]}

    def boundary_force(self, id: int, centre=(0.0, 0.0, 0.0)):
        """Hydrodynamic force and torque (about ``centre``) on the cells of
        boundary ``id`` (e.g. a body from :meth:`add_geometry`), lattice units
        per step. A wall or velocity boundary: momentum exchange. An IBM body:
        minus the marker forces plus the inertia of the enclosed fluid. Not
        available with a phase field or with shape links. Returns ``(force,
        torque)``: force has ``dim`` components; torque is a number in 2D, a
        3-vector in 3D."""
        c = (list(centre) + [0.0] * 3)[:3]
        r = _np.array(self._c.boundary_force(int(id), [float(v) for v in c]))
        return r[: self.dim], (r[5] if self.dim == 2 else r[3:])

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
        return self._c.add_porous(float(porosity), float(permeability),
                                  -1.0 if forchheimer is None else float(forchheimer))

    def update_porous(self, id: int, porosity: float, permeability: float,
                      forchheimer: float | None = None) -> None:
        """Change a porous zone's properties between runs."""
        self._c.update_porous(int(id), float(porosity), float(permeability),
                              -1.0 if forchheimer is None else float(forchheimer))

    # ---- scalars and buoyancy ---------------------------------------------
    def add_scalar(self, diffusivity: float, expansion: float = 0.0,
                   reference: float = 0.0, scheme: str = "lattice") -> int:
        """Add a scalar (temperature, salinity, concentration, dye) carried by
        the flow: dC/dt + u.grad C = D lap C, on D2Q5 (2D) / D3Q7 (3D).
        Returns its index (0, 1, ...; at most 4 scalars). Starts at 0
        everywhere; boundaries act on it via ``scalar`` / ``scalar_bc`` in
        :meth:`add_boundary`.

        expansion, reference: buoyancy (Boussinesq). With :attr:`gravity` set,
        the flow feels the force ``-gravity * expansion * (C - reference)``:
        expansion > 0 for temperature (warm fluid rises), < 0 for salinity.
        0 (default) keeps the scalar passive.

        scheme: ``"lattice"`` (default) or ``"weno5"``. ``"weno5"`` stores one
        value C per cell and updates it by finite volumes,
        ``d(rho C)/dt = Q - sum_faces (J C_f - D dC/dn)``, with ``J`` the mass
        that the lattice links carry through a face and ``C_f`` the
        fifth-order WENO-Z value from the upwind side; SSP-RK3 advances it once
        every m flow steps, m = floor(0.5 / sum of the largest |rho u| per
        axis), at least 1 and at most 16, 1 / (4 dim diffusivity) and the
        steps left in :meth:`run`; the flow feels its buoyancy at the middle
        of that window. A constant stays constant to round-off. Use it for sharp scalars of very low diffusivity that the
        grid does not resolve (cell Peclet number >> 1, e.g. salt beside heat):
        the lattice scalar oscillates there. Where the grid resolves the
        scalar it is not more accurate than ``"lattice"``. It needs
        ``diffusivity <= 1 / (4 dim)``. Walls, resting bodies, inlets with a
        fixed ``scalar`` value, outlets and sponge layers work; at an outlet
        backflow carries the value of the last cell. :meth:`run` raises for
        immersed (IBM) bodies, porous zones, the adjoint and Flux / Robin
        scalar boundaries. It has no populations and cannot be checkpointed.
        Guide: docs/scalar-porous-guide.md.
        """
        if scheme not in ("lattice", "weno5"):
            raise ValueError(f"scheme must be 'lattice' or 'weno5', got {scheme!r}")
        if scheme == "lattice":
            i = self._c.add_scalar(float(diffusivity))
        else:
            i = self._c.add_scalar(float(diffusivity), scheme)
            self._weno_scalars = {*getattr(self, "_weno_scalars", ()), i}  # for lf.check
        if expansion != 0.0:
            if self.dim == 3:
                _experimental("Buoyant convection in 3D")
            self.set_buoyancy(i, expansion, reference)
        return i

    def set_buoyancy(self, i: int, expansion: float, reference: float = 0.0) -> None:
        """Change how scalar ``i`` acts on the flow (see :meth:`add_scalar`)."""
        self._c.set_buoyancy(int(i), float(expansion), float(reference))
        if self.dim == 3 and expansion != 0.0:
            _experimental("Buoyant convection in 3D")

    num_scalars = property(lambda self: self._c.num_scalars)

    def scalar_diffusivity(self, i: int = 0) -> float:
        return self._c.scalar_diffusivity(int(i))

    def set_scalar(self, values, i: int = 0) -> None:
        """Set scalar ``i``: a number, or an array of shape ``shape``."""
        if _np.isscalar(values):
            self._c.set_scalar_uniform(float(values), int(i))
            return
        v = _np.asarray(values, dtype=_np.float64)
        if v.shape != self.shape:
            raise ValueError(f"scalar field must have shape {self.shape}, got {v.shape}")
        self._c.set_scalar(_np.ascontiguousarray(v).ravel(), int(i))

    def scalar(self, i: int = 0) -> _np.ndarray:
        """Scalar ``i``, shape ``shape`` (boundary cells show their boundary value)."""
        return self._c.scalar(int(i)).reshape(self.shape)

    def total_scalar(self, i: int = 0) -> float:
        """Sum of scalar ``i`` over the fluid cells; of rho C with ``scheme="weno5"``."""
        return self._c.total_scalar(int(i))

    def set_scalar_diffusivity(self, i: int, diffusivity: float) -> None:
        """Change the diffusivity of scalar ``i`` between runs."""
        self._c.set_scalar_diffusivity(int(i), float(diffusivity))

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
            f = _np.ascontiguousarray(f).ravel()
        self._c.set_scalar_source(int(i), float(rate), _vec3(velocity, self.dim), f)
        self._sources[int(i)] = bool(rate) or any(_vec3(velocity, self.dim)) or bool(f.any())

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
        direction. The vortex force of a Stokes drift u_s(z) is the one of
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
        if sponge is not None and (drag is not None or rotation is not None):
            if drag is not None or self.dim != 3:
                raise NotImplementedError(
                    "a sponge layer (set_sponge) cannot be used together with set_drag"
                    + ("" if self.dim == 3 else " or, in 2D, set_rotation") + " yet")
            if planes is None:
                planes = _np.tile(rotation, (self.shape[2], 1))
        if planes is not None:
            if drag is not None:
                raise NotImplementedError("a drag (set_drag) cannot be used together with a "
                                          "rotation that changes with z (a Stokes drift) yet")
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

    # ---- two-phase flow (phase field) ---------------------------------------
    def add_phase_field(self, rho_light: float, rho_heavy: float, nu_light: float,
                        nu_heavy: float, sigma: float, width: float = 4.0,
                        mobility: float = 0.02) -> None:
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

        Call after the geometry is set, then :meth:`set_phase`. Afterwards
        :meth:`density` is ``rho(phi)``, :meth:`velocity` the fluid velocity,
        :meth:`pressure` the hydrodynamic pressure. :attr:`gravity` gives the
        force ``rho(phi) g`` and :attr:`body_force` adds a uniform force (e.g.
        ``-rho_mean g`` for a periodic direction). Walls (also moving) act
        with a 90 degree contact angle. Not combinable with scalars, porous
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
        self._c.add_phase_field(float(rho_light), float(rho_heavy), float(nu_light),
                                float(nu_heavy), float(sigma), float(width), float(mobility))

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
        ``rho = rho_light + phi * (rho_heavy - rho_light)`` is close enough
        (a constant added to p changes nothing)."""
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
        the flow, ``field=s`` scalar ``s``. A copy, in double precision."""
        p = self._c.populations(int(field))
        return p.reshape(*self.shape, p.size // self.num_cells)

    def set_populations(self, values, field: int = -1) -> None:
        """Set the populations of the flow (``field=-1``) or of scalar ``field``,
        shape ``(*shape, q)``. Setting all of them restores a state saved with
        :meth:`populations` (in double precision, to round-off)."""
        v = _np.ascontiguousarray(values, dtype=_np.float64)
        if v.shape[:-1] != self.shape:
            raise ValueError(f"the populations must have shape {self.shape + ('q',)}, got {v.shape}")
        self._c.set_populations(v.ravel(), int(field))

    def set_tau(self, tau: float) -> None:
        """Change the relaxation time (viscosity) between runs."""
        self._c.set_tau(float(tau))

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
        settings and start again from zero samples."""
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
        self._c.set_brinkman(_np.ascontiguousarray(a).ravel())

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
        self._c.set_geometry(_np.ascontiguousarray(ids, dtype=_np.uint8).ravel())
        self._geometry_set = True
        self._sharp_bodies = False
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
        """
        if field is None:
            self._c.set_body_force_field(_np.zeros(0))
            return
        f = _np.asarray(field, dtype=_np.float64)
        if f.shape != (self.dim,) + self.shape:
            raise ValueError(f"the body force field must have shape {(self.dim,) + self.shape}, "
                             f"got {f.shape}")
        self._c.set_body_force_field(_np.ascontiguousarray(f).ravel())

    # ---- running and results ----------------------------------------------
    def run(self, steps: int) -> "Solver":
        """Advance ``steps`` time steps (other Python threads keep running)."""
        _run_steps(self, steps)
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
        the wall temperatures and the fluid height. All forms are equal for a
        statistically steady state (Ahlers, Grossmann & Lohse 2009).

        Both walls need a fixed value of the scalar: a flux, transfer or
        no-flux wall, and a diffusivity per cell, raise an error.
        """
        return self._c.nusselt(int(i), int(axis), -1.0 if delta is None else float(delta),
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
        self._c.start_averaging([str(f) for f in fields], int(every), bool(products))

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


class _NotOnRefinedGrid(AttributeError, NotImplementedError):
    """A call of :class:`Solver` that :class:`RefinedSolver` does not have yet."""


class _MethodNotOnRefinedGrid(_NotOnRefinedGrid, ValueError):
    """The same for a value of an argument (a ValueError before 0.3.0 and still one)."""


def _copied(a):
    """Arguments with copies of their NumPy arrays."""
    if isinstance(a, _np.ndarray):
        return a.copy()
    if type(a) in (tuple, list):
        return type(a)(_copied(v) for v in a)
    if type(a) is dict:
        return {k: _copied(v) for k, v in a.items()}
    return a


def _no_stress(stress):
    if stress is not None and _np.any(stress):
        raise NotImplementedError("stress= is not available on a refined grid yet")


def _setup(state: bool = False):
    """A RefinedSolver method that sets the run up: see RefinedSolver._call."""
    def wrap(method):
        @_functools.wraps(method)
        def call(self, *args, **kwargs):
            return self._call(method, args, kwargs, state)
        return call
    return wrap


class RefinedSolver:
    """Lattice Boltzmann on a block-structured, statically refined grid.

    The level-0 grid (``shape``, multiples of ``block_size``) is split into
    square (2D) / cubic (3D) blocks of ``block_size`` cells per edge;
    blocks can be refined (half the cell size per level) inside boxes and
    around chosen boundaries. Each level runs with its own time step
    (a level-L cell is updated 2^L times per level-0 step) and
    tau_L = 2^L (tau - 1/2) + 1/2, so the viscosity is uniform. Velocities are
    in the same lattice units on every level::

        sim = lf.RefinedSolver((512, 128), tau=0.55, device="gpu")
        wall = sim.add_boundary("wall")
        cyl = sim.add_boundary("wall")
        sim.build(geometry=lambda x, y: np.where((x - 100)**2 + (y - 64)**2 < 100, cyl, 0),
                  refine=[((80, 44), (200, 84), 1)],     # (lo, hi, level), level-0 units
                  refine_near={cyl: 2})                   # level 2 around the cylinder
        sim.run(10_000)                                   # level-0 steps
        u = sim.velocity()                                # on the finest level's grid

    block_size: cells per block edge, 16 (default), 32 or 64. Larger blocks
        have less halo overhead per cell but refine in coarser pieces; the
        level-0 shape must be a multiple of it. A build from source has 32
        and 64 only if configured with
        ``-DLATTIFLOW_BLOCK_SIZES="16;32;64"``.

    collision, trt_lambda, smagorinsky, hrr_sigma: as for :class:`Solver`,
        on every level. The limit of Lambda uses the relaxation time of the
        level: ``min(trt_lambda, s (1/10 + 20 s))`` with ``s = tau_L - 1/2``. The Smagorinsky
        filter width is the local cell size (docs/methods.md section 14).

    2D: D2Q9; 3D: D3Q19 (default) or D3Q27, with ``geometry(x, y, z)``.

    refine: the inputs of a uniform grid plus the refinement. With
        ``refine=[(lower, upper, level), ...]`` here (boxes as in
        :meth:`build`; an empty list for no refinement) the solver is used
        like :class:`Solver`: boundaries, ``sim.geometry = ids`` (an id array
        on the level-0 grid, or a function), bodies, the initial state, then
        ``run``. There is no call to :meth:`build`: the blocks are created at
        the first run or the first read of a result, from all that was given
        until then. A change of the geometry after that creates them again
        from the inputs, as long as no step has run; later it is an error.
        ``lattiflow.Solver(shape, ..., refine=[...])`` returns this object.
        Fields come on the uniform grid of the finest level (``level=...``
        for another one).
    """

    def __init__(self, shape, lattice: str | None = None, tau: float = 0.6,
                 device: str = "auto", precision: str = "double", block_size: int = 16,
                 collision: str = "bgk", trt_lambda: float = 3.0 / 16.0,
                 smagorinsky: float = 0.0, refine=None, hrr_sigma: float = 0.995):
        shape = tuple(int(s) for s in shape)
        if len(shape) not in (2, 3):
            raise ValueError("shape must be (nx, ny) or (nx, ny, nz)")
        if lattice is None:
            lattice = "D2Q9" if len(shape) == 2 else "D3Q19"
        if refine is not None:
            refine = self._boxes(refine, len(shape))
            if any(n % int(block_size) for n in shape):
                raise ValueError(
                    f"a refined grid is made of blocks of {int(block_size)} cells per edge: "
                    f"shape {shape} must be a multiple of {int(block_size)} on every axis "
                    f"(nearest: {tuple(max(1, round(n / int(block_size))) * int(block_size) for n in shape)})")
        initialize()
        nz = shape[2] if len(shape) == 3 else 1
        self._core_args = (lattice.upper(), (shape[0], shape[1], nz), float(tau),
                           device, precision, int(block_size), collision,
                           float(trt_lambda), float(smagorinsky), float(hrr_sigma))
        self._c = _core.RefinedSolver(*self._core_args)
        if smagorinsky:
            _experimental("The Smagorinsky LES model (smagorinsky > 0)")
        self._shape = shape
        self._force = (0.0,) * len(shape)
        self._gravity = (0.0,) * len(shape)
        self._amplitudes = {}  # id -> (amplitude(t), arguments): time-dependent inlets
        self._timed = {}  # name -> [every, update(step, every), step of the last update] (Simulation)
        self._kinds = {}  # boundary id -> kind: the inlets and outlets, for lattiflow.ecs
        self._porous_shapes = []  # (zone id, inside(x, y, z)), marked in build()
        self._solid_shapes = []  # (wall id, inside(x, y, z)) of staircase bodies, marked in build()
        self._wall_shapes = []  # the same for bodies with an interpolated wall (the solver marks them)
        self._geometry_fn = None  # the cell ids at points, as build() got them (for _cell_ids)
        self._geometry = None  # what `geometry = ...` got: used by build() without geometry
        self._refine = refine  # boxes of the constructor: the blocks are created when needed
        self._sources = {}      # scalar index -> it has a source term (set_scalar_source)
        self._sponge = False    # a sponge layer that relaxes a scalar is set (set_sponge)
        self._damping = None    # "sponge" (set_sponge) or "drag" (set_drag, set_rotation)
        self._drag = self._rotation = None
        self._near = None  # refine_near of an explicit build(), kept for _regrid
        self._log = []  # with refine=: (needs the blocks, method, args, kwargs) until the first step
        self._noting = True  # False while a noted call runs (its inner calls are not noted)
        self._started = False  # with refine=: a step was run, the blocks stay
        self._run_seconds, self._mlups = 0.0, None  # of the last run()

    @staticmethod
    def _boxes(refine, dim):
        """``refine`` as a list of (lower, upper, level), checked."""
        boxes = []
        for box in refine:
            try:
                lo, hi, level = box
                lo, hi = [float(v) for v in lo], [float(v) for v in hi]
            except (TypeError, ValueError):
                raise ValueError("refine must be a list of boxes (lower, upper, level), e.g. "
                                 f"[((16, 16), (48, 32), 1)]; got the entry {box!r}") from None
            if len(lo) != dim or len(hi) != dim or any(b <= a for a, b in zip(lo, hi)):
                raise ValueError(f"a refine box needs {dim} lower and {dim} upper coordinates "
                                 f"with upper > lower, got {box!r}")
            if int(level) != level or not 1 <= level <= 7:
                raise ValueError(f"the level of a refine box is an integer from 1 to 7, "
                                 f"got {level!r}")
            boxes.append((tuple(lo), tuple(hi), int(level)))
        return boxes

    # ---- the blocks are created when needed (refine= in the constructor) ------
    def __getattr__(self, name):
        if not name.startswith("_") and hasattr(Solver, name):
            raise _NotOnRefinedGrid(
                f"Solver.{name} is not available on a refined grid yet (this is a "
                f"lattiflow.RefinedSolver; docs/user-guide/grid-refinement.md lists what is)")
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def _ready(self) -> None:
        """With ``refine=`` in the constructor: create the blocks now if they
        do not exist yet."""
        if self._refine is not None and not self._c.num_levels:
            try:
                self.build()
            except AttributeError as e:  # in a property Python would hide it behind __getattr__
                raise RuntimeError(f"creating the blocks failed: {e}") from e

    def _call(self, method, args, kwargs, state: bool = False):
        """Run ``method``. With ``refine=`` in the constructor the call is
        also kept until the first step, so that the blocks can be created
        (again) from the inputs. ``state``: the call needs the blocks
        (initial values); it waits for them."""
        if self._refine is None or not self._noting:
            return method(self, *args, **kwargs)
        entry = None
        if self._started or self._c.time_step > 0:
            self._log.clear()  # the run has started: the blocks stay
            self._started = True
        else:
            entry = (state, method, _copied(args), _copied(kwargs))
            self._log.append(entry)
            if state and not self._c.num_levels:
                return None
        self._noting = False  # calls made inside are part of this one
        try:
            return method(self, *args, **kwargs)
        except Exception:  # a refused call is not repeated
            self._log = [e for e in self._log if e is not entry]
            raise
        finally:
            self._noting = True

    def _replay(self, state: bool) -> None:
        for entry in list(self._log):
            st, method, args, kwargs = entry
            if st != state:
                continue
            self._noting = False
            try:
                method(self, *args, **kwargs)
            except Exception:
                # An initial value is checked only here, after its call: leave it out and
                # keep the others for the next time the blocks are created.
                self._log = [e for e in self._log if e is not entry]
                if state:
                    self._regrid("an initial value")
                raise
            finally:
                self._noting = True

    def _regrid(self, what: str) -> None:
        """A change of the geometry (``what``) when the blocks exist: with
        ``refine=`` in the constructor and no step run, start again from the
        inputs (the blocks are created anew when needed)."""
        if not self._c.num_levels:
            return
        if self._refine is None:
            raise RuntimeError(f"{what}: the refinement is static, give it before build() "
                               "(or pass refine= to the constructor: the blocks are then "
                               "created from the inputs when the run starts)")
        if self._started or self._c.time_step > 0:
            raise RuntimeError(f"{what} is not available on a refined grid after the run has "
                               "started yet: the blocks are created once, from the geometry "
                               "given before the first step")
        self._c = _core.RefinedSolver(*self._core_args)
        self._amplitudes, self._porous_shapes, self._solid_shapes = {}, [], []
        self._wall_shapes = []
        self._sources, self._sponge, self._damping = {}, False, None
        self._drag = self._rotation = None
        self._geometry_fn = None
        self._replay(state=False)

    @property
    def shape(self) -> tuple[int, ...]:
        """Level-0 grid size."""
        return self._shape

    @property
    def dim(self) -> int:
        return len(self._shape)

    lattice = property(lambda self: self._c.lattice)
    device = property(lambda self: self._c.device)
    precision = property(lambda self: self._c.precision)
    backend = property(lambda self: self._c.backend)
    block_size = property(lambda self: self._c.block_size, doc="Cells per block edge.")
    collision = property(lambda self: self._c.collision,
                         doc="'bgk', 'trt', 'mrt' or 'hrr'.")
    trt_lambda = property(lambda self: self._c.trt_lambda, doc="TRT / MRT magic parameter Lambda.")
    smagorinsky = property(lambda self: self._c.smagorinsky,
                           doc="Smagorinsky constant Cs (0 = no LES).")
    hrr_sigma = property(lambda self: self._c.hrr_sigma, doc="HRR blending parameter sigma.")
    viscosity = property(lambda self: (self._c.tau(0) - 0.5) / 3.0,
                         doc="Kinematic viscosity (level-0 lattice units; the same on every "
                             "level), without the LES eddy viscosity.")
    num_levels = property(lambda self: self._ready() or self._c.num_levels,
                          doc="Number of levels (after build).")
    num_cells = property(lambda self: self._ready() or self._c.num_cells,
                         doc="Cells of all levels.")
    num_fluid_cells = property(lambda self: self._ready() or self._c.num_fluid_cells)
    memory_bytes = property(lambda self: self._ready() or self._c.memory_bytes)
    time_step = property(lambda self: self._c.time_step, doc="Level-0 steps run.")
    mlups = property(lambda self: self._mlups or 0.0,
                     doc="Cell updates per second of the last run() (fine cells count 2^L).")
    run_seconds = property(lambda self: self._run_seconds,
                           doc="Seconds that the solver needed for the last run().")

    def tau(self, level: int = 0) -> float:
        """Relaxation time on a level."""
        return self._c.tau(int(level))

    @property
    def blocks(self) -> list[tuple[int, tuple[float, ...], float]]:
        """(level, lower corner, edge length) of every block, level-0 units."""
        self._ready()
        return [(lv, tuple(lo[: self.dim]), size) for lv, lo, size in self._c.blocks()]

    def __repr__(self) -> str:
        if self._refine is not None and not self._c.num_levels:
            return (f"lattiflow.RefinedSolver(shape={self.shape}, refine={self._refine}, "
                    f"blocks not created yet, device='{self.device}', "
                    f"precision='{self.precision}')")
        return (f"lattiflow.RefinedSolver(shape={self.shape}, levels={self._c.num_levels}, "
                f"blocks={len(self._c.blocks())}, device='{self.device}', "
                f"precision='{self.precision}')")

    @_setup()
    def add_boundary(self, kind: str = "wall", velocity=(0.0, 0.0, 0.0),
                     density: float = 1.0, scalar=None, scalar_bc="auto",
                     slip_length: float = 0.0, amplitude=1.0, scalar_transfer=0.0,
                     stress=None) -> int:
        """Register a boundary behaviour (see :meth:`Solver.add_boundary`).
        ``slip_length`` is in level-0 cells; an inlet profile is a function
        ``f(x, y[, z])`` of the cell centres in level-0 units, evaluated on
        every level, or an array of shape ``(dim, *shape)`` on the level-0
        grid: every cell of every level then takes the value of the level-0
        cell that holds its centre (no interpolation, so values of cells
        that are not inlet cells never mix in). ``stress`` is not available
        on a refined grid yet."""
        _no_stress(stress)
        id = _set_boundary(self, None, kind, velocity, density, scalar, scalar_bc,
                           slip_length, amplitude, scalar_transfer)
        self._kinds[id] = kind.lower()
        return id

    @_setup()
    def update_boundary(self, id: int, kind: str = "wall", velocity=(0.0, 0.0, 0.0),
                        density: float = 1.0, scalar=None, scalar_bc="auto",
                        slip_length: float = 0.0, amplitude=1.0, scalar_transfer=0.0,
                        stress=None) -> None:
        _no_stress(stress)
        _set_boundary(self, id, kind, velocity, density, scalar, scalar_bc, slip_length,
                      amplitude, scalar_transfer)
        self._kinds[int(id)] = kind.lower()

    def _set_profile(self, id, profile):
        dim = self.dim
        if not callable(profile):
            u = _np.array(profile, dtype=_np.float64)  # a copy: read again on every level

            def profile(*pts):
                return u[(slice(None),) + _level0_cell(pts)]

        self._c.set_boundary_profile(int(id),
                                     lambda x, y, z: _profile_values(profile, dim, x, y, z))

    @_setup()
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
        return self._c.add_porous(float(porosity), float(permeability),
                                  -1.0 if forchheimer is None else float(forchheimer))

    @_setup()
    def update_porous(self, id: int, porosity: float, permeability: float,
                      forchheimer: float | None = None) -> None:
        """Change a porous zone's properties between runs."""
        self._c.update_porous(int(id), float(porosity), float(permeability),
                              -1.0 if forchheimer is None else float(forchheimer))

    def add_geometry(self, shape, scale: float = 1.0, offset=0.0, method: str = "auto",
                     velocity=None, angular_velocity=None,
                     porosity: float | None = None, permeability: float | None = None,
                     forchheimer: float | None = None, spring=None) -> int:
        """Add a solid body and return its id; with ``porosity``, fill the
        shape with a porous zone instead and return the zone id.

        As :meth:`Solver.add_geometry`, with the same ``method``: "auto"
        (a body at rest: "interpolated"; a moving body: "ibm"),
        "interpolated", "staircase" or "ibm". shape: 2D polygon (array
        (n, 2)), 3D :class:`Mesh`, ``(vertices, triangles)`` or an STL path;
        scale, offset: placement in level-0 cells.

        method "interpolated": a resting body whose wall acts at its exact
        position (interpolated bounce-back, second order), as on
        :class:`Solver`. The cells of every level whose centre is inside the
        shape become a wall, over what the ``geometry`` gives there, and the
        wall distances are taken from the shape with the cell size of the
        level. The body must lie inside one level, its surface at
        least 2 cells of that level away from the other levels: refine around
        it with ``refine_near={id: level}`` or a ``refine`` box (:meth:`build`
        reports the place otherwise). Returns the boundary id, for
        :meth:`boundary_force`. Call before :meth:`build`.

        method "ibm": an immersed-boundary body. It runs on the finest level
        that holds its centre, with markers at that level's resolution,
        forced and moved at every step of that level. Every cell within 3
        cells (of that level) of the body must be on that level: add the body
        *before* :meth:`build` and refine around it with
        ``refine_near={id: level}`` (a moving body also needs a ``refine``
        box over its path). velocity, angular_velocity: prescribed motion in
        level-0 lattice units (angular velocity per level-0 step).
        spring: a spring-mounted body, as :meth:`Solver.add_geometry`, with
        mass, stiffness, U and D in level-0 lattice units. Its motion is
        advanced with the time step of its level; the level must cover the
        whole path (the run stops with the place otherwise). See
        :meth:`body_history`.
        porosity, permeability, forchheimer: as in :meth:`Solver.add_geometry`:
        :meth:`build` marks the cells of every level whose centre is inside
        the shape with a new porous zone, where its ``geometry`` gives 0
        (fluid) or an earlier porous zone; boundary cells stay. Call before
        :meth:`build`; ``method`` is not used, and ``velocity`` and
        ``angular_velocity`` are errors. The zone must lie inside one level,
        like every porous zone. In 3D the cells are found by the voxelizer
        of :func:`lattiflow.geometry.from_stl` on the bounding box of the
        shape at the level of the cells (about 160 bytes per cell of that
        box while :meth:`build` runs).
        method "staircase": a resting solid body as on :class:`Solver`:
        :meth:`build` marks the cells of every level whose centre is inside
        the shape as a no-slip wall (plain bounce-back, the wall half-way
        between the cells, a staircase at the local resolution), where its
        ``geometry`` gives fluid or a porous zone. Returns the boundary id,
        for :meth:`boundary_force`. Call before :meth:`build`.
        """
        kind = self._wall_method(method, velocity, angular_velocity, porosity, spring)
        if kind == "staircase" or (self._refine is not None
                                   and (kind == "interpolated" or porosity is not None)):
            self._regrid("add_geometry with a shape marked on the cells")
        return self._call(RefinedSolver._add_geometry,
                          (shape, scale, offset, method, velocity, angular_velocity, porosity,
                           permeability, forchheimer, spring), {})

    def _wall_method(self, method, velocity, angular_velocity, porosity=None, spring=None):
        """``method`` of :meth:`add_geometry` in lower case, with "auto" as on
        :class:`Solver`: "interpolated" for a body at rest, "ibm" for a
        moving one (a porous shape keeps "auto")."""
        kind = str(method).lower()
        if kind == "auto" and porosity is None:
            v, w = Solver._motion(self, velocity, angular_velocity)
            kind = "ibm" if spring is not None or any(c != 0.0 for c in v + w) else "interpolated"
        return kind

    def _inside(self, shape, scale, off):
        """``inside(x, y, z)``: True where the points (level-0 units) are in
        the shape placed by ``scale`` and ``off``."""
        if self.dim == 3:
            if isinstance(shape, (str, _os.PathLike)):
                shape = load_stl(shape)
            elif isinstance(shape, tuple) and len(shape) == 2:
                shape = Mesh(*shape)
            if not isinstance(shape, Mesh):
                raise ValueError("3D shapes are an STL path, a Mesh or (vertices, triangles)")
            self._in_domain(float(scale) * _np.asarray(shape.vertices) + off)
            return _functools.partial(_inside_mesh, shape, float(scale), off, {})
        pts = _np.asarray(shape, dtype=_np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("2D shapes are polygons: an array of shape (n, 2)")
        from .geometry import _inside_polygon  # noqa: PLC0415  (it imports this module)

        polygon = float(scale) * pts + off[:2]
        self._in_domain(polygon)

        def inside(x, y, z):
            return _inside_polygon(polygon, x, y)

        return inside

    def _in_domain(self, points):
        if any(points[:, a].max() <= 0 or points[:, a].min() >= n for a, n in enumerate(self.shape)):
            raise ValueError("add_geometry: the shape covers no cell centre: it lies outside the "
                             "domain (check its placement and scale)")

    def _add_geometry(self, shape, scale, offset, method, velocity, angular_velocity,
                      porosity, permeability, forchheimer, spring):
        method = str(method).lower()
        off = [float(offset)] * 3 if _np.isscalar(offset) else [float(o) for o in offset]
        off = (off + [0.0] * 3)[:3]
        if porosity is not None:
            _check_porous_shape("auto", velocity, angular_velocity, spring, permeability)
            if self._c.num_levels:
                raise RuntimeError("RefinedSolver.add_geometry: add porous shapes before build() "
                                   "(the cells are marked there)")
            inside = self._inside(shape, scale, off)
            zone = self.add_porous(porosity, permeability, forchheimer)
            self._porous_shapes.append((zone, inside))
            return zone
        if permeability is not None or forchheimer is not None:
            raise ValueError("add_geometry: permeability and forchheimer describe a porous zone; "
                             "give porosity too")
        if method == "staircase":
            if velocity is not None or angular_velocity is not None or spring is not None:
                raise ValueError("add_geometry: a staircase body does not move; give "
                                 "method='ibm' for a moving body")
            inside = self._inside(shape, scale, off)
            id = self.add_boundary("wall")
            self._solid_shapes.append((id, inside))
            return id
        v, w = Solver._motion(self, velocity, angular_velocity)
        walls = self._wall_method(method, velocity, angular_velocity,
                                  spring=spring) == "interpolated"
        if walls:  # the solver marks the cells; `inside` is for the ids this class reports
            self._wall_shapes.append([None, self._inside(shape, scale, off)])
        try:
            id = self._add_body(shape, scale, off, method, v, w, spring, ibm=not walls)
        except Exception:
            if walls:
                self._wall_shapes.pop()
            raise
        if walls:
            self._wall_shapes[-1][0] = id
        return id

    def _add_body(self, shape, scale, off, method, v, w, spring, ibm):
        if isinstance(shape, (str, _os.PathLike)):
            shape = load_stl(shape)
        elif isinstance(shape, tuple) and len(shape) == 2:
            shape = Mesh(*shape)
        if isinstance(shape, Mesh):
            sp, dof = _spring_args(
                spring, _mesh_volume(shape) * scale**3 if spring is not None else 0.0)
            id = self._c.add_geometry_mesh(_np.ascontiguousarray(shape.vertices).ravel(),
                                           _np.ascontiguousarray(shape.triangles).ravel(),
                                           float(scale), off, method, v, w, sp, dof)
            if ibm:
                _experimental("An immersed body on a refined grid in 3D")
            if spring is not None:
                _experimental("A spring-mounted body in 3D")
            return id
        pts = _np.asarray(shape, dtype=_np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("2D shapes are polygons: an array of shape (n, 2)")
        sp, dof = _spring_args(spring, _polygon_area(pts) * scale**2)
        return self._c.add_geometry_polygon(_np.ascontiguousarray(pts).ravel(), float(scale),
                                            off, method, v, w, sp, dof)

    @_setup()
    def set_body_motion(self, id: int, velocity=None, angular_velocity=None) -> None:
        """Change the prescribed motion of an IBM body (level-0 units: lattice
        velocity, angular velocity per level-0 step)."""
        v, w = Solver._motion(self, velocity, angular_velocity)
        self._c.set_body_motion(int(id), v, w)

    def body_position(self, id: int):
        """Current centre (surface centroid) of an IBM body, level-0 units."""
        return _np.array(self._c.body_position(int(id)))[: self.dim]

    def body_displacement(self, id: int):
        """Centre of an IBM body minus its centre when it was placed (level-0 units)."""
        return _np.array(self._c.body_displacement(int(id)))[: self.dim]

    def body_velocity(self, id: int):
        """Current velocity of an IBM body (lattice units)."""
        return _np.array(self._c.body_velocity(int(id)))[: self.dim]

    def body_history(self, id: int, clear: bool = False) -> dict:
        """Time history of a spring-mounted body, as :meth:`Solver.body_history`:
        one row per level-0 step (a step of :meth:`run`), level-0 units.
        ``displacement`` and ``velocity`` are at the end of the step, ``force``
        is the mean over the 2^L steps of the body's level in it (the value of
        :meth:`boundary_force` after that step). ``id`` is the body id of
        :meth:`add_geometry`; ``clear=True`` empties the record after reading."""
        return Solver.body_history(self, id, clear)

    def body_level(self, id: int) -> int:
        """Level an IBM body runs on (-1 before :meth:`build`)."""
        return self._c.body_level(int(id))

    def boundary_force(self, id: int, centre=(0.0, 0.0, 0.0)):
        """Force and torque (about ``centre``, level-0 cells) on wall or body
        ``id``, as :meth:`Solver.boundary_force`. A boundary id of the
        :meth:`build` geometry (a channel wall, a staircase body): momentum
        exchange over its links on every level, at the end of the last
        level-0 step. An IBM body: minus the marker forces plus the inertia
        of the enclosed fluid, averaged over the steps of its level in the
        last level-0 step. Level-0 units per level-0 step (2D: per level-0
        cell of length). Returns ``(force, torque)``: torque is a number in
        2D, a 3-vector in 3D."""
        self._ready()
        c = (list(centre) + [0.0] * 3)[:3]
        r = _np.array(self._c.boundary_force(int(id), [float(v) for v in c]))
        return r[: self.dim], (r[5] if self.dim == 2 else r[3:])

    def build(self, geometry=None, refine=(), refine_near=None) -> None:
        """Create the blocks (once; the refinement is static).

        geometry: function ``f(x, y)`` (2D) or ``f(x, y, z)`` of cell-centre
            coordinates in level-0 units (NumPy arrays) returning a cell id
            per point: 0 = fluid, or an id from :meth:`add_boundary`. Called
            for every level, so curved shapes follow the local resolution.
            Level-0 cell (i, j) spans [i, i+1) x [j, j+1). Porous shapes
            of :meth:`add_geometry` are marked afterwards, on its fluid cells.
        refine: list of ``(lo, hi, level)`` boxes in level-0 units; blocks
            overlapping a box are refined to that level.
        refine_near: ``{boundary_id: level}``: refine every block containing
            cells of that boundary to the level; with the id of an IBM body
            (:meth:`add_geometry`), every block near the body.

        Neighbouring blocks differ by at most one level (added automatically).

        ``geometry`` may also be an array of cell ids on the level-0 grid
        (shape ``shape``), the form of ``Solver.geometry``: every cell of
        every level takes the id of the level-0 cell that holds its centre.
        Without ``geometry``, what ``sim.geometry = ...`` got is used. Shapes
        of :meth:`add_geometry` with ``method="staircase"`` are marked last, in
        the fluid only; a body with an interpolated wall replaces the ids under
        it, as on :class:`Solver`.
        With ``refine=`` in the constructor there is no need to call this;
        a call adds its boxes to those.
        """
        if geometry is None:
            geometry = self._geometry
        if geometry is not None and not callable(geometry):
            geometry = self._ids_function(geometry)
        if self._refine is not None:
            refine = list(self._refine) + list(refine)
            self._near = refine_near = self._near if refine_near is None else refine_near
        fn = None
        shapes = self._porous_shapes  # of add_geometry(porosity=...)
        solids = self._solid_shapes  # of add_geometry(method="staircase")
        if geometry is not None or shapes or solids:
            dim = self.dim

            def fn(x, y, z):
                ids = 0 if geometry is None else geometry(x, y) if dim == 2 else geometry(x, y, z)
                ids = _np.broadcast_to(_np.asarray(ids), x.shape)
                if ids.size and (ids.min() < 0 or ids.max() > 255):
                    raise ValueError("geometry ids must be in 0..255")
                ids = _np.array(ids, dtype=_np.uint8).ravel()
                for zone, inside in shapes:
                    ids[inside(x, y, z).ravel() & ((ids == 0) | (ids >= 128))] = zone
                for wall, inside in solids:
                    ids[inside(x, y, z).ravel() & ((ids == 0) | (ids >= 128))] = wall
                return ids

        boxes = []
        for lo, hi, level in refine:
            lo = [float(v) for v in lo] + [0.0] * (3 - len(lo))
            hi = [float(v) for v in hi] + [0.0] * (3 - len(hi))
            boxes.append((lo[:3], hi[:3], int(level)))
        near = [(int(k), int(v)) for k, v in (refine_near or {}).items()]
        self._c.build(fn, boxes, near)
        walls = list(self._wall_shapes)  # add_geometry with an interpolated wall
        if walls:
            def report(x, y, z, fn=fn):
                ids = _np.zeros(x.size, dtype=_np.uint8) if fn is None else fn(x, y, z)
                for wall, inside in walls:
                    ids[inside(x, y, z).ravel()] = wall
                return ids

            fn = report
        self._geometry_fn = fn
        if self._refine is not None:  # for _regrid
            self._refine, self._geometry = refine, geometry
        self._replay(state=True)  # with refine= in the constructor: the initial values given

    def _ids_function(self, ids):
        """An id array on the level-0 grid as a function of points."""
        ids = _np.asarray(ids)
        if ids.shape != self.shape:
            raise ValueError(f"geometry must have shape {self.shape} (the level-0 grid) or be "
                             f"a function of the cell centres, got shape {ids.shape}")
        if ids.dtype == bool:
            raise TypeError("pass boundary ids, not a boolean mask "
                            "(e.g. ids = np.where(mask, wall, 0))")
        if ids.min(initial=0) < 0 or ids.max(initial=0) > 255:
            raise ValueError("geometry ids must be in 0..255")
        ids = _np.array(ids, dtype=_np.uint8)  # a copy: read again for every level
        return lambda *pts: ids[_level0_cell(pts)]

    @property
    def geometry(self) -> _np.ndarray:
        """Cell ids on the level-0 grid, shape ``shape``: 0 = fluid, 1..127 a
        boundary, 128..255 a porous zone; the ids that the cells of every
        level take come from the same geometry at their own centres.

        Setting it is the form of :class:`Solver`: an id array on the level-0
        grid (a cell of a finer level takes the id of the level-0 cell that
        holds its centre, so walls stay where the level-0 grid has them) or a
        function ``f(x, y[, z])`` of cell centres as in :meth:`build`, which
        follows curved walls on every level. Set it before :meth:`build`.
        With ``refine=`` in the constructor it can be set until the first
        step: the blocks are created anew."""
        fn = self._geometry_fn
        if fn is None and self._geometry is None:
            return _np.zeros(self.shape, dtype=_np.uint8)
        pts = [(c + 0.5).ravel() for c in _np.indices(self.shape)]
        if fn is not None:
            pts += [_np.zeros(pts[0].size)] * (3 - self.dim)
            return _np.asarray(fn(*pts), dtype=_np.uint8).reshape(self.shape)
        g = self._geometry
        if not callable(g):
            return _np.array(g, dtype=_np.uint8)
        return _np.array(_np.broadcast_to(g(*pts), pts[0].shape), dtype=_np.uint8).reshape(self.shape)

    @geometry.setter
    def geometry(self, ids) -> None:
        if not callable(ids):
            self._ids_function(ids)  # checks the shape and the ids
            ids = _np.array(ids, dtype=_np.uint8)
        self._regrid("setting the geometry")
        self._geometry = ids

    def _cell_ids(self) -> _np.ndarray:
        """Cell ids (0 fluid, 1..127 boundary, 128..255 porous) on the uniform
        grid of the finest level: each cell has the id of the cell that owns
        it, from the geometry of :meth:`build` evaluated again at the centres
        of that level (used by :func:`lattiflow.check`)."""
        finest, shape = self._grid(None)
        ids = _np.zeros(shape, dtype=_np.uint8)
        if self._geometry_fn is None:
            return ids
        owner = self.level_map()
        for level in range(self.num_levels):
            grid = tuple(n << level for n in self.shape)
            pts = [((c + 0.5) / 2.0**level).ravel() for c in _np.indices(grid)]
            pts += [_np.zeros(pts[0].size)] * (3 - self.dim)
            a = _np.asarray(self._geometry_fn(*pts)).reshape(grid)
            for axis in range(self.dim):
                a = a.repeat(1 << (finest - level), axis=axis)
            ids[owner == level] = a[owner == level]
        return ids

    @_setup(state=True)
    def set_uniform(self, rho: float = 1.0, u=(0.0, 0.0, 0.0)) -> None:
        self._c.set_uniform(float(rho), *_vec3(u, self.dim))

    @_setup(state=True)
    def set_fields(self, rho, u) -> None:
        """Set equilibrium from fields, as :meth:`Solver.set_fields`: ``rho``
        a number or an array of shape ``shape``, ``u`` one vector or an array
        of shape ``(dim, *shape)``, both on the level-0 grid; or functions
        ``f(x, y)`` / ``f(x, y, z)`` of cell-centre coordinates (level-0
        units) evaluated on every level (``u`` returns the ``dim``
        components). With an array every cell of every level takes the value
        of the level-0 cell that holds its centre, as in :meth:`set_scalar`;
        give a function for a field that is smooth on the fine levels."""
        dim = self.dim

        def on_cells(values, shape):
            if not callable(values):
                a = _np.asarray(values, dtype=_np.float64)
                if len(shape) > dim and a.shape == (dim,):
                    a = a.reshape((dim,) + (1,) * dim)
                a = _np.broadcast_to(a, shape)

                def values(*pts):
                    return a[(...,) + _level0_cell(pts)]

            def fn(x, y, z):
                v = values(x, y) if dim == 2 else values(x, y, z)
                if len(shape) > dim:
                    v = [_np.broadcast_to(_np.asarray(c, dtype=_np.float64), x.shape) for c in v]
                else:
                    v = _np.broadcast_to(_np.asarray(v, dtype=_np.float64), x.shape)
                return _np.ascontiguousarray(v).ravel()

            return fn

        if not callable(u):
            _warn_fast(_np.asarray(u, dtype=_np.float64), "the initial velocity", stacklevel=5)
        self._c.set_fields(on_cells(rho, self.shape), on_cells(u, (dim,) + self.shape))

    # ---- full state and parameters (as in Solver) ---------------------------
    def populations(self, field: int = -1) -> _np.ndarray:
        """Populations of the flow (``field=-1``) or of scalar ``field`` on the
        uniform grid of the finest level, shape ``(*grid, q)``: each cell shows
        those of the cell that owns it, as stored (not rescaled between
        levels). A copy, in double precision; the shape of
        :meth:`Solver.populations` without refinement."""
        _, shape = self._grid(None)
        return self._c.populations(int(field)).reshape(*shape, -1)

    @_setup(state=True)
    def set_populations(self, values, field: int = -1) -> None:
        """Set the populations from an array as :meth:`populations` returns
        it (``field``: -1 for the flow, i for scalar i); a coarser cell takes the
        mean over the cells it covers, so :meth:`populations` gives the same
        values back. Without refinement this
        restores a state, as :meth:`Solver.set_populations`. With refinement
        the values that the levels exchange between steps are derived again
        from the array: the run goes on close to the first one, not bit for
        bit. Use :meth:`save_checkpoint` for an exact restart, or set the
        :meth:`interface_records` too."""
        v = _np.ascontiguousarray(values, dtype=_np.float64)
        shape = self._grid(None)[1]
        if v.shape[:-1] != shape:
            raise ValueError(f"the populations must have shape {shape + ('q',)}, got {v.shape}")
        self._c.set_populations(v.ravel(), int(field))

    def interface_cells(self, level: int) -> _np.ndarray:
        """The fluid cells of ``level`` next to another level that have a
        record (:meth:`interface_records`): indices on the uniform grid of
        ``level``, shape ``(n, dim)``."""
        self._ready()
        return self._c.interface_cells(int(level)).reshape(-1, 3)[:, :self.dim]

    def interface_records(self, level: int) -> _np.ndarray:
        """What ``level`` exchanges at the next step, the part of the state that
        :meth:`populations` does not hold: the moments of the populations
        before the last collision in the cells of :meth:`interface_cells`.

        Shape ``(n, m)``. Columns in 2D: rho, jx, jy, Sxx, Syy, Sxy, Sxyy,
        Sxxy (``S_ab = sum_i c_ia c_ib f_i``), in 3D 17 (rho, j, Sxx, Syy, Szz,
        Sxy, Sxz, Syz, Sxyy, Sxzz, Syxx, Syzz, Szxx, Szyy, Sxyz); then for every
        scalar C and the ``dim`` components of its flux."""
        n = len(self.interface_cells(level))
        m = (8 if self.dim == 2 else 17) + self.num_scalars * (1 + self.dim)
        return self._c.interface_records(int(level)).reshape(n, m)

    @_setup(state=True)
    def set_interface_records(self, values, level: int) -> None:
        """Set the records of ``level``: ``values`` as :meth:`interface_records`
        returns them. After :meth:`set_populations` of the flow and of every scalar
        (which derives the records anew) this restores a state exactly."""
        v = _np.ascontiguousarray(values, dtype=_np.float64)
        self._c.set_interface_records(v.ravel(), int(level))

    @_setup()
    def set_tau(self, tau: float) -> None:
        """Change the relaxation time (viscosity) between runs: the level-0
        value, as in the constructor; level L gets 2^L (tau - 1/2) + 1/2."""
        self._c.set_tau(float(tau))

    @_setup(state=True)
    def set_brinkman(self, alpha) -> None:
        """Brinkman field ``alpha >= 0`` on every level, as
        :meth:`Solver.set_brinkman`: a drag ``-alpha rho u``, alpha per level-0
        time step (a level-L step uses 2^-L alpha). An array of shape
        ``shape`` (the level-0 grid; finer cells get the value interpolated
        linearly between the level-0 cell centres) or a function ``f(x, y)`` /
        ``f(x, y, z)`` of cell-centre coordinates (level-0 units) evaluated on
        every level. The field may cross a level interface. All zeros removes
        it. Works with every collision model and with scalars; not with a
        sponge layer, porous zones or immersed (IBM) bodies. Not stored in a
        checkpoint: set it again before :meth:`load_checkpoint`."""
        if not callable(alpha) and _np.shape(alpha) != self.shape:
            raise ValueError(f"alpha must have shape {self.shape}, got {_np.shape(alpha)}")
        self._c.set_brinkman(self._field(alpha, "alpha"))

    def brinkman(self, level: int | None = None) -> _np.ndarray:
        """The Brinkman field per level-0 step on the uniform grid of ``level``
        (default: the finest; zeros if never set)."""
        level, shape = self._grid(level)
        return self._c.brinkman(level).reshape(shape)

    @property
    def body_force(self) -> tuple[float, ...]:
        """Uniform body force per unit volume, level-0 lattice units."""
        return self._force

    @body_force.setter
    def body_force(self, f) -> None:
        f = _vec3(f, self.dim)
        self._force = tuple(f[: self.dim])
        # kept in the order of the calls with set_uniform (the initial state depends on it)
        self._call(lambda self: self._c.set_body_force(*f), (), {}, state=True)

    @_setup(state=True)
    def set_body_force_field(self, field) -> None:
        """Steady body force per cell on every level, added to
        :attr:`body_force`, as :meth:`Solver.set_body_force_field` (after
        :meth:`build`), in level-0 lattice units.

        field: a function ``f(x, y)`` / ``f(x, y, z)`` of cell-centre
        coordinates (level-0 units) that returns the ``dim`` components,
        evaluated on every level; an array of shape ``(dim, *shape)`` (the
        level-0 grid; finer cells get the value interpolated linearly between
        the level-0 cell centres, and that of the nearest one in the outer half
        of the first and last cells, also at a periodic side); or None for no such force.

        The force may vary across a level interface. Not stored in a
        checkpoint. Not with immersed (IBM) bodies yet (:meth:`run` raises an
        error).
        """
        if callable(field):
            field = self._vector_fn(field)
        elif field is not None:
            field = _np.asarray(field, dtype=_np.float64)
            if field.shape != (self.dim,) + self.shape:
                raise ValueError(f"the body force field must be a function of position or an array "
                                 f"of shape {(self.dim,) + self.shape}, got {field.shape}")
            field = _np.ascontiguousarray(field).ravel()
        self._c.set_body_force_field(field)

    def run(self, steps: int) -> "RefinedSolver":
        """Advance ``steps`` level-0 time steps."""
        self._ready()
        _run_steps(self, steps)
        return self

    def save_checkpoint(self, path) -> None:
        """Write everything that changes in time (every level) to the binary
        file ``path``, like :meth:`Solver.save_checkpoint`."""
        self._ready()
        self._c.save_checkpoint(str(path))

    def load_checkpoint(self, path) -> None:
        """Continue the run that wrote ``path``, like
        :meth:`Solver.load_checkpoint`: build the solver as before, up to and
        including :meth:`build`, then call this in place of the initial
        condition. Running averages are not in the file: they start again
        from zero."""
        self._ready()
        _load_checkpoint(self, path)

    def _grid(self, level):
        self._ready()
        level = self.num_levels - 1 if level is None else int(level)
        if level < 0:
            raise ValueError(f"level must be 0 or more, got {level}")
        return level, tuple(n << level for n in self.shape)

    def density(self, level: int | None = None) -> _np.ndarray:
        """Density on the uniform grid of ``level`` (default: the finest).
        Finer cells are averaged, coarser cells repeated."""
        level, shape = self._grid(level)
        return self._c.density(level).reshape(shape)

    def velocity(self, level: int | None = None) -> _np.ndarray:
        """Velocity, shape ``(dim, *grid)``, on the uniform grid of ``level``."""
        level, shape = self._grid(level)
        return self._c.velocity(level).reshape((self.dim,) + shape)

    def pressure(self, level: int | None = None) -> _np.ndarray:
        """Pressure ``rho / 3`` on the uniform grid of ``level`` (default: the
        finest), as :meth:`Solver.pressure` for one phase: :meth:`density`
        times the squared speed of sound."""
        return self.density(level) / 3.0

    def level_map(self, level: int | None = None) -> _np.ndarray:
        """Refinement level covering each cell of the uniform grid of ``level``."""
        level, shape = self._grid(level)
        return self._c.level_map(level).reshape(shape)

    def device_array(self, name: str, level: int, field: int | None = None):
        """Array ``name`` of one level where the solver keeps it (GPU memory on
        a GPU), no copy; wrap it with ``cupy.from_dlpack``, ``torch.from_dlpack``
        or, for a CPU solver, ``numpy.from_dlpack``. Blocks are in the order of
        :attr:`blocks` for that level (lower corner and cell size there).

        - ``"density"``      shape ``(nblocks, B, B[, B])``, float64
        - ``"velocity"``     shape ``(dim, nblocks, B, B[, B])``, float64
        - ``"scalar"``       like density, scalar ``field`` (default 0)
        - ``"populations"``  shape ``(nblocks, B+2, B+2[, B+2], q)`` with the halo
          cells (index 0 and B+1), the solver's precision;
          flow (``field=-1``, default) or scalar ``field``

        B is :attr:`block_size`. ``"density"`` etc. are computed on the device
        into one buffer per quantity and level, equal to :meth:`density` at
        the cells that level owns; the next call overwrites it. ``"populations"``
        holds the state until the next :meth:`run` (the buffers swap); treat it
        as read only (halo cells are rebuilt from other levels every step).
        """
        self._ready()
        if name == "populations":
            return self._c.device_array(name, int(level), -1 if field is None else int(field))
        return self._c.device_array(name, int(level), 0 if field is None else int(field))

    def probe(self, cells, level: int | None = None) -> dict:
        """Values at a few cells of the uniform grid of ``level`` (default:
        the finest), without copying whole fields.

        Each value is that of the cell that owns the cell's centre (the
        finest level there), so with the finest level it equals
        :meth:`density`, :meth:`velocity` and :meth:`scalar`. Returns
        ``{"density": (n,), "velocity": (dim, n), "scalar": (num_scalars, n)}``.
        """
        level, _ = self._grid(level)
        c = Solver._cells(self, cells)
        v = self._c.probe(c, level).reshape(1, len(c) // 3, 1 + self.dim + self.num_scalars)
        return {k: a[0] for k, a in Solver._probe_dict(self, v).items()}

    def run_probes(self, steps: int, cells, every: int = 1, level: int | None = None) -> dict:
        """:meth:`run` ``steps`` steps, recording :meth:`probe` at ``cells``
        after every ``every`` steps on the device; as :meth:`Solver.run_probes`."""
        level, _ = self._grid(level)
        if self._timed or self._amplitudes:
            raise NotImplementedError("run_probes does not update a force, a source or an inlet that "
                                      "depends on time: call run and probe in turn")
        c = Solver._cells(self, cells)
        t0, steps, every = self.time_step, int(steps), int(every)
        v = self._c.run_probes(steps, c, level, every)
        self._run_seconds, self._mlups = self._c.last_run_seconds, self._c.last_mlups
        v = v.reshape(steps // every, len(c) // 3, 1 + self.dim + self.num_scalars)
        out = Solver._probe_dict(self, v)
        out["time_step"] = t0 + every * _np.arange(1, v.shape[0] + 1)
        return out

    def mass(self) -> float:
        """Fluid mass in level-0 cell volumes."""
        self._ready()
        return self._c.total_mass()

    # ---- scalars and buoyancy (as in Solver) --------------------------------
    @_setup()
    def add_scalar(self, diffusivity: float, expansion: float = 0.0,
                   reference: float = 0.0, scheme: str = "lattice") -> int:
        """Add a scalar carried by the flow on every level (see
        :meth:`Solver.add_scalar`); diffusivity in level-0 lattice units.
        Returns its index. Before or after :meth:`build`.

        ``scheme="weno5"``: finite volumes with one value per cell, for sharp
        scalars of low diffusivity, advanced once every 1, 2 or 4 flow steps of
        a level. A constant stays constant to round-off across the level edges.
        It needs a diffusivity of at most ``1 / (4 dim 2**L)``,
        L the finest level. Walls, resting bodies, inlets with a fixed value,
        outlets and sponge layers work; :meth:`run` refuses immersed (IBM)
        bodies, porous zones and Flux / Robin scalar boundaries."""
        if scheme not in ("lattice", "weno5"):
            raise ValueError(f"scheme must be 'lattice' or 'weno5', got {scheme!r}")
        i = self._c.add_scalar(float(diffusivity), scheme)
        if scheme == "weno5":
            self._weno_scalars = {*getattr(self, "_weno_scalars", ()), i}  # for lf.check
        if expansion != 0.0:
            if self.dim == 3:
                _experimental("Buoyant convection in 3D")
            self.set_buoyancy(i, expansion, reference)
        return i

    @_setup()
    def set_buoyancy(self, i: int, expansion: float, reference: float = 0.0) -> None:
        self._c.set_buoyancy(int(i), float(expansion), float(reference))
        if self.dim == 3 and expansion != 0.0:
            _experimental("Buoyant convection in 3D")

    num_scalars = property(lambda self: self._c.num_scalars)

    def scalar_diffusivity(self, i: int = 0) -> float:
        return self._c.scalar_diffusivity(int(i))

    @_setup()
    def set_scalar_diffusivity(self, i: int, diffusivity: float) -> None:
        """Change scalar ``i``'s diffusivity between runs (level-0 lattice units)."""
        self._c.set_scalar_diffusivity(int(i), float(diffusivity))

    @_setup(state=True)
    def set_scalar(self, values, i: int = 0) -> None:
        """Set scalar ``i`` (after :meth:`build`): a number, a function
        ``f(x, y)`` / ``f(x, y, z)`` of cell-centre coordinates (level-0 units)
        evaluated on every level, or an array of shape ``shape`` on the
        level-0 grid.

        With an array every cell of every level takes the value of the
        level-0 cell that holds its centre, the same as the function
        ``lambda x, y: values[np.floor(x).astype(int), np.floor(y).astype(int)]``.
        There is no interpolation: the mean over each level-0 cell is the
        given value, and values next to a wall are not mixed with values
        inside it. Fine cells then start in steps of one level-0 cell; give a
        function for a field that is smooth on the fine levels."""
        dim = self.dim
        if not callable(values):
            if _np.ndim(values) == 0:
                self._c.set_scalar_uniform(float(values), int(i))
                return
            a = _np.asarray(values, dtype=_np.float64)
            if a.shape != self.shape:
                raise ValueError(f"scalar field must have shape {self.shape} (the level-0 "
                                 f"grid), got {a.shape}")

            def values(*pts):
                return a[_level0_cell(pts)]

        def fn(x, y, z):
            v = values(x, y) if dim == 2 else values(x, y, z)
            v = _np.broadcast_to(_np.asarray(v, dtype=_np.float64), x.shape)
            return _np.ascontiguousarray(v).ravel()

        self._c.set_scalar(fn, int(i))

    def scalar(self, i: int = 0, level: int | None = None) -> _np.ndarray:
        """Scalar ``i`` on the uniform grid of ``level`` (default: the finest)."""
        level, shape = self._grid(level)
        return self._c.scalar(level, int(i)).reshape(shape)

    def total_scalar(self, i: int = 0) -> float:
        """Integral of scalar ``i`` over the fluid, in level-0 cell volumes; of rho C
        with ``scheme="weno5"``."""
        self._ready()
        return self._c.total_scalar(int(i))

    # ---- scalar source terms and sponge layers (as in Solver) ---------------
    def _field(self, values, what: str):
        """A per-cell input of :meth:`set_scalar_source` / :meth:`set_sponge`
        as the compiled module takes it: None, a function of (x, y, z)
        arrays, or a flat array on the level-0 grid."""
        if values is None:
            return None
        if callable(values):
            dim = self.dim

            def fn(x, y, z):
                v = values(x, y) if dim == 2 else values(x, y, z)
                v = _np.broadcast_to(_np.asarray(v, dtype=_np.float64), x.shape)
                return _np.ascontiguousarray(v).ravel()

            return fn
        v = _np.asarray(values, dtype=_np.float64)
        if v.shape != self.shape:
            raise ValueError(f"{what} must be a function f(x, y[, z]) of position or an array of "
                             f"shape {self.shape} (the level-0 grid), got shape {v.shape}")
        return _np.ascontiguousarray(v).ravel()

    def _vector_fn(self, fn):
        """A function of position that returns the ``dim`` components, as the
        compiled module calls it."""
        dim = self.dim

        def vector(x, y, z):
            v = fn(x, y) if dim == 2 else fn(x, y, z)
            v = _np.asarray([_np.broadcast_to(_np.asarray(c, dtype=_np.float64), x.shape)
                             for c in v])
            return _np.ascontiguousarray(v).ravel()

        return vector

    @_setup(state=True)
    def set_scalar_source(self, i: int = 0, rate: float = 0.0, velocity=(0.0, 0.0, 0.0),
                          field=None) -> None:
        """Source term of scalar ``i`` on every level, as
        :meth:`Solver.set_scalar_source` (after :meth:`build`):

            Q = rate + velocity . (rho u) + field(x)

        per level-0 time step, in level-0 lattice units. A level-L step is
        2^-L of that and adds 2^-L of the source, like the body force.
        field: a function ``f(x, y)`` / ``f(x, y, z)`` of cell-centre
        coordinates (level-0 units) evaluated on every level, or an array of
        shape ``shape`` (the level-0 grid; finer cells get the value
        interpolated linearly between the level-0 cell centres), or None.
        The source region may cross a level interface.

        Replaces the source set before; the defaults remove it. Not stored in
        a checkpoint: set it again before :meth:`load_checkpoint`. Not with
        ``lattiflow.ecs``.
        """
        f = self._field(field, "the source field")
        self._c.set_scalar_source(int(i), float(rate), _vec3(velocity, self.dim), f)
        self._sources[int(i)] = (bool(rate) or any(_vec3(velocity, self.dim)) or callable(f)
                                 or (f is not None and bool(f.any())))

    @_setup(state=True)
    def set_sponge(self, rate, velocity=(0.0, 0.0, 0.0), scalars=None) -> None:
        """Sponge (relaxation) layer on every level, as
        :meth:`Solver.set_sponge` (after :meth:`build`):

            F = -rate rho (u - velocity),    Q_i = -rate (C_i - scalars[i]).

        rate: per level-0 time step, 0 <= rate < 2: a function ``f(x, y)`` /
        ``f(x, y, z)`` of cell-centre coordinates (level-0 units), or an
        array of shape ``shape`` (the level-0 grid, e.g. from
        :func:`sponge_ramp`; finer cells get the value interpolated linearly
        between the level-0 cell centres). ``None`` removes the sponge.
        velocity: the target velocity, a vector, a function that returns the
        ``dim`` components, or an array of shape ``(dim, *shape)``.
        scalars: one entry per scalar: a number, a function, an array of
        shape ``shape``, or None for a scalar that is not relaxed.

        A level-L step uses the rate 2^-L, like the body force, so the
        relaxation time is the same on every level. The layer may cross a
        level interface. Not stored in a checkpoint. Not with immersed (IBM)
        bodies (:meth:`run` raises an error) or ``lattiflow.ecs``.
        """
        if self._damping == "drag":
            if rate is None:
                return
            raise NotImplementedError("a sponge layer (set_sponge) cannot be used together "
                                      "with set_drag or set_rotation yet")
        dim = self.dim
        if rate is None:
            self._c.set_sponge(None, [0.0] * 3, None, [], [], [1.0] * 3, [0.0] * 3)
            self._sponge, self._damping = False, None
            return
        r = self._field(rate, "the sponge rate")
        u, uf = velocity, None
        if callable(velocity):
            u, uf = (0.0,) * dim, self._vector_fn(velocity)
        elif _np.ndim(velocity) > 1:
            uf = _np.asarray(velocity, dtype=_np.float64)
            if uf.shape != (dim,) + self.shape:
                raise ValueError(f"a target velocity profile must be a function of position or "
                                 f"an array of shape {(dim,) + self.shape}, got {uf.shape}")
            u, uf = (0.0,) * dim, _np.ascontiguousarray(uf).ravel()
        if scalars is None:
            scalars = []
        elif _np.isscalar(scalars) or callable(scalars):
            scalars = [scalars]
        if len(scalars) > self.num_scalars:
            raise ValueError(f"scalars needs one entry per scalar: got {len(scalars)} entries, "
                             f"the solver has {self.num_scalars} scalars")
        values, fields = [], []
        for i, t in enumerate(scalars):
            if t is None or _np.isscalar(t):
                values.append(float("nan") if t is None else float(t))
                fields.append(None)
            else:
                values.append(float("nan"))
                fields.append(self._field(t, f"the target profile of scalar {i}"))
        self._c.set_sponge(r, _vec3(u, dim), uf, values, fields, [1.0] * 3, [0.0] * 3)
        self._sponge = (callable(r) or bool(r.any())) and any(t is not None for t in scalars)
        self._damping = "sponge"

    @_setup(state=True)
    def set_drag(self, rate) -> None:
        """Drag on the velocity in every cell, one rate per component:

            F_a = -rate[a] rho u_a.

        rate: one number per axis (or one for all), per level-0 time step, 0 <=
        rate < 2; ``None`` removes it. ``(Q nu / H^2, 0)`` is the magnetic
        force on a conducting fluid in a strong field along y in 2D (the
        quasi-static limit, Q the Chandrasekhar number for the length H).

        A level-L step uses the value times 2^-L.
        The force is solved together with the velocity it depends on, so it is
        stable at every rate below 2. Can be used with :meth:`set_rotation`, not
        with :meth:`set_sponge`. Set it before the initial state. Not stored in
        a checkpoint. Not with moving (IBM) bodies, a phase field or the adjoint;
        with porous zones only with the same rate for every component.
        """
        self._set_damping(None if rate is None else _drag_rates(rate, self.dim), self._rotation)

    @_setup(state=True)
    def set_rotation(self, f) -> None:
        """Coriolis force in every cell of a frame that rotates:

            F = -rho f x u.

        f: the Coriolis parameter, twice the rotation rate, per level-0 time step:
        one number for a rotation about z (2D and 3D; F = rho f (u_y, -u_x)),
        or in 3D the vector ``(f_x, f_y, f_z)``. Each component below 2 in
        size, may be negative; ``None`` removes it. The centrifugal force is
        left to the pressure.

        A level-L step uses the value times 2^-L.
        The force is solved together with the velocity, so it does no work and
        is stable: it turns u by the angle 2 atan(f / 2) per step and keeps
        its size. In 2D an incompressible flow between walls or in a periodic
        box does not feel a constant f (the pressure balances it). Can be used
        with :meth:`set_drag`, not with :meth:`set_sponge`. Set it before the
        initial state. Not stored in a checkpoint. Not with moving (IBM)
        bodies, porous zones, a phase field or the adjoint.
        """
        if _np.ndim(f) == 2:
            raise NotImplementedError("a rotation per plane of the z axis is not available on a "
                                      "refined grid yet")
        self._set_damping(self._drag, None if f is None else _rotation_vector(f, self.dim))

    def _set_damping(self, drag, rotation) -> None:
        if self._damping == "sponge":
            if drag is None and rotation is None:
                return
            raise NotImplementedError("a sponge layer (set_sponge) cannot be used together "
                                      "with set_drag or set_rotation yet")
        rate, directions, rotation_part = _damping_parts(drag, rotation, self.dim)
        if rate == 0.0:
            self._c.set_sponge(None, [0.0] * 3, None, [], [], [1.0] * 3, [0.0] * 3)
        else:
            if rate >= 2.0:
                raise ValueError(f"a drag rate or Coriolis parameter must be below 2 per "
                                 f"time step, got {rate:g}; use a smaller time step")
            self._c.set_sponge(self._field(_np.full(self.shape, rate), "the rate"), [0.0] * 3, None,
                               [], [], directions, rotation_part)
        self._drag, self._rotation = drag, rotation
        self._damping = "drag" if rate > 0.0 else None

    def write_vtk(self, path, fields=_VTK_DEFAULT, precision: str = "single",
                  spacing=1.0, origin=0.0, time: float | None = None, extra=()) -> str:
        """Write the current state for ParaView: ``path.vtm`` (multiblock)
        plus one ImageData file per level in the directory ``path/``.

        Each level file covers the bounding box of that level's blocks with
        cell data; cells owned by another level are hidden (vtkGhostType), so
        ParaView shows each region at its own resolution. ``spacing`` is the
        level-0 cell size. ``fields`` and ``extra`` as for
        :meth:`Solver.write_vtk` (derived fields of every level, see
        :meth:`derived`); a cell array "level" is always written. Returns the .vtm path.
        """
        self._ready()
        f, single, sp, og = _vtk_args(fields, precision, spacing, origin, extra)
        return self._c.write_vtk(str(path), f, single, sp, og,
                                 -1.0 if time is None else float(time))

    @property
    def gravity(self) -> tuple[float, ...]:
        """Gravity vector for buoyancy (level-0 lattice units)."""
        return self._gravity

    @gravity.setter
    def gravity(self, g) -> None:
        g = _vec3(g, self.dim)
        self._gravity = tuple(g[: self.dim])
        self._call(lambda self: self._c.set_gravity(*g), (), {}, state=True)

    # ---- time averages (as in Solver); the per-level readers are added below -
    @_setup(state=True)
    def start_averaging(self, fields=("velocity",), every: int = 1, products: bool = True) -> None:
        """Accumulate running sums on every level after every ``every``
        level-0 steps of :meth:`run`, as :meth:`Solver.start_averaging`.
        fields: "velocity", "density", "pressure", "scalar:<i>". ``products``:
        also the sums of products, for fluctuations and fluxes. A derived
        quantity cannot be averaged here; take it of an average instead, e.g.
        ``sim.vorticity("avg:velocity")``. The sums are not part of a
        checkpoint (those of :class:`Solver` are)."""
        Solver.start_averaging(self, fields, every, products)

    @_setup(state=True)
    def stop_averaging(self) -> None:
        """Pause the averaging, as :meth:`Solver.stop_averaging`."""
        self._c.stop_averaging()

    @_setup(state=True)
    def reset_averaging(self) -> None:
        """Zero the sums and the sample count."""
        self._c.reset_averaging()

    @property
    def averaging_samples(self) -> int:
        """Number of samples in the running sums."""
        return self._c.averaging_samples()

    monitor = Solver.monitor


class _LevelCore:
    """The post-processing calls of the compiled solver for one level."""

    def __init__(self, core, level):
        self._core, self._level = core, level

    def derived(self, quantity, name, array, dx, method, device):
        if device:
            raise ValueError("device=True is not available on a refined grid: the result is a "
                             "NumPy array (RefinedSolver.device_array gives the blocks of one "
                             "level in device memory)")
        return self._core.derived(self._level, quantity, name, array, dx, method)

    def reduce(self, *args):
        return self._core.reduce(self._level, *args)

    def nusselt(self, *args):
        return self._core.nusselt(self._level, *args)

    def time_covariance(self, a, b):
        return self._core.time_covariance(self._level, a, b)


class _LevelGrid(Solver):
    """The post-processing methods of :class:`Solver` on the uniform grid of
    one level of a :class:`RefinedSolver`."""

    shape = dim = viscosity = None      # properties of Solver, set per object here
    device = "cpu"                      # arrays given in GPU memory are copied to the host

    def __init__(self, sim, level):
        self._level, self.shape = sim._grid(level)
        self.dim, self.viscosity, self._sim = sim.dim, sim.viscosity, sim
        self._c = _LevelCore(sim._c, self._level)

    def _field(self, field):
        return super()._field(field)[:2] + (None,)      # results are NumPy arrays

    @property
    def geometry(self):
        """1 in the boundary cells of this grid, 0 elsewhere. A cell that
        covers finer cells is a boundary cell if they all are."""
        ids = self._sim._cell_ids()
        finer = self._level - (self._sim.num_levels - 1)
        for axis in range(self.dim if finer > 0 else 0):
            ids = ids.repeat(1 << finer, axis)
        m = 1 << max(-finer, 0)
        wall = ((ids > 0) & (ids < 128)).reshape([k for n in self.shape for k in (n, m)])
        return wall.all(axis=tuple(range(1, 2 * self.dim, 2))).astype(_np.uint8)

    def scalar(self, i=0):
        return self.derived("value", f"scalar:{int(i)}")

    def energy_spectrum(self, axis=None, dx=1.0, field="velocity"):
        return super().energy_spectrum(axis, dx / 2.0**self._level, field)

    def scalar_spectrum(self, i=0, axis=None, dx=1.0):
        return super().scalar_spectrum(i, axis, dx / 2.0**self._level)


def _on_level(name):
    """``Solver.<name>`` as a method of RefinedSolver, with ``level=``."""
    method = getattr(Solver, name)

    @_functools.wraps(method)
    def call(self, *args, level: int | None = None, **kwargs):
        return getattr(_LevelGrid(self, level), name)(*args, **kwargs)

    sig = _inspect.signature(method)
    level = _inspect.Parameter("level", _inspect.Parameter.KEYWORD_ONLY, default=None,
                               annotation="int | None")
    call.__signature__ = sig.replace(parameters=[*sig.parameters.values(), level])
    call.__qualname__ = f"RefinedSolver.{name}"
    call.__doc__ = (_inspect.cleandoc(method.__doc__) + "\n\n"
                    "On the uniform grid of ``level`` (default: the finest): arrays, boxes and "
                    "indices are those of that grid, ``dx`` is the size of a level-0 cell. "
                    "See docs/algorithms/refined_output.md.")
    return call


for _name in ("derived", "grad", "div", "curl", "laplacian", "vorticity", "strain_rate",
              "dissipation", "q_criterion", "lambda2", "liutex", "liutex_magnitude",
              "omega_criterion", "liutex_omega", "delta_criterion", "stream_function",
              "wall_shear_stress", "thermal_dissipation", "integrate", "mean", "norm", "rms",
              "max", "min", "plane_average", "surface_integral", "flux_through",
              "kinetic_energy", "enstrophy", "reynolds_number", "nusselt", "sherwood",
              "buoyancy_flux", "time_average", "time_rms", "time_covariance", "reynolds_stress",
              "fft", "energy_spectrum", "scalar_spectrum", "pdf", "joint_pdf", "skewness",
              "flatness"):
    setattr(RefinedSolver, _name, _on_level(_name))
del _name
for _name in ("nusselt", "sherwood"):
    getattr(RefinedSolver, _name).__doc__ += (
        " The wall flux is a one-sided difference on the grid of ``level``: where the grid at the "
        "walls is coarser than the finest level, give the level of the walls.")
del _name


from .units import Simulation, Units  # noqa: E402  (needs Solver)
from .preflight import check  # noqa: E402  (needs the solvers)

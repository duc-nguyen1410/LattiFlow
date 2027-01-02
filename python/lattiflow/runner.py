"""A run manager: the time loop with schedules, callbacks, output and checkpoints.

A :class:`Runner` owns the loop of a :class:`~lattiflow.Solver`, a
:class:`~lattiflow.RefinedSolver` or a :class:`~lattiflow.Simulation`. Things
to do during the run are attached with a schedule each; the runner advances the
solver in the largest pieces the schedules allow::

    import lattiflow as lf
    from lattiflow import runner

    sim = lf.Solver((200, 100), tau=0.8)
    sim.body_force = (1e-6, 0)

    run = runner.Runner(sim, stop_step=5000)
    run.add_callback(lambda run: print(run.step, run.sim.mass()), runner.EverySteps(1000))
    run.add_output(lf.VtkSeries("out/flow"), runner.EverySteps(500))
    run.add_output(runner.NpzSeries("out/line", ["velocity"], index=(100,)), runner.EveryTime(250))
    run.add_checkpointer("out/state", runner.EveryWallTime(600))
    run.run(pickup=True)       # continues from out/state_*.chk if there is one

Schedules: :class:`EverySteps`, :class:`EveryTime`, :class:`EveryWallTime`,
:class:`AtSteps`, :class:`AtTimes`. Steps are the solver's ``time_step``,
counted from 0, and time is ``time_step * dt``: lattice time (``dt = 1``) for
the solvers, seconds for a ``Simulation``. The time step never changes: a
schedule in time is due at the first step at or after each of its times.
Nothing is done at the step the run starts from.

Guide: docs/user-guide/running.md.
"""
from __future__ import annotations

import glob
import math
import os
import re
import time as _time

import numpy as np

__all__ = ["Runner", "EverySteps", "EveryTime", "EveryWallTime", "AtSteps", "AtTimes",
           "NpzSeries", "load_npz", "H5Series", "load_h5"]


def _step_of(time: float, dt: float) -> int:
    """The first step at or after ``time`` (a time within 1e-9 of a step counts as that step)."""
    x = time / dt
    return math.ceil(x - 1e-9 * max(1.0, abs(x)))


# ---- schedules ---------------------------------------------------------------------
# A schedule is an object with next_step(step, dt): the first step after `step` at which
# it is due, or None if there is none. It keeps no state, so a run that is picked up
# from a checkpoint is due at the same steps as one that was not interrupted.

class EverySteps:
    """Due every ``steps`` time steps: at steps ``steps``, ``2 steps``, ..."""

    def __init__(self, steps: int):
        self.steps = int(steps)
        if self.steps < 1:
            raise ValueError("EverySteps needs a number of steps >= 1")

    def next_step(self, step: int, dt: float):
        return (step // self.steps + 1) * self.steps

    def __repr__(self) -> str:
        return f"EverySteps({self.steps})"


class EveryTime:
    """Due every ``interval`` of simulated time: at the first step at or after
    ``interval``, ``2 interval``, ... (lattice time for a solver, seconds for a
    ``Simulation``). The k-th time is ``k * interval``, so the times do not drift."""

    def __init__(self, interval: float):
        self.interval = float(interval)
        if not self.interval > 0:
            raise ValueError("EveryTime needs an interval > 0")

    def next_step(self, step: int, dt: float):
        k = max(1, int(step * dt / self.interval))
        while _step_of(k * self.interval, dt) <= step:
            k += 1
        while k > 1 and _step_of((k - 1) * self.interval, dt) > step:
            k -= 1
        return _step_of(k * self.interval, dt)

    def __repr__(self) -> str:
        return f"EveryTime({self.interval:g})"


class AtSteps:
    """Due at the given time steps."""

    def __init__(self, steps):
        self.steps = sorted({int(s) for s in steps})

    def next_step(self, step: int, dt: float):
        return next((s for s in self.steps if s > step), None)

    def __repr__(self) -> str:
        return f"AtSteps({self.steps})"


class AtTimes:
    """Due at the first step at or after each of the given simulated times."""

    def __init__(self, times):
        self.times = sorted({float(t) for t in times})

    def next_step(self, step: int, dt: float):
        return next((s for s in (_step_of(t, dt) for t in self.times) if s > step), None)

    def __repr__(self) -> str:
        return f"AtTimes([{', '.join(f'{t:g}' for t in self.times)}])"


class EveryWallTime:
    """Due when ``seconds`` of wall-clock time have passed since it was last due
    (or since the run started). The steps depend on the speed of the machine."""

    def __init__(self, seconds: float):
        self.seconds = float(seconds)
        if not self.seconds > 0:
            raise ValueError("EveryWallTime needs a number of seconds > 0")

    def next_step(self, step: int, dt: float):
        return None

    def __repr__(self) -> str:
        return f"EveryWallTime({self.seconds:g})"


# ---- NumPy output ------------------------------------------------------------------

def _field_table(fields) -> dict:
    """{name: method name or function} from a name, a list of names or a dict."""
    if isinstance(fields, str):
        fields = (fields,)
    return dict(fields) if isinstance(fields, dict) else {str(f): str(f) for f in fields}


def _snapshot(sim, fields: dict, index=None):
    """The step, the fields {name: array} and the cell-centre coordinates of ``sim`` now."""
    from . import RefinedSolver  # noqa: PLC0415
    step = int(getattr(sim, "solver", sim).time_step)
    data = {}
    for name, f in fields.items():
        if callable(f):
            data[name] = np.asarray(f(sim))
            continue
        a = sim.scalar(f) if not hasattr(sim, f) and f in getattr(sim, "_names", ()) else getattr(sim, f)()
        if index is not None:
            dim = len(sim.shape)
            a = a[(Ellipsis,) + index + (slice(None),) * (dim - len(index))]
        data[name] = a
    if hasattr(sim, "coordinates"):
        coordinates = sim.coordinates()
    elif isinstance(sim, RefinedSolver):     # the finest grid; level-0 cell i is centred on i
        h = 0.5 ** (sim.num_levels - 1)
        coordinates = [(np.arange(n << (sim.num_levels - 1)) + 0.5) * h - 0.5 for n in sim.shape]
    else:
        coordinates = [np.arange(n, dtype=float) for n in sim.shape]
    return step, data, [np.asarray(c) for c in coordinates]


class NpzSeries:
    """Snapshots as NumPy files ``prefix_<step>.npz``, one per snapshot.

    fields: names of solver methods without arguments that return an array
        (``"density"``, ``"velocity"``, ``"scalar"``, ``"vorticity"``, ...) or of
        scalars (the ``name`` of :meth:`Simulation.add_scalar`), or a
        dict ``{name: f}`` of functions ``f(sim) -> array or number`` (a dict
        value may also be one of these names).
    index: optional index into the grid, applied to the fields given by name:
        ``(i,)`` the plane (in 2D the line) x = i, ``(slice(None), j)`` y = j,
        ``(i, j)`` a point in 2D (a line in 3D). It acts on the last axes, so
        a velocity keeps its component axis. Functions store what they return.

    Every file also holds ``step``, ``time`` and the cell-centre coordinates of
    the whole grid, ``x``, ``y`` (and ``z``): 1D arrays, in the units of the
    simulation (``Simulation.coordinates()``; cell numbers for a ``Solver``).
    A ``RefinedSolver`` gives its fields on the uniform grid of the finest
    level; the coordinates are those of that grid in level-0 cells, with
    level-0 cell ``i`` centred on ``i`` as for a ``Solver`` (with one more
    level: -0.25, 0.25, 0.75, ...).
    :func:`load_npz` reads the series back with the snapshots stacked along a
    first axis; a plot then needs no simulation object. One file per
    snapshot: a run that dies loses nothing that was written, and a run that
    is picked up writes the same files again.
    """

    def __init__(self, prefix, fields=("density", "velocity"), index=None):
        self.prefix = str(prefix)
        self.fields = _field_table(fields)
        self.index = None if index is None else (index if isinstance(index, tuple) else (index,))
        self.paths = []

    def write(self, sim, time: float | None = None) -> str:
        """Write the current state of ``sim``; returns the path. ``time``:
        the time to store (default: the step number)."""
        step, data, coordinates = _snapshot(sim, self.fields, self.index)
        for name, c in zip("xyz", coordinates):
            data.setdefault(name, c)                 # a field of that name keeps it
        path = f"{self.prefix}_{step:08d}.npz"
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "wb") as file:         # complete or absent, as the checkpoints
            np.savez(file, step=step, time=float(step if time is None else time), **data)
        os.replace(path + ".tmp", path)
        if path not in self.paths:
            self.paths.append(path)
        return path

    def __len__(self) -> int:
        return len(self.paths)

    def __repr__(self) -> str:
        index = "" if self.index is None else f", index={self.index}"
        return f"NpzSeries('{self.prefix}', fields={list(self.fields)}{index})"


def _numbered(prefix: str, extension: str) -> list[tuple[int, str]]:
    """(step, path) of the files prefix_<step>.<extension>, in the order of the steps."""
    found = []
    for path in glob.glob(glob.escape(prefix) + "_*." + extension):
        m = re.fullmatch(r"_(\d+)\." + extension, path[len(prefix):])
        if m:
            found.append((int(m.group(1)), path))
    return sorted(found)


def load_npz(prefix) -> dict:
    """Read the snapshots of an :class:`NpzSeries`: a dict of arrays with one
    more axis in front, the snapshots in the order of their steps
    (``data["step"]``, ``data["time"]``, and the fields). The coordinates
    ``data["x"]``, ``data["y"]`` (and ``data["z"]``) are the same in every
    snapshot and come back once, as 1D arrays."""
    files = _numbered(str(prefix), "npz")
    if not files:
        raise FileNotFoundError(f"no files {prefix}_<step>.npz")
    snapshots = []
    for _, path in files:
        with np.load(path) as f:
            snapshots.append({k: f[k] for k in f.files})
    first = snapshots[0]
    fixed = {k for k in "xyz" if k in first and first[k].ndim == 1
             and all(np.array_equal(s[k], first[k]) for s in snapshots)}
    return {k: first[k] if k in fixed else np.stack([s[k] for s in snapshots]) for k in first}


# ---- HDF5 output with an XDMF file -------------------------------------------------

def _h5py():
    """The h5py module, or an ImportError that says how to install it."""
    try:
        import h5py  # noqa: PLC0415  (optional: the package itself needs only NumPy)
    except ImportError as error:
        raise ImportError('HDF5 output needs the h5py package: pip install "lattiflow[io]"') \
            from error
    return h5py


_H5_FIXED = ("lattice", "precision", "shape", "spacing", "origin", "dt", "units")


class H5Series:
    """Snapshots in one HDF5 file ``path.h5``, with ``path.xdmf`` for ParaView.

    For a :class:`~lattiflow.Solver`, a :class:`~lattiflow.Simulation` or a
    :class:`~lattiflow.RefinedSolver` (serial). Needs the ``h5py`` package:
    ``pip install "lattiflow[io]"``.

    A ``RefinedSolver`` is stored as an :class:`NpzSeries` stores it: every
    field on the uniform grid of the finest level (finer cells averaged,
    coarser cells repeated, as ``density()`` returns it), so the file and the
    XDMF file describe one uniform grid: ``shape`` is that grid, ``spacing``
    is ``1 / 2**(num_levels - 1)`` and the coordinates are in level-0 cells.
    The file does not hold the levels or the blocks; add
    ``{"level": "level_map"}`` to the fields to store which level owns each
    cell, and use ``write_vtk`` / ``VtkSeries`` for files with every level at
    its own resolution.

    path: the name of the two files without the extension
        (a trailing ``.h5`` is dropped).
    fields: as for :class:`NpzSeries`: names of solver methods without
        arguments that return an array, or a dict ``{name: f}`` of functions
        ``f(sim) -> array or number`` (a dict value may also be a method name).
    compression: ``None`` or ``"gzip"``
        (lossless: a smaller file, slower writing).

    Layout of the file:

    - attributes of the file: ``lattiflow_version``, ``lattice``,
      ``precision``, ``shape`` (nx, ny[, nz]), ``spacing`` (dx per axis),
      ``origin`` (position of the first cell centre), ``dt`` (time per step),
      ``units`` (``"SI"`` for a ``Simulation``, ``"lattice"`` for a
      ``Solver``) and ``axis_order`` (``"zyx"``);
    - ``/x``, ``/y`` (and ``/z``): the cell-centre coordinates, stored once;
    - one group per snapshot, ``/step_00001200``, with the attributes ``step``
      and ``time`` and one dataset per field.

    Axis order: a field on the whole grid is stored with z first and x last,
    the order XDMF and ParaView read. A scalar field has the shape
    ``(nz, ny, nx)`` and a vector field ``(nz, ny, nx, 3)``, so
    ``dataset[k, j, i]`` is the cell ``(i, j, k)``. A 2D grid is stored as one
    layer, ``nz = 1``, and its vectors get a third component of zeros: XDMF
    vectors have three components, and ParaView puts a grid given with two
    dimensions in the y-z plane. The attribute ``kind`` of a dataset says which:
    ``"scalar"``, ``"vector"`` or ``"other"`` (anything else a function
    returned; stored as it is and not listed in the XDMF file).
    :func:`load_h5` gives the arrays back in the order of the solver's getters.

    The XDMF file is rewritten after every snapshot and lists every snapshot
    in the HDF5 file as one time series on a uniform grid with cell data (a
    2D grid as one layer of cells, one cell thick in z, centred on z = 0). The
    HDF5 file is opened and closed for every snapshot. A run that is picked up
    from a checkpoint appends to the file; a snapshot of a step that is
    already there is written over, so no step appears twice. Writing to a file
    of another grid, lattice, precision or unit system is an error: delete the
    file or choose another path.
    """

    def __init__(self, path, fields=("density", "velocity"), compression=None):
        _h5py()                              # fail here, not at the first snapshot of a run
        path = str(path)
        self.prefix = path[:-3] if path.endswith(".h5") else path
        self.path, self.xdmf_path = self.prefix + ".h5", self.prefix + ".xdmf"
        self.fields = _field_table(fields)
        if compression not in (None, "gzip"):
            raise ValueError(f"compression must be None or 'gzip', not {compression!r}")
        self.compression = compression
        self.steps = []                      # the steps this object has written
        self._grids = None                   # {step: its part of the XDMF file}, the whole file

    def write(self, sim, time: float | None = None) -> str:
        """Write the current state of ``sim``; returns the path of the HDF5
        file. ``time``: the time to store (default: the step number)."""
        from . import RefinedSolver, __version__  # noqa: PLC0415
        h5py = _h5py()
        solver = getattr(sim, "solver", sim)
        step, data, coordinates = _snapshot(sim, self.fields)
        shape, physical = tuple(int(n) for n in sim.shape), hasattr(sim, "units")
        dim = len(shape)
        dx = float(sim.units.dx) if physical else 1.0
        if isinstance(solver, RefinedSolver):    # the uniform grid of the finest level
            shape = tuple(n << (solver.num_levels - 1) for n in shape)
            dx *= 0.5 ** (solver.num_levels - 1)
        about = {"lattiflow_version": __version__, "lattice": str(solver.lattice),
                 "precision": str(solver.precision), "shape": np.array(shape, np.int64),
                 "spacing": np.full(dim, dx), "origin": np.array([c[0] for c in coordinates]),
                 "dt": float(sim.units.dt) if physical else 1.0,
                 "units": "SI" if physical else "lattice", "axis_order": "zyx"}
        if os.path.dirname(self.path):
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with h5py.File(self.path, "a") as file:
            if "shape" not in file.attrs:
                file.attrs.update(about)
                for name, c in zip("xyz", coordinates):
                    file.create_dataset(name, data=c)
            else:
                for key in _H5_FIXED:
                    if not np.array_equal(file.attrs[key], about[key]):
                        raise ValueError(
                            f"{self.path} holds another run ({key} = {file.attrs[key]}, this run "
                            f"has {about[key]}): delete the file or choose another path")
            name = f"step_{step:08d}"       # the fields stay in the order they were given
            group = file[name] if name in file else file.create_group(name, track_order=True)
            group.attrs["step"] = step
            group.attrs["time"] = float(step if time is None else time)
            for name in set(group) - set(data):
                del group[name]
            for name, a in data.items():
                a = np.asarray(a)
                kind = "scalar" if a.shape == shape else \
                    "vector" if a.shape == (dim,) + shape else "other"
                if kind != "other":
                    a = a.T                  # (nz, ny, nx) or (nz, ny, nx, dim): a view, no copy
                    if a.ndim > dim and dim == 2:     # XDMF vectors have three components
                        a = np.concatenate([a, np.zeros(a.shape[:-1] + (1,), a.dtype)], axis=-1)
                    if dim == 2:
                        a = a[None]          # one layer in z
                old = group.get(name)
                if old is not None and (old.shape, old.dtype, old.attrs.get("kind")) \
                        == (a.shape, a.dtype, kind):
                    old[...] = a             # the same step again after a pickup: in place
                    continue
                if old is not None:
                    del group[name]
                dataset = group.create_dataset(
                    name, data=a, compression=self.compression if a.ndim else None)
                dataset.attrs["kind"] = kind
            if self._grids is None:          # the first snapshot of this job: what is there
                self._grids = {int(g.attrs["step"]): self._xdmf_grid(g, about)
                               for g in file.values()
                               if isinstance(g, h5py.Group) and "step" in g.attrs}
            else:
                self._grids[step] = self._xdmf_grid(group, about)
        lines = ['<?xml version="1.0" ?>', '<!DOCTYPE Xdmf SYSTEM "Xdmf.dtd" []>',
                 '<Xdmf Version="3.0">', '  <Domain>',
                 '    <Grid Name="lattiflow" GridType="Collection" CollectionType="Temporal">']
        lines += [self._grids[s] for s in sorted(self._grids)]
        lines += ['    </Grid>', '  </Domain>', '</Xdmf>', '']
        with open(self.xdmf_path + ".tmp", "w", encoding="utf-8") as file:
            file.write("\n".join(lines))
        os.replace(self.xdmf_path + ".tmp", self.xdmf_path)
        if step not in self.steps:
            self.steps.append(step)
        return self.path

    def _xdmf_grid(self, group, about) -> str:
        """The XDMF description of one snapshot: a uniform grid with cell data.
        XDMF lists every dimension, origin and spacing as Z Y X, and the grid
        by its nodes: one more than the cells per axis, from half a cell before
        the first cell centre. A 2D grid is a ``3DCoRectMesh`` one cell thick
        in z: ParaView puts a ``2DCoRectMesh`` in the y-z plane."""
        from xml.sax.saxutils import escape, quoteattr  # noqa: PLC0415
        nodes = [int(n) + 1 for n in about["shape"]][::-1]
        dx = [float(d) for d in about["spacing"]][::-1]
        corner = [float(o) - 0.5 * d for o, d in zip(about["origin"][::-1], dx)]
        if len(nodes) == 2:                  # one layer of cells, centred on z = 0
            nodes, dx, corner = [2] + nodes, dx[:1] + dx, [-0.5 * dx[0]] + corner
        item = '<DataItem Dimensions="3" NumberType="Float" Precision="8" Format="XML">'
        lines = [
            f'      <Grid Name={quoteattr(group.name[1:])} GridType="Uniform">',
            f'        <Time Value="{float(group.attrs["time"])!r}"/>',
            f'        <Topology TopologyType="3DCoRectMesh" '
            f'Dimensions="{" ".join(str(n) for n in nodes)}"/>',
            '        <Geometry GeometryType="ORIGIN_DXDYDZ">',
            f'          {item}{" ".join(repr(c) for c in corner)}</DataItem>',
            f'          {item}{" ".join(repr(d) for d in dx)}</DataItem>',
            '        </Geometry>']
        for name, dataset in group.items():
            kind, dtype = dataset.attrs.get("kind"), dataset.dtype
            if kind not in ("scalar", "vector") or dtype.kind not in "fiu":
                continue
            if dtype.kind == "f":
                number = "Float"
            else:
                number = {"i": "Int", "u": "UInt"}[dtype.kind] if dtype.itemsize > 1 \
                    else {"i": "Char", "u": "UChar"}[dtype.kind]
            lines += [
                f'        <Attribute Name={quoteattr(name)} AttributeType="{kind.capitalize()}" '
                'Center="Cell">',
                f'          <DataItem Dimensions="{" ".join(str(n) for n in dataset.shape)}" '
                f'NumberType="{number}" Precision="{dtype.itemsize}" Format="HDF">'
                f'{escape(os.path.basename(self.path) + ":" + dataset.name)}</DataItem>',
                '        </Attribute>']
        lines.append('      </Grid>')
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self.steps)

    def __repr__(self) -> str:
        compression = "" if self.compression is None else f", compression='{self.compression}'"
        return f"H5Series('{self.prefix}', fields={list(self.fields)}{compression})"


def load_h5(path) -> dict:
    """Read the snapshots of an :class:`H5Series` (``path`` with or without
    ``.h5``): the same dict as :func:`load_npz` gives for an
    :class:`NpzSeries` of the same fields. ``data["step"]``, ``data["time"]``
    and the fields have the snapshots along a first axis, in the order of
    their steps; the fields are in the order of the solver's getters
    (``(snapshots, nx, ny[, nz])``, a velocity ``(snapshots, dim, nx, ny[, nz])``);
    the coordinates ``data["x"]``, ``data["y"]`` (and ``data["z"]``) come once."""
    h5py = _h5py()
    path = str(path)
    path = path if path.endswith(".h5") else path + ".h5"
    if not os.path.exists(path):
        raise FileNotFoundError(f"no file {path}")
    with h5py.File(path, "r") as file:
        dim = len(file.attrs["shape"])
        groups = sorted((g for g in file.values()
                         if isinstance(g, h5py.Group) and "step" in g.attrs),
                        key=lambda g: int(g.attrs["step"]))
        if not groups:
            raise FileNotFoundError(f"no snapshots in {path}")

        def read(dataset):
            a, kind = dataset[()], dataset.attrs["kind"]
            if kind == "other":
                return a
            a = a[..., :dim] if kind == "vector" else a
            return np.ascontiguousarray((a[0] if dim == 2 else a).T)

        data = {"step": np.array([int(g.attrs["step"]) for g in groups]),
                "time": np.array([float(g.attrs["time"]) for g in groups])}
        for name in groups[0]:
            data[name] = np.stack([read(g[name]) for g in groups])
        for name in "xyz"[:dim]:
            data.setdefault(name, file[name][()])     # a field of that name keeps it
    return data


# ---- the runner --------------------------------------------------------------------

class _Item:
    """Something to call on a schedule."""

    def __init__(self, f, schedule, name):
        self.f, self.schedule, self.name = f, schedule, name
        self.next, self.last = None, 0.0     # next step due; wall time when last due


class Runner:
    """Runs a solver to a stopping point and calls what is attached on the way.

    Parameters
    ----------
    sim : Solver, RefinedSolver or Simulation
        What to run. A ``Simulation`` makes the times seconds.
    stop_step : int, optional
        The run ends when the solver's ``time_step`` reaches this (counted
        from 0, not from where the run starts).
    stop_time : float, optional
        The run ends at the first step at or after this simulated time.
    wall_time_limit : float, optional
        The run ends after the first piece that finishes later than this many
        seconds of wall-clock time after it started. For a batch job with a
        time limit: with a checkpointer, :meth:`run` with ``pickup=True``
        continues in the next job.
    progress : float or None
        Seconds of wall-clock time between progress lines (step, per cent,
        speed in MLUPS of the last piece, time passed, time left). Default 2;
        ``None`` prints nothing.
    check : schedule or None
        When to check that the run has not blown up: the total mass
        (``mass()``, one sum over the grid on the device, no copy) must be
        finite. Default every 1000 steps, and always at the end and before a
        checkpoint is written. A failed check raises ``FloatingPointError``
        that names the step.

    Attributes
    ----------
    sim
        The object the runner was built from (what callbacks read).
    solver
        The solver that is stepped (``sim.solver`` of a ``Simulation``).
    dt : float
        Simulated time per step (1 for a solver, seconds for a ``Simulation``).
    stop_reason : str
        Why the last :meth:`run` ended: ``"stop_step"``, ``"stop_time"``,
        ``"wall_time_limit"`` or the text given to :meth:`stop`.
    wall_seconds, solver_seconds : float
        Wall-clock time of the last :meth:`run`, and the part of it spent
        inside the solver.

    Give at least one of ``stop_step``, ``stop_time``, ``wall_time_limit``;
    they may be changed between runs. The solver advances with ``solver.run(n)``,
    with ``n`` the number of steps to the next thing that is due.
    """

    def __init__(self, sim, stop_step: int | None = None, stop_time: float | None = None,
                 wall_time_limit: float | None = None, progress: float | None = 2.0,
                 check=EverySteps(1000)):
        self.sim = sim
        self.solver = getattr(sim, "solver", sim)
        self.dt = float(sim.units.dt) if hasattr(sim, "units") else 1.0
        self.stop_step, self.stop_time, self.wall_time_limit = stop_step, stop_time, wall_time_limit
        self.progress, self.check = progress, check
        self.stop_reason = None
        self.wall_seconds = self.solver_seconds = 0.0
        self._items = []
        self._checkpointer = None     # (prefix, schedule, keep)
        self._checked = -1            # the last step at which the mass was finite
        self._saved = self._printed = -1   # steps of the last checkpoint and progress line

    step = property(lambda self: int(self.solver.time_step), doc="The solver's time step.")
    time = property(lambda self: self.solver.time_step * self.dt,
                    doc="Simulated time: ``step * dt``.")

    def __repr__(self) -> str:
        stops = ", ".join(f"{k}={getattr(self, k):g}" for k in
                          ("stop_step", "stop_time", "wall_time_limit")
                          if getattr(self, k) is not None)
        lines = [f"lattiflow.runner.Runner({stops}) at step {self.step} of {self.sim!r}"]
        lines += [f"  {i.name}: {i.schedule!r}" for i in self._items]
        if self._checkpointer:
            prefix, schedule, keep = self._checkpointer
            lines.append(f"  checkpointer '{prefix}', keep {keep}: {schedule!r}")
        if self.check is not None:
            lines.append(f"  check: {self.check!r}")
        if self.progress is not None:
            lines.append(f"  progress: {EveryWallTime(self.progress)!r}")
        return "\n".join(lines)

    # ---- what to do during the run ------------------------------------------------
    def add_callback(self, f, schedule, name: str | None = None) -> None:
        """Call ``f(runner)`` when ``schedule`` is due. Callbacks due at the
        same step are called in the order they were added. ``f`` reads the
        state from ``runner.sim``, ``runner.step``, ``runner.time`` and may
        call :meth:`stop`. ``name`` is used in ``repr(runner)``."""
        if not callable(getattr(schedule, "next_step", None)):
            raise TypeError("the schedule must be one of lattiflow.runner (EverySteps(100), ...), "
                            f"not {schedule!r}")
        self._items.append(_Item(f, schedule, name or getattr(f, "__name__", "callback")))

    def add_output(self, writer, schedule, name: str | None = None) -> None:
        """Write a snapshot when ``schedule`` is due: ``writer`` is a
        :class:`~lattiflow.VtkSeries` (lattice units; SI units if it comes from
        :meth:`Simulation.vtk_series <lattiflow.Simulation.vtk_series>`)
        or an :class:`NpzSeries` or :class:`H5Series` (they receive
        ``runner.sim`` and the time), or any object with ``write(sim)``."""
        from . import VtkSeries  # noqa: PLC0415  (this module needs the compiled code only here)
        if isinstance(writer, (NpzSeries, H5Series)):
            self.add_callback(lambda run: writer.write(run.sim, run.time), schedule,
                              name or repr(writer))
        elif isinstance(writer, VtkSeries):
            self.add_callback(lambda run: writer.write(run.solver), schedule,
                              name or f"VtkSeries('{writer.pvd_path}')")
        else:
            self.add_callback(lambda run: writer.write(run.sim), schedule, name or repr(writer))

    def add_checkpointer(self, prefix, schedule, keep: int = 2) -> None:
        """Write a checkpoint ``prefix_<step>.chk`` when ``schedule`` is due
        and when a run ends, and keep the newest ``keep`` files. A file is
        written under a temporary name and renamed when it is complete, so a
        job that dies while writing leaves the earlier files intact. At a
        step the checkpoint is written after the callbacks and the output.
        ``run(pickup=True)`` continues from the newest file."""
        if int(keep) < 1:
            raise ValueError("keep must be >= 1")
        if not callable(getattr(schedule, "next_step", None)):
            raise TypeError(f"the schedule must be one of lattiflow.runner, not {schedule!r}")
        self._checkpointer = (str(prefix), schedule, int(keep))

    def stop(self, reason: str = "stopped by a callback") -> None:
        """End the run after the step in progress (from a callback). What else
        is due at this step is still done."""
        self.stop_reason = str(reason)

    # ---- checkpoints -----------------------------------------------------------------
    def checkpoints(self) -> list[str]:
        """Paths of the checkpoint files on disk, oldest first."""
        return [path for _, path in _numbered(self._checkpointer[0], "chk")] \
            if self._checkpointer else []

    def write_checkpoint(self) -> str:
        """Write a checkpoint of the current step now; returns its path. The
        file name comes from :meth:`add_checkpointer`, which must be called first."""
        if not self._checkpointer:
            raise ValueError("write_checkpoint() needs a checkpointer: call "
                             "add_checkpointer(prefix, schedule) first")
        prefix, _, keep = self._checkpointer
        self._check_finite()
        path = f"{prefix}_{self.step:08d}.chk"
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        self.solver.save_checkpoint(path + ".tmp")
        os.replace(path + ".tmp", path)
        for old in self.checkpoints()[:-keep] + glob.glob(glob.escape(prefix) + "_*.chk.tmp"):
            os.remove(old)                   # also what a job that died while writing left
        self._saved = self.step
        return path

    def _pickup(self) -> bool:
        """Load the newest checkpoint that is complete. False if there is none."""
        if not self._checkpointer:
            raise ValueError("run(pickup=True) needs a checkpointer: call add_checkpointer() first")
        for path in reversed(self.checkpoints()):
            try:
                self.solver.load_checkpoint(path)
            except RuntimeError as error:
                if "incomplete" not in str(error):
                    raise
                continue
            if self.progress is not None:
                print(f"picked up from {path} at step {self.step}", flush=True)
            return True
        return False

    def _check_finite(self) -> None:
        if self.check is None or self._checked == self.step:
            return
        mass = self.solver.mass()
        if not math.isfinite(mass):
            last = f"it was finite at step {self._checked}" if self._checked >= 0 \
                else "no earlier check in this run"
            raise FloatingPointError(
                f"the run has blown up: the total mass is {mass} at step {self.step} ({last}). "
                "Usual causes: a velocity above about 0.1 in lattice units, or a relaxation "
                "time tau too close to 0.5 for the resolution.")
        self._checked = self.step

    # ---- the loop ----------------------------------------------------------------------
    def _last_step(self):
        stops = [] if self.stop_step is None else [(int(self.stop_step), "stop_step")]
        if self.stop_time is not None:
            stops.append((_step_of(self.stop_time, self.dt), "stop_time"))
        return min(stops, default=(None, None))

    def _print_progress(self, first, last, start) -> None:
        passed = _time.perf_counter() - start
        line = f"step {self.step}"
        if last is not None:
            line += f"/{last} ({100 * self.step / last:3.0f} %)"
        line += f"  {self.solver.mlups:6.0f} MLUPS  passed {passed:5.0f} s"
        if last is not None and self.step > first:
            line += f"  left {passed * (last - self.step) / (self.step - first):5.0f} s"
        print(line, flush=True)
        self._printed = self.step

    def run(self, pickup: bool = False) -> "Runner":
        """Run to the stopping point. With ``pickup=True`` the run first loads
        the newest checkpoint of the checkpointer, if there is one, and goes
        on from its step; without a file it starts from the solver's present
        state. Returns the runner."""
        if self.stop_step is None and self.stop_time is None and self.wall_time_limit is None:
            raise ValueError("give stop_step, stop_time or wall_time_limit")
        if pickup:
            self._pickup()
        solver, dt = self.solver, self.dt
        last, reason = self._last_step()
        first = step = self.step
        if first == 0 and getattr(self.sim, "_fluids", None) and self.sim._refined:
            self.sim._check_fluids()                 # the warnings of Simulation.run
        start = _time.perf_counter()
        self.stop_reason, self.solver_seconds, self._checked = None, 0.0, -1
        self._saved = self._printed = step           # nothing to write or print at the start

        if self._checkpointer:
            if hasattr(solver, "_ready"):
                solver._ready()                      # a refined grid: make the blocks
            solver._c.check_checkpoint()             # an error now, not when the first one is due
        items = list(self._items)
        if self.check is not None:
            items.append(_Item(lambda run: run._check_finite(), self.check, "check"))
        if self._checkpointer:                       # last: after everything else at its step
            items.append(_Item(lambda run: run.write_checkpoint(), self._checkpointer[1],
                               "checkpointer"))
        if self.progress is not None:
            items.append(_Item(lambda run: run._print_progress(first, last, start),
                               EveryWallTime(self.progress), "progress"))
        for item in items:
            item.next, item.last = item.schedule.next_step(step, dt), start
        timed = [i for i in items if isinstance(i.schedule, EveryWallTime)]
        rate, piece = 0.0, 1                         # speed (steps/s) and size of the last piece
        # The end of run() ends the window of the finite-volume scalars (up to 16 steps). Pieces of a
        # fixed size then: the result must not depend on the speed of the computer.
        fixed = max(64, 10**8 // solver.num_cells) if getattr(solver, "_weno_scalars", ()) else None

        while self.stop_reason is None and (last is None or step < last):
            # the number of steps to the next thing that is due
            n = min([i.next - step for i in items if i.next is not None]
                    + ([] if last is None else [last - step]), default=None)
            now = _time.perf_counter()
            waits = [i.last + i.schedule.seconds - now for i in timed]
            if self.wall_time_limit is not None:
                waits.append(start + self.wall_time_limit - now)
            if waits:      # wall clock: as many steps as should fit; a short piece
                #            measures the speed badly, so at most 8 times the last piece
                fit = max(1, min(int(rate * min(waits)), 8 * piece))
                if fixed and not (rate and self.wall_time_limit is not None and rate * waits[-1] < fixed):
                    fit = fixed - step % fixed       # but the run still stops at its time limit
                n = fit if n is None else min(n, fit)
            solver.run(n)
            self.solver_seconds += solver.run_seconds
            rate, piece = n / max(_time.perf_counter() - now, 1e-9), n
            now = _time.perf_counter()
            step = self.step
            for item in items:
                if item.next == step or (item in timed
                                         and now - item.last >= item.schedule.seconds):
                    item.f(self)
                    item.next, item.last = item.schedule.next_step(step, dt), now
            if self.wall_time_limit is not None and now - start >= self.wall_time_limit \
                    and self.stop_reason is None:
                self.stop_reason = "wall_time_limit"

        if self.stop_reason is None:
            self.stop_reason = reason
        self._check_finite()
        if self._checkpointer and self._saved != step:
            self.write_checkpoint()
        self.wall_seconds = _time.perf_counter() - start
        if self.progress is not None and self._printed != step:
            self._print_progress(first, last, start)
        return self

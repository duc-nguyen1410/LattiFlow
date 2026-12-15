"""A run manager: the time loop with schedules, callbacks, output and checkpoints.

A :class:`Runner` owns the loop of a :class:`~lattiflow.Solver`, a
:class:`~lattiflow.RefinedSolver` or a :class:`~lattiflow.Simulation`. Things
to do during the run are attached with a schedule each; the runner advances the
solver in the largest pieces the schedules allow::

    import lattiflow
    from lattiflow import runner

    sim = lattiflow.Solver((200, 100), tau=0.8)
    sim.body_force = (1e-6, 0)

    run = runner.Runner(sim, stop_step=5000)
    run.add_callback(lambda run: print(run.step, run.sim.mass()), runner.EverySteps(1000))
    run.add_output(lattiflow.VtkSeries("out/flow"), runner.EverySteps(500))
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
           "NpzSeries", "load_npz"]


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

class NpzSeries:
    """Snapshots as NumPy files ``prefix_<step>.npz``, one per snapshot.

    fields: names of solver methods without arguments that return an array
        (``"density"``, ``"velocity"``, ``"scalar"``, ``"vorticity"``, ...), or a
        dict ``{name: f}`` of functions ``f(sim) -> array or number`` (a dict
        value may also be a method name).
    index: optional index into the grid, applied to the fields given by name:
        ``(i,)`` the plane (in 2D the line) x = i, ``(slice(None), j)`` y = j,
        ``(i, j)`` a point in 2D (a line in 3D). It acts on the last axes, so
        a velocity keeps its component axis. Functions store what they return.

    Every file also holds ``step``, ``time`` and the cell-centre coordinates of
    the whole grid, ``x``, ``y`` (and ``z``): 1D arrays, in the units of the
    simulation (``Simulation.coordinates()``; cell numbers for a ``Solver``).
    :func:`load_npz` reads the series back with the snapshots stacked along a
    first axis; a plot then needs no simulation object. One file per
    snapshot: a run that dies loses nothing that was written, and a run that
    is picked up writes the same files again.
    """

    def __init__(self, prefix, fields=("density", "velocity"), index=None):
        self.prefix = str(prefix)
        if isinstance(fields, str):
            fields = (fields,)
        self.fields = dict(fields) if isinstance(fields, dict) else {str(f): str(f) for f in fields}
        self.index = None if index is None else (index if isinstance(index, tuple) else (index,))
        self.paths = []

    def write(self, sim, time: float | None = None) -> str:
        """Write the current state of ``sim``; returns the path. ``time``:
        the time to store (default: the step number)."""
        step = int(getattr(sim, "solver", sim).time_step)
        data = {}
        for name, f in self.fields.items():
            if callable(f):
                data[name] = np.asarray(f(sim))
                continue
            a = getattr(sim, f)()
            if self.index is not None:
                dim = len(sim.shape)
                a = a[(Ellipsis,) + self.index + (slice(None),) * (dim - len(self.index))]
            data[name] = a
        if hasattr(sim, "coordinates"):
            coordinates = sim.coordinates()
        else:
            coordinates = [np.arange(n, dtype=float) for n in sim.shape]
        for name, c in zip("xyz", coordinates):
            data.setdefault(name, np.asarray(c))     # a field of that name keeps it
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
    they may be changed between runs. The solver advances with ``sim.run(n)``,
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
        :class:`~lattiflow.VtkSeries` (it receives the solver, lattice units)
        or an :class:`NpzSeries` (it receives ``runner.sim``), or any object
        with ``write(sim)``."""
        from . import VtkSeries  # noqa: PLC0415  (this module needs the compiled code only here)
        if isinstance(writer, NpzSeries):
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
        """Write a checkpoint of the current step now; returns its path."""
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
        start = _time.perf_counter()
        self.stop_reason, self.solver_seconds, self._checked = None, 0.0, -1
        self._saved = self._printed = step           # nothing to write or print at the start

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

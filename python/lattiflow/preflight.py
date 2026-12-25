"""Preflight checks: look at a simulation before a long run.

:func:`check` (also ``lattiflow.check``) reads values the solver already has
and returns a list of findings; it changes nothing and runs no step::

    import lattiflow as lf

    sim = lf.Solver((400, 100), tau=0.505, device="cpu")
    report = lf.check(sim, steps=10_000)
    print(report)                     # or lattiflow.check(sim, show=True)
    for f in report:
        print(f.level, f.check, f.value, f.message, f.fix)

It is never called automatically. Guide: docs/user-guide/preflight.md.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as _np

from . import RefinedSolver, _core, post as _post
from .units import _CS2, Units

__all__ = ["check", "Finding", "Report"]

#: relaxation time: a warning below ``TAU_WARN`` (plain BGK; a note with
#: another collision model or LES), a note below ``TAU_NOTE`` (plain BGK)
TAU_WARN, TAU_NOTE = Units.TAU_WARN, 0.55
#: relaxation time: a note above ``TAU_NOTE_LARGE``, a warning above ``TAU_LARGE``
TAU_NOTE_LARGE, TAU_LARGE = 1.0, Units.TAU_LARGE
#: Mach number (largest speed / c_s): a note above ``MACH_NOTE``, a warning above ``MACH_WARN``
MACH_NOTE, MACH_WARN = 0.1, 0.3
#: relaxation time of a scalar, ``tau_s = 1/2 + diffusivity / c_s^2`` (c_s^2 = 1/3 in
#: 2D, 1/4 in 3D): a warning below ``TAU_S_WARN``, a note below ``TAU_S_NOTE``
TAU_S_WARN, TAU_S_NOTE = 0.51, 0.55
#: relaxation time of a scalar: a note above ``TAU_S_NOTE_LARGE`` (diffusion of a wave
#: of 32 cells slower by 1 %), a warning above ``TAU_S_LARGE`` (by 5 %); measured,
#: docs/user-guide/preflight.md
TAU_S_NOTE_LARGE, TAU_S_LARGE = 1.2, 1.75
#: fluid cells across a non-periodic axis: a note below ``MIN_CELLS``
MIN_CELLS = 8
# A "pressure" outlet failed at tau = 0.524 and below (docs/known-issues.md, issue 23), not at 0.55.
TAU_OUTLET = 0.53


class Finding(NamedTuple):
    """One result of :func:`check`."""

    level: str      #: "warning" or "note"
    check: str      #: "tau", "mach", "scalar", "memory", "updates" or "grid"
    value: float    #: the number that was checked (tau, Mach number, lattice diffusivity,
                    #: bytes, updates, cells)
    message: str    #: what was found
    fix: str        #: what to change ("" if there is nothing to change)


class Report(list):
    """The list of :class:`Finding` of one :func:`check`; ``print(report)``
    gives the summary."""

    def __str__(self) -> str:
        n = sum(f.level == "warning" for f in self)
        lines = [f"Preflight: {n} warning(s), {len(self) - n} note(s)"]
        for f in self:
            lines.append(f"  {f.level:7s} [{f.check}] {f.message}")
            if f.fix:
                lines.append(f"          fix: {f.fix}")
        return "\n".join(lines)


def check(sim, steps: int | None = None, show: bool = False) -> Report:
    """Check a simulation before running it; returns a :class:`Report`.

    Nothing is printed unless ``show=True``; nothing is changed and no step
    is run. Call it after the geometry and the initial state are set (a
    :class:`RefinedSolver`: after ``build()``), so that the velocity field
    holds the boundary velocities.

    The checks, with all values in lattice units:

    - ``tau``: relaxation time. Below 0.51 (the limit of :meth:`Units.check`):
      a warning with plain BGK, a note with another collision model or with
      Smagorinsky LES. From 0.51 to 0.55 with plain BGK: a note. Above 1: a
      note (BGK walls move with tau); above 2 (the limit of
      :meth:`Units.check`): a warning. A :class:`RefinedSolver` is checked
      with the smallest tau (level 0) and the largest (finest level).
    - ``outlet``: a ``"pressure"`` boundary with tau (level 0) below 0.53: a
      warning, a cell-to-cell oscillation can grow there.
    - ``mach``: largest speed of the current velocity field divided by
      ``c_s = 1/sqrt(3)``. Boundary cells hold their boundary velocity once
      the geometry is set, so inlets and moving walls count. Above 0.3
      (speed 0.173): a warning; above 0.1 (speed 0.058): a note. Skipped for a
      :class:`RefinedSolver` before ``build()``.
    - ``scalar``: for each scalar, its lattice diffusivity D
      (``scalar_diffusivity(i)``) through the relaxation time of the scalar
      (not for the finite-volume schemes, which have none),
      ``tau_s = 1/2 + D / c_s^2`` with c_s^2 = 1/3 in 2D and 1/4 in 3D.
      ``tau_s`` above 1.2 (D above 0.233 in 2D, 0.175 in 3D): a note, a wave
      of 32 cells diffuses more than 1 % too slowly; above 1.75 (D above
      0.417 in 2D, 0.3125 in 3D): a warning, more than 5 %. ``tau_s`` below
      0.55 (D below 0.0167 in 2D, 0.0125 in 3D): a note; below 0.51 (D below
      0.0033 in 2D, 0.0025 in 3D): a warning: sharp fronts overshoot and
      grid-scale noise hardly decays; ``scheme="fv"`` in ``add_scalar`` is a
      way out. A :class:`RefinedSolver` is checked
      with the smallest ``tau_s`` (level 0) and the largest (finest level).
    - ``memory``: a note with the solver's ``memory_bytes`` (populations, cell
      ids and scalars; the arrays of immersed bodies are not counted). The
      free memory of a GPU is not available from Python, so there is no
      comparison. Skipped for a :class:`RefinedSolver` before ``build()``.
    - ``updates`` (only with ``steps``): a note with the number of cell
      updates, ``steps * num_cells``; on a refined grid a cell of level L
      counts ``2**L`` times per step. Skipped for a :class:`RefinedSolver`
      before ``build()``.
    - ``grid``: a note for each non-periodic axis with fewer than 8 planes
      that hold fluid cells. A :class:`RefinedSolver` is checked on the
      uniform grid of its finest level, where every cell has the size it is
      solved with: a plane of that grid counts as ``2**(L - finest)`` cells,
      with L the finest level that owns a fluid cell in the plane (8 planes
      of level-0 cells, or 8 of level-1 cells, are 8 cells). The cell ids
      come from the geometry function of ``build()``, evaluated again.
      Skipped before ``build()``.

    Parameters
    ----------
    sim : Solver, RefinedSolver or Simulation
        A :class:`Simulation` is checked through its solver, in lattice units.
    steps : int, optional
        Planned number of steps: adds the number of cell updates.
    show : bool
        Print the report.
    """
    sim = getattr(sim, "solver", sim)  # Simulation -> its Solver
    refined = isinstance(sim, RefinedSolver)
    built = not refined or sim.num_levels > 0
    out = Report()

    def add(level, name, value, message, fix=""):
        out.append(Finding(level, name, value, message, fix))

    # ---- relaxation time ----
    tau = sim.tau(0) if refined else sim.tau
    tau_max = sim.tau(max(sim.num_levels - 1, 0)) if refined else tau
    if getattr(sim, "has_phase_field", False):  # each fluid has its own; add_phase_field checks them
        tau = tau_max = 1.0
    plain = sim.collision == "bgk" and not sim.smagorinsky
    fix = ("use more cells or a higher lattice velocity (both raise tau)"
           + (", or collision='hrr', or smagorinsky=0.17" if plain else ""))
    if tau < TAU_WARN:
        add("warning" if plain else "note", "tau", tau,
            f"relaxation time tau = {tau:.5g} is closer to 0.5 than {TAU_WARN}: "
            + ("the run can become unstable" if plain
               else "under-resolved flow; the collision model keeps it stable only up to a point"),
            fix)
    elif tau < TAU_NOTE and plain:
        add("note", "tau", tau,
            f"relaxation time tau = {tau:.5g} is below {TAU_NOTE}: BGK is unstable here "
            "unless the flow is well resolved", fix)
    if tau_max > TAU_NOTE_LARGE:
        add("warning" if tau_max > TAU_LARGE else "note", "tau", tau_max,
            f"relaxation time tau = {tau_max:.4g} is above "
            f"{TAU_LARGE if tau_max > TAU_LARGE else TAU_NOTE_LARGE:g}: "
            "accuracy falls and BGK bounce-back walls move with tau",
            "lower the lattice velocity or use fewer cells (both lower tau); collision='trt' "
            "keeps the walls in place")

    # ---- pressure outlet ----
    if tau < TAU_OUTLET and {"pressure", "outlet"} & set(sim._kinds.values()):
        add("warning", "outlet", tau,
            f"a \"pressure\" boundary with tau = {tau:.5g}, below {TAU_OUTLET}: a cell-to-cell "
            "oscillation can grow there until the run fails",
            "use \"pressure_extrapolated\" or \"outflow\"; the adjoint and set_brinkman() need "
            "\"pressure\": raise tau (more cells or a higher lattice velocity)")

    # ---- Mach number ----
    if built:
        u = sim.velocity()
        speed = float(_np.sqrt((u * u).sum(axis=0)).max())
        mach = speed / _CS2 ** 0.5
        if mach > MACH_NOTE:
            warn = mach > MACH_WARN
            add("warning" if warn else "note", "mach", mach,
                f"largest speed {speed:.3g} (Mach {mach:.2f}) is above Mach "
                f"{MACH_WARN if warn else MACH_NOTE:g}: "
                + ("the flow is no longer nearly incompressible and the run can become unstable"
                   if warn else "the compressibility error grows like the Mach number squared"),
                "lower the lattice velocity (0.05 is a good value): a smaller time step")

    # ---- scalars ----
    cs2 = 1.0 / 3.0 if sim.dim == 2 else 0.25  # D2Q5, D3Q7 (detail/stencils.hpp)
    finest = max(sim.num_levels - 1, 0) if refined else 0
    for i in range(sim.num_scalars):
        if i in getattr(sim, "_weno_scalars", ()):  # finite volumes: no relaxation time
            continue
        d = sim.scalar_diffusivity(i)
        ts, ts_max = 0.5 + d / cs2, 0.5 + 2 ** finest * d / cs2
        on_finest = f" on the finest level ({finest})" if finest else ""
        if ts < TAU_S_NOTE:
            warn = ts < TAU_S_WARN
            lim = TAU_S_WARN if warn else TAU_S_NOTE
            add("warning" if warn else "note", "scalar", d,
                f"scalar {i}: lattice diffusivity {d:.4g} is below {cs2 * (lim - 0.5):.3g} "
                f"(relaxation time tau_s = {ts:.4g}, below {lim}): sharp fronts over- and "
                f"undershoot and grid-scale noise "
                + ("hardly decays" if warn else "decays slowly"),
                "add the scalar with scheme=\"fv\" (finite volumes: it keeps the bounds of the "
                "scalar and needs no relaxation time), or raise the lattice diffusivity, "
                "kappa dt / dx^2: use more cells or a higher lattice velocity; smooth a sharp "
                "initial field")
        if ts_max > TAU_S_NOTE_LARGE:
            warn = ts_max > TAU_S_LARGE
            lim = TAU_S_LARGE if warn else TAU_S_NOTE_LARGE
            add("warning" if warn else "note", "scalar", d,
                f"scalar {i}: lattice diffusivity {d:.4g} is above "
                f"{cs2 * (lim - 0.5) / 2 ** finest:.3g} (relaxation time tau_s = {ts_max:.4g}"
                f"{on_finest}, above {lim}): a wave of 32 cells diffuses more than "
                f"{5 if warn else 1} % too slowly",
                "lower the lattice diffusivity, kappa dt / dx^2: lower the lattice velocity "
                "(a smaller time step) or use fewer cells")

    # ---- memory ----
    if built:
        b = sim.memory_bytes
        where = sim.device
        if where == "cpu":
            where += f" ({_core.num_threads()} threads)"
        add("note", "memory", b,
            f"the solver holds {b} bytes ({b / 2**20:.1f} MiB) on the {where} "
            f"({sim.lattice}, {sim.precision} precision, {sim.num_scalars} scalar(s))",
            "precision='single' halves it" if sim.precision == "double"
            and _core.single_precision_available() else "")

    # ---- cell updates ----
    if steps is not None and built:
        if refined:
            per_step = sim.block_size ** sim.dim * sum(2 ** b[0] for b in sim.blocks)
        else:
            per_step = sim.num_cells
        n = int(steps) * per_step
        add("note", "updates", n,
            f"{int(steps)} steps are {n:.3e} cell updates ({per_step} per step)")

    # ---- grid ----
    if built:
        ids = sim._cell_ids() if refined else sim.geometry
        fluid = (ids == 0) | (ids >= 128)
        if refined:  # each plane of the finest grid in cells of the finest fluid level in it
            size = _np.where(fluid, 0.5 ** (sim.num_levels - 1 - sim.level_map()), 0.0)
            periodic = [a for a in range(sim.dim)
                        if (_np.take(fluid, 0, axis=a) & _np.take(fluid, -1, axis=a)).any()]
        else:
            size = fluid
            periodic = _post.periodic_axes(sim)
        for a in range(sim.dim):
            if a in periodic:
                continue
            n = size.max(axis=tuple(i for i in range(sim.dim) if i != a)).sum()
            n = int(n) if n == int(n) else float(n)
            if n < MIN_CELLS:
                add("note", "grid", n,
                    f"only {n:g} cells hold fluid across the non-periodic axis {'xyz'[a]} "
                    f"(fewer than {MIN_CELLS}): the flow between the walls is poorly resolved",
                    "use more cells across this axis")

    if show:
        print(out)
    return out

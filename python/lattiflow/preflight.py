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

from . import RefinedSolver, _core, combinations as _combinations, post as _post, reactions as _reactions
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
#: false stress of the force term "guo" over the friction, ``3 nu U k``: a note above ``FORCE_NOTE``
#: where tau is above ``TAU_NOTE_LARGE`` (measured, docs/user-guide/preflight.md)
FORCE_NOTE = 1e-3
#: fluid cells across a non-periodic axis: a note below ``MIN_CELLS``
MIN_CELLS = 8
# A "pressure" outlet failed at tau = 0.524 and below (docs/known-issues.md, issue 23), not at 0.55.
TAU_OUTLET = 0.53


class Finding(NamedTuple):
    """One result of :func:`check`."""

    level: str      #: "warning" or "note"
    check: str      #: "combination", "tau", "contact_angle", "mach", "scalar", "memory", "updates", "grid",
                    #: "force", "drag", "constant_force" or "reaction"
    value: float    #: the number that was checked (tau, angle, Mach number, lattice diffusivity,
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


def _false_stress(u, nu, fluid) -> float:
    """``3 nu U k`` over the cells with fluid on all sides, U the largest speed and k the wavenumber
    of the flow, ``k^2 = rms(lap u) / rms(u)``: the false stress of the force term "guo" over the
    friction in a steady flow. 0 where the velocity does not change along the flow (a channel)."""
    axes, ok = range(u.shape[0]), fluid
    for a in axes:
        ok = ok & _np.roll(fluid, -1, a) & _np.roll(fluid, 1, a)
    speed2 = (u**2).sum(axis=0)[ok]
    if not speed2.any():  # at rest, or no such cell
        return 0.0
    along2 = lap2 = 0.0  # sums of |u . grad u|^2 and |lap u|^2
    for v in u:  # one component at a time, for the memory
        along, lap = 0.0, -2.0 * u.shape[0] * v
        for a in axes:
            up, down = _np.roll(v, -1, a), _np.roll(v, 1, a)
            along = along + 0.5 * u[a] * (up - down)
            lap += up + down
        along2 += (along[ok] ** 2).sum()
        lap2 += (lap[ok] ** 2).sum()
    k2 = _np.sqrt(lap2 / speed2.sum())
    parallel = along2 < 0.01**2 * speed2.max() * k2 * speed2.sum()
    return 0.0 if parallel else float(3 * nu * _np.sqrt(speed2.max() * k2))


def check(sim, steps: int | None = None, show: bool = False) -> Report:
    """Check a simulation before running it; returns a :class:`Report`.

    Nothing is printed unless ``show=True``; nothing is changed and no step
    is run. Call it after the geometry and the initial state are set (a
    :class:`RefinedSolver`: after ``build()``), so that the velocity field
    holds the boundary velocities.

    The checks, with all values in lattice units:

    - ``combination``: a warning for two features that do not work together
      (:mod:`lattiflow.combinations`). The call that adds the second one
      raises an error, so this is rare.
    - ``tau``: relaxation time. Below 0.51 (the limit of :meth:`Units.check`):
      a warning with plain BGK, a note with another collision model or with
      Smagorinsky LES. From 0.51 to 0.55 with plain BGK: a note. Above 1: a
      note (BGK walls move with tau); above 2 (the limit of
      :meth:`Units.check`): a warning. A :class:`RefinedSolver` is checked
      with the smallest tau (level 0) and the largest (finest level).
    - ``outlet``: a ``"pressure"`` boundary with tau (level 0) below 0.53: a
      warning, a cell-to-cell oscillation can grow there.
    - ``contact_angle``: a wall with a contact angle but no two fluids (it has
      no effect), or with an angle below 30 or above 150 degrees, outside the
      tested range: a warning.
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
      grid-scale noise hardly decays; ``scheme="weno5"`` or ``"fv"`` in
      ``add_scalar`` is a way out. A :class:`RefinedSolver` is checked
      with the smallest ``tau_s`` (level 0) and the largest (finest level).
    - ``force``: with buoyancy or a force per cell, and tau above 1: the false
      stress that ``forcing="guo"`` leaves in a steady or slowly changing flow,
      over the friction, ``3 nu U k`` with U the largest speed and k the
      wavenumber of the current velocity field; 0 in a parallel flow. Above
      0.001: a note that names ``forcing="first_order"``.
    - ``drag``: a body force from ``lattiflow.formula`` that slows the flow down
      by more than 0.33 of its velocity per time step, at rest or at the
      largest speed expected: a warning, the run can blow up. The limit is 0.2
      with tau above 1.5; with BGK at most 2 (tau - 1/2); with TRT and MRT at
      most 0.2 + 40 (tau - 1/2). :meth:`Simulation.run` gives it too.
    - ``constant_force``: a body force from ``lattiflow.formula`` whose mean over
      the fluid changes the density by more than 5 % across the box, along an
      axis that is not periodic: a warning. Between walls this part changes only
      the pressure; subtract it. :meth:`Simulation.run` gives it too.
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

    # ---- features that do not work together ----
    for row in _combinations.conflicts(sim):
        add("warning", "combination", 0.0, str(_combinations.error(*row[:4])), row[4])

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

    # ---- contact angle of two fluids ----
    for id, angle in sim._contact_angles.items():
        if angle != 90 and not sim.has_phase_field:
            add("warning", "contact_angle", angle,
                f"boundary {id} has a contact angle of {angle:g} degrees, which has no effect without two fluids",
                "call add_phase_field, or leave contact_angle out")
        elif not 30 <= angle <= 150:
            add("warning", "contact_angle", angle,
                f"boundary {id}: the contact angle of {angle:g} degrees is outside the tested range, 30 to 150 degrees",
                "measure the angle of a drop at rest first")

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
    cs2 = 1.0 / 3.0 if sim.dim == 2 else 0.25  # D2Q5, D3Q7 (detail/cell/stencils.hpp)
    finest = max(sim.num_levels - 1, 0) if refined else 0
    for i in range(sim.num_scalars):
        if i in getattr(sim, "_weno_scalars", ()):  # finite volumes: no relaxation time
            continue
        if built:
            c = _np.asarray(sim.scalar(i))
            c = c[_np.isfinite(c)]
            ref = getattr(sim, "_references", {}).get(i, 0.0)
            off, spread = (abs(float(c.mean()) - ref), float(_np.ptp(c))) if c.size else (0.0, 0.0)
            if spread > 0 and off > 20 * spread:
                add("warning", "scalar", off,
                    f"scalar {i}: its values are {off:.4g} away from its reference value {ref:.4g}, but differ by "
                    f"only {spread:.3g} from each other: small changes of the density act on this constant part "
                    "and can hide the differences",
                    "give the constant part to add_scalar(reference=...)")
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
                "add the scalar with scheme=\"weno5\" (finite volumes, no relaxation time; with "
                "bounds=(lower, upper) it stays within limits) or scheme=\"fv\" (keeps the bounds by "
                "itself, smooths small waves more), or raise the lattice diffusivity, "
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

    # ---- drag of a force formula, reactions ----
    if built:
        k, limit = _reactions.drag_rate(sim), _reactions.drag_limit(sim)
        if k > limit:
            add("warning", "drag", k, *_reactions.strong_drag(k, limit, sim.collision))
        density, axis, mean = _reactions.constant_force(sim)
        if density > _reactions.CONSTANT_FORCE:
            add("warning", "constant_force", density, *_reactions.large_constant_force(density, axis, mean))
        k = sim._c.reaction_speed()
        if k > 1:
            add("warning", "reaction", k, *_reactions.fast_reaction(k))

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

    # ---- force term ----
    varies = sim._force_field or (any(sim.gravity) and sim.num_scalars > 0)
    if built and varies and tau_max > TAU_NOTE_LARGE and sim.forcing == "guo":
        if refined:  # level 0 is enough: the value is the same on every level
            for a in range(sim.dim):  # fluid: no solid cell among the finest ones
                fluid = _np.logical_and.reduceat(fluid, _np.arange(0, fluid.shape[a], 2 ** finest), axis=a)
        size = _false_stress(sim.velocity(level=0) if refined else u, (tau - 0.5) / 3, fluid)
        if size > FORCE_NOTE:
            add("note", "force", size,
                f"the force term \"guo\" leaves a false stress of about {100 * size:.2g} % of the friction "
                f"(above {100 * FORCE_NOTE:g} %) in a steady or slowly changing flow; it grows with the "
                "square of the time step, and a flow close to its onset can respond much more strongly",
                "forcing='first_order' with collision='trt' (or 'mrt') if the flow is steady or changes "
                "slowly, or a lower lattice velocity (a smaller time step)")

    if show:
        print(out)
    return out

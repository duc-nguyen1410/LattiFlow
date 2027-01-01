"""What works together: one table for the errors, :func:`lattiflow.check` and the documentation.

``FEATURES`` names every feature that has a limit and says how to see that a solver uses it.
``NOT_TOGETHER`` holds every pair that does not work, with the reason and, where there is one, a
way out. A pair that is not listed works on both grids. ``python/tests/test_combinations.py``
tries every pair on both grids, so a missing or a wrong row fails there.

    >>> from lattiflow import combinations
    >>> print(combinations.table())      # the table as text (markdown)
"""

from __future__ import annotations

import numpy as _np

__all__ = ["FEATURES", "NOT_TOGETHER", "NotTogether", "table"]


class NotTogether(NotImplementedError, ValueError):
    """Two features that do not work together were asked for."""


def _kind(key):
    return lambda s: any(_KIND_KEYS.get(k) == key for k in s._kinds.values())


def _used(name):
    return lambda s: name in s._in_use


#: key -> (name in the errors, how to see that a solver uses it)
FEATURES = {
    "hrr": ('collision="hrr"', lambda s: s._c.collision.lower() == "hrr"),
    "mrt": ('collision="mrt"', lambda s: s._c.collision.lower() == "mrt"),
    "les": ("the Smagorinsky model (LES)", lambda s: s._c.smagorinsky > 0),
    "corrected": ('equilibrium="corrected"', lambda s: getattr(s._c, "equilibrium", "") == "corrected"),
    "first_order": ("the first-order force term (forcing)", lambda s: "first" in s._c.forcing.lower()),
    "scalars": ("scalars", lambda s: s._c.num_scalars > 0),
    "fv": ('a finite-volume scalar (scheme="fv", "weno5", ...)',
           lambda s: bool(getattr(s, "_weno_scalars", ()))),
    "finer": ("a scalar on finer cells (finer= of add_scalar)", _used("finer")),
    "reaction": ("a reaction (set_reaction)", lambda s: bool(s._reactions)),
    "source": ("a scalar source (set_scalar_source)", lambda s: any(s._sources.values())),
    "two_fluids": ("two fluids (a phase field, add_phase_field)", lambda s: s._c.has_phase_field),
    "viscosity": ("a viscosity per cell (set_viscosity)", lambda s: s._viscosity is not None),
    "force_field": ("a body force per cell (set_body_force_field)",
                    lambda s: bool(s._force_field) or s._force_formula is not None),
    "sponge": ("a sponge layer (set_sponge)", lambda s: s._sponge_args is not None),
    "drag": ("a drag (set_drag)", lambda s: s._drag is not None),
    "drag_per_axis": ("a drag that differs between the axes (set_drag)",
                      lambda s: s._drag is not None and _np.ptp(s._drag[:s.dim]) > 0),
    "rotation": ("a rotation (set_rotation, a Stokes drift)", lambda s: s._rotation is not None),
    "planes": ("a rotation that changes with z (set_rotation, a Stokes drift)", lambda s: s._planes),
    "brinkman": ("a Brinkman field (set_brinkman)", _used("brinkman")),
    "immersed": ('an immersed body (a shape that moves, or method="ibm")', _used("immersed")),
    "interpolated": ("a shape with an interpolated wall (add_geometry)", _used("interpolated")),
    "porous": ("porous zones and porous shapes", _used("porous")),
    "moving_porous": ("a porous shape that moves", _used("moving_porous")),
    "inlet": ('a "velocity" boundary (an inlet)', _kind("inlet")),
    "pressure": ("a pressure boundary", _kind("pressure")),
    "pressure_extrapolated": ('a "pressure_extrapolated" boundary', _kind("pressure_extrapolated")),
    "outflow": ('an "outflow" boundary', _kind("outflow")),
    "zero_gradient": ('a "zero_gradient" boundary', _kind("zero_gradient")),
    "slip": ("a free-slip or partial-slip boundary", _kind("slip")),
    "profile": ("an inlet with a velocity profile", _used("profile")),
    "averages": ("time averages (start_averaging)", _used("averages")),
    "particles": ("particles (add_particles)", _used("particles")),
    "grains": ("particles with a weight (diameter= and density= of add_particles)", _used("grains")),
    "ice": ("ice that melts and freezes (add_ice)", _used("ice")),
    "flat_ice": ("flat ice at a wall (add_ice with a face)", _used("flat_ice")),
    "moving": ("a body or a porous shape that moves (velocity=, angular_velocity=, spring= or density= of add_geometry)",
               lambda s: bool(s._moving_bodies)),
    "timed": ("a force, a source or an inlet that depends on time",
              lambda s: bool(s._timed or s._amplitudes or s._timed_sources)),
    "force_formula": ("a body force from lattiflow.formula", lambda s: s._force_formula is not None),
    "buoyancy_field": ("a buoyancy that is a function of position", lambda s: bool(s._buoyancy_fields)),
    "sponge_scalar": ("a sponge layer that relaxes a scalar (set_sponge)", lambda s: s._sponge),
    "ecs": ("lattiflow.ecs", lambda s: False),
    "adaptive": ("adaptive refinement (set_adaptive_refinement)", lambda s: bool(getattr(s, "_follow", None))),
}

_FLUIDS = "two fluids have a time step of their own, without this term"
_ADJOINT = "set_brinkman runs the time step of the adjoint, which does not have it"
_LAYER = "both act through the same force of the time step, not together"
_NU = "it reads one viscosity for all cells"
_ECS = "its state holds only the flow and the scalars, without it"
_WALLS = 'use walls or periodic faces'
_FINER = "the fluid that crosses the boundary has no value on the finer cells"
_STAIRCASE = 'use method="staircase" for a shape at rest'
_BGK = 'use collision="bgk" or "trt"'
_ICE = "its cells change between water and ice, which the feature does not know"
_HEAT = "the temperature and the salt of ice take no source"
_ICE_FORCE = "the heat of the ice does not see a force that differs from cell to cell there"

#: (feature, does not work with, grid ("" both, "regular" or "refined"; "2D": only there), reason, way out)
NOT_TOGETHER = [
    ("hrr", "les", "", "both change the relaxation of the stress", "leave smagorinsky out"),
    ("first_order", "hrr", "", "it gains nothing there", 'use collision="trt" or "mrt"'),
    # two fluids
    ("hrr", "two_fluids", "", _FLUIDS, 'use collision="trt" or "mrt"'),
    ("les", "two_fluids", "", _FLUIDS, "leave smagorinsky out"),
    ("first_order", "two_fluids", "", _FLUIDS, 'use forcing="guo"'),
    ("averages", "two_fluids", "refined", "the blocks move with the interface", "use a regular grid"),
    ("scalars", "two_fluids", "", _FLUIDS, ""),
    ("sponge", "two_fluids", "", _FLUIDS, ""),
    ("drag", "two_fluids", "", _FLUIDS, ""),
    ("rotation", "two_fluids", "", _FLUIDS, ""),
    ("force_field", "two_fluids", "", _FLUIDS, "use a uniform force or gravity"),
    ("viscosity", "two_fluids", "", "each fluid has its own viscosity (add_phase_field)", ""),
    ("brinkman", "two_fluids", "", _FLUIDS, ""),
    ("immersed", "two_fluids", "", _FLUIDS, _STAIRCASE),
    ("interpolated", "two_fluids", "", _FLUIDS, _STAIRCASE),
    ("porous", "two_fluids", "", _FLUIDS, ""),
    ("moving_porous", "two_fluids", "", _FLUIDS, ""),
    ("pressure", "two_fluids", "", _FLUIDS, _WALLS),
    ("pressure_extrapolated", "two_fluids", "", _FLUIDS, _WALLS),
    ("outflow", "two_fluids", "", _FLUIDS, _WALLS),
    ("zero_gradient", "two_fluids", "", _FLUIDS, _WALLS),
    ("slip", "two_fluids", "", _FLUIDS, _WALLS),
    ("profile", "two_fluids", "", _FLUIDS, _WALLS),
    # viscosity per cell
    ("les", "viscosity", "", "both set the viscosity of a cell", "put the eddy viscosity into the formula"),
    ("hrr", "viscosity", "", _NU, _BGK),
    ("fv", "viscosity", "", _NU, 'use scheme="lattice"'),
    ("porous", "viscosity", "", _NU, ""),
    ("moving_porous", "viscosity", "", _NU, ""),
    ("brinkman", "viscosity", "regular", _ADJOINT, ""),
    # finite-volume scalars
    ("immersed", "fv", "", "its fluxes do not see the surface", 'use scheme="lattice"'),
    ("porous", "fv", "", "its fluxes do not see the porosity", 'use scheme="lattice"'),
    ("moving_porous", "fv", "", "its fluxes do not see the porosity", 'use scheme="lattice"'),
    ("brinkman", "fv", "", "its fluxes do not see the solid cells", 'use scheme="lattice"'),
    # a scalar on finer cells
    ("finer", "inlet", "", _FINER, _WALLS),
    ("finer", "pressure", "", _FINER, _WALLS),
    ("finer", "pressure_extrapolated", "", _FINER, _WALLS),
    ("finer", "outflow", "", _FINER, _WALLS),
    ("finer", "zero_gradient", "", _FINER, _WALLS),
    ("finer", "ecs", "", "its state holds the scalars on the cells of the flow", "leave finer= out"),
    # sponge, drag, rotation
    ("sponge", "drag", "", _LAYER, ""),
    ("sponge", "rotation", "2D", _LAYER, ""),
    ("planes", "drag", "", _LAYER, ""),
    ("sponge", "immersed", "", "the force of the body does not see the layer", _STAIRCASE),
    ("drag", "immersed", "", "the force of the body does not see the drag", _STAIRCASE),
    ("rotation", "immersed", "", "the force of the body does not see the rotation", _STAIRCASE),
    ("rotation", "porous", "", "a zone has one resistance for all directions", ""),
    ("rotation", "moving_porous", "", "a zone has one resistance for all directions", ""),
    ("drag_per_axis", "porous", "", "a zone has one resistance for all directions", "give one rate"),
    ("drag_per_axis", "moving_porous", "", "a zone has one resistance for all directions", "give one rate"),
    ("sponge", "moving_porous", "", "the force of the shape does not see the layer", "let the shape rest"),
    ("drag", "moving_porous", "", "the force of the shape does not see the drag", "let the shape rest"),
    # Brinkman field
    ("sponge", "brinkman", "", _LAYER, ""),
    ("drag", "brinkman", "", _LAYER, ""),
    ("rotation", "brinkman", "", _LAYER, ""),
    ("porous", "brinkman", "", "both are a resistance of the cell", "put the zone into set_brinkman"),
    ("moving_porous", "brinkman", "", "both are a resistance of the cell", "put the zone into set_brinkman"),
    ("immersed", "brinkman", "", "the force of the body does not see it", _STAIRCASE),
    ("interpolated", "brinkman", "regular", _ADJOINT, _STAIRCASE),
    ("hrr", "brinkman", "regular", _ADJOINT, _BGK),
    ("mrt", "brinkman", "regular", _ADJOINT, _BGK),
    ("les", "brinkman", "regular", _ADJOINT, "leave smagorinsky out"),
    ("corrected", "brinkman", "regular", _ADJOINT, 'use equilibrium="standard"'),
    ("first_order", "brinkman", "regular", _ADJOINT, 'use forcing="guo"'),
    ("force_field", "brinkman", "regular", _ADJOINT, "use a uniform force"),
    ("reaction", "brinkman", "regular", _ADJOINT, ""),
    ("source", "brinkman", "regular", _ADJOINT, ""),
    ("outflow", "brinkman", "regular", _ADJOINT, 'use a "pressure" outlet'),
    ("zero_gradient", "brinkman", "regular", _ADJOINT, 'use a "pressure" outlet'),
    ("pressure_extrapolated", "brinkman", "regular", _ADJOINT, 'use a "pressure" outlet'),
    ("slip", "brinkman", "regular", _ADJOINT, "use a wall or a periodic face"),
    ("profile", "brinkman", "regular", _ADJOINT, "use a uniform inlet"),
    # particles
    ("particles", "porous", "", "their velocity between the grains of a medium is not known", ""),
    ("particles", "moving_porous", "", "their velocity between the grains of a medium is not known", ""),
    ("particles", "brinkman", "", "its solid cells are not walls for them", "add a shape with add_geometry"),
    ("grains", "two_fluids", "", "their weight and drag are those in one fluid", "leave diameter= and density= out"),
    ("grains", "viscosity", "", _NU, "leave diameter= and density= out"),
    ("grains", "rotation", "", "the Coriolis force on them is not there yet", "leave diameter= and density= out"),
    ("grains", "buoyancy_field", "", "their weight has one direction", "use set_gravity and expansion="),
    # ice
    ("ice", "two_fluids", "", _FLUIDS, ""),
    ("ice", "immersed", "", _ICE, _STAIRCASE),
    ("ice", "interpolated", "", _ICE, _STAIRCASE),
    ("ice", "porous", "", _ICE, ""),
    ("ice", "moving_porous", "", _ICE, ""),
    ("ice", "brinkman", "", _ICE, ""),
    ("ice", "source", "", _HEAT, ""),
    ("ice", "reaction", "", _HEAT, ""),
    ("ice", "sponge_scalar", "", _HEAT, "relax only the velocity"),
    ("ice", "particles", "", _ICE, ""),
    ("ice", "flat_ice", "", "both set the state of the water at the ice", ""),
    ("flat_ice", "two_fluids", "", _FLUIDS, ""),
    ("flat_ice", "brinkman", "regular", _ADJOINT, ""),
    # lattiflow.ecs
    ("timed", "ecs", "", "it needs equations that do not change in time", ""),
    ("moving", "ecs", "", "its state does not hold the place of the body", ""),
    ("moving_porous", "ecs", "", "its state does not hold the place of the shape", "leave velocity= out for a shape at rest"),
    ("reaction", "ecs", "", _ECS, ""),
    ("force_formula", "ecs", "", _ECS, "give the force as an array"),
    ("buoyancy_field", "ecs", "", _ECS, ""),
    ("viscosity", "ecs", "", _ECS, ""),
    ("sponge_scalar", "ecs", "", _ECS, "relax only the velocity"),
    ("two_fluids", "ecs", "", "the phase is not part of its state", ""),
    ("particles", "ecs", "", "the positions are not part of its state", ""),
    ("ice", "ecs", "", "the share of water is not part of its state", ""),
    # refined grids
    ("averages", "adaptive", "refined", "the blocks of the average would change", "use fixed boxes (refine=[...])"),
    ("ice", "finer", "refined", "the ice has the cells of the flow, and the blocks must follow both", "use a regular grid, or leave finer= out"),
    ("ice", "viscosity", "refined", _NU, "use a regular grid"),
    ("ice", "sponge", "refined", _ICE_FORCE, "use a regular grid"),
    ("ice", "drag", "refined", _ICE_FORCE, "use a regular grid"),
    ("ice", "drag_per_axis", "refined", _ICE_FORCE, "use a regular grid"),
    ("ice", "rotation", "refined", _ICE_FORCE, "use a regular grid"),
    ("ice", "force_field", "refined", _ICE_FORCE, "use a regular grid"),
    ("ice", "buoyancy_field", "refined", _ICE_FORCE, "use a regular grid"),
]


def _grid(solver) -> str:
    return "refined" if hasattr(solver, "_follow") else "regular"


def _applies(where, solver) -> bool:
    return where in ("", _grid(solver), f"{solver.dim}D")


def error(a: str, b: str, where: str = "", reason: str = "", way: str = "") -> NotTogether:
    """The error for the pair, in the words of the table. ``a``, ``b``: names of features (:data:`FEATURES`);
    ``where``, ``reason``, ``way``: the other columns of the table, for a pair that is not in it."""
    on = {"regular": " on a regular grid", "refined": " on a refined grid", "2D": " in 2D"}.get(where, "")
    text = f"{FEATURES[a][0]} cannot be combined with {FEATURES[b][0]}{on}: {reason}"
    return NotTogether(text + (f". Way out: {way}." if way else "."))


def in_use(solver) -> set:
    """The keys of the features that the solver uses now."""
    return {key for key, (_, uses) in FEATURES.items() if uses(solver)}


#: the parts of one force: a call gives all of them anew
LAYER = {"sponge", "drag", "drag_per_axis", "rotation", "planes"}


def adding(solver, *keys, instead=()) -> None:
    """Called by a method before it switches on ``keys``, in place of ``instead``: raises if one does not
    work with what is in use. ``solver``: the one whose features in use count."""
    if not keys:
        return
    now = in_use(solver) - set(instead)
    for row in NOT_TOGETHER:
        a, b, where = row[:3]
        if _applies(where, solver) and ((a in keys and b in now) or (b in keys and a in now)
                                        or (a in keys and b in keys)):
            raise error(*row)


def conflicts(solver) -> list:
    """The rows of the table that the solver breaks (empty: everything works together)."""
    now = in_use(solver)
    return [row for row in NOT_TOGETHER if row[0] in now and row[1] in now and _applies(row[2], solver)]


_KIND_KEYS = {"velocity": "inlet", "inlet": "inlet", "pressure": "pressure", "outlet": "pressure", "outflow": "outflow", "zero_gradient": "zero_gradient",
              "pressure_extrapolated": "pressure_extrapolated", "free_slip": "slip", "symmetry": "slip",
              "stress_free": "slip", "partial_slip": "slip"}


def boundary_keys(kind, profile=False) -> list:
    """The features of a boundary. ``kind`` and ``profile`` as given to ``add_boundary``."""
    return [k for k in (_KIND_KEYS.get(str(kind).lower()), "profile" if profile else None) if k]


def shape_key(method, velocity, angular_velocity, spring, porosity) -> str | None:
    """The feature of a shape of ``add_geometry`` (None: a staircase wall, which works with everything).
    ``method``, ``velocity``, ``angular_velocity``, ``spring`` and ``porosity`` as given to that call."""
    rests = spring is None and not any(v is not None and _np.any(v) for v in (velocity, angular_velocity))
    if porosity is not None:
        return "porous" if velocity is None and angular_velocity is None and spring is None else "moving_porous"
    kind = str(method).lower()
    if kind == "auto":
        kind = "interpolated" if rests else "ibm"
    return {"ibm": "immersed", "interpolated": "interpolated"}.get(kind)


def table() -> str:
    """All pairs that do not work together, as a markdown table."""
    grids = {"": "both", "regular": "regular", "refined": "refined", "2D": "both, only 2D"}
    lines = ["| Feature | Not with | Grid | Reason | Way out |", "|---|---|---|---|---|"]
    lines += [f"| {FEATURES[a][0]} | {FEATURES[b][0]} | {grids[where]} | {reason} | {way} |"
              for a, b, where, reason, way in NOT_TOGETHER]
    return "\n".join(lines)

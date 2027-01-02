"""The solver on a refined grid (:class:`RefinedSolver`). Used as ``lattiflow.RefinedSolver``."""
from __future__ import annotations

import functools as _functools
import inspect as _inspect
import os as _os

import numpy as _np

from . import _core
from . import combinations as _combinations
from .schemes import scalar_bounds, scheme_name
from .solver import (Mesh, Solver, _NO_VESSEL, _VTK_DEFAULT, _behind_opening, _check_finer, _check_porous_shape, _check_vessel, _check_wetted,
                     _damping_parts, _drag_rates, _experimental, _forchheimer, _grain, _check_grains, _check_ice, _inside_mesh, _level0_cell, _load_checkpoint, _start_points,
                     _mesh_volume, _polygon_area, _porous_coverage, _prandtl, _profile_values, _rotation_vector,
                     _finite, _run_steps, _set_boundary, _free_body, _spring_args, _vec3, _vtk_args, _warn_fast, _wetted,
                     initialize, load_stl)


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


# the blocks beside boundaries of these kinds keep their level with adaptive refinement
_LEVEL_STAYS = ("pressure_extrapolated", "outflow", "zero_gradient")


def _setup(state: bool = False, replaces: bool = False):
    """A RefinedSolver method that sets the run up: see RefinedSolver._call."""
    def wrap(method):
        @_functools.wraps(method)
        def call(self, *args, **kwargs):
            if replaces:  # of two calls only the last one counts
                self._log = [e for e in self._log if e[1] is not method]
            return self._call(method, args, kwargs, state)
        return call
    return wrap


_NEEDS_ADAPTIVE = ("add_geometry: max_level is the level of the blocks around a shape with adaptive "
                   "refinement: call set_adaptive_refinement() with refine=[] in the constructor "
                   '(lattiflow.Simulation: refine="adaptive"). With fixed blocks give refine boxes '
                   "or refine_near={id: level}")


class RefinedSolver:
    """Lattice Boltzmann on a block-structured refined grid.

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
        level-0 shape must be a multiple of it. 32 and 64 need a build from
        source with ``-DLATTIFLOW_BLOCK_SIZES="16;32;64"``.

    collision, trt_lambda, smagorinsky, hrr_sigma, forcing: as for :class:`Solver`,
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
                 smagorinsky: float = 0.0, refine=None, hrr_sigma: float = 0.995,
                 forcing: str = "guo"):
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
                           float(trt_lambda), float(smagorinsky), float(hrr_sigma), str(forcing))
        self._c = _core.RefinedSolver(*self._core_args)
        if smagorinsky:
            _experimental("The Smagorinsky LES model (smagorinsky > 0)")
        self._shape = shape
        self._force = (0.0,) * len(shape)
        self._force_field = False  # a force per cell is set
        self._in_use, self._moving_bodies, self._timed_sources = set(), set(), set()  # as Solver
        self._force_formula = None  # the formula of set_body_force_field
        self._drag_seen = True  # its drag has been compared with the limit (reactions.py)
        self._constant_seen = True  # its constant part too
        self._reaction_seen = True  # the speed of the reactions too
        self._buoyancy_fields = set()  # scalars with a buoyancy per cell
        self._reactions = {}  # scalar index -> its reaction (set_reaction)
        self._viscosity = None  # the formula of set_viscosity, and the message to give once
        self._viscosity_note = None
        self._gravity = (0.0,) * len(shape)
        self._amplitudes = {}  # id -> (amplitude(t), arguments): time-dependent inlets
        self._timed = {}  # name -> [every, update(step, every), step of the last update] (Simulation)
        self._kinds = {}  # boundary id -> kind: the inlets and outlets, for lattiflow.ecs
        self._contact_angles = {}  # as Solver
        self._porous_shapes = []  # (zone id, inside(x, y, z)), marked in build()
        self._solid_shapes = []  # (wall id, inside(x, y, z)) of staircase bodies, marked in build()
        self._wall_shapes = []  # the same for bodies with an interpolated wall (the solver marks them)
        self._vessel = False  # the id of the last shape with the fluid inside
        # every shape of add_geometry, whatever fills it: id -> [max_level or None, lower and upper
        # corner (level-0 cells), its cells are marked (a wall or a porous zone; else an immersed body)]
        self._levels = {}
        # porous shapes that move: id -> [shape, scale, offset, level of its coverage grid]
        self._moving_zones = {}
        self._geometry_fn = None  # the cell ids at points, as build() got them (for _cell_ids)
        self._geometry = None  # what `geometry = ...` got: used by build() without geometry
        self._refine = refine  # boxes of the constructor: the blocks are created when needed
        self._follow = None     # set_adaptive_refinement(): vorticity, velocity, every, max_level, scalars
        self._sources = {}      # scalar index -> it has a source term (set_scalar_source)
        self._sponge = False    # a sponge layer that relaxes a scalar is set (set_sponge)
        self._sponge_args, self._planes = None, False   # as Solver (_apply_damping)
        self._drag = self._rotation = None
        self._near = None  # refine_near of an explicit build(), kept for _regrid
        self._log = []  # with refine=: (needs the blocks, method, args, kwargs) until the first step
        self._noting = True  # False while a noted call runs (its inner calls are not noted)
        self._started = False  # with refine=: a step was run, the blocks stay
        self._particles = []  # start, diameter, density of each add_particles(), given to every new _c in build()
        self._grains = set()  # as Solver
        self._run_seconds, self._mlups = 0.0, None  # of the last run()

    @staticmethod
    def _boxes(refine, dim):
        """``refine`` as a list of (lower, upper, level), checked."""
        if isinstance(refine, str):
            raise ValueError(f'refine={refine!r}: refine="adaptive" is an input of lattiflow.Simulation; '
                             "here give refine=[] and call set_adaptive_refinement(vorticity, velocity)")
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
            if state and self._follow:  # the blocks depend on the initial flow
                self._regrid("an initial value")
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
        self._wall_shapes, self._levels, self._moving_zones = [], {}, {}
        self._vessel = False
        self._sources, self._sponge = {}, False
        self._sponge_args, self._planes = None, False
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
    forcing = property(lambda self: self._c.forcing, doc="'guo' or 'first_order'.")
    viscosity = property(lambda self: (self._c.tau(0) - 0.5) / 3.0,
                         doc="Kinematic viscosity (level-0 lattice units; the same on every "
                             "level), without the LES eddy viscosity.")
    num_levels = property(lambda self: self._ready() or max(self._c.num_levels,
                                                            1 + self._follow[3] if self._follow else 0),
                          doc="Number of levels (after build); with :meth:`set_adaptive_refinement` "
                              "those that may come, so that the grid of the fields stays the same.")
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
        """(level, lower corner, edge length) of every block, level-0 units. Of
        the blocks without fluid around a vessel (``fluid="inside"`` of
        :meth:`add_geometry`) one per level is in the list: it stands for all."""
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
                     stress=(0.0, 0.0, 0.0), contact_angle: float = 90.0) -> int:
        """Register a boundary behaviour (see :meth:`Solver.add_boundary`).
        ``slip_length`` is in level-0 cells; an inlet profile is a function
        ``f(x, y[, z])`` of the cell centres in level-0 units, evaluated on
        every level, or an array of shape ``(dim, *shape)`` on the level-0
        grid: every cell of every level then takes the value of the level-0
        cell that holds its centre (no interpolation, so values of cells
        that are not inlet cells never mix in). ``stress`` (a force per area
        of a "free_slip" face, in level-0 lattice units) acts on the cells of
        every level next to the face: ``rho nu du_t/dn = stress`` there.
        ``contact_angle`` (degrees, in the heavy fluid; "wall" only) is the
        angle at which the interface of two fluids meets the wall."""
        id = _set_boundary(self, None, kind, velocity, density, scalar, scalar_bc,
                           slip_length, amplitude, scalar_transfer,
                           (0.0, 0.0, 0.0) if stress is None else stress, contact_angle)
        self._kinds[id] = kind.lower()
        return id

    @_setup()
    def update_boundary(self, id: int, kind: str = "wall", velocity=(0.0, 0.0, 0.0),
                        density: float = 1.0, scalar=None, scalar_bc="auto",
                        slip_length: float = 0.0, amplitude=1.0, scalar_transfer=0.0,
                        stress=(0.0, 0.0, 0.0), contact_angle: float = 90.0) -> None:
        _set_boundary(self, id, kind, velocity, density, scalar, scalar_bc, slip_length,
                      amplitude, scalar_transfer, (0.0, 0.0, 0.0) if stress is None else stress,
                      contact_angle)
        before, self._kinds[int(id)] = self._kinds.get(int(id)), kind.lower()
        if self._follow and self._c.num_levels and (before in _LEVEL_STAYS) != (kind.lower() in _LEVEL_STAYS):
            self._c.set_adaptive_refinement(*self._follow, self._level_stays(self._geometry_fn), self._shape_levels)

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
        _combinations.adding(self, "porous")
        zone = self._c.add_porous(float(porosity), float(permeability), _forchheimer(forchheimer))
        self._in_use.add("porous")
        return zone

    @_setup()
    def update_porous(self, id: int, porosity: float, permeability: float,
                      forchheimer: float | None = None) -> None:
        """Change a porous zone's properties between runs."""
        self._c.update_porous(int(id), float(porosity), float(permeability),
                              _forchheimer(forchheimer))

    def add_geometry(self, shape, scale: float = 1.0, offset=0.0, method: str = "auto",
                     velocity=None, angular_velocity=None, spring=None,
                     porosity: float | None = None, permeability: float | None = None,
                     forchheimer: float | None = None, max_level: int | None = None,
                     contact_angle: float = 90.0, fluid: str = "outside", density: float | None = None) -> int:
        """Add a solid body and return its id; with ``porosity``, fill the
        shape with a porous zone instead and return the zone id.

        max_level: with :meth:`set_adaptive_refinement`, the level of the
        blocks around this shape, e.g. ``s.add_geometry(shape, max_level=3)``.
        They are on exactly that level from the first step on, whatever the
        shape is (a body at rest or moving, a porous zone), and no finer
        blocks come there. Around a moving body they go with it and become
        coarse again behind it. None: the ``max_level`` of
        :meth:`set_adaptive_refinement`, or the level of a finer box of
        ``refine`` that the shape lies in. A box of ``refine`` that is
        coarser is refined around the shape; one that is finer than a
        ``max_level`` given here is an error at the start of the run. Without
        :meth:`set_adaptive_refinement` it is an error too: there the blocks
        are those of ``refine`` and ``refine_near``.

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
        box over its path, or :meth:`set_adaptive_refinement`: then the
        blocks of ``max_level`` are made around the body and go with it,
        with nothing else to give; add the body before the first step).
        velocity, angular_velocity: prescribed motion in
        level-0 lattice units (angular velocity per level-0 step).
        spring: a spring-mounted body, as :meth:`Solver.add_geometry`, with
        mass, stiffness, U and D in level-0 lattice units. Its motion is
        advanced with the time step of its level; the level must cover the
        whole path (the run stops with the place otherwise), which
        :meth:`set_adaptive_refinement` sees to by itself. See
        :meth:`body_history`.
        density: a free body, as in :meth:`Solver.add_geometry`.
        porosity, permeability, forchheimer: as in :meth:`Solver.add_geometry`:
        :meth:`build` marks the cells of every level whose centre is inside
        the shape with a new porous zone, where its ``geometry`` gives 0
        (fluid) or an earlier porous zone; boundary cells stay. Call before
        :meth:`build`; ``method`` is not used. With ``velocity``,
        ``angular_velocity`` or ``spring`` the porous shape moves like a body
        and marks no cells; with fixed blocks it can also be added during a
        run. The zone must lie inside one level, like every porous zone. In 3D the cells are found by the voxelizer
        of :func:`lattiflow.geometry.from_stl` on the bounding box of the
        shape at the level of the cells (about 160 bytes per cell of that
        box while :meth:`build` runs).
        method "staircase": a resting solid body as on :class:`Solver`:
        :meth:`build` marks the cells of every level whose centre is inside
        the shape as a no-slip wall (plain bounce-back, the wall half-way
        between the cells, a staircase at the local resolution), where its
        ``geometry`` gives fluid or a porous zone. Returns the boundary id,
        for :meth:`boundary_force`. Call before :meth:`build`.
        contact_angle: with two fluids, for "staircase" only, as in
        :meth:`Solver.add_geometry`.
        fluid: "inside" makes the shape a vessel with the fluid inside and
        solid cells everywhere else, as in :meth:`Solver.add_geometry`. Its
        whole wall must lie inside one level like that of a body. Blocks
        without fluid are then not made, which saves their memory and time:
        a thin vessel in a large box costs about as much as the vessel. All
        results are the same as with these blocks. They are made with
        ``method="staircase"``, with two fluids and with
        :meth:`set_adaptive_refinement`; :meth:`rebuild` is an error without
        them.
        """
        _check_wetted(contact_angle, method, porosity)
        spring = _free_body(density, spring, porosity)
        vessel = _check_vessel(fluid, method, velocity, angular_velocity, spring, porosity)
        key = _combinations.shape_key(method, velocity, angular_velocity, spring, porosity)
        _combinations.adding(self, *[key] * (key is not None))
        kind = self._wall_method(method, velocity, angular_velocity, porosity, spring)
        if max_level is not None:
            if isinstance(max_level, bool) or not isinstance(max_level, (int, _np.integer)) \
                    or not 0 <= max_level <= 7:
                raise ValueError("add_geometry: max_level is the level of the blocks around the shape, "
                                 f"an integer from 0 to 7, got {max_level!r}")
            if self._refine is None:
                raise ValueError(_NEEDS_ADAPTIVE)
        # a porous shape that moves marks no cells: it can be added during the run
        marks = porosity is not None and not (
            (self._started or self._c.time_step > 0)
            and any(a is not None for a in (velocity, angular_velocity, spring)))
        if kind == "staircase" or (self._refine is not None and (kind == "interpolated" or marks)):
            self._regrid("add_geometry with a shape marked on the cells")
        elif self._follow:  # the blocks around the body are made at the start
            self._regrid("add_geometry with adaptive refinement")
        id = self._call(RefinedSolver._add_geometry,
                        (shape, scale, offset, method, velocity, angular_velocity, porosity,
                         permeability, forchheimer, spring, max_level, vessel), {})
        return _wetted(self, id, contact_angle)

    def _wall_method(self, method, velocity, angular_velocity, porosity=None, spring=None):
        """``method`` of :meth:`add_geometry` in lower case, with "auto" as on
        :class:`Solver`: "interpolated" for a body at rest, "ibm" for a
        moving one (a porous shape keeps "auto")."""
        kind = str(method).lower()
        if kind == "auto" and porosity is None:
            v, w = Solver._motion(self, velocity, angular_velocity)
            kind = "ibm" if spring is not None or any(c != 0.0 for c in v + w) else "interpolated"
        return kind

    def _inside(self, shape, scale, off, vessel=False):
        """``inside(x, y, z)``: True where the points (level-0 units) are in
        the shape placed by ``scale`` and ``off``; ``vessel``: outside it."""
        if vessel:
            inside = self._inside(shape, scale, off)
            return lambda x, y, z: ~inside(x, y, z)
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
                      porosity, permeability, forchheimer, spring, max_level=None, vessel=False):
        off = [float(offset)] * 3 if _np.isscalar(offset) else [float(o) for o in offset]
        off = (off + [0.0] * 3)[:3]
        if self.dim == 3 and isinstance(shape, (str, _os.PathLike)):
            shape = load_stl(shape)
        if self.dim == 3 and vessel:
            v, t = shape if isinstance(shape, tuple) else (shape.vertices, shape.triangles)
            shape = Mesh(*_core.close_ends(_np.ascontiguousarray(v, dtype=_np.float64).ravel(),
                                           _np.ascontiguousarray(t, dtype=_np.int32).ravel()))
        id = self._add_shape(shape, scale, off, str(method).lower(), velocity, angular_velocity,
                             porosity, permeability, forchheimer, spring, max_level, vessel)
        points = shape[0] if isinstance(shape, tuple) and len(shape) == 2 else shape
        points = _np.asarray(points.vertices if isinstance(points, Mesh) else points, dtype=_np.float64)
        points = float(scale) * points[:, :self.dim] + off[:self.dim]
        self._vessel = id if vessel else self._vessel
        moves = velocity is not None or angular_velocity is not None or spring is not None
        cells = (porosity is not None and not moves) or any(
            id == i for i, _ in self._solid_shapes + self._wall_shapes)
        self._in_use |= {_combinations.shape_key(method, velocity, angular_velocity, spring, porosity)} - {None}
        Solver._note_motion(self, id, *Solver._motion(self, velocity, angular_velocity), spring)
        self._levels[id] = [None if max_level is None else int(max_level),
                            points.min(axis=0), points.max(axis=0), cells]
        return id

    def _add_shape(self, shape, scale, off, method, velocity, angular_velocity,
                   porosity, permeability, forchheimer, spring, max_level=None, vessel=False):
        if porosity is not None:
            _check_porous_shape(method, permeability)
            if velocity is not None or angular_velocity is not None or spring is not None:
                # a porous shape that moves: a body without cells of its own, on one level
                self._inside(shape, scale, off)  # the check that it lies in the domain
                level = max_level if max_level is not None else max(self._c.num_levels - 1, 0)
                *cover, volume = _porous_coverage(self.dim, shape, scale, off, cells=2**int(level))
                sp, dof = _spring_args(spring, volume, self.dim)
                zone = self.add_porous(porosity, permeability, forchheimer)
                self._c.move_porous(zone, *cover, *Solver._motion(self, velocity, angular_velocity),
                                    sp, dof)
                self._moving_zones[zone] = [shape, scale, off, int(level)]
                if self._c.num_levels:
                    self._cover_zones(self._c.body_level)
                return zone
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
            inside = self._inside(shape, scale, off, vessel)
            id = self.add_boundary("wall")
            self._solid_shapes.append((id, inside))
            return id
        v, w = Solver._motion(self, velocity, angular_velocity)
        walls = self._wall_method(method, velocity, angular_velocity,
                                  spring=spring) == "interpolated"
        if walls:  # the solver marks the cells; `inside` is for the ids this class reports
            self._wall_shapes.append([None, self._inside(shape, scale, off, vessel)])
        try:
            id = self._add_body(shape, scale, off, method, v, w, spring, ibm=not walls, vessel=vessel)
        except Exception:
            if walls:
                self._wall_shapes.pop()
            raise
        if walls:
            self._wall_shapes[-1][0] = id
        return id

    def mark_opening(self, id: int, centre, normal, radius: float) -> None:
        """Let fluid in or out of a vessel through a flat cut in any direction,
        as :meth:`Solver.mark_opening`, before :meth:`build`.

        ``id`` comes from :meth:`add_boundary`, of the kind "velocity" or
        "pressure". ``centre`` and ``radius``: the cut is a disc (2D: a line,
        ``radius`` is half its length), in level-0 cells. ``normal``: direction
        across the cut that points into the vessel, of any length.

        The cells of every level up to 2 level-0 cells behind the cut become
        the inlet or outlet."""
        self._regrid("mark_opening")
        self._call(RefinedSolver._mark_opening, (id, centre, normal, radius), {})

    def _mark_opening(self, id, centre, normal, radius):
        if not self._vessel:
            raise RuntimeError(_NO_VESSEL)
        c, n = _vec3(centre, self.dim), _np.array(_vec3(normal, self.dim))
        self._c.mark_opening(int(id), c, n.tolist(), float(radius))
        behind = _functools.partial(_behind_opening, c, n / _np.linalg.norm(n), float(radius))
        self._wall_shapes.append([int(id), behind])
        self._solid_shapes.append((self._vessel, _functools.partial(behind, wall=True)))

    def _cover_zones(self, level_of):
        """The edge of a porous shape that moves is one cell of its level wide: its coverage grid
        again where ``level_of(id)`` is another level than the one that it was made for."""
        for zone, moving in self._moving_zones.items():
            level = level_of(zone)
            if level not in (-1, moving[3]):  # -1: not placed yet
                *cover, _ = _porous_coverage(self.dim, *moving[:3], cells=2**level)
                self._c.set_porous_coverage(zone, *cover)
                moving[3] = level

    def _add_body(self, shape, scale, off, method, v, w, spring, ibm, vessel=False):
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
            if ibm:
                _experimental("An immersed body on a refined grid in 3D")
            if spring is not None:
                _experimental("A body in 3D that the flow moves")
            return id
        pts = _np.asarray(shape, dtype=_np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("2D shapes are polygons: an array of shape (n, 2)")
        sp, dof = _spring_args(spring, _polygon_area(pts) * scale**2, 2)
        return self._c.add_geometry_polygon(_np.ascontiguousarray(pts).ravel(), float(scale),
                                            off, method, v, w, sp, dof, vessel)

    @_setup()
    def set_body_motion(self, id: int, velocity=None, angular_velocity=None) -> None:
        """Change the prescribed motion of an IBM body (level-0 units: lattice
        velocity, angular velocity per level-0 step)."""
        v, w = Solver._motion(self, velocity, angular_velocity)
        if any(int(id) == zone for zone, _ in self._porous_shapes):
            raise NotImplementedError(f"set_body_motion: the porous shape {id} was added at rest, and on a "
                                      "refined grid it stays there: give its velocity= in add_geometry")
        self._c.set_body_motion(int(id), v, w)
        Solver._note_motion(self, int(id), v, w)

    def add_particles(self, start, diameter: float | None = None, density: float | None = None) -> int:
        """Particles that follow the flow from the points ``start``, shape
        ``(n, dim)``, in level-0 cells, as :meth:`Solver.add_particles`
        (``diameter`` in level-0 cells, ``density`` over that of the fluid).
        The blocks may be fixed or follow the flow."""
        x = _start_points(start, self.dim).ravel()
        self._ready()  # first: what was given before the blocks counts below
        diameter, density = _grain(diameter, density, 0.5 ** (self._follow[3] if self._follow else self.num_levels - 1))
        _combinations.adding(self, "particles", *["grains"] * (diameter > 0))
        if self._c.num_levels:  # else build() adds them
            self._c.add_particles(x, diameter, density)
        self._particles.append((x, diameter, density))
        self._in_use.add("particles")
        if diameter:
            self._in_use.add("grains")
            self._grains.add(len(self._particles) - 1)
        return len(self._particles) - 1

    def particle_positions(self, id: int = 0):
        """Positions now of the particles ``id``, shape ``(n, dim)``, in level-0
        cells, as :meth:`Solver.particle_positions`."""
        self._ready()
        return self._c.particle_positions(int(id)).reshape(-1, 3)[:, : self.dim]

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
        ``displacement``, ``velocity``, ``angle`` and ``angular_velocity`` are
        at the end of the step, ``force`` and ``torque`` are the mean over the
        2^L steps of the body's level in it (``force``: the value of
        :meth:`boundary_force` after that step). ``id`` is the body id of
        :meth:`add_geometry`; ``clear=True`` empties the record after reading."""
        return Solver.body_history(self, id, clear)

    def body_level(self, id: int) -> int:
        """Level an IBM body runs on (-1 before :meth:`build`; with ``refine=``
        in the constructor the blocks are created for it). With
        :meth:`set_adaptive_refinement`: the ``max_level`` of the body."""
        self._ready()
        return self._c.body_level(int(id))

    def boundary_force(self, id: int, centre=(0.0, 0.0, 0.0)):
        """Force and torque (about ``centre``, level-0 cells) on wall or body
        ``id``, as :meth:`Solver.boundary_force`. A boundary id of the
        :meth:`build` geometry (a channel wall, a staircase body, an inlet, a
        pressure outlet): momentum exchange over its links on every level, at the end of the last
        level-0 step. An IBM body: minus the marker forces plus the inertia
        of the enclosed fluid, averaged over the steps of its level in the
        last level-0 step. A porous shape or zone: the drag that the medium
        takes from the fluid and the pressure on its solid part at the end of
        the last level-0 step, summed over
        its cells on every level with their volume. Level-0 units per level-0
        step (2D: per level-0
        cell of length). Returns ``(force, torque)``: torque is a number in
        2D, a 3-vector in 3D."""
        self._ready()
        c = (list(centre) + [0.0] * 3)[:3]
        r = _np.array(self._c.boundary_force(int(id), [float(v) for v in c]))
        return r[: self.dim], (r[5] if self.dim == 2 else r[3:])

    def flow_rate(self, id: int) -> float:
        """Flow into the domain through the velocity or pressure boundary
        ``id``, as :meth:`Solver.flow_rate`: mass per level-0 step in level-0
        units, summed over the levels."""
        self._ready()
        return self._c.boundary_flow(int(id))

    def scalar_flux(self, id: int, i: int = 0) -> float:
        """What the wall at rest ``id`` gives to scalar ``i``, as
        :meth:`Solver.scalar_flux`: per level-0 step, value times level-0
        cells, summed over the levels."""
        self._ready()
        return self._c.scalar_flux(int(id), int(i))

    def build(self, geometry=None, refine=(), refine_near=None) -> None:
        """Create the blocks (once; with :meth:`set_adaptive_refinement` they change during the run).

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
            (:meth:`add_geometry`), every block near the body. The id of a
            porous zone (:meth:`add_porous`, :meth:`add_geometry` with
            ``porosity``) refines around the zone like around a body.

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
        if not self._follow and any(level is not None for level, *_ in self._levels.values()):
            raise ValueError(_NEEDS_ADAPTIVE)
        levels = []  # set_adaptive_refinement(): (id, level) of every shape, -1: none was given
        if self._follow:  # the blocks at a shape are on its level
            near = dict(refine_near or {})
            for id, (level, lo, hi, cells) in self._levels.items():
                # a box of refine that the shape lies in, with the cells that it needs around it
                reach = 4.0 * 0.5 ** (self._follow[3] if level is None else level) + 1.0
                boxes = [b[2] for b in refine
                         if all(l - reach < q and h + reach > p for l, h, p, q in zip(lo, hi, b[0], b[1]))]
                finest = max(boxes, default=0)
                if level is not None and finest > level:
                    raise ValueError(
                        f"add_geometry: the shape with id {id} has max_level={level}, but it lies in a box "
                        f"of refine with level {finest}: give the shape max_level={finest} or the box "
                        f"level {level}")
                if id in near:  # refine_near of build(): given, like max_level
                    if level not in (None, int(near[id])):
                        raise ValueError(f"add_geometry: the shape with id {id} has max_level={level}, but "
                                         f"refine_near gives it the level {near[id]}: give one of them")
                    level = int(near[id])
                elif cells:
                    near[id] = max(self._follow[3], finest) if level is None else level
                elif level is None and finest > self._follow[3]:  # an immersed body in a finer box
                    level = finest
                levels.append((int(id), -1 if level is None else level))
            refine_near = near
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
        keep = self._level_stays(fn) if self._follow else []
        self._shape_levels = levels
        near = [(int(k), int(v)) for k, v in (refine_near or {}).items()]
        given = {id: level for id, level in levels if level >= 0}
        finest = self._follow[3] if self._follow else max([b[2] for b in boxes] + [v for _, v in near], default=0)
        self._cover_zones(lambda zone: given.get(zone, finest))  # not wider than on its level
        # with adaptive refinement the blocks around immersed bodies are made below (adaptive_start)
        self._c.build(fn, boxes, near, bool(self._follow))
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
        if self._follow and self._c.has_phase_field:  # then set_phase() chooses the blocks
            self._c.set_adaptive_refinement(*self._follow, keep, levels)
        self._replay(state=True)  # with refine= in the constructor: the initial values given
        if self._follow and not self._c.has_phase_field:
            self._c.set_adaptive_refinement(*self._follow, keep, levels)
            for _ in range(self._follow[3]):  # finer blocks where the initial flow needs them
                if not self._c.adaptive_start():
                    break
                self._replay(state=True)
        self._cover_zones(self._c.body_level)
        try:
            for args in self._particles:
                self._c.add_particles(*args)
        except ValueError:  # a body over a particle: not a solver without them
            if self._refine is not None:
                self._regrid("particles")
            raise

    def _level_stays(self, fn) -> list:
        """Boxes ``(lo, hi, 0)`` whose blocks adaptive refinement leaves as they are; ``fn``: the cell ids at points."""
        keep = []
        if fn is not None:
            # those with fluid beside an outlet of these kinds keep the level that they have now: a
            # box for each finest block there
            outlets = [i for i, kind in self._kinds.items()
                       if kind in _LEVEL_STAYS]
            points = list(_np.indices(self.shape).reshape(self.dim, -1) + 0.5)
            ids = fn(*points, *[0 * points[0]] * (3 - self.dim)).reshape(self.shape)
            beside = _np.isin(ids, outlets)
            # a porous zone of the geometry function stays on the level of the start, its blocks and those
            # beside them too (a porous shape of add_geometry has its level like every shape: _levels)
            zone = (ids >= 128) & ~_np.isin(ids, list(self._levels))
            for axis in range(self.dim):
                beside = beside | _np.roll(beside, 1, axis) | _np.roll(beside, -1, axis)
                zone = zone | _np.roll(zone, 1, axis) | _np.roll(zone, -1, axis)
            edge = max(1, self.block_size >> self._follow[3])
            for lo in _np.unique(_np.argwhere(((ids == 0) & beside) | zone) // edge, axis=0) * edge:
                lo, rest = lo.tolist(), [0.0] * (3 - self.dim)
                keep.append((lo + rest, [a + edge for a in lo] + rest, 0))
        return keep

    def set_adaptive_refinement(self, vorticity: float | None = None, velocity: float | None = None,
                                max_level: int = 2, every: int = 32, scalars: dict | None = None) -> None:
        """Adaptive refinement: the levels follow the flow. Every ``every``
        level-0 steps the blocks are made anew: level ``m`` is put where the velocity
        changes by more than ``vorticity * velocity`` across a cell of level
        ``m - 1``, that is where the size of the vorticity times this cell size
        is above that limit. A level that is there stays until this falls below
        half of the limit. The refined region reaches further by the way that
        the flow goes until the next time, and by one level-0 cell.

        The blocks of ``refine`` stay. Those around a shape of
        :meth:`add_geometry` are on ``max_level`` all the time, or on the level
        given there for the shape: ``s.add_geometry(shape, max_level=3)``. No
        ``refine`` box and no ``refine_near`` is needed for them. Around an
        immersed body that moves they go with it and become coarse again
        behind it; if the body would leave them before the next time, they
        are made anew earlier. Those beside an
        outlet of the kind "pressure_extrapolated", "outflow" or
        "zero_gradient" keep the level that they have at the start, level 0 or
        that of a box of ``refine``: such an outlet is not at the same place on
        every level, and a change of its level would send sound through the
        whole flow. A wall that does not lie on the faces of level-0 cells must
        be on ``max_level`` too (``refine_near`` of :meth:`build`): new blocks
        there are an error.

        ``vorticity`` is the limit of ``|curl u| h / velocity`` in a cell of size
        ``h``, without unit, e.g. 0.1: a smaller value refines more.
        ``velocity`` is the reference velocity in lattice units, ``max_level``
        the finest level that may be used (each one halves the cell size), and
        ``every`` the number of level-0 steps from one time to the next.

        ``scalars`` puts fine blocks also where a scalar changes quickly:
        ``scalars={1: 0.1}`` where scalar 1 changes by more than 0.1 from one
        cell to the next, with the same rule for the levels.

        With two fluids (:meth:`add_phase_field`) the finest level,
        ``max_level``, lies around the interface instead: 12 of its cells
        beyond those with 0.01 < phi < 0.99, and further by the way that the
        flow goes until the next time. ``vorticity`` and ``velocity`` have no
        effect then, and giving them is an error at the start of the run:
        ``s.set_adaptive_refinement(max_level=3)``. With one fluid both are needed.

        Give it before the first step, with ``refine=`` in the constructor
        (``refine=[]`` for no fixed boxes). Velocities, walls, inlets, outlets,
        free-slip and periodic sides and bodies, at rest or moving (prescribed
        motion or on springs, ``method="ibm"``), work with it, with every
        collision model and LES, with a uniform body force
        (:attr:`body_force`, also one that changes during the run), a force
        per cell (:meth:`set_body_force_field`), a sponge layer, a drag or a
        rotation (:meth:`set_sponge`, :meth:`set_drag`, :meth:`set_rotation`),
        a Brinkman field (:meth:`set_brinkman`), with scalars of every
        scheme (:meth:`add_scalar`: buoyancy, source terms, bounds, eddy
        diffusivity, every boundary rule of a scalar) and with porous zones;
        time averages are an error at the start of the run. What was given
        per cell as a function is evaluated again at the cells of new blocks,
        an array is interpolated there. A scalar of a finite-volume scheme
        starts its time step anew on new blocks, as after :meth:`set_scalar`.
        A body that comes too close to blocks of another level that must
        stay (beside an outlet, or at a shape with another ``max_level``)
        stops the run with the place.

        A porous zone stays on one level, as on a fixed refined grid. A porous
        shape (``add_geometry(shape, porosity=...)``) is treated like a body
        at rest: the blocks at the shape are on its level from the start
        (``max_level`` of the shape, else the one of this call) and stay
        there, and the rule above decides about the rest. The blocks of a
        zone that the geometry function marks (:meth:`add_porous`) keep the
        level that they have at the start: level 0, or the one of a box of
        ``refine=`` or of ``refine_near={zone: level}`` in :meth:`build`."""
        if self._refine is None:
            raise RuntimeError("set_adaptive_refinement() needs refine= in the constructor: a list of "
                               "boxes that stay refined, or refine=[]")
        _combinations.adding(self, "adaptive")
        self._regrid("set_adaptive_refinement()")
        self._follow = (float(vorticity or 0), float(velocity or 0), int(every), int(max_level),
                        [(int(s), float(limit)) for s, limit in (scalars or {}).items()])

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
        self._c.set_uniform(_finite(rho, "the density"), *_vec3(u, self.dim))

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
        self._ready()
        _, shape = self._grid(self._c.num_levels - 1)
        return self._c.populations(int(field)).reshape(*shape, -1)

    def set_populations(self, values, field: int = -1) -> None:
        """Set the populations from an array as :meth:`populations` returns
        it (``field``: -1 for the flow, i for scalar i); a coarser cell takes the
        mean over the cells it covers, so :meth:`populations` gives the same
        values back. Without refinement this
        restores a state, as :meth:`Solver.set_populations`. With refinement
        the values that the levels exchange between steps are derived again
        from the array: the run goes on close to the first one, not bit for
        bit. Use :meth:`save_checkpoint` for an exact restart, or set the
        :meth:`interface_records` too. With adaptive refinement only after
        the first step: the blocks of the start are made from the initial
        flow, so give it with :meth:`set_fields`."""
        if self._follow and not self._started and self._c.time_step == 0:
            raise RuntimeError("set_populations: with adaptive refinement the blocks of the start are "
                               "made from the initial flow, and populations belong to given blocks: use "
                               "set_fields() for the start, or load_checkpoint() to continue a run")
        self._call(RefinedSolver._set_populations, (values, field), {}, state=True)

    def _set_populations(self, values, field):
        v = _np.ascontiguousarray(values, dtype=_np.float64)
        self._ready()
        shape = self._grid(self._c.num_levels - 1)[1]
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
        _combinations.adding(self, "brinkman")
        alpha = self._field(alpha, "alpha")
        self._c.set_brinkman(alpha)
        on = callable(alpha) or alpha is not None and alpha.any()
        (self._in_use.add if on else self._in_use.discard)("brinkman")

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
        checkpoint.

        ``lattiflow.formula(f)`` in place of the function: the solver evaluates it before every step of
        every level, at the time of that level, so the force can also depend on the time and the flow.
        Its arguments are the cell centre ``x``, ``y``, ``z``, the time ``t`` in level-0 steps, the velocity
        ``u``, ``v``, ``w`` and the scalars ``c0`` to ``c3``; it returns the dim components. The limit of a
        drag is that of :meth:`Solver.set_body_force_field`, per time step of level 0.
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
        if callable(field):
            field = self._vector_fn(field)
        elif field is not None:
            field = _np.asarray(field, dtype=_np.float64)
            if field.shape != (self.dim,) + self.shape:
                raise ValueError(f"the body force field must be a function of position or an array "
                                 f"of shape {(self.dim,) + self.shape}, got {field.shape}")
            field = _np.ascontiguousarray(field).ravel()
        self._c.set_body_force_field(field)

    _check_formulas = Solver._check_formulas

    @_setup(state=True)
    def _set_force_formula(self, formula, index, names, axes, factor, dt, speed, largest=None):
        """A force formula next to the field set before. dt, speed: units of t and of the velocity;
        largest: the lattice velocity expected."""
        from .reactions import record
        rates = {"t": ("Time", dt), **{n: ("Velocity" + a, speed) for n, a in zip("uvw"[:self.dim], "XYZ")}}
        self._c.set_body_force_formula(*record(formula, None, index, names, axes, factor, "force", rates, self.dim))
        self._force_formula, self._drag_seen, self._constant_seen = formula, False, False
        self._force_inputs = index, names, axes, factor, dt, speed, largest

    @_setup(state=True)
    def _set_buoyancy_field(self, i, field, reference):
        """Buoyancy ``field * (C_i - reference)``: a function of position with dim components, or None."""
        self._c.set_buoyancy_field(i, field and self._vector_fn(field), reference)
        self._buoyancy_fields.discard(i)
        if field is not None:
            self._buoyancy_fields.add(i)

    def set_reaction(self, i: int, reaction) -> None:
        """Reaction of scalar ``i`` on every level (after :meth:`build`), as :meth:`Solver.set_reaction`:
        per level-0 time step, with the cell centre ``x``, ``y``, ``z`` in level-0 units. New blocks of a
        grid that changes react too. ``reaction``: a formula or a law of :mod:`lattiflow.reactions`."""
        def index(j):
            if isinstance(j, str) and j[:1] == "c" and j[1:].isdigit():
                return int(j[1:])
            return int(j)

        self._set_reaction(index(i), reaction, index, [f"c{k}" for k in range(self.num_scalars)],
                           {a: (0.0, 1.0) for a in "xyz"[:self.dim]}, 1.0)

    @_setup(state=True)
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
        """Viscosity of each cell from a formula on every level (after :meth:`build`), as
        :meth:`Solver.set_viscosity`: in level-0 lattice units, with the cell centre ``x``, ``y``, ``z`` in
        level-0 units. By default the highest viscosity is that with tau = 2 on the finest level. ``lowest``
        and ``highest`` limit the values."""
        def index(j):
            return int(j[1:])

        self._set_viscosity(viscosity, lowest, highest, index, [f"c{k}" for k in range(self.num_scalars)],
                            {a: (0.0, 1.0) for a in "xyz"[:self.dim]}, 1.0, 1.0)

    @_setup(state=True)
    def _set_viscosity(self, viscosity, lowest, highest, index, names, axes, factor, dt):
        Solver._set_viscosity(self, viscosity, lowest, highest, index, names, axes, factor, dt,
                              0.5 / 2 ** (self.num_levels - 1))

    _check_viscosity = Solver._check_viscosity

    def viscosity_field(self, level: int | None = None) -> _np.ndarray:
        """Viscosity of each cell now (level-0 lattice units) on the uniform grid of ``level`` (default: the
        finest): that of :meth:`set_viscosity`, or one value everywhere."""
        level, shape = self._grid(level)
        return self._c.viscosity_field(level).reshape(shape)

    def _set_source_formula(self, i, op, value):
        """The source of scalar i from a recorded formula, next to the rate and velocity set before."""
        if i in getattr(self, "_weno_scalars", ()):  # here, before the blocks exist, as on a regular grid
            raise RuntimeError("set_scalar_source: a finite-volume scalar does not take a formula as source yet: "
                               'give the function without lattiflow.formula, or the scalar scheme="lattice"')
        self._call(RefinedSolver._source_formula, (i, op, value), {}, True)

    def _source_formula(self, i, op, value):
        self._c.set_scalar_source_formula(i, op, value)
        self._sources[i] = self._sources.get(i, False) or bool(op)
        Solver._note_source(self, i, op)

    def run(self, steps: int) -> "RefinedSolver":
        """Advance ``steps`` level-0 time steps."""
        self._ready()
        if not self._follow and any(level is not None for level, *_ in self._levels.values()):
            raise ValueError(_NEEDS_ADAPTIVE)
        self._check_formulas()
        self._noting = False  # a force that depends on time acts on these blocks
        try:
            _run_steps(self, steps)
        finally:
            self._noting = True
        _check_ice(self)
        _check_grains(self)
        if self._viscosity_note is not None:
            self._check_viscosity()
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
        if self._refine is not None:  # the state is that of the file, also at step 0: the blocks stay
            self._started = True
            self._log.clear()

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
        """Pressure on the uniform grid of ``level`` (default: the finest), as
        :meth:`Solver.pressure`: for one phase ``rho / 3``, :meth:`density`
        times the squared speed of sound; for two fluids the hydrodynamic
        pressure (0 on boundary cells)."""
        level, shape = self._grid(level)
        return self._c.pressure(level).reshape(shape)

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

    # ---- two fluids (phase field, as in Solver) ------------------------------
    @_setup()
    def add_phase_field(self, rho_light: float, rho_heavy: float, nu_light: float,
                        nu_heavy: float, sigma: float, width: float = 4.0,
                        mobility: float = 0.02, scheme="lattice") -> None:
        """Two immiscible fluids tracked by a phase field ``phi``, as
        :meth:`Solver.add_phase_field`. The interface must lie inside the
        finest level, about 16 of its cells away from the edge of that level;
        every block of a coarser level holds one fluid.

        rho_light, rho_heavy: densities, the same numbers on every level;
        width: interface width W in cells of the finest level (3 - 5). The
        other parameters are in level-0 lattice units, as the viscosity on the
        whole refined grid: for the fluids of a uniform grid with the cells of
        level M, divide its ``nu_light``, ``nu_heavy``, ``sigma`` and
        ``mobility`` by 2^M and multiply its gravity by 2^M.
        scheme: as there; with ``"weno5"`` the mobility on the finest level,
        2^M times ``mobility``, must be below 0.375 (D3Q27: 0.346).

        Then :meth:`set_phase`. :meth:`density`, :meth:`velocity`,
        :meth:`pressure`, :attr:`gravity` and :attr:`body_force` as for
        :class:`Solver`. The volume of each fluid stays the same: every 8
        level-0 steps the little that went through the edge of the finest
        level is given back at the interface (docs/algorithms/refined_phase.md).
        Works with walls (also moving) and periodic sides; :meth:`run` raises
        an error that names what does not work with it: scalars, bodies other
        than staircase walls, porous zones, inlets with a profile, pressure,
        outflow and slip boundaries, LES, sponge layers, forces per cell and
        the collision "hrr"."""
        if self._follow and not self.has_phase_field:  # blocks that follow one fluid
            self._regrid("add_phase_field()")
        _combinations.adding(self, "two_fluids")
        self._c.add_phase_field(float(rho_light), float(rho_heavy), float(nu_light),
                                float(nu_heavy), float(sigma), float(width), float(mobility),
                                scheme_name(scheme))

    has_phase_field = property(lambda self: self._c.has_phase_field,
                               doc="True after :meth:`add_phase_field`.")

    @_setup(state=True, replaces=True)
    def set_phase(self, phi, pressure=None) -> None:
        """Set the order parameter ``phi`` (0 light, 1 heavy) and start at rest
        with the pressure ``pressure`` (None: 0), as :meth:`Solver.set_phase`.
        Both are functions ``f(x, y[, z])`` of the cell centres in level-0 units,
        evaluated on every level (an array on the level-0 grid would be too
        coarse for the interface). It is an error if the interface reaches a
        block of a coarser level."""
        if not callable(phi) or not (pressure is None or callable(pressure)):
            raise TypeError("on a refined grid phi and pressure are functions f(x, y[, z]) of the "
                            "cell centres (level-0 units), evaluated on every level")
        self._c.set_phase(self._field(phi, "phi"), self._field(pressure, "the pressure"))

    def phase(self, level: int | None = None) -> _np.ndarray:
        """Order parameter ``phi`` on the uniform grid of ``level`` (default: the
        finest; 0 on boundary cells)."""
        level, shape = self._grid(level)
        return self._c.phase(level).reshape(shape)

    # ---- scalars and buoyancy (as in Solver) --------------------------------
    @_setup()
    def add_scalar(self, diffusivity: float, expansion: float = 0.0,
                   reference: float = 0.0, scheme="lattice", bounds=None,
                   turbulent_prandtl: float | None = None, finer: int = 1) -> int:
        """Add a scalar carried by the flow on every level (see
        :meth:`Solver.add_scalar`); diffusivity in level-0 lattice units.
        Returns its index. Before or after :meth:`build`.

        ``scheme="fv"``, ``"weno5"`` or a :class:`lattiflow.FiniteVolume`: finite
        volumes with one value per cell, for sharp scalars of low diffusivity,
        advanced once every few flow steps of a level. A constant stays
        constant to round-off across the level edges, and with ``"fv"`` the
        scalar keeps its bounds there too.
        They need a diffusivity of at most ``1 / (4 dim 2**L)``,
        L the finest level. Every ``scalar_bc`` of :meth:`add_boundary`,
        resting bodies and sponge layers work; :meth:`run` refuses immersed
        (IBM) bodies and porous zones.

        ``bounds=(lower, upper)``: limits for the values of a finite-volume scalar,
        also across the level edges, as in :meth:`Solver.add_scalar`.

        ``turbulent_prandtl``: an eddy diffusivity ``nu_t / turbulent_prandtl``
        on top of ``diffusivity``, with ``smagorinsky`` > 0 (see
        :meth:`Solver.add_scalar`); the filter width of ``nu_t`` is the cell
        size of each level.

        ``finer``: 2 or 4, cells that many times finer than those of the flow on
        every level, as :meth:`Solver.add_scalar`; not together with ice of a region."""
        scheme, bounds = scheme_name(scheme), scalar_bounds(scheme, bounds)
        _check_finer(finer, scheme, bounds, turbulent_prandtl)
        _combinations.adding(self, "scalars", *["fv"] * (scheme != "lattice"), *["finer"] * (finer != 1))
        i = self._c.add_scalar(float(diffusivity), scheme, _prandtl(turbulent_prandtl), int(finer))
        if finer != 1:
            self._in_use.add("finer")
        if bounds:
            self._c.set_scalar_bounds(i, *bounds)
        if scheme != "lattice":
            self._weno_scalars = {*getattr(self, "_weno_scalars", ()), i}  # for lf.check
        if expansion != 0.0 or reference != 0.0:
            self.set_buoyancy(i, expansion, reference)
        return i

    @_setup()
    def set_buoyancy(self, i: int, expansion: float, reference: float = 0.0) -> None:
        self._c.set_buoyancy(int(i), _finite(expansion, "the expansion coefficient"),
                             _finite(reference, "the reference value"))
        self._references = {**getattr(self, "_references", {}), int(i): float(reference)}  # for lf.check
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
        function for a field that is smooth on the fine levels. A scalar with
        ``finer`` takes the function at its finer cells."""
        if not callable(values) and _np.ndim(values) == 0:
            self._c.set_scalar_uniform(_finite(values, "the value of a scalar"), int(i))
            return
        self._c.set_scalar(self._on_cells(values), int(i))

    def _on_cells(self, values):
        """``values`` of :meth:`set_scalar`, a function or an array, as the compiled solver takes them."""
        dim = self.dim
        if not callable(values):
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

        return fn

    @_setup(state=True)
    def add_ice(self, share, temperature: int = 0, *, latent_heat: float, melting_point: float = 0.0,
                conductivity: float = 1.0, heat_capacity: float = 1.0, salt: int | None = None,
                melting_slope: float = 0.0) -> None:
        """Ice that melts and freezes, as :meth:`Solver.add_ice`, after :meth:`build`.

        share: a function ``f(x, y)`` / ``f(x, y, z)`` of cell-centre coordinates (level-0 units) that gives the
        share of ice, 0 to 1, or an array of shape ``shape`` on the level-0 grid. The surface of the ice must
        stay on the finest level: :meth:`run` stops with an error where it does not. With
        :meth:`set_adaptive_refinement` the finest level follows it.
        temperature: the number of the scalar that is the temperature.
        latent_heat: heat to melt over the heat capacity of the water, in units of the temperature.
        melting_point: temperature at which ice melts and water freezes.
        conductivity, heat_capacity: of the ice over those of the water.
        salt: the number of the scalar that is the salinity; None: fresh water.
        melting_slope: the melting point is ``melting_point - melting_slope * salinity``."""
        _combinations.adding(self, "ice")
        self._c.add_ice(int(temperature), self._on_cells(share), float(latent_heat), float(melting_point),
                        float(conductivity), float(heat_capacity), -1 if salt is None else int(salt), float(melting_slope))
        self._in_use.add("ice")

    @_setup(state=True)
    def add_flat_ice(self, id: int, temperature: int = 0, *, latent_heat: float, melting_point: float = 0.0,
                     conductivity: float = 1.0, heat_capacity: float = 1.0, salt: int | None = None,
                     melting_slope: float = 0.0) -> None:
        """Flat ice at the wall ``id``, as :meth:`Solver.add_flat_ice`, after :meth:`build`. The cells beside it can
        be on any level.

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
        """How fast the flat ice at wall ``id`` (:meth:`add_flat_ice`) melts now, in cells per step, negative where
        water freezes, on the uniform grid of the finest level: 0 in the cells that are not beside it."""
        level, shape = self._grid(None)
        return self._c.melting_rate(int(id), level).reshape(shape)

    def liquid_fraction(self, level: int | None = None) -> _np.ndarray:
        """The share of water on the uniform grid of ``level`` (default: the finest): 1 water, 0 ice (:meth:`add_ice`)."""
        level, shape = self._grid(level)
        return self._c.liquid_fraction(level).reshape(shape)

    def scalar(self, i: int = 0, level: int | None = None, finer: bool = False) -> _np.ndarray:
        """Scalar ``i`` on the uniform grid of ``level`` (default: the finest). ``finer=True``: on its own
        cells, for a scalar with ``finer`` (:meth:`add_scalar`), ``finer`` times as many along each axis."""
        level, shape = self._grid(level)
        if finer:
            r = self._c.scalar_finer(int(i))
            return self._c.finer_scalar(level, int(i)).reshape([r * n for n in shape])
        return self._c.scalar(level, int(i)).reshape(shape)

    def total_scalar(self, i: int = 0) -> float:
        """Integral of scalar ``i`` over the fluid, in level-0 cell volumes; of rho C
        with a finite-volume scheme."""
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
                if not x.size:  # a level without blocks
                    return x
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
        a checkpoint: set it again before :meth:`load_checkpoint`.
        """
        f = self._field(field, "the source field")
        self._c.set_scalar_source(int(i), _finite(rate, "the source rate"), _vec3(velocity, self.dim), f)
        self._sources[int(i)] = (bool(rate) or any(_vec3(velocity, self.dim)) or callable(f)
                                 or (f is not None and bool(f.any())))
        Solver._note_source(self, int(i))

    _set_source_rate = Solver._set_source_rate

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
        bodies; with ``lattiflow.ecs`` only without ``scalars``.

        In 3D it can be used together with :meth:`set_rotation` (one vector
        or one per plane), as on the uniform grid: ``F = -rate rho (u -
        velocity) - rho f x u``, the target belongs to the sponge alone. Not
        with :meth:`set_drag`, and in 2D not with :meth:`set_rotation`.
        """
        dim = self.dim
        if rate is None:
            if self._sponge_args is not None:
                self._apply_damping(None, self._drag, self._rotation)
            self._sponge = False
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
        self._apply_damping((r, _vec3(u, dim), uf, values, fields), self._drag, self._rotation)
        self._sponge = (callable(r) or bool(r.any())) and any(t is not None for t in scalars)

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
        stable at every rate below 2. Can be used with :meth:`set_rotation` (one
        vector), not with :meth:`set_sponge`. Set it before the initial state. Not stored in
        a checkpoint. Not with moving (IBM) bodies, a phase field or the adjoint;
        with porous zones only with the same rate for every component.
        """
        self._apply_damping(self._sponge_args,
                            None if rate is None else _drag_rates(rate, self.dim), self._rotation)

    @_setup(state=True)
    def set_rotation(self, f) -> None:
        """Coriolis force in every cell of a frame that rotates:

            F = -rho f x u.

        f: the Coriolis parameter, twice the rotation rate, per level-0 time step:
        one number for a rotation about z (2D and 3D; F = rho f (u_y, -u_x)),
        or in 3D the vector ``(f_x, f_y, f_z)``. Each component below 2 in
        size, may be negative; ``None`` removes it. The centrifugal force is
        left to the pressure.

        In 3D also a rotation that changes with z in size and direction, as
        :meth:`Solver.set_rotation`: an array of shape ``(shape[2], 3)``, one
        vector per plane of the level-0 grid, or a function ``f(z)`` of the
        height of the cell centres (level-0 units) that returns an array of
        shape ``(len(z), 3)``. Every level takes the value at the centres of
        its own cells: the function there; of an array the value interpolated
        linearly between the centres of the level-0 planes (that of the
        nearest plane in the outer half of the first and the last one). Not
        with :meth:`set_drag` or moving (IBM) bodies.

        A level-L step uses the value times 2^-L.
        The force is solved together with the velocity, so it does no work and
        is stable: it turns u by the angle 2 atan(f / 2) per step and keeps
        its size. In 2D an incompressible flow between walls or in a periodic
        box does not feel a constant f (the pressure balances it). Can be used
        with :meth:`set_drag` (one vector only), and in 3D with
        :meth:`set_sponge`; not with both. Set it before the
        initial state. Not stored in a checkpoint. Not with moving (IBM)
        bodies, porous zones, a phase field or the adjoint.
        """
        if callable(f) or (f is not None and _np.ndim(f) == 2):
            if self.dim != 3:
                raise NotImplementedError("a rotation per plane of the z axis needs a 3D solver")
            if not callable(f):
                v = _np.array(f, dtype=_np.float64)
                if v.shape != (self.shape[2], 3) or not _np.isfinite(v).all():
                    raise ValueError(f"a rotation per plane must be finite and have shape "
                                     f"{(self.shape[2], 3)}, one vector per plane of the z axis, "
                                     f"got shape {v.shape}")
                f = v
            self._apply_damping(self._sponge_args, self._drag, f)
            return
        self._apply_damping(self._sponge_args, self._drag,
                            None if f is None else _rotation_vector(f, self.dim))

    def _apply_damping(self, sponge, drag, rotation) -> None:
        """Passes the sponge layer (the arguments of the compiled set_sponge up to the scalar
        fields, or None), the drag and the rotation to the solver, as Solver._apply_damping: a
        rotation per plane, and a sponge together with any rotation (3D), go through the
        rotation per plane of the compiled solver; the rest through its sponge."""
        if drag is not None and not drag.any():
            drag = None
        if not callable(rotation) and _np.ndim(rotation) == 1 and not rotation.any():
            rotation = None
        none = (None, [0.0] * 3, None, [], [])
        planes = rotation if callable(rotation) or _np.ndim(rotation) == 2 else None
        on = {"sponge": sponge is not None, "drag": drag is not None, "rotation": rotation is not None,
              "drag_per_axis": drag is not None and _np.ptp(drag[:self.dim]) > 0, "planes": planes is not None}
        _combinations.adding(self, *[k for k, v in on.items() if v], instead=_combinations.LAYER)
        if sponge is not None and rotation is not None:
            if planes is None:
                planes = _np.tile(rotation, (self.shape[2], 1))
        if planes is not None:
            if not callable(planes) and _np.abs(planes).max() >= 2.0:
                raise ValueError(f"a Coriolis parameter must be below 2 per time step, got "
                                 f"{_np.abs(planes).max():g}; use a smaller time step")
            self._c.set_sponge(*(sponge or none), [1.0] * 3, [0.0] * 3)
            self._c.set_rotation_profile(self._plane_fn(planes))
        else:
            rate, directions, rotation_part = _damping_parts(drag, rotation, self.dim)
            if rate >= 2.0:
                raise ValueError(f"a drag rate or Coriolis parameter must be below 2 per "
                                 f"time step, got {rate:g}; use a smaller time step")
            if self._planes:
                self._c.set_rotation_profile(None)
            if sponge is not None:
                self._c.set_sponge(*sponge, [1.0] * 3, [0.0] * 3)
            elif rate == 0.0:
                self._c.set_sponge(*none, [1.0] * 3, [0.0] * 3)
            else:
                self._c.set_sponge(self._field(_np.full(self.shape, rate), "the rate"),
                                   [0.0] * 3, None, [], [], directions, rotation_part)
        self._sponge_args, self._drag, self._rotation = sponge, drag, rotation
        self._planes = planes is not None

    def _plane_fn(self, planes):
        """The rotation per plane as the compiled module calls it: a function ``f(z)`` of the
        height of the cell centres (level-0 units), or one vector per level-0 plane,
        interpolated linearly between the centres of the planes."""
        if callable(planes):
            def fn(x, y, z):
                v = _np.asarray(planes(z), dtype=_np.float64)
                if v.shape != z.shape + (3,):
                    raise ValueError(f"a rotation as a function of z must return an array of "
                                     f"shape (len(z), 3), got {v.shape}")
                return v.T
        else:
            centres = _np.arange(self.shape[2]) + 0.5

            def fn(x, y, z):
                return [_np.interp(z, centres, planes[:, k]) for k in range(3)]
        return self._vector_fn(fn)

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

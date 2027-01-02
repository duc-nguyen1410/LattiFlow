"""
Exact coherent structures (ECS) with LattiFlow: Newton-Krylov search for
equilibria, Arnoldi linear stability and parameter continuation, built around
the GPU/CPU time stepper.

The algorithms are a serial port of ``ecs_core`` in DECS
(github.com/duc-nguyen1410/decs): GMRES with a hookstep trust region, Arnoldi
on the linearised flow map, and continuation with a secant predictor and
step-size control. Needs numpy and scipy. With a GPU solver and CuPy
installed, the Krylov vectors (Newton's GMRES basis, Arnoldi's basis) live on
the GPU; only the small Hessenberg matrices are on the host. Inputs and
results (states, modes) are always numpy arrays.

State
-----
x holds the populations entering the next time step at the active cells
(fluid and porous; wall cells never change): the flow populations f first, then
those of each scalar. ``FlowMap(solver)(x, steps)`` runs ``steps`` time steps
from x and returns the new state. The equations are those of the solver: a
steady scalar source (``set_scalar_source``; ``background_gradient`` of
``Simulation.add_scalar``, the equations of the perturbations about a
background) is part of them, and rest is then an equilibrium.

Finite-volume scalars
---------------------
A scalar added with a finite-volume scheme (``"weno5"``, ``"fv"``, any
:class:`lattiflow.FiniteVolume`) has no populations. Its part of x is two
values per active cell: C now, and C one window ago, from which the solver
extrapolates the buoyancy of the next window. The solver advances such a scalar
once per window of m flow steps and normally chooses m from the flow at every
window; a flow map must be the same function of x at every call, so ``FlowMap``
fixes m when it is made (``Solver.fv_window``: ``fv_adaptive_window(margin=True)`` for the
state at that moment, or the value already set) and keeps it. F^T is then whole windows
of m steps and one shorter window for the steps left (T need not be a multiple of
m, so an odd T stays possible); after a shorter last window the second value is
scaled to a whole window, C - (m / m_last) (C - C_last). The fixed m is not adapted
to the flow afterwards: if the flow becomes much faster along a branch, make a new
``FlowMap`` (``Solver.fv_window = 0`` first). The schemes that keep the bounds of the
scalar (``"fv"``, ``"fv-minmod"``, ``"fv-upwind1"``, and the others with ``bounds``)
and every scheme with ``turbulent_prandtl`` need more than one step for a window that
is too long for the flow. Their number
jumps with the state and so would F^T, so ``FlowMap`` raises :class:`WindowTooLong`
then. For uniform grids; ``tangent``, ``vector_jacobian`` and
``optimal_perturbation`` do not take such a scalar.

Equilibria
----------
An equilibrium solves  x - F^T(x) = 0,  with F^T the flow map over T time steps
(T an integer number of steps). Use an odd T: the
lattice Boltzmann method has odd-even modes that flip sign every step, so with
an even T a period-2 orbit solves x = F^T(x) too. Newton steps are
found with GMRES in the Krylov space of the Jacobian I - DF^T, applied by finite
differences, and limited by a trust region (hookstep).

Periodic orbits
---------------
``newton(..., search_period=True)`` also solves for the period T, a real
number of steps: F^T(x) for a non-integer T is the cubic through the states
after n0, n0 + 2, n0 + 4, n0 + 6 steps (``FlowMap.fractional``), and a phase
condition <dx/dt, dx> = 0 makes the step unique. ``stability(fmap, x, T)``
then gives the Floquet multipliers (1 for the shift along the orbit).

Travelling waves and symmetries
-------------------------------
Along a periodic axis with a uniform geometry, ``FlowMap.shift(x, a, axis)``
translates a state by a real number of cells a (FFT of every population along
the axis). ``newton(..., search_shift=axis)`` solves x = S(a) F^T(x) with a
unknown: a travelling wave (a relative periodic orbit with search_period too),
a = c T for a wave of speed c. ``FlowMap.reflect(x, axis)`` mirrors a state
(grid and lattice directions); with ``symmetry=R`` newton and stability stay in
the subspace R x = x, and ``parity(R, modes)`` classifies modes as symmetric
(+1) or antisymmetric (-1). ``find_symmetries(fmap, x)`` lists the mirrors and
shifts that a state has; ``symmetry=[R1, R2]`` imposes several at once.

Bifurcations
------------
``bifurcations(branch)`` finds them along a branch of ``continuation``: folds,
where the parameter turns back, and with ``compute_stability=True`` the places
where the growth rate of a mode is zero: a pitchfork or a transcritical
bifurcation (real mode, with or without a broken symmetry) and a Hopf
bifurcation (pair of complex modes). The mode is followed by its shape, and more
points are computed until the place is known. ``switch_branch`` gives the first
point of the branch that begins there::

    branch = ecs.continuation(fmap, set_ra, x0, 1600.0, 50.0, steps, mu_end=1900.0, compute_stability=True)
    for b in ecs.bifurcations(branch):
        print(b.kind, b.mu)
    p = ecs.switch_branch(fmap, set_ra, b)     # p.mu, p.x; at a Hopf bifurcation p.period too

Mass conservation
-----------------
In a closed domain (walls and periodic sides only) collisions and walls
conserve the total flow mass, so DF^T maps perturbations of zero total mass to
perturbations of zero total mass. Restricted to that subspace the Newton
Jacobian is regular and the neutral "add mass" mode drops out of the stability
spectrum; ``FlowMap.project`` removes the mass component. With an inlet or an
outlet (velocity or pressure boundary) mass is not conserved and set by the
boundaries: then ``project`` changes nothing.

Refined grids
-------------
``FlowMap`` also takes a refined grid (``Solver(..., refine=[...])``,
``RefinedSolver``), and newton, stability and continuation are then called in
the same way; one step is one level-0 step. The state x holds, level by level,
the populations of the cells that a level solves (a coarse cell under finer ones
is not in it), then the records that the levels exchange at the next step
(``RefinedSolver.interface_records``): without them a restart is not the same
run. Every value is multiplied by the square root of its cell's volume,
2^(-dim L / 2) on level L, so norms, inner products, the mass and ``project``
are sums over volume; on level 0 nothing changes. ``FlowMap.shift`` needs a
refinement that is uniform along the axis, ``reflect`` one that is mirror
symmetric; otherwise they raise a ValueError. ``tangent``, ``vector_jacobian``
and ``optimal_perturbation`` are for uniform grids only.

Example
-------
    fmap = ecs.FlowMap(sim)
    res = ecs.newton(fmap, fmap.state(), steps=501)
    st = ecs.stability(fmap, res.x, steps=501)
    print(st.growth_rate[:5])             # per time step, most unstable first
"""
from __future__ import annotations

import itertools as _itertools
import logging
from dataclasses import dataclass, field

import numpy as _np
import scipy.linalg
import scipy.optimize

from . import combinations as _combinations

try:
    import cupy as _cp

    if not _cp.cuda.is_available():  # CuPy without a usable GPU
        _cp = None
except ImportError:  # CPU only: everything in numpy
    _cp = None

logger = logging.getLogger(__name__)


def _xp(a):
    """Array module of a (cupy for GPU arrays, else numpy)."""
    return _cp if _cp is not None and isinstance(a, _cp.ndarray) else _np


def _host(a):
    """a as a numpy array."""
    return _cp.asnumpy(a) if _xp(a) is not _np else _np.asarray(a)


def _release_gpu_cache():
    """Give CuPy's cached free blocks back to the GPU (a Krylov basis is
    several GB; a cached one does not fit the next, larger request)."""
    if _cp is not None:
        _cp.get_default_memory_pool().free_all_blocks()


# ----------------------------------------------------------------------
# Flow map
# ----------------------------------------------------------------------
class WindowTooLong(RuntimeError):
    """The fixed window of a :class:`FlowMap` is too long for the flow: see "Finite-volume
    scalars" above. The message names a window that fits."""


class FlowMap:
    """State vector and flow map of a :class:`lattiflow.Simulation` or a
    :class:`lattiflow.Solver`.

    The state covers the flow and every scalar of the solver, at the active
    cells (geometry id 0 or a porous id >= 128). Wall cells keep the values they
    had when the FlowMap was made. With a finite-volume scalar (``scheme="weno5"``,
    ``"fv"``, ...) the window of the solver is fixed (``fv_window``, in steps, None
    without such a scalar; see "Finite-volume scalars" above).

    gpu_arrays: keep Newton's and Arnoldi's vectors on the GPU (needs CuPy
    and a GPU that it can use).
    Default: yes for a GPU solver when CuPy is installed.
    closed: the domain conserves flow mass (see "Mass conservation").
    Default: no cell of the geometry is an inlet or outlet.

    A refined grid (``Solver(..., refine=[...])``, :class:`lattiflow.RefinedSolver`)
    is used in the same way; one step is one level-0 step. See "Refined grids"
    above for what its state holds.
    """

    def __new__(cls, solver, *args, **kwargs):
        from . import RefinedSolver  # noqa: PLC0415
        solver = getattr(solver, "solver", solver)  # of a Simulation
        return super().__new__(_RefinedFlowMap if isinstance(solver, RefinedSolver) else cls)

    def __init__(self, solver, gpu_arrays: bool | None = None, closed: bool | None = None):
        solver = getattr(solver, "solver", solver)  # of a Simulation
        self._start(solver, gpu_arrays)
        geometry = self._geometry = solver.geometry
        if geometry.ndim == 3:
            from . import _experimental  # noqa: PLC0415
            _experimental("lattiflow.ecs on a 3D solver")
        outflow = [i for i, kind in getattr(solver, "_kinds", {}).items() if kind == "outflow"]
        if _np.isin(geometry, outflow).any():
            raise NotImplementedError(
                "lattiflow.ecs does not support the convective outflow (kind \"outflow\"): the "
                "populations of its cells are not part of the state. Use a \"pressure\" or "
                "\"zero_gradient\" outlet")
        if closed is None:
            open_ids = list(getattr(solver, "_open_ids", ()))
            closed = not _np.isin(geometry, open_ids).any()
        self.closed = closed
        self.active = (geometry == 0) | (geometry >= 128)
        if self._fv:  # one window for every call of the flow map
            self.fv_window = solver.fv_window or solver.fv_adaptive_window(margin=True)
            solver.fv_window = self.fv_window
            logger.info(f"FlowMap: the window of the finite-volume scalars is fixed at {self.fv_window} "
                        "time steps (Solver.fv_window)")
        self._full = {f: self._read(f) for f in self.fields}
        self._sizes = [int(self.active.sum()) * self._full[f].shape[-1] for f in self.fields]
        self.n_flow = self._sizes[0]

    def _start(self, solver, gpu_arrays):
        if gpu_arrays is None:
            gpu_arrays = _cp is not None and solver.device == "gpu"
        if gpu_arrays and _cp is None:
            raise ImportError("gpu_arrays=True needs CuPy and a GPU that it can use")
        self.xp = _cp if gpu_arrays else _np  # array module of the Krylov vectors
        if hasattr(solver, "_in_use"):
            if hasattr(solver, "_ready"):
                solver._ready()  # a refined grid: sources and forces wait for the blocks
            _combinations.adding(solver, "ecs")
        self.solver = solver
        self.fields = [-1] + list(range(solver.num_scalars))
        # finite-volume scalars and their schemes: values per cell, no populations ("Finite-volume scalars")
        scheme = getattr(solver, "scalar_scheme", None)
        names = {f: scheme(f) if scheme is not None else "lattice" for f in self.fields[1:]}
        self._fv = {f: name for f, name in names.items() if name != "lattice"}
        self.fv_window = None  # steps of their window, fixed by __init__
        # A lattice scalar with a source term (set_scalar_source, a background gradient) keeps its
        # value per cell, which set_populations derives from the velocity, and the velocity holds
        # half the buoyancy force of that value: three passes of set_state settle the two.
        sources = getattr(solver, "_sources", {})
        self._passes = 3 if any(on for f, on in sources.items() if f not in self._fv) else 1

    def size(self) -> int:
        return sum(self._sizes)

    def _read(self, f):
        """Field f of the solver on the full grid, shape (*shape, columns): the
        populations, or for a finite-volume scalar its values now and one window of
        ``fv_window`` steps ago."""
        if f not in self._fv:
            return self.solver.populations(f)
        v = self.solver.fv_state(f)
        last = self.solver.fv_last_window
        if last != self.fv_window:  # a shorter last window, scaled to a whole one
            v[1] = v[0] - (self.fv_window / last) * (v[0] - v[1])
        return _np.moveaxis(v, 0, -1)

    def state(self) -> _np.ndarray:
        """Current state of the solver."""
        parts = [self._read(f)[self.active].ravel() for f in self.fields]
        return _np.concatenate(parts)

    def set_state(self, x) -> None:
        """Load state x (numpy or cupy) into the solver."""
        x = self._checked(x)
        full, start = {}, 0
        for f, n in zip(self.fields, self._sizes):
            full[f] = self._full[f].copy()
            full[f][self.active] = x[start:start + n].reshape(-1, full[f].shape[-1])
            start += n
        # the finite-volume scalars first: a lattice scalar with a source reads the velocity, which
        # holds half of their buoyancy force
        for f in self._fv:
            self.solver.set_fv_state(_np.moveaxis(full[f], -1, 0), f)
            self.solver.fv_window = self.solver.fv_last_window = self.fv_window
        for _ in range(self._passes):
            for f in self.fields:
                if f not in self._fv:
                    self.solver.set_populations(full[f], f)

    def _checked(self, x):
        """State x as a numpy array, if its size is that of this flow map."""
        x = _host(x)
        if x.shape != (self.size(),):
            raise ValueError(
                f"a state of this FlowMap is a vector of {self.size()} numbers, and x has the shape {x.shape}: "
                "it belongs to another grid or lattice, or to other scalars (a scalar has 5 or 7 numbers "
                "per cell with scheme=\"lattice\" and 2 with a finite-volume scheme)")
        return x

    def _run(self, steps):
        """Run the solver ``steps`` time steps with whole windows (see :class:`WindowTooLong`)."""
        self.solver.run(steps)
        parts = self.solver._c._fv_last_parts if self._fv else 1  # a number that run() has left
        if parts > 1:
            m, s = self.fv_window, self.solver
            fits = min(m // parts, s.fv_adaptive_window(margin=True))
            raise WindowTooLong(
                f"the window of {m} time steps that this FlowMap keeps for its finite-volume scalars is too long "
                "for the flow: to keep the bounds of the scalar, or for its eddy diffusivity, a window took "
                f"{parts} steps of the scalar instead of one. " + (
                    f"Set solver.fv_window = {fits} and make a new FlowMap" if fits else
                    "No window is short enough: use a smaller velocity or diffusivity in lattice units (a "
                    "smaller time step), or scheme=\"weno5\" without bounds"))

    def __call__(self, x, steps) -> _np.ndarray:
        """F^steps(x): run ``steps`` time steps from state x; same array type as x.
        A non-integer ``steps`` uses :meth:`fractional`."""
        if steps != int(steps):
            return self.fractional(x, steps)
        self.set_state(x)
        self._run(int(steps))
        return _xp(x).asarray(self.state())

    def fractional(self, x, T, derivative=False):
        """F^T(x) for a real T >= 3 (periodic orbits): the cubic through the states
        after n0, n0 + 2, n0 + 4, n0 + 6 steps, n0 odd and T - n0 in [2, 4).
        The stride of 2 steps keeps lattice odd-even modes at multiplier -1.
        derivative: also return dF^T/dT."""
        n0 = int(_np.floor(T)) - 2
        n0 -= 1 - n0 % 2  # odd
        s = (T - n0) / 2  # in [1, 2): between the middle nodes
        self.set_state(x)
        self._run(n0)
        xp = _xp(x)
        ys = [xp.asarray(self.state())]
        for _ in range(3):
            self._run(2)
            ys.append(xp.asarray(self.state()))
        w = [-(s - 1) * (s - 2) * (s - 3) / 6, s * (s - 2) * (s - 3) / 2,
             -s * (s - 1) * (s - 3) / 2, s * (s - 1) * (s - 2) / 6]
        fx = sum(wj * yj for wj, yj in zip(w, ys))
        if not derivative:
            return fx
        dw = [-(3 * s * s - 12 * s + 11) / 6, (3 * s * s - 10 * s + 6) / 2,
              -(3 * s * s - 8 * s + 3) / 2, (3 * s * s - 6 * s + 2) / 6]
        return fx, sum(dj * yj for dj, yj in zip(dw, ys)) / 2

    def time_derivative(self, x):
        """dx/dt per time step at state x, (-3 x + 4 F^2(x) - F^4(x)) / 4."""
        f2 = self(x, 2)
        return (-3 * x + 4 * f2 - self(f2, 2)) / 4

    def project(self, v) -> _np.ndarray:
        """v without its total-flow-mass component (sum of the flow part set to 0);
        a copy of v unchanged if the domain is open."""
        v = _xp(v).array(v, dtype=float)
        if self.closed:
            v[:self.n_flow] -= v[:self.n_flow].mean()
        return v

    def mass(self, x) -> float:
        """Total flow mass of state x."""
        return float(_xp(x).sum(x[:self.n_flow]))

    def _flow_cells(self, x):
        """Flow populations of state x, shape (active cells, q)."""
        return x[:self.n_flow].reshape(-1, self._full[-1].shape[-1])

    def _per_field(self, x, fn):
        """State x with fn(p, f) applied to the populations p of each field f on the
        full grid (shape (*shape, q), zero at inactive cells; a finite-volume scalar:
        its two values per cell)."""
        xp = _xp(x)
        active = xp.asarray(self.active)
        out, start = [], 0
        for f, n in zip(self.fields, self._sizes):
            p = xp.zeros(self._full[f].shape, dtype=x.dtype)
            p[active] = x[start:start + n].reshape(-1, p.shape[-1])
            out.append(fn(p, f)[active].ravel())
            start += n
        return xp.concatenate(out)

    def _fourier(self, x, axis, multiplier):
        """x with each Fourier mode k along `axis` multiplied by multiplier(k / n)
        (k = 0 .. n/2). The axis must be periodic with the geometry uniform along it."""
        g = self._geometry
        if not (g == g.take([0], axis=axis)).all():
            raise ValueError(f"shifts along axis {axis} need a periodic axis with the geometry "
                             "uniform along it (each line along the axis all fluid or one boundary)")
        xp, n = _xp(x), g.shape[axis]
        m = multiplier(xp.fft.rfftfreq(n), n).reshape((-1,) + (1,) * (g.ndim - axis))
        return self._per_field(x, lambda p, f: xp.fft.irfft(xp.fft.rfft(p, axis=axis) * m,
                                                            n=n, axis=axis))

    def shift(self, x, a, axis):
        """S(a) x: state x moved by -a cells along `axis` (cell s takes the value
        at s + a), a real, by FFT (exact for an integer a). A wave travelling at
        speed c solves x = S(c T) F^T(x)."""
        return self._fourier(x, axis, lambda f, n: _xp(f).exp(2j * _np.pi * f * a))

    def shift_derivative(self, x, axis):
        """dx/ds along `axis` (per cell, spectral; d/da of S(a) x at a = 0)."""
        def multiplier(f, n):
            m = 2j * _np.pi * f
            if n % 2 == 0:
                m[-1] = 0  # Nyquist mode: no derivative
            return m
        return self._fourier(x, axis, multiplier)

    def reflect(self, x, axis, same_boundaries=True):
        """R x: state x mirrored about the centre plane of `axis` (cell i -> n - 1 - i),
        each population moved to the mirrored direction (c_axis -> -c_axis; the
        values of a finite-volume scalar have no direction).
        R R = I; a symmetry of the flow if geometry, boundaries and forces are.
        same_boundaries: the cell ids must be mirror symmetric (default). False:
        only the pattern of active cells must be, for two boundaries with
        different ids that the mirror maps onto each other together with a
        second mirror (walls moving at +U and -U: mirror y and x)."""
        g = self._geometry if same_boundaries else self.active
        if not (g == _np.flip(g, axis)).all():
            raise ValueError(f"the geometry is not symmetric about the centre plane of axis {axis}")
        def mirror(p, f):
            xp = _xp(p)
            if f in self._fv:
                return xp.flip(p, axis)
            return xp.flip(p, axis)[..., xp.asarray(_mirror(p.shape[-1], g.ndim, axis))]
        return self._per_field(x, mirror)


class _Part:
    """A piece of the state of a refined grid: the values of one field in the
    active cells of one level (records=False), or the interface records of one
    level (records=True)."""

    def __init__(self, field, level, shape, cells, columns, start, records=False):
        self.field, self.level, self.records = field, level, records
        self.shape, self.columns = shape, columns  # grid of the level, values per cell
        self.index = _np.ravel_multi_index(tuple(cells), shape)  # flat cell numbers on that grid
        self.slice = slice(start, start + self.index.size * columns)
        self.scale = 2.0 ** (-0.5 * len(shape) * level)  # square root of the cell volume


class _RefinedFlowMap(FlowMap):
    """FlowMap of a :class:`lattiflow.RefinedSolver` (see "Refined grids" above)."""

    def __init__(self, solver, gpu_arrays: bool | None = None, closed: bool | None = None):
        solver = getattr(solver, "solver", solver)  # of a Simulation
        self._start(solver, gpu_arrays)
        if getattr(solver, "_weno_scalars", None):
            raise NotImplementedError(
                "lattiflow.ecs does not support a finite-volume scalar (scheme=\"weno5\", \"fv\", ...) on "
                "a refined grid (RefinedSolver) yet: the values and windows of its levels are not part of the "
                "state. Use a uniform Solver, or scheme=\"lattice\"")
        if solver._follow:
            raise NotImplementedError(
                "lattiflow.ecs does not support adaptive refinement (set_adaptive_refinement()): the "
                "state would change with the blocks. Keep them: refine=[...] without that call")
        finest, dim = solver.num_levels - 1, solver.dim
        ids = self._geometry = solver._cell_ids()  # on the grid of the finest level
        owner = self._owner = solver.level_map()
        if dim == 3:
            from . import _experimental  # noqa: PLC0415
            _experimental("lattiflow.ecs on a 3D solver")
        kinds = {k: _np.isin(ids, [i for i, kind in solver._kinds.items() if kind == k]).any()
                 for k in set(solver._kinds.values())}
        if kinds.get("outflow") and finest > 0:
            raise NotImplementedError(
                "lattiflow.ecs does not support the convective outflow (kind \"outflow\") on a "
                "refined grid: its ghost populations are not part of the state. Use a "
                "\"pressure\" or \"zero_gradient\" outlet")
        if closed is None:
            from . import _OPEN_KINDS  # noqa: PLC0415
            closed = not any(kinds.get(k) for k in _OPEN_KINDS)
        self.closed = closed
        self.active = (ids == 0) | (ids >= 128)
        self._full = {f: solver.populations(f) for f in self.fields}
        self._parts, start = [], 0
        row = _np.full(ids.shape, -1)  # number of the owner among the active cells of all levels
        for f in self.fields:
            count = 0
            for level in range(finest + 1):
                m = 1 << (finest - level)
                corner = (slice(None, None, m),) * dim  # one cell of the finest grid per cell
                mine = ((owner == level) & self.active)[corner]
                part = _Part(f, level, mine.shape, _np.nonzero(mine), self._full[f].shape[-1], start)
                self._parts.append(part)
                if f == -1:
                    number = _np.full(mine.shape, -1)
                    number.flat[part.index] = count + _np.arange(part.index.size)
                    for axis in range(dim):
                        number = number.repeat(m, axis=axis)
                    row = _np.where((owner == level) & self.active, number, row)
                count += part.index.size
                start = part.slice.stop
            if f == -1:
                self.n_flow, self._n_cells = start, count
        self._filled = _np.flatnonzero(row >= 0)  # cells of the finest grid that set_state fills
        self._row = row.flat[self._filled]
        if finest > 0:
            for level in range(finest + 1):
                cells = solver.interface_cells(level)
                columns = solver.interface_records(level).shape[1]
                part = _Part(None, level, tuple(n << level for n in solver.shape), cells.T, columns,
                             start, records=True)
                self._parts.append(part)
                start = part.slice.stop
        self._sizes = [start]
        # square root of the cell volume of every flow value of the state
        self._root = self.xp.asarray(_np.concatenate(
            [_np.full(p.index.size * p.columns, p.scale) for p in self._parts if p.field == -1]))

    def _weights(self, x):
        """Square root of the cell volume of every flow value, array type of x."""
        return _host(self._root) if _xp(x) is _np else _cp.asarray(self._root)

    def _read(self, part, values):
        """The rows of ``part`` from the populations on the finest grid."""
        m = values.shape[0] // part.shape[0]
        cells = _np.unravel_index(part.index, part.shape)
        return values[tuple(c * m for c in cells)]

    def state(self) -> _np.ndarray:
        values = {f: self.solver.populations(f) for f in self.fields}
        return _np.concatenate([
            part.scale * (self.solver.interface_records(part.level) if part.records
                          else self._read(part, values[part.field])).ravel()
            for part in self._parts])

    def set_state(self, x) -> None:
        x = self._checked(x)
        rows = {p: x[p.slice].reshape(-1, p.columns) / p.scale for p in self._parts}
        for f in self.fields * self._passes:
            full = self._full[f].copy()
            q = full.shape[-1]
            cells = _np.concatenate([rows[p] for p in self._parts if p.field == f])
            full.reshape(-1, q)[self._filled] = cells[self._row]
            self.solver.set_populations(full, f)
        for p in self._parts:  # after the populations, which derive the records anew
            if p.records:
                self.solver.set_interface_records(rows[p], p.level)

    def project(self, v) -> _np.ndarray:
        v = _xp(v).array(v, dtype=float)
        if self.closed:  # subtract a uniform change of all flow populations
            w = self._weights(v)
            v[:self.n_flow] -= w * ((w @ v[:self.n_flow]) / (w @ w))
        return v

    def mass(self, x) -> float:
        """Total flow mass of state x in level-0 cell volumes."""
        return float(self._weights(x) @ x[:self.n_flow])

    def _flow_cells(self, x):
        return (x[:self.n_flow] / self._weights(x)).reshape(
            -1, self._full[-1].shape[-1])

    def fine_odd_even(self, mode) -> bool:
        """Is this mode a lattice odd-even mode of a level finer than 0? Such a
        mode changes sign at every step of its level, and a level-0 step holds
        an even number of those, so its multiplier is positive and only its
        pattern tells: the sign also alternates from cell to cell, and the mean
        over blocks of 2^dim cells removes it. True if that mean removes more
        than half of the momentum squared of the mode, on the levels above 0.
        mode: one complex or real vector (numpy or cupy)."""
        if self.solver.num_levels == 1:
            return False
        xp, dim = _xp(mode), self.solver.dim
        c = xp.asarray(_VELOCITIES[dim][:, :self._full[-1].shape[-1]].T.astype(float))
        total = removed = 0.0
        for part in self._parts:
            if part.field != -1:
                continue
            j = xp.zeros((int(_np.prod(part.shape)), dim + 1), dtype=mode.dtype)
            index = xp.asarray(part.index)
            j[index, :dim] = mode[part.slice].reshape(-1, part.columns) @ c
            j[index, dim] = 1.0  # counts the cells of the block that the level solves
            energy = float(xp.sum(xp.abs(j[:, :dim]) ** 2))
            total += energy
            if part.level > 0:
                blocks = j.reshape([k for n in part.shape for k in (n // 2, 2)] + [dim + 1]).sum(
                    axis=tuple(range(1, 2 * dim, 2)))
                cells = xp.maximum(blocks[..., dim].real, 1.0)
                removed += energy - float(xp.sum((xp.abs(blocks[..., :dim]) ** 2).sum(-1) / cells))
        return removed > 0.5 * total

    def _per_part(self, x, fn):
        """State x with fn(values, part) applied to every part, its values on the
        grid of its level (shape (*grid, columns), zero where it has no cells)."""
        xp = _xp(x)
        out = xp.empty_like(x)
        for part in self._parts:
            p = xp.zeros((int(_np.prod(part.shape)), part.columns), dtype=x.dtype)
            index = xp.asarray(part.index)
            p[index] = x[part.slice].reshape(-1, part.columns)
            p = fn(p.reshape(part.shape + (part.columns,)), part)
            out[part.slice] = p.reshape(-1, part.columns)[index].ravel()
        return out

    def _fourier(self, x, axis, multiplier):
        for a, what in ((self._geometry, "geometry"), (self._owner, "refinement")):
            if not (a == a.take([0], axis=axis)).all():
                raise ValueError(
                    f"shifts along axis {axis} need a periodic axis with the geometry and the "
                    f"refinement uniform along it, and the {what} is not: " +
                    ("each line along the axis must be all fluid or one boundary"
                     if what == "geometry" else
                     "every refined region must reach over the full length of the axis"))
        xp = _xp(x)

        def apply(p, part):
            n = p.shape[axis]
            # wave numbers per level-0 cell on every level
            m = multiplier(xp.fft.rfftfreq(n) * 2.0**part.level, n)
            m = m.reshape((-1,) + (1,) * (p.ndim - 1 - axis))
            return xp.fft.irfft(xp.fft.rfft(p, axis=axis) * m, n=n, axis=axis)
        return self._per_part(x, apply)

    def reflect(self, x, axis, same_boundaries=True):
        ids = self._geometry if same_boundaries else self.active
        for a, what in ((ids, "geometry"), (self._owner, "layout of the refined blocks")):
            if not (a == _np.flip(a, axis)).all():
                raise ValueError(f"the {what} is not symmetric about the centre plane of axis {axis}")
        dim = self.solver.dim

        def mirror(p, part):
            xp = _xp(p)
            p = xp.flip(p, axis)
            if part.records:
                return p * xp.asarray(_record_signs(dim, part.columns, axis))
            return p[..., xp.asarray(_mirror(part.columns, dim, axis))]
        return self._per_part(x, mirror)


# Lattice velocities in LattiFlow's order (detail/cell/stencils.hpp): D2Q5 is the
# first 5 of D2Q9; D3Q7 and D3Q19 are the first 7 and 19 of D3Q27.
_VELOCITIES = {
    2: _np.array([[0, 1, 0, -1, 0, 1, -1, -1, 1],
                  [0, 0, 1, 0, -1, 1, 1, -1, -1]]),
    3: _np.array([[0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1],
                  [0, 0, 0, 1, -1, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, -1],
                  [0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1]]),
}


def _mirror(q, dim, axis):
    """Index map m of the q-velocity lattice: c_m[i] is c_i with its `axis` component reversed."""
    c = _VELOCITIES[dim][:, :q].T
    r = c.copy()
    r[:, axis] *= -1
    return _np.array([int(_np.flatnonzero((c == ri).all(axis=1))[0]) for ri in r])


# Powers of (c_x, c_y[, c_z]) in the flow moments of an interface record
# (detail/refined/refined_moments.hpp raw_moments)
_RECORD_POWERS = {
    2: [(0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (1, 1), (1, 2), (2, 1)],
    3: [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (0, 2, 0), (0, 0, 2),
        (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 2, 0), (1, 0, 2), (2, 1, 0), (0, 1, 2),
        (2, 0, 1), (0, 2, 1), (1, 1, 1)],
}


def _record_signs(dim, columns, axis):
    """Sign of each column of an interface record when `axis` is mirrored: -1
    for an odd power of c_axis. After the flow: C and its flux of every scalar."""
    flow = [(-1.0) ** p[axis] for p in _RECORD_POWERS[dim]]
    scalar = [1.0] + [-1.0 if a == axis else 1.0 for a in range(dim)]
    return _np.array(flow + scalar * ((columns - len(flow)) // len(scalar)))


def _onto(symmetry, fmap):
    """The projection v -> (v + R v) / 2 on the states that the symmetry R keeps; with a list of
    symmetries on those that every one of them keeps."""
    if symmetry is None:
        return lambda v: v
    each = list(symmetry) if isinstance(symmetry, (list, tuple)) else [symmetry]

    def project(v):
        for R in each:
            v = (v + R(v)) / 2
        return v
    if len(each) > 1:  # they must commute, otherwise this is no projection
        v = _np.random.default_rng(0).standard_normal(fmap.size())
        for axis in _periodic_axes(fmap, v) if hasattr(fmap, "_geometry") else ():
            v = v + fmap.shift(v, 1, axis)  # no wave of two cells: a shift by a part of a cell damps it
        v = project(v)
        if _np.linalg.norm(project(v) - v) > 1e-10 * max(_np.linalg.norm(v), 1e-300):
            raise ValueError("symmetry: these symmetries cannot be used together, each must be its own "
                             "inverse and they must commute")
    return project


def parity(symmetry, modes) -> _np.ndarray:
    """Re <v, R v> / <v, v> for each column v of modes (e.g. Stability.modes),
    R = symmetry: +1 symmetric, -1 antisymmetric (about an R-symmetric state)."""
    modes = _np.asarray(modes).reshape(len(modes), -1)
    out = []
    for v in modes.T:
        rv = _host(symmetry(_np.ascontiguousarray(v.real))) + 1j * _host(symmetry(_np.ascontiguousarray(v.imag)))
        out.append((_np.vdot(v, rv) / _np.vdot(v, v)).real)
    return _np.array(out)


def jacobian_vector(fmap, x, v, steps, fx=None, eps=None):
    """DF^steps(x) v by a forward difference with a perturbation of size eps;
    fx = F^steps(x) if already known. eps None: 1e-7 max(||x||, 1), relative
    to the state, so that round-off in F does not dominate the difference."""
    xp = _xp(v)
    norm_v = float(xp.linalg.norm(v))
    if norm_v == 0:
        return xp.zeros_like(v)
    if fx is None:
        fx = fmap(x, steps)
    if eps is None:
        eps = 1e-7 * max(float(xp.linalg.norm(x)), 1.0)
    h = eps / norm_v
    return (fmap(x + h * v, steps) - fx) / h


def _full(fmap, v):
    """Flow state v (active cells) as populations on the full grid, 0 elsewhere."""
    if len(fmap.fields) > 1:
        raise NotImplementedError(
            "tangent, vector_jacobian and optimal_perturbation are not implemented for a solver "
            "with scalars: the exact tangent and adjoint cover the flow only. Use "
            "jacobian_vector (finite differences) for a state with scalars.")
    p = _np.zeros(fmap._full[-1].shape)
    p[fmap.active] = _host(v).reshape(-1, p.shape[-1])
    return p


def _needs_uniform_grid(fmap, what):
    if isinstance(fmap, _RefinedFlowMap):
        raise NotImplementedError(
            f"lattiflow.ecs.{what} is not available on a refined grid yet: it needs the exact "
            "tangent and adjoint of the time step, which only the uniform Solver has. "
            "jacobian_vector (finite differences) works on refined grids, and with it newton, "
            "stability and continuation")
    if getattr(fmap, "_fv", None):
        raise NotImplementedError(
            f"lattiflow.ecs.{what} is not available with a scalar of scheme={next(iter(fmap._fv.values()))!r}: "
            "the exact tangent and adjoint of the time step do not cover a finite-volume scalar. "
            "jacobian_vector (finite differences) works with it, and so do newton, stability "
            "and continuation")


def tangent(fmap, x, v, steps):
    """DF^steps(x) v, exact: forward-mode differentiation of the time step
    (:meth:`lattiflow.Solver.tangent_steps`), the counterpart of
    :func:`jacobian_vector` without its finite-difference error."""
    _needs_uniform_grid(fmap, "tangent")
    fmap.set_state(x)
    out = fmap.solver.tangent_steps(_full(fmap, v), int(steps))
    return _xp(v).asarray(out[fmap.active].ravel())


def vector_jacobian(fmap, x, w, steps, checkpoints=20):
    """(DF^steps(x))^T w: the transpose of :func:`tangent`, by the unsteady
    discrete adjoint (:meth:`lattiflow.Solver.adjoint_steps`, binomial
    checkpointing with ``checkpoints`` stored states). Same array type as w."""
    _needs_uniform_grid(fmap, "vector_jacobian")
    fmap.set_state(x)
    lam, _, _ = fmap.solver.adjoint_steps(_full(fmap, w), int(steps), checkpoints=checkpoints)
    return _xp(w).asarray(lam[fmap.active].ravel())


@dataclass
class OptimalPerturbation:
    gain: float            # largest singular value of DF^steps(x): max |DF v| / |v|
    v: _np.ndarray         # optimal initial perturbation, |v| = 1
    response: _np.ndarray  # DF^steps(x) v
    products: int          # number of tangent + adjoint pairs used
    converged: bool


def optimal_perturbation(fmap, x, steps, max_iter=50, tol=1e-8, checkpoints=20, seed=0):
    """Transient growth: the largest singular value of the linearized flow map
    DF^steps(x) and its right singular vector (Euclidean norm of the
    populations): the largest eigenpair of (DF)^T DF by Lanczos
    (``scipy.sparse.linalg.eigsh``, at most ``max_iter`` restarts, relative
    tolerance ``tol``), each product one :func:`tangent` and one
    :func:`vector_jacobian`. In a closed domain the total-mass component is
    projected out (:meth:`FlowMap.project`)."""
    _needs_uniform_grid(fmap, "optimal_perturbation")
    import scipy.sparse.linalg as sla  # noqa: PLC0415

    count = [0]

    def jtj(v):
        count[0] += 1
        v = _host(fmap.project(_np.asarray(v).ravel()))
        return _host(fmap.project(vector_jacobian(fmap, x, tangent(fmap, x, v, steps), steps, checkpoints)))

    n = fmap.n_flow
    op = sla.LinearOperator((n, n), matvec=jtj, dtype=float)
    v0 = _host(fmap.project(_np.random.default_rng(seed).standard_normal(n)))
    try:
        lam, vec = sla.eigsh(op, k=1, which="LA", v0=v0, tol=tol, maxiter=max_iter)
        converged = True
    except sla.ArpackNoConvergence as e:
        lam, vec, converged = e.eigenvalues, e.eigenvectors, False
        if len(lam) == 0:
            return OptimalPerturbation(0.0, v0 / _np.linalg.norm(v0), None, count[0], False)
    v = _host(fmap.project(vec[:, 0]))
    v /= _np.linalg.norm(v)
    jv = tangent(fmap, x, v, steps)
    return OptimalPerturbation(float(_np.linalg.norm(jv)), v, jv, count[0], converged)


# ----------------------------------------------------------------------
# GMRES with hookstep and trust region (port of DECS ecs_core/krylov.py)
# ----------------------------------------------------------------------
def _orthogonalize(Q, k, v):
    """Orthogonalise v against the basis rows Q[:k] by classical Gram-Schmidt
    applied twice (as stable as modified Gram-Schmidt, and two matrix-vector
    products instead of k vector updates). Returns (v, h) with h (numpy) the
    projections h[:k] and h[k] = ||v|| after orthogonalisation."""
    xp = _xp(v)
    h = xp.zeros(k + 1)
    for _ in range(2):
        c = Q[:k] @ v
        v = v - Q[:k].T @ c
        h[:k] += c
    h[k] = xp.linalg.norm(v)
    return v, _host(h)


def hookstep(H, beta, k, radius):
    """Minimise ||H[:k+1, :k] w + beta e1||^2 subject to ||w|| <= radius.
    Returns (w, squared residual of the linear model)."""
    F = H[:k + 1, :k]
    e1 = _np.zeros(k + 1)
    e1[0] = beta
    fun = lambda w: (F @ w + e1) @ (F @ w + e1)
    jac = lambda w: 2 * F.T @ (F @ w + e1)
    constraint = {"type": "ineq", "fun": lambda w: radius * radius - w @ w,
                  "jac": lambda w: -2 * w}
    w0 = _np.zeros(k)
    w0[0] = 1e-3
    r = scipy.optimize.minimize(fun, w0, method="SLSQP", jac=jac, constraints=(constraint,),
                                options={"ftol": 1e-34, "maxiter": 1000})  # more: no end if F is singular
    return r.x, r.fun


def linear_residual(H, beta, k):
    """Relative GMRES residual min_y ||H[:k+1, :k] y + beta e1|| / beta of the
    linear system (no trust region)."""
    e1 = _np.zeros(k + 1)
    e1[0] = beta
    y = _np.linalg.lstsq(H[:k + 1, :k], -e1, rcond=None)[0]
    return float(_np.linalg.norm(H[:k + 1, :k] @ y + e1)) / beta if beta > 0 else 0.0


class KrylovReuse:
    """Directions Z and their images W = A Z from earlier linear solves, used
    to precondition the next one (port of DECS ecs_core/krylov.py). The
    Jacobian A = DF - I changes little between Newton steps, and A ~ -I on
    what decays over the flow map, so

        M^-1 v = Z W^+ v - (v - W W^+ v)

    is close to A^-1 on span(W). It costs no flow map and only steers the
    search: with flexible GMRES the residual of the linear system stays the
    true one. At most nmax pairs are kept, the latest ones (rows of Z and W,
    in the array module of the vectors, so 2 nmax vectors of memory).

    rcond: directions of W below rcond times its largest singular value are
    left out."""

    def __init__(self, nmax, rcond=1e-6):
        self.nmax, self.rcond = int(nmax), rcond
        self.Z = self.W = None

    def store(self, Z, W):
        """Add the directions Z (rows) and their images W = A Z (rows)."""
        xp = _xp(W)
        norms = xp.linalg.norm(W, axis=1)[:, None]
        Z, W = Z / norms, W / norms
        if self.Z is not None:
            Z, W = xp.concatenate([self.Z, Z]), xp.concatenate([self.W, W])
        self.Z, self.W = Z[-self.nmax:], W[-self.nmax:]

    def preconditioner(self):
        """v -> M^-1 v, or None if nothing is stored yet."""
        if self.Z is None:
            return None
        xp, Z, W = _xp(self.W), self.Z, self.W
        d2, V = _np.linalg.eigh(_host(W @ W.T))    # W = U d V^T by its Gram matrix: no copy of W
        keep = d2 > self.rcond ** 2 * d2[-1]       # directions repeated in several solves count once
        V, d = xp.asarray(V[:, keep]), xp.asarray(_np.sqrt(d2[keep]))

        def apply(v):
            c = V @ ((V.T @ (W @ v)) / d ** 2)     # W^+ v in the stored directions
            return Z.T @ c - (v - W.T @ c)
        return apply


def gmres_hookstep(matvec, b, kmax, radius, kmin=1, min_error=0.0, project=None,
                   rel_tol=None, reuse=None):
    """Krylov basis for A dx = b (Q[:, 0] = -b / ||b||, minimising ||H w + beta e1||,
    as in DECS; Newton passes A = DF - I and b = x - F(x)) with the hookstep solved after every step;
    stops after kmax steps, or when k >= kmin and the squared linear-model
    residual is below min_error. Returns (Q, H, k, beta, w, res_sq); the basis
    vectors are the rows of Q, in the array module of b.
    project: applied to each new basis vector before it is normalised. b and
    matvec's output lie in its range, so in exact arithmetic it changes nothing;
    it removes the round-off that dividing by a small h[k] would otherwise
    amplify (the mass component in closed domains).
    rel_tol: also stop when k >= kmin and the relative residual of the linear
    system (linear_residual) is below rel_tol.
    reuse (KrylovReuse): flexible GMRES with its preconditioner, A P = Q H,
    where P[k-1] is M^-1 Q[k-1] orthonormalised against the earlier rows of P.
    The step dx = P^T w then has ||dx|| = ||w||, so the trust region applies
    as usual; P is returned in place of Q. The directions and their images
    are stored in reuse for the next solve."""
    xp = _xp(b)
    beta = float(xp.linalg.norm(b))
    Q = xp.zeros((kmax + 1, b.size))
    H = _np.zeros((kmax + 1, kmax))
    Q[0] = -b / beta if beta > 0 else -b
    if reuse is not None and reuse.W is not None and reuse.W.shape[1] != b.size:
        reuse.Z = reuse.W = None  # of a system with other unknowns (continuation: with and without mu)
    precondition = reuse.preconditioner() if reuse is not None else None
    P = xp.zeros((kmax, b.size)) if precondition is not None else None
    for k in range(1, kmax + 1):
        z = Q[k - 1]
        if P is not None:
            z = precondition(z)
            for _ in range(2):  # twice: M^-1 v is nearly dependent if A has neutral directions
                z, hz = _orthogonalize(P, k - 1, z)
                z = z / hz[k - 1]
            P[k - 1] = z
        v, h = _orthogonalize(Q, k, matvec(z))
        if project is not None:
            v = project(v)
            h[k] = float(xp.linalg.norm(v))
        H[:k + 1, k - 1] = h
        if h[k] > 0:
            Q[k] = v / h[k]
        w, res_sq = hookstep(H, beta, k, radius)
        logger.debug(f"GMRES {k}: squared linear residual {abs(res_sq):.3e}")
        if (k >= kmin and abs(res_sq) < min_error) or h[k] <= 1e-14 * float(_np.linalg.norm(h)):
            break  # the latter: no new direction is left, only round-off
        if rel_tol is not None and k >= kmin and linear_residual(H, beta, k) < rel_tol:
            break
    if reuse is not None:
        basis = (Q if P is None else P)[:k]
        reuse.store(basis, xp.asarray(H[:k + 1, :k].T) @ Q[:k + 1])
        if P is not None:
            return basis, H, k, beta, w, res_sq
    return Q[:k + 1], H, k, beta, w, res_sq


def trust_region_step(Q, H, k, beta, w, res_sq, radius, b_norm, evaluate,
                      radius_min, radius_max):
    """Take dx = sum_j w_j Q[j] (j < k), halving the radius until the true residual falls,
    then pick the next radius from ratio = actual / predicted reduction:
    double if ratio > 0.75 on the boundary, halve if ratio < 0.25.
    evaluate(dx) -> (residual norm, payload). Returns (dx, error, radius, payload).
    If no radius lowers the residual by 1 %, the trial with the smallest residual is
    taken, and dx = 0 if none lowers it at all. The halving stops when a shorter step is
    no better than one that lowers it, when the linear model promises less than 0.1 %, or
    at radius_min. A residual that is not a number (the time stepping failed from the
    trial state) counts as a failed step."""
    xp = _xp(Q)

    def trial(w, res_sq, radius):
        dx = Q[:k].T @ xp.asarray(w)
        return (*evaluate(dx), dx, w, res_sq, radius)
    best = new = trial(w, res_sq, radius)
    while not new[0] <= 0.99 * b_norm and radius > radius_min:
        radius = 0.5 * min(radius, float(_np.linalg.norm(new[3])))  # shorter than the last step
        w, res_sq = hookstep(H, beta, k, radius)
        if _np.sqrt(max(res_sq, 0.0)) > 0.999 * b_norm:  # the linear model promises less than 0.1 %
            break
        new = trial(w, res_sq, radius)
        if best[0] < b_norm and not new[0] < best[0]:
            break
        if not best[0] <= new[0]:
            best = new
    del new
    test, payload, dx, w, res_sq, radius = best
    if not test < b_norm:
        dx = 0 * dx
        test, payload = evaluate(dx)
    predicted = b_norm - _np.sqrt(max(res_sq, 0.0))
    ratio = (b_norm - test) / predicted if predicted > 0 else 0.0
    if ratio > 0.75 and _np.linalg.norm(w) >= 0.99 * radius:
        radius_next = min(2 * radius, radius_max)
    elif ratio < 0.25:
        radius_next = 0.5 * radius
    else:
        radius_next = radius
    logger.info(f"trust region {radius:.3g}, actual/predicted {ratio:.3f}, next {radius_next:.3g}")
    return dx, abs(res_sq), max(radius_next, radius_min), payload


# ----------------------------------------------------------------------
# Newton
# ----------------------------------------------------------------------
@dataclass
class NewtonResult:
    x: _np.ndarray               # final state (numpy)
    success: bool                # residual below tol
    residual: float              # ||x - F^T(x)||
    history: list = field(default_factory=list)   # residual norm per iteration
    period: float | None = None  # periodic orbit: the period in time steps
    shift: float | None = None   # travelling wave / relative periodic orbit: the shift in cells
    param: float | None = None   # arclength: the parameter mu found with x


def newton(fmap, x0, steps, tol=1e-8, max_iter=20, krylov_dim=50, krylov_dim_min=20,
           gmres_min_error=1e-20, trust_radius=1.0, trust_radius_min=None,
           trust_radius_max=None, eps=None, search_period=False, search_shift=None,
           shift=0.0, symmetry=None, arclength=None, gmres_rel_tol=None, krylov_reuse=0):
    """Equilibrium x = F^steps(x) by Newton-GMRES with hookstep, from x0.
    Parameter names and defaults follow DECS's ECSSolver.

    search_period: periodic orbit x = F^T(x) with the period T unknown, starting
    from T = steps (any real >= 3; F^T by FlowMap.fractional). The unknowns are
    (x, c T), c = |dx/dt| at x0 so that both have the units of x; the phase
    condition <dx/dt, dx> = 0 fixes the position along the orbit.

    search_shift: an axis (0 = x); travelling wave x = S(a) F^T(x) (a relative
    periodic orbit with search_period) with the shift a in cells unknown,
    starting from ``shift`` (S: FlowMap.shift; a = c T for a wave of speed c).
    Unknown c_s a, c_s = |dx/ds| at x0; phase condition <dx/ds, dx> = 0.

    symmetry: R (state -> state, R R = I, commuting with the flow map), e.g.
    ``lambda v: fmap.reflect(v, 0)``: x0, residuals and Krylov vectors are
    projected by v -> (v + R v) / 2, so the search stays in R x = x. A list [R1, R2, ...] uses
    several at once (:func:`find_symmetries` finds those of a state).

    arclength: (set_param, mu, scale, tx, tmu), used by continuation(arclength=True):
    the parameter mu, set by set_param(mu), is an unknown too, starting from mu.
    The unknown is c_mu mu, c_mu = |x0| / scale, and the corrections stay
    orthogonal to the direction (tx, tmu) of (x, c_mu mu): <tx, dx> + tmu c_mu dmu = 0
    (pseudo-arclength, Keller 1977). The parameter found is in ``param``, and
    set_param is left there.

    trust_radius_min: the smallest step that is tried; None (default) is
    1e-10 ||x0||, at most 1e-4. Steps for which the linear model promises less
    than 0.1 % are not tried either. A step that raises the residual is never
    taken: Newton stops if none lowers it. A step to a flow that is too fast for the
    window of a finite-volume scalar (:class:`WindowTooLong`) counts as such a step; the
    error is raised if x0 needs it, or if the last step tried does.

    eps: size of the perturbation in the finite-difference Jacobian products;
    None (default) is 1e-7 max(||x||, 1).

    gmres_rel_tol: stop each linear solve when its relative residual is below
    this value (and at least krylov_dim_min vectors are built), instead of
    always building krylov_dim vectors; 1e-3 is a usual choice.

    krylov_reuse: number of Krylov directions kept from the earlier Newton
    iterations to precondition the next linear solve (flexible GMRES,
    :class:`KrylovReuse`); 0 is off. It needs no extra flow map, but memory
    for 2 krylov_reuse + krylov_dim more vectors. A :class:`KrylovReuse`
    object is used and filled as it is, to keep the directions over several
    calls (the same grid and nearby states). Use it with gmres_rel_tol:
    the later solves then stop after fewer vectors."""
    trust_radius_max = trust_radius if trust_radius_max is None else trust_radius_max
    xp = getattr(fmap, "xp", _np)
    sym = _onto(symmetry, fmap)
    project = lambda v: sym(fmap.project(v))
    x = sym(xp.array(_host(x0), dtype=float))
    n = x.size
    if trust_radius_min is None:
        trust_radius_min = min(1e-10 * float(xp.linalg.norm(x)), 1e-4)
    c = float(xp.linalg.norm(fmap.time_derivative(x))) if search_period else 1.0
    c_s = float(xp.linalg.norm(fmap.shift_derivative(x, search_shift))) if search_shift is not None else 1.0
    extra = ([c * float(steps)] if search_period else []) + ([c_s * shift] if search_shift is not None else [])
    if arclength is not None:
        set_param, mu0, mu_scale, tx, tmu = arclength
        c_mu = float(xp.linalg.norm(x)) / mu_scale
        tx = sym(xp.asarray(_host(tx), dtype=float))
        i_mu = n + len(extra)
        extra.append(c_mu * mu0)
    z = xp.concatenate([x, xp.asarray(extra, dtype=float)])

    def unpack(z):
        """z -> (x, T, a)."""
        T = float(z[n]) / c if search_period else steps
        a = float(z[n + bool(search_period)]) / c_s if search_shift is not None else 0.0
        return z[:n], T, a

    def flow(y, T, a):
        """(S(a) F^T(y), its derivative in T or None)."""
        if search_period:
            fy, dfdT = fmap.fractional(y, T, derivative=True)
        else:
            fy, dfdT = fmap(y, T), None
        if search_shift is not None:
            fy = fmap.shift(fy, a, search_shift)
            dfdT = None if dfdT is None else fmap.shift(dfdT, a, search_shift)
        return fy, dfdT

    def evaluate(z):
        """Residual b = x - S F^T(x) (and 0 for the phase conditions), (S F^T(x), dF/dT)."""
        x, T, a = unpack(z)
        if arclength is not None:
            set_param(float(z[i_mu]) / c_mu)
        fx, dfdT = flow(x, T, a)
        return xp.concatenate([project(x - fx), xp.zeros(len(extra))]), (fx, dfdT)

    b, (fx, dfdT) = evaluate(z)
    norm_b = float(xp.linalg.norm(b))
    history = [norm_b]
    reuse = KrylovReuse(krylov_reuse) if isinstance(krylov_reuse, int) and krylov_reuse else (krylov_reuse or None)
    logger.info(f"Newton start: residual {norm_b:.5e}")
    for i in range(max_iter):
        if norm_b < tol:
            break
        z_base, fx_base, dfdT_base = z, fx, dfdT
        x_base, T_base, a_base = unpack(z_base)
        columns = []  # (d(S F^T x)/d unknown, unit tangent of its phase condition)
        if search_period:
            t = fmap.time_derivative(x_base)
            columns.append((dfdT_base / c, t / xp.linalg.norm(t)))
        if search_shift is not None:
            t = fmap.shift_derivative(x_base, search_shift)
            columns.append((fmap.shift_derivative(fx_base, search_shift) / c_s, t / xp.linalg.norm(t)))
        g = lambda y, T, a=a_base: flow(y, T, a)[0]
        if arclength is not None:
            # dF/dmu by a forward difference; the last trial may have left another mu set
            mu_base = float(z_base[i_mu]) / c_mu
            h = 1e-6 * mu_scale
            set_param(mu_base + h)
            columns.append(((g(x_base, T_base) - fx_base) / (h * c_mu), tx))
            set_param(mu_base)

        def matvec(v):
            # (D(S F^T) - I) vx + sum_j column_j v_j; phase rows <tangent_j, vx>
            vx = v[:n]
            jv = jacobian_vector(g, x_base, vx, T_base, fx_base, eps) - vx
            for j, (col, _) in enumerate(columns):
                jv = jv + col * v[n + j]
            rows = [(t @ vx)[None] for _, t in columns]
            if arclength is not None:
                rows[-1] = rows[-1] + tmu * v[i_mu]
            return xp.concatenate([project(jv)] + rows)
        Q, H, k, beta, w, res_sq = gmres_hookstep(
            matvec, b, krylov_dim, trust_radius, krylov_dim_min, gmres_min_error,
            project=lambda v: xp.concatenate([project(v[:n]), v[n:]]),
            rel_tol=gmres_rel_tol, reuse=reuse)

        too_long = None  # the error of the last step tried, if its flow was too fast for the window

        def trial(dz):
            nonlocal too_long
            try:
                b_new, payload = evaluate(z_base + dz)
            except WindowTooLong as e:
                if too_long is None:
                    logger.warning(f"Newton {i}: a step is refused: {e}")
                too_long = e
                return _np.nan, (None, None)
            if float(xp.linalg.norm(dz)) > 0:
                too_long = None
            return float(xp.linalg.norm(b_new)), (b_new, payload)

        dz, error, trust_radius, (b, (fx, dfdT)) = trust_region_step(
            Q, H, k, beta, w, res_sq, trust_radius, norm_b, trial,
            trust_radius_min, trust_radius_max)
        del Q  # free this basis before the next one is built
        if not float(xp.linalg.norm(dz)) > 0:
            if too_long:
                raise too_long
            logger.info(f"Newton {i}: no step lowers the residual {norm_b:.5e}, stopped")
            break
        z = z_base + dz
        norm_b = float(xp.linalg.norm(b))
        history.append(norm_b)
        _, T, a = unpack(z)
        info = (f", period {T:.8f}" if search_period else "") + \
               (f", shift {a:.8f}" if search_shift is not None else "")
        logger.info(f"Newton {i}: residual {norm_b:.5e}, {k} GMRES vectors, GMRES error {error:.3e}, "
                    f"trust radius {trust_radius:.3g}{info}")
    x, T, a = unpack(z)
    param = None
    if arclength is not None:
        param = float(z[i_mu]) / c_mu
        set_param(param)
    fmap.set_state(x)
    x = _host(x)
    _release_gpu_cache()
    return NewtonResult(x, norm_b < tol, norm_b, history, T if search_period else None,
                        a if search_shift is not None else None, param)


# ----------------------------------------------------------------------
# Arnoldi stability (port of DECS ecs_core/stability.py)
# ----------------------------------------------------------------------
@dataclass
class Stability:
    growth_rate: _np.ndarray     # log(multiplier) / steps, per time step, most unstable first
    multiplier: _np.ndarray      # eigenvalues of DF^steps
    residual: _np.ndarray        # relative Ritz residuals
    modes: _np.ndarray           # leading eigenvectors (columns, numpy), complex, nmodes of them
    odd_even: int = 0            # Ritz values dropped as lattice odd-even modes


def _ritz(H, steps, drop_odd_even=True):
    """Ritz values of the (k+1, k) Hessenberg matrix, most unstable first.
    drop_odd_even: leave out negative real multipliers (see stability())."""
    mu, Y = scipy.linalg.eig(H[:-1, :])
    with _np.errstate(divide="ignore"):
        lam = _np.log(mu.astype(complex)) / steps
    res = _np.abs(H[-1, :] @ Y)
    idx = _np.argsort(lam.real)[::-1]
    if drop_odd_even:
        # arg(mu) within 1e-6 of pi: Arnoldi returns a double -1 as -1 +- i delta
        # with delta up to ~1e-7, which a tighter test lets through
        odd = (mu.real < 0) & (_np.abs(mu.imag) <= 1e-6 * _np.abs(mu))
        idx = idx[~odd[idx]]
    return lam[idx], mu[idx], res[idx] / _np.maximum(_np.abs(mu[idx]), 1e-300), Y[:, idx]


def _drop_fine_odd_even(fmap, Q, lam, mu, rel, Y, count):
    """Ritz values (sorted) without the odd-even modes of the finer levels of a
    refined grid, looked for until `count` other ones are found; Q: basis (rows)."""
    xp, keep, good = _xp(Q), [], 0
    for i in range(len(lam)):
        if good < count:
            mode = Q.T @ xp.asarray(Y[:, i].real) + 1j * (Q.T @ xp.asarray(Y[:, i].imag))
            if fmap.fine_odd_even(mode):
                continue
            good += 1
        keep.append(i)
    return lam[keep], mu[keep], rel[keep], Y[:, keep]


def density_fraction(fmap, x, modes) -> _np.ndarray:
    """Share of each mode's energy in density (pressure) perturbations:
    cs^2 |drho|^2 / (cs^2 |drho|^2 + |du|^2) summed over the active cells, with
    drho, dj the density and momentum of the mode's flow populations and
    du = (dj - u drho) / rho about state x (cs^2 = 1/3, units rho ~ 1).
    About 1/2 for an acoustic mode (equipartition), O(Ma^2) for a vortical one:
    use it to tell acoustic / non-hydrodynamic LB modes from physical ones in
    Stability.modes (columns of modes; complex allowed)."""
    q = fmap._full[-1].shape[-1]
    c = _VELOCITIES[fmap._geometry.ndim][:, :q].T.astype(float)
    f0 = fmap._flow_cells(_host(x))
    rho = f0.sum(axis=1)
    u = f0 @ c / rho[:, None]
    modes = _np.asarray(modes).reshape(len(modes), -1)
    out = []
    for v in modes.T:
        df = v[:fmap.n_flow].reshape(-1, q)
        drho = df.sum(axis=1)
        du = (df @ c - u * drho[:, None]) / rho[:, None]
        e_rho = _np.sum(_np.abs(drho) ** 2) / 3
        out.append(e_rho / (e_rho + _np.sum(_np.abs(du) ** 2)))
    return _np.array(out)


def neutral_basis(fmap, x, steps, project=None):
    """Orthonormal basis of the neutral directions of x (port of DECS
    ecs_core/stability.py): the shift derivative along every axis that is
    periodic with a uniform geometry, and dx/dt if steps is not an integer
    (a periodic orbit's period from newton(search_period=True)). Each
    direction is first passed through project (mass / symmetry constraint);
    directions that are ~0 there or depend on the earlier ones are skipped."""
    xp = _xp(x)
    norm_x = float(xp.linalg.norm(x))
    candidates = []
    for axis in range(fmap._geometry.ndim):
        try:
            candidates.append((f"d/ds axis {axis}", fmap.shift_derivative(x, axis)))
        except ValueError:  # not periodic / geometry not uniform along the axis
            pass
    if steps != int(steps):
        candidates.append(("d/dt", fmap.time_derivative(x)))
    basis = []
    for name, u in candidates:
        u = u if project is None else project(u)
        norm_u = float(xp.linalg.norm(u))
        if norm_u <= 1e-8 * norm_x:
            continue
        for b in basis:  # Gram-Schmidt against the directions kept so far
            u = u - b * xp.vdot(b, u)
        if float(xp.linalg.norm(u)) > 1e-6 * norm_u:
            basis.append(u / xp.linalg.norm(u))
            logger.info(f"neutral direction projected out: {name}")
    return basis


def stability(fmap, x, steps, n=60, tol=1e-6, nconv=5, nmodes=5, guess=None, eps=None,
              seed=0, drop_odd_even=True, shift_axis=None, shift=0.0, symmetry=None,
              project_neutral=False):
    """Leading eigenvalues of DF^steps at state x by Arnoldi (at most n steps;
    stops once the nconv leading modes have relative Ritz residual < tol).
    guess: state vectors close to the wanted modes (warm start).
    shift_axis, shift: travelling wave / relative periodic orbit, eigenvalues of
    D(S(shift) F^steps) (S: FlowMap.shift along shift_axis).
    symmetry: R as in newton; only modes with R v = v (use -R for R v = -v).
    project_neutral: Arnoldi on P DF P, P projecting out the neutral directions
    of neutral_basis() (shifts along periodic axes; d/dt for a periodic orbit,
    i.e. a non-integer steps). Removes the multiplier-1 modes (orbit phase,
    translations) and leaves the other eigenvalues unchanged, as DECS's
    projectNeutralDrift.
    x should be a fixed point of the flow map: a warning gives |x - F^steps(x)| if it
    is above 1e-6 max(|x|, 1).

    drop_odd_even: leave out Ritz values with a negative real multiplier
    (Im lambda = pi / steps). These are lattice odd-even modes that flip sign
    every time step; the neutral ones (|multiplier| = 1, growth rate 0) are LB
    invariants and would otherwise rank above every decaying physical mode.
    A physical mode of the continuous flow has a negative real multiplier
    only if its period is exactly 2 steps / odd. Their number is in
    ``Stability.odd_even``; pass False to keep them. On a refined grid the
    odd-even modes of the finer levels have positive multipliers (an even
    number of steps per level-0 step); they are recognised by their
    cell-to-cell pattern (FlowMap.fine_odd_even) and left out too."""
    xp = getattr(fmap, "xp", _np)
    x = xp.asarray(_host(x), dtype=float)
    flow = fmap if shift_axis is None else (lambda y, T: fmap.shift(fmap(y, T), shift, shift_axis))
    sym = _onto(symmetry, fmap)
    project = lambda v: sym(fmap.project(v))
    if project_neutral:
        basis = neutral_basis(fmap, x, steps, project)
        constrained = project
        def project(v):
            v = constrained(v)
            for b in basis:
                v = v - b * xp.vdot(b, v)
            return v
    fx = flow(x, steps)
    residual = float(xp.linalg.norm(fmap.project(fx - x)))
    if residual > 1e-6 * max(float(xp.linalg.norm(x)), 1.0):
        logger.warning(f"stability: x is not a fixed point of the flow map, |x - F^T(x)| = {residual:.2e}. The "
                       "growth rates are those of a flow that changes: converge x first (newton)")
    apply = lambda v: project(jacobian_vector(flow, x, v, steps, fx, eps))
    rng = _np.random.default_rng(seed)
    r = rng.random(fmap.size())
    if guess is not None and len(guess):
        g = sum(rng.uniform(0.5, 1.0) * p / _np.linalg.norm(p)
                for v in guess for p in (_np.real(_host(v)), _np.imag(_host(v)))
                if _np.linalg.norm(p) > 0)
        r = g / _np.linalg.norm(g) + 1e-4 * r / _np.linalg.norm(r)
    r = project(xp.asarray(r))

    refined = drop_odd_even and isinstance(fmap, _RefinedFlowMap)
    Q = xp.zeros((n + 1, r.size))  # basis vectors are rows
    H = _np.zeros((n + 1, n))
    Q[0] = r / xp.linalg.norm(r)
    for k in range(1, n + 1):
        v, h = _orthogonalize(Q, k, apply(Q[k - 1]))
        v = project(v)  # drop round-off outside the constrained space (as in GMRES)
        h[k] = float(xp.linalg.norm(v))
        H[:k + 1, k - 1] = h
        if h[k] < 1e-12:
            logger.info(f"Arnoldi: Krylov space closed at step {k}")
            break
        Q[k] = v / h[k]
        lam, _, rel, _ = _ritz(H[:k + 1, :k], steps, drop_odd_even)
        logger.debug(f"Arnoldi {k}: leading {lam[:nconv]}, residuals {rel[:nconv]}")
        if refined and (rel < tol).sum() >= nconv:
            lam, _, rel, _ = _drop_fine_odd_even(fmap, Q[:k], *_ritz(H[:k + 1, :k], steps), nconv)
        if len(lam) >= nconv and rel[:nconv].max() < tol:
            break
    H = H[:k + 1, :k]
    lam, mu, rel, Y = _ritz(H, steps, drop_odd_even)
    if refined:
        lam, mu, rel, Y = _drop_fine_odd_even(fmap, Q[:k], lam, mu, rel, Y, max(nconv, nmodes))
    m = min(nmodes, len(lam))
    Yr, Yi = xp.asarray(Y[:, :m].real), xp.asarray(Y[:, :m].imag)
    modes = _host(Q[:k].T @ Yr) + 1j * _host(Q[:k].T @ Yi)
    del Q
    _release_gpu_cache()
    logger.info(f"Arnoldi: {k} steps, leading growth rate {lam[0]:.6e}, "
                f"{k - len(lam)} odd-even modes dropped")
    return Stability(lam, mu, rel, modes, k - len(lam))


# ----------------------------------------------------------------------
# Continuation (port of the secant predictor of DECS ecs_core/continuation.py)
# ----------------------------------------------------------------------
@dataclass
class BranchPoint:
    mu: float
    x: _np.ndarray
    residual: float
    period: float | None = None      # search_period: the period in time steps
    shift: float | None = None       # search_shift: the shift in cells
    stability: Stability | None = None   # compute_stability: Floquet / eigenvalues


class Branch(list):
    """The points of :func:`continuation`, a list of :class:`BranchPoint` that also knows how they
    were computed, so that :func:`bifurcations` can compute points between them."""
    solve = None  # solve(x, mu, T, a, tangent, guess): one more point, None if Newton fails

    def __reduce__(self):  # saved with pickle: the points alone
        return Branch, (list(self),)


def _secant(a, b, x, mu_ref):
    """(scale, tx, tmu) of newton(arclength=): the direction from point a to point b."""
    scale = max(abs(b.mu), abs(mu_ref))
    dmu = (b.mu - a.mu) * float(_np.linalg.norm(x)) / scale
    norm = float(_np.sqrt(_np.linalg.norm(b.x - a.x) ** 2 + dmu ** 2))
    return scale, (b.x - a.x) / norm, dmu / norm


def continuation(fmap, set_param, x0, mu0, dmu, steps, n_points=20, mu_end=None,
                 ds_min=1e-4, ds_max=0.05, guess_error_min=0.1, guess_error_max=10.0,
                 ndsadjust=5, mu_ref=1.0, search_period=False, search_shift=None, shift=0.0,
                 symmetry=None, compute_stability=False, project_neutral=False,
                 stability_kw=None, arclength=False, **newton_kw):
    """Follow a branch of equilibria, travelling waves or (relative) periodic
    orbits in the parameter mu, set by set_param(mu).

    Two Newton solves at mu0 and mu0 + dmu start the branch; then each new
    point is predicted along the secant of the last two in the scaled metric
    ds^2 = (|dx| / |x|)^2 + (dmu / max(|mu|, mu_ref))^2 (+ the searched period
    and shift, as DECS: (dT / T)^2, (da / max(|a|, 1))^2), ds is adjusted until
    the predicted residual lies in [guess_error_min, guess_error_max], and
    Newton corrects at fixed mu. If Newton fails, ds is halved (and not enlarged
    again before a point converges); the branch ends when it fails at ds_min, and with a
    warning where the flow gets too fast for the window of a finite-volume scalar
    (:class:`WindowTooLong`). Stops after n_points or once mu passes mu_end.

    arclength: True corrects mu together with x, orthogonally to the secant
    (pseudo-arclength continuation, Keller 1977; DECS continuation_type
    'arclength'), so the branch goes around a fold (saddle-node), where mu turns
    back; with mu fixed (False, default) the Newton solves fail there and the
    branch ends. It costs one more flow map per Newton step, for dF/dmu.

    search_period, search_shift, shift, symmetry: as in newton(); steps and
    shift are the period and shift guesses at mu0. The searched period and
    shift are predicted along the secant with x and mu, as in DECS.
    compute_stability: stability() at each point (DECS computeStability), of
    D(S(shift) F^T) with no symmetry constraint (full stability, as DECS),
    with project_neutral and the keywords in stability_kw.
    Other keywords go to newton(). Returns the list of BranchPoint; :func:`bifurcations` finds
    the bifurcations along it."""
    sym = _onto(symmetry, fmap)
    stability_kw = dict(stability_kw or {})

    def solve(x, mu, T, a, tangent=None, guess=None):
        set_param(mu)
        r = newton(fmap, x, T, search_period=search_period, search_shift=search_shift,
                   shift=a, symmetry=symmetry, arclength=tangent and (set_param, mu) + tangent,
                   **newton_kw)
        mu = mu if tangent is None else r.param
        T = r.period if search_period else steps
        a = r.shift if search_shift is not None else 0.0
        info = (f", period {T:.6f}" if search_period else "") + \
               (f", shift {a:.6f}" if search_shift is not None else "")
        logger.info(f"continuation: mu = {mu:.6g}, residual {r.residual:.3e}{info}, "
                    f"{'converged' if r.success else 'failed'}")
        if not r.success:
            return None
        st = None
        if compute_stability:
            kw = stability_kw if guess is None else {**stability_kw, "guess": guess}
            st = stability(fmap, r.x, T, shift_axis=search_shift, shift=a, project_neutral=project_neutral, **kw)
        return BranchPoint(mu, r.x, r.residual, r.period, r.shift, st)

    def residual(x, mu, T, a):
        """Newton's residual of the guess (x, T, a) at mu."""
        set_param(mu)
        fx = fmap(x, T)
        if search_shift is not None:
            fx = fmap.shift(fx, a, search_shift)
        return float(_np.linalg.norm(_host(sym(fmap.project(x - fx)))))

    def aux(p):
        """Searched values of a branch point and their scales in the metric."""
        out = []
        if search_period:
            out.append((p.period, abs(p.period)))
        if search_shift is not None:
            out.append((p.shift, max(abs(p.shift), 1.0)))
        return out

    branch = Branch()
    branch.fmap, branch.set_param, branch.solve = fmap, set_param, solve
    branch.steps, branch.mu_ref = steps, mu_ref
    x, T, a = x0, steps, shift
    for mu in (mu0, mu0 + dmu):
        p = solve(x, mu, T, a)
        if p is None:
            raise RuntimeError(f"continuation: Newton failed at the start, mu = {mu}")
        branch.append(p)
        x = p.x
        T = p.period if search_period else steps
        a = p.shift if search_shift is not None else 0.0

    def scaled(p, q):
        """Distance from branch point p to q in the scaled metric."""
        d2 = (_np.linalg.norm(q.x - p.x) / max(_np.linalg.norm(p.x), 1e-12)) ** 2 \
            + ((q.mu - p.mu) / max(abs(q.mu), abs(mu_ref))) ** 2
        for (vp, scale), (vq, _) in zip(aux(p), aux(q)):
            d2 += ((vq - vp) / scale) ** 2
        return _np.sqrt(d2)

    ds = min(scaled(branch[-2], branch[-1]), ds_max)
    target = _np.sqrt(guess_error_min * guess_error_max)
    failed = False  # Newton failed at the last step: the halved ds is not enlarged again
    while len(branch) < n_points:
        a_, b_ = branch[-2], branch[-1]
        if mu_end is not None and (b_.mu - mu_end) * (a_.mu - mu_end) <= 0:
            break
        t = scaled(a_, b_)
        for _ in range(ndsadjust):
            f = ds / t
            mu_p = b_.mu + f * (b_.mu - a_.mu)
            x_p = b_.x + f * (b_.x - a_.x)
            T_p = b_.period + f * (b_.period - a_.period) if search_period else steps
            s_p = b_.shift + f * (b_.shift - a_.shift) if search_shift is not None else 0.0
            try:
                err = residual(x_p, mu_p, T_p, s_p)
            except WindowTooLong:  # solve() starts from the same state
                break
            logger.info(f"continuation: ds {ds:.3g}, predicted mu {mu_p:.6g}, residual {err:.3e}")
            if guess_error_min <= err <= guess_error_max:
                break
            if err < guess_error_min:
                if failed or _np.isclose(ds, ds_max):
                    break
                ds = min(ds * 1.15, ds_max)
            else:
                ds = max(ds * (target / err) ** (1 / 3), ds_min)
        tangent = None
        # the secant in the unknowns (x, c_mu mu) of newton, c_mu = |x_p| / scale; along the state 0
        # (a base flow that is the reference state) there is none: mu is fixed, as without arclength
        if arclength and _np.linalg.norm(x_p) > 0:
            tangent = _secant(a_, b_, x_p, mu_ref)
        try:
            p = solve(x_p, mu_p, T_p, s_p, tangent)
        except WindowTooLong as e:
            logger.warning(f"continuation: the branch ends at mu = {branch[-1].mu:.6g}, before {mu_p:.6g}: {e}")
            break
        failed = p is None
        if p is not None:
            branch.append(p)
        elif ds <= ds_min:
            logger.info("continuation: Newton failed at the smallest step; stopping")
            break
        else:
            ds = max(0.5 * ds, ds_min)
    set_param(branch[-1].mu)
    fmap.set_state(branch[-1].x)
    return branch


# ----------------------------------------------------------------------
# Symmetries of a state (as find_symmetries of DECS tools/symmetry_search.py)
# ----------------------------------------------------------------------
class Symmetry:
    """A symmetry R of the states of ``fmap`` (:class:`FlowMap`): mirror about the centre planes of the axes
    ``mirrors``, then shift by ``shifts[axis]`` cells. Call it on a state; give it to newton, stability and
    continuation as ``symmetry``. ``distance``: how far R changes the state for which it was found."""

    def __init__(self, fmap, mirrors=(), shifts=None, distance: float = 0.0):
        self.fmap, self.mirrors, self.shifts = fmap, tuple(mirrors), dict(shifts or {})
        self.distance = distance

    def __call__(self, x):
        for axis in self.mirrors:
            x = self.fmap.reflect(x, axis, same_boundaries=len(self.mirrors) < 2)
        for axis, a in self.shifts.items():
            if a:
                x = self.fmap.shift(x, a, axis)
        return x

    def __repr__(self):
        does = [f"mirror {'xyz'[a]}" for a in self.mirrors]
        does += [f"shift {'xyz'[axis]} by {a:g} cells" for axis, a in self.shifts.items() if a]
        return f"Symmetry({', '.join(does)})"


def _varying_size(fmap, x) -> float:
    """|x| without the mean of every population over the cells: 0 for a uniform state."""
    if isinstance(fmap, _RefinedFlowMap):
        parts = [x[p.slice].reshape(-1, p.columns) for p in fmap._parts]
    else:
        parts = [p.reshape(-1, fmap._full[f].shape[-1])
                 for f, p in zip(fmap.fields, _np.split(x, _np.cumsum(fmap._sizes)[:-1]))]
    rest = sum(float(((p - p.mean(axis=0)) ** 2).sum()) for p in parts)
    return float(_np.sqrt(rest)) or float(_np.linalg.norm(x))


def _periodic_axes(fmap, x):
    """The axes along which states can be shifted, and the number of cells along each."""
    out = {}
    for axis in range(fmap._geometry.ndim):
        try:
            fmap.shift(x, 1, axis)
            out[axis] = fmap._geometry.shape[axis]
        except ValueError:
            pass
    return out


def _half_shifts(axes):
    """No shift, and the shifts by half the length of every choice of the periodic axes."""
    return [{a: axes[a] / 2 for a in some}
            for k in range(len(axes) + 1) for some in _itertools.combinations(axes, k)]


def _best_shift(fmap, x, y, axes):
    """The shifts a (cells, one per axis of ``axes``) for which S(a) y is closest to x: the largest
    value of sum_s x(s) y(s + a), from the Fourier modes along these axes."""
    along, n = tuple(axes), list(axes.values())
    spectrum = 0.0

    def add(values):
        nonlocal spectrum
        other = tuple(a for a in range(values[0].ndim) if a not in along)
        X, Y = (_np.fft.fftn(v, axes=along) for v in values)
        spectrum = spectrum + (X.conj() * Y).sum(axis=other)
    fields = []
    fmap._per_field(x, lambda p, f: fields.append(p) or p)
    fmap._per_field(y, lambda p, f: add((fields.pop(0), p)) or p)
    spectrum[(0,) * len(n)] = 0  # the mean does not depend on a
    waves = 2 * _np.pi * _np.array(_np.meshgrid(*[_np.fft.fftfreq(m) for m in n], indexing="ij")).reshape(len(n), -1)
    on_cells = _np.fft.ifftn(spectrum).real
    start = _np.unravel_index(int(on_cells.argmax()), on_cells.shape)
    best = _np.array(start, dtype=float)
    for _ in range(20):  # Newton's method for the largest value, from the best whole cell
        terms = spectrum.ravel() * _np.exp(1j * (best @ waves))
        slope, curvature = -(waves * terms.imag).sum(axis=1), -(waves * terms.real) @ waves.T
        step = _np.linalg.lstsq(curvature, slope, rcond=1e-10)[0]
        best -= _np.clip(step, -0.5, 0.5)
        if abs(step).max() < 1e-12:
            break
    value = lambda a: float((spectrum.ravel() * _np.exp(1j * (a @ waves))).real.sum())
    if value(_np.zeros(len(n))) >= value(best) * (1 - 1e-12):  # no shift is better: a uniform direction
        return dict.fromkeys(axes, 0.0)
    best %= n
    nearest = _np.round(2 * best) / 2  # a mirror plane on or between two cells
    return {a: float(v) for a, v in zip(axes, _np.where(abs(best - nearest) < 1e-6, nearest, best) % n)}


def find_symmetries(fmap, x, tol=1e-6):
    """The symmetries of the state x, most exact first: a list of :class:`Symmetry`.

    Every combination of mirrors of the axes is tried, each with the shift along the periodic axes
    that brings the mirrored state closest to x, and the shifts by half the length of periodic axes.
    One is listed if |R x - x| is below ``tol`` times |x| (x without its mean over the cells), and if
    it is a symmetry of the flow too: one step from a mirrored state is the mirrored step. On a
    refined grid only shifts by 0 and by half the length are tried. Symmetries that change the sign of a
    scalar (hot and cold exchanged in convection) are not among them. The solver is left at the state x.

    Example: a solution that was found without symmetries, converged again with them::

        R = ecs.find_symmetries(fmap, eq.x)
        eq = ecs.newton(fmap, eq.x, steps, symmetry=R[:2])
    """
    x = _np.asarray(_host(x), dtype=float)
    size, axes = _varying_size(fmap, x), _periodic_axes(fmap, x)
    halves = _half_shifts(axes)
    noise = x + 1e-3 * size / _np.sqrt(x.size) * _np.random.default_rng(0).standard_normal(x.size)
    after = fmap(noise, 1)
    found = []
    for k in range(fmap._geometry.ndim + 1):
        for mirrors in _itertools.combinations(range(fmap._geometry.ndim), k):
            try:
                y = Symmetry(fmap, mirrors)(x)
            except ValueError:  # the geometry has no such symmetry
                continue
            # along a mirrored axis any shift gives R R = 1, along the others only half the length
            free = {} if isinstance(fmap, _RefinedFlowMap) else {a: n for a, n in axes.items() if a in mirrors}
            for a in halves if mirrors else halves[1:]:
                if free and any(b in free for b in a):
                    continue
                if free:
                    a = {**a, **_best_shift(fmap, x, Symmetry(fmap, (), a)(y), free)}
                R = Symmetry(fmap, mirrors, a)
                R.distance = float(_np.linalg.norm(R(x) - x)) / size
                # the flow: with whole cells, a shift by a part of a cell is exact for smooth states only
                whole = Symmetry(fmap, mirrors, {b: round(v) for b, v in a.items()})
                if R.distance < tol and _np.linalg.norm(fmap(whole(noise), 1) - whole(after)) < 1e-9 * _np.linalg.norm(x):
                    found.append(R)
    fmap.set_state(x)
    return sorted(found, key=lambda R: R.distance)


def symmetry_distance(fmap, x, y) -> float:
    """How far the states x and y of ``fmap`` are apart: |R y - x| / |x| (x without its mean over the cells) for the
    mirrors and shifts R that bring y closest to x: about 0 if y is a copy of x, so no new solution.
    On a refined grid only shifts by 0 and by half the length are tried."""
    x, y = (_np.asarray(_host(v), dtype=float) for v in (x, y))
    axes, best = _periodic_axes(fmap, x), _np.inf
    for k in range(fmap._geometry.ndim + 1):
        for mirrors in _itertools.combinations(range(fmap._geometry.ndim), k):
            try:
                z = Symmetry(fmap, mirrors)(y)
            except ValueError:
                continue
            refined = isinstance(fmap, _RefinedFlowMap)
            for a in _half_shifts(axes) if refined or not axes else [_best_shift(fmap, x, z, axes)]:
                best = min(best, float(_np.linalg.norm(Symmetry(fmap, (), a)(z) - x)))
    return best / _varying_size(fmap, x)


# ----------------------------------------------------------------------
# Bifurcations along a branch, and the step to the new branch
# ----------------------------------------------------------------------
@dataclass
class Bifurcation:
    """A bifurcation on a branch, found by :func:`bifurcations`.

    kind: ``"fold"`` (the branch turns back in the parameter), ``"pitchfork"`` (a steady mode that breaks
    a symmetry of the state), ``"transcritical"`` (a steady mode that breaks none), ``"hopf"`` (a pair
    of complex modes: a periodic orbit begins; on a branch of periodic orbits an orbit with a second
    period) or ``"steady"`` (a steady mode, and no flow map to look for the symmetries)."""
    kind: str
    mu: float                    # the parameter there
    x: _np.ndarray               # the state there
    mode: _np.ndarray            # the critical mode, |mode| = 1; fold: the direction of the branch
    growth_rate: complex         # of the mode at mu, per time step: real part about 0
    bracket: tuple               # the parameters of the two points around it
    steps: float                 # time of the flow map (orbits: their period)
    period: float | None = None  # hopf: 2 pi / |Im growth_rate|, in time steps
    shift: float | None = None   # travelling waves: the shift at mu


def _overlaps(V, v):
    """|<v_i, v>| of the columns v_i of V with v."""
    return abs(V.conj().T @ v) / _np.maximum(_np.linalg.norm(V, axis=0) * _np.linalg.norm(v), 1e-300)


def _rate_before(stability, mode):
    """Growth rate that the modes of ``stability`` give for ``mode`` of a neighbouring point: the mean
    over those that overlap with it, weighted with the overlap squared. None if nearly none does."""
    w = _overlaps(stability.modes, mode) ** 2
    k = len(w)
    return None if w.sum() < 0.25 else complex((w * stability.growth_rate[:k]).sum() / w.sum())


def _crossings(p, q, steps):
    """Modes whose growth rate changes its sign between the points p and q of a branch:
    [(rate at p, rate at q, mode at q)]; a pair of complex modes, or equal real modes, once."""
    found = []
    for k in range(q.stability.modes.shape[1]):
        rate, mode = complex(q.stability.growth_rate[k]), q.stability.modes[:, k]
        if rate.imag < 0 or q.stability.residual[k] > 1e-3:
            continue
        before = _rate_before(p.stability, mode)
        if before is None or before.real * rate.real >= 0:
            continue
        if max(abs(before.real), abs(rate.real)) * steps < 1e-6:  # neutral: a shift, the phase of an orbit
            continue
        if any(abs(rate - r) * steps < 1e-4 for _, r, _ in found):
            continue
        found.append((before, rate, mode))
    return found


def _between(p, q, f):
    """State, parameter, period and shift at the fraction f of the way from point p to q."""
    line = lambda a, b: None if a is None else a + f * (b - a)
    return line(p.x, q.x), line(p.mu, q.mu), line(p.period, q.period), line(p.shift, q.shift)


def _steady_kind(fmap, x, mode):
    """"pitchfork" if the real mode breaks a symmetry of x, else "transcritical"."""
    if not hasattr(fmap, "_geometry"):
        return "steady"
    size = _np.linalg.norm(mode)
    symmetries = find_symmetries(fmap, x)
    for axis, n in _periodic_axes(fmap, x).items():  # x uniform along an axis: any shift is a symmetry
        if _np.linalg.norm(fmap.shift(x, 1, axis) - x) < 1e-6 * _varying_size(fmap, x):
            symmetries += [Symmetry(fmap, (), {axis: n / k}) for k in (2, 3)]
    broken = any(_np.linalg.norm(R(mode) - mode) > 1e-3 * size for R in symmetries)
    return "pitchfork" if broken else "transcritical"


def _refine_crossing(branch, p, q, crossing, tol, max_iter):
    """Points between p and q until the parameter of the crossing is known to ``tol``."""
    before, rate, mode = crossing
    ends = [(p, before), (q, rate)]
    f = before.real / (before.real - rate.real)
    mu_last = None
    for _ in range(max_iter):
        (a, ra), (b, rb) = ends
        x, mu, T, s = _between(a, b, f)
        if mu_last is not None and abs(mu - mu_last) <= tol * abs(mu):
            break
        mu_last = mu
        new = branch.solve(x, mu, branch.steps if T is None else T, 0.0 if s is None else s, None, [mode])
        if new is None or new.stability is None:
            logger.warning(f"bifurcations: Newton failed at mu = {mu:.6g}; the place is that of the line "
                           "between the neighbouring points")
            break
        w = _overlaps(new.stability.modes, mode)
        k = int(w.argmax())
        if w[k] < 0.5:  # equal modes turn in their plane: the one with the nearest rate
            line = ra + f * (rb - ra)
            k = int(abs(new.stability.growth_rate[:len(w)] - line).argmin())
        r, mode = complex(new.stability.growth_rate[k]), new.stability.modes[:, k]
        side = 0 if r.real * ra.real > 0 else 1
        ends[side] = (new, r)
        (_, ra), (_, rb) = ends
        f = min(max(ra.real / (ra.real - rb.real), 0.0), 1.0)
    return ends, f, mode


def _parabola(points, mu_ref):
    """The turning point of the parabola mu(s) through three points of a branch, s their distance along
    it: (x, mu, period, shift, dx/ds)."""
    d = [_np.hypot(_np.linalg.norm(b.x - a.x) / max(_np.linalg.norm(a.x), 1e-12),
                   (b.mu - a.mu) / max(abs(b.mu), abs(mu_ref))) for a, b in zip(points, points[1:])]
    s = _np.array([0.0, d[0], d[0] + d[1]])
    c = _np.polyfit(s, [p.mu for p in points], 2)
    at = -c[1] / (2 * c[0])
    weight = lambda t: [_np.prod([(t - s[j]) / (s[i] - s[j]) for j in range(3) if j != i]) for i in range(3)]
    slope = [sum(_np.prod([(at - s[m]) for m in range(3) if m not in (i, j)]) for j in range(3) if j != i)
             / _np.prod([s[i] - s[j] for j in range(3) if j != i]) for i in range(3)]
    mix = lambda w, v: None if v[0] is None else sum(a * b for a, b in zip(w, v))
    w = weight(at)
    return (mix(w, [p.x for p in points]), float(_np.polyval(c, at)), mix(w, [p.period for p in points]),
            mix(w, [p.shift for p in points]), mix(slope, [p.x for p in points]), at, s)


def _refine_fold(branch, points, tol, max_iter):
    """Points beside the turning point until its parameter is known to ``tol``; the three nearest."""
    mu_last = None
    for _ in range(max_iter):
        x, mu, T, a, _, at, s = _parabola(points, branch.mu_ref)
        if mu_last is not None and abs(mu - mu_last) <= tol * abs(mu):
            break
        mu_last = mu
        new = branch.solve(x, mu, branch.steps if T is None else T, 0.0 if a is None else a,
                           _secant(points[0], points[2], x, branch.mu_ref))
        if new is None:
            logger.warning(f"bifurcations: Newton failed at the fold near mu = {mu:.6g}; its place is that "
                           "of the parabola through three points")
            break
        four = points[:1] + ([new, points[1]] if at < s[1] else [points[1], new]) + points[2:]
        turn = [(four[1].mu - four[0].mu) * (four[2].mu - four[1].mu) < 0,
                (four[2].mu - four[1].mu) * (four[3].mu - four[2].mu) < 0]
        if not any(turn) or _np.linalg.norm(new.x - points[1].x) < 1e-9 * _np.linalg.norm(new.x):
            break
        points = four[:3] if turn[0] else four[1:]
    return points


def bifurcations(branch, refine=True, tol=1e-4, max_iter=8) -> list:
    """Bifurcations along a branch of :func:`continuation`, a list of :class:`Bifurcation`.

    A fold is where the parameter turns back (``arclength=True``). The others are where the growth rate
    of a mode changes its sign, so the branch needs ``compute_stability=True``. A mode is followed from
    point to point by its shape, not by its place in the list. The stability must contain the critical
    mode at both points: give ``stability_kw`` enough ``nmodes`` and ``nconv``, or a ``symmetry`` that leaves
    only the modes looked for.

    refine: compute more points, each with Newton and Arnoldi, until the parameter of the bifurcation
    changes by less than ``tol`` times its value, at most ``max_iter``. False, or for a plain list of
    points: the straight line (fold: the parabola) between the points that are there.

    Growth rates of shifts and of the phase of an orbit are zero along the whole branch and are not
    reported; the smallest growth that counts is 1e-6 per flow map.

    Example::

        branch = ecs.continuation(fmap, set_ra, x0, 1600.0, 50.0, steps, mu_end=1900.0, compute_stability=True)
        for b in ecs.bifurcations(branch):
            print(b.kind, b.mu)
    """
    refine = refine and getattr(branch, "solve", None) is not None
    fmap, steps = getattr(branch, "fmap", None), getattr(branch, "steps", 1)
    mu_ref = getattr(branch, "mu_ref", 1.0)
    points, out, folds = list(branch), [], set()
    for i in range(1, len(points) - 1):
        three = points[i - 1:i + 2]
        if (three[1].mu - three[0].mu) * (three[2].mu - three[1].mu) >= 0:
            continue
        folds |= {i - 1, i}
        bracket = (three[0].mu, three[2].mu)
        if refine:
            three = _refine_fold(branch, three, tol, max_iter)
        x, mu, T, a, along, _, _ = _parabola(three, mu_ref)
        out.append((i - 0.5, Bifurcation("fold", mu, x, along / _np.linalg.norm(along), 0j, bracket,
                                         steps if T is None else T, shift=a)))
    for i, (p, q) in enumerate(zip(points, points[1:])):
        if p.stability is None or q.stability is None:
            continue
        T = steps if p.period is None else p.period
        crossings = _crossings(p, q, T)
        changed = [int((s.growth_rate.real * T > 1e-6).sum()) for s in (p.stability, q.stability)]
        if changed[0] != changed[1] and not crossings:
            logger.warning(f"bifurcations: {changed[0]} unstable modes at mu = {p.mu:.6g} and {changed[1]} at "
                           f"{q.mu:.6g}, but no mode that belongs to both: smaller steps of the branch, or "
                           "more nmodes in stability_kw")
        steady = [c for c in crossings if abs(c[1].imag) * T < 1e-3]
        if i in folds and steady:  # the mode of the fold itself is not a second bifurcation
            crossings.remove(steady[0])
        for c in crossings:
            ends, f, mode = ((p, c[0]), (q, c[1])), c[0].real / (c[0].real - c[1].real), c[2]
            if refine:
                ends, f, mode = _refine_crossing(branch, p, q, c, tol, max_iter)
            x, mu, period, a = _between(ends[0][0], ends[1][0], f)
            rate = ends[0][1] + f * (ends[1][1] - ends[0][1])
            real = abs(c[1].imag) * T < 1e-3
            mode = mode / _np.linalg.norm(mode)
            if real:  # real up to a factor
                mode = (mode * _np.exp(-1j * _np.angle(mode[abs(mode).argmax()]))).real
            kind = "hopf" if not real else "steady" if fmap is None else _steady_kind(fmap, x, mode)
            out.append((i, Bifurcation(kind, mu, x, mode, rate, (p.mu, q.mu), steps if period is None else period,
                                       None if real else 2 * _np.pi / abs(rate.imag), a)))
    if refine:  # leave the solver where the branch ended, as continuation() does
        branch.set_param(points[-1].mu)
        fmap.set_state(points[-1].x)
    return [b for _, b in sorted(out, key=lambda b: b[0])]


def switch_branch(fmap, set_param, bifurcation, steps=None, amplitude=1e-3, change=0.01, search_shift=None,
                  **newton_kw) -> BranchPoint:
    """First point of the branch that begins at a pitchfork, transcritical or Hopf bifurcation.

    The search starts at the state of the bifurcation plus a small step along its critical mode, as
    ``branch_guesses`` of DECS. Newton then keeps the size of this step and finds the parameter
    together with the state, so it cannot fall back to the old branch, and it does not matter to which side
    the new branch goes. The step is raised, at most doubled each time, until the parameter has changed by
    ``change`` times its value.

    fmap, set_param: as for :func:`continuation`. bifurcation: one of :func:`bifurcations`. steps: time of the flow map, default that of the
    bifurcation; at a Hopf bifurcation the period is found too, from ``bifurcation.period``.
    amplitude: the first step, relative to |x|; negative: to the other side, which for a pitchfork
    gives the mirrored solution. search_shift: the axis along which the new state travels, its shift is then
    found too (see :func:`newton`). Other keywords go to :func:`newton`; a ``symmetry`` that the mode
    keeps removes the free place of the new pattern along a periodic axis.

    Returns the :class:`BranchPoint`. Go on from it with :func:`continuation`, away from the bifurcation::

        p = ecs.switch_branch(fmap, set_ra, b)
        new = ecs.continuation(fmap, set_ra, p.x, p.mu, p.mu - b.mu, steps)
    """
    b = bifurcation
    if b.kind == "fold":
        raise ValueError("switch_branch: no other branch begins at a fold; continuation(..., arclength=True) "
                         "follows this one around it")
    hopf = b.kind == "hopf"
    if hopf and b.steps != int(b.steps):
        raise NotImplementedError("switch_branch: the branch is one of periodic orbits; the orbits with a second "
                                  "period that begin here are not searched")
    w = _onto(newton_kw.get("symmetry"), fmap)(_np.real(b.mode))
    if _np.linalg.norm(w) < 1e-3 * _np.linalg.norm(_np.real(b.mode)):
        raise ValueError("switch_branch: the critical mode breaks the symmetry given, the new branch does not have it")
    w = w / _np.linalg.norm(w)
    size, scale = float(_np.linalg.norm(b.x)), max(abs(b.mu), 1e-300)
    T, a = (b.period if hopf else b.steps if steps is None else steps), b.shift or 0.0
    last = None
    while abs(amplitude) < 0.5:
        if last is None:
            x, mu = b.x + amplitude * size * w, b.mu
        else:  # the change of the state grows with the step, that of the parameter with its square
            x, mu = b.x + factor * (last.x - b.x), b.mu + factor**2 * (last.mu - b.mu)
        r = newton(fmap, x, T, search_period=hopf, search_shift=search_shift, shift=a,
                   arclength=(set_param, mu, scale, w, 0.0), **newton_kw)
        logger.info(f"switch_branch: step {amplitude:.1e} |x|, mu = {r.param:.6g}, residual {r.residual:.2e}, "
                    f"{'converged' if r.success else 'failed'}")
        if not r.success:
            if last is not None:
                logger.warning(f"switch_branch: Newton failed for the step {amplitude:.1e} |x|; the point returned is at "
                               f"mu = {last.mu:.6g}, closer to the bifurcation than asked for")
            break
        last = BranchPoint(r.param, r.x, r.residual, r.period, r.shift)
        T, a = (r.period if hopf else T), r.shift or 0.0
        done = abs(last.mu - b.mu) / (change * scale)
        if done >= 1:
            break
        factor = min(2.0, (1.2 / max(done, 1e-300)) ** 0.5)
        amplitude *= factor
    if last is None:
        raise RuntimeError(f"switch_branch: Newton failed beside the bifurcation at mu = {b.mu:.6g}, residual "
                           f"{r.residual:.2e}; try another amplitude")
    set_param(last.mu)
    fmap.set_state(last.x)
    return last

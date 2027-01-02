"""Physical units: give metres, seconds and kilograms; get results in SI.

:class:`Solver` works in lattice units (cell size 1, time step 1, density 1).
This module puts a front end over it::

    import lattiflow as lf

    # water between two plates 1 mm apart, 4 mm long, about 1 cm/s
    sim = lf.Simulation(size=(4e-3, 1e-3), ref_length=1e-3, cells=32,
                        ref_velocity=0.01, viscosity=1e-6, density=1000.0,
                        periodic=(True, False))
    sim.set_body_force(pressure_gradient=(80.0, 0.0))    # Pa/m
    sim.run(time=2.0)                                     # seconds
    u = sim.velocity()                                    # m/s

- :class:`Units` holds the conversion (cell size, time step, density) and
  checks the lattice velocity and the relaxation time.
- :class:`Simulation` builds a :class:`Solver` and wraps, in physical
  units: the boundaries on the faces of the box, body forces, the initial
  velocity, resting, moving and spring-mounted bodies, porous zones, two
  fluids that do not mix, scalars, ``run`` and the velocity, pressure,
  density, scalar, phase and force getters.

A refined grid is the same set-up plus ``refine=[(lower, upper, level), ...]``
(boxes in metres), or ``refine="adaptive"`` for levels that follow the flow.

Not covered: exact coherent structures (:mod:`lattiflow.ecs`). They take
``Simulation.solver``, the ordinary :class:`Solver`, in lattice units;
``Simulation.units`` converts the values.
Guide: docs/units-guide.md; derivation: docs/lbm-guide.md section 6.
"""

from __future__ import annotations

import inspect as _inspect
import math as _math
import os as _os
import types as _types
import warnings as _warnings

import numpy as _np

from . import (_OPEN_KINDS, _SCALAR_BCS, Solver, VtkSeries, _copied, _drop_timed, _LevelGrid, _reset_timed,
               _rotation_vector, _set_boundary, _set_timed, _vtk_args, load_stl)
from . import combinations as _combinations
from .particles import Particles
from . import post as _post
from .reactions import _Formula, record

__all__ = ["Units", "Simulation", "UnitsWarning"]

_CS2 = 1.0 / 3.0  # speed of sound squared, lattice units

# quantity -> exponents (dx, dt, rho0) of the factor: physical = lattice * factor
_QUANTITIES = {
    "length": (1, 0, 0),              # m
    "time": (0, 1, 0),                # s
    "velocity": (1, -1, 0),           # m/s
    "acceleration": (1, -2, 0),       # m/s^2
    "viscosity": (2, -1, 0),          # m^2/s (kinematic)
    "density": (0, 0, 1),             # kg/m^3
    "pressure": (2, -2, 1),           # Pa
    "force_density": (1, -2, 1),      # N/m^3 (force per volume; also a pressure gradient, Pa/m)
    "force": (4, -2, 1),              # N (3D)
    "force_per_length": (3, -2, 1),   # N/m (2D: force per metre of depth)
}


# the same for the fields that the reductions, the derivatives and the files of Simulation take by name
_FIELD_UNITS = {
    **{k: _QUANTITIES[k] for k in ("velocity", "pressure", "density", "viscosity")},
    "phase": (0, 0, 0),
    "vorticity": (0, -1, 0), "strain_rate": (0, -1, 0),                          # 1/s
    "liutex": (0, -1, 0), "liutex_magnitude": (0, -1, 0),                        # 1/s
    "q_criterion": (0, -2, 0), "lambda2": (0, -2, 0),                            # 1/s^2
    "enstrophy_density": (0, -2, 0),                                             # 1/s^2
    "delta_criterion": (0, -6, 0),                                               # 1/s^6
    "omega_criterion": (0, 0, 0), "liutex_omega": (0, 0, 0),
    "stream_function": (2, -1, 0),                                               # m^2/s
    "wall_shear_stress": (2, -2, 1),                                             # Pa
    "kinetic_energy_density": (2, -2, 0), "reynolds_stress": (2, -2, 0),         # m^2/s^2
    "dissipation": (2, -3, 0), "buoyancy_flux": (2, -3, 0),                      # m^2/s^3
    "thermal_dissipation": (0, -1, 0),                                           # (unit of the scalar)^2/s
}

# names of the flow fields in Simulation.__getitem__, and the methods that return them
_FIELDS = {"u": "velocity", "p": "pressure", "rho": "density"}

_VTK_FIELDS = ("velocity", "pressure", "cell_id", "scalar")   # default of the files

_USE_GRAVITY = ("with two fluids (add_phase_field) a uniform body force is the same per volume in both: "
                "for an acceleration, which acts as density * acceleration in each fluid, use "
                "set_gravity; for a force per volume use set_body_force(pressure_gradient=...)")
_GRAIN_GRAVITY = ("particles with a weight (add_particles) need the gravity itself: call set_gravity and give expansion= "
                  "to add_scalar in place of buoyancy=")
_FLUID_FACES = "two fluids (add_phase_field) need walls or periodic faces, not '{}' on face {}"
_FLUID_FOLLOW = ("set_adaptive_refinement(): with two fluids (add_phase_field) the finest level lies "
                 "around the interface; vorticity has no effect then, leave it out (scalars too)")


class UnitsWarning(UserWarning):
    """A lattice velocity or relaxation time outside the comfortable range."""


class Units:
    """Conversion between physical (SI) and lattice units.

    The values that are given are checked (:meth:`check`). Most users start
    from the flow instead: :meth:`from_flow`.

    Parameters
    ----------
    dx : float
        Cell size (m).
    dt : float
        Time step (s).
    rho0 : float
        Density of the fluid (kg/m³); lattice density 1.
    viscosity : float, optional
        Kinematic viscosity (m²/s). Needed for :attr:`lattice_viscosity`,
        :attr:`tau` and :attr:`reynolds`.
    velocity : float, optional
        Reference velocity (m/s), a typical or the largest speed of the flow.
        Needed for :attr:`lattice_velocity`, :attr:`mach` and :attr:`reynolds`.
    length : float, optional
        Reference length (m). Needed for :attr:`reynolds`.
    """

    #: lattice velocity: a warning above ``U_WARN``, an error above ``U_MAX``
    U_WARN, U_MAX = 0.1, 0.3
    #: relaxation time: a warning below ``TAU_WARN`` or above ``TAU_LARGE``
    #: (one limit for all collision models, docs/lbm-guide.md section 6.2)
    TAU_WARN, TAU_LARGE = 0.51, 2.0

    def __init__(self, dx: float, dt: float, rho0: float, viscosity: float | None = None,
                 velocity: float | None = None, length: float | None = None):
        self.dx, self.dt, self.rho0 = float(dx), float(dt), float(rho0)
        if not (self.dx > 0 and self.dt > 0 and self.rho0 > 0):
            raise ValueError("dx (m), dt (s) and rho0 (kg/m^3) must be positive")
        self.viscosity = None if viscosity is None else float(viscosity)
        self.velocity = None if velocity is None else float(velocity)
        self.length = None if length is None else float(length)
        self.check()

    @classmethod
    def from_flow(cls, length: float, cells: float, velocity: float, viscosity: float,
                  density: float, lattice_velocity: float = 0.05) -> "Units":
        """Units from the flow (the recipe of docs/lbm-guide.md section 6.2).

        Parameters
        ----------
        length : float
            Reference length (m), e.g. a channel height or a diameter.
        cells : float
            Number of cells across ``length``; ``dx = length / cells``.
        velocity : float
            Reference velocity (m/s), a typical or the largest speed.
        viscosity : float
            Kinematic viscosity (m²/s).
        density : float
            Density of the fluid (kg/m³).
        lattice_velocity : float
            ``velocity`` in lattice units (no unit), default 0.05. It fixes
            the time step, ``dt = lattice_velocity dx / velocity``. Smaller
            is more accurate and needs more steps.
        """
        if not (length > 0 and cells > 0 and velocity > 0 and lattice_velocity > 0):
            raise ValueError("length, cells, velocity and lattice_velocity must be positive")
        dx = float(length) / float(cells)
        return cls(dx, float(lattice_velocity) * dx / float(velocity), density,
                   viscosity=viscosity, velocity=velocity, length=length)

    # ---- numbers of the flow ------------------------------------------------
    def _need(self, name, what):
        v = getattr(self, name)
        if v is None:
            raise ValueError(f"{what} needs {name}: pass {name}= to Units")
        return v

    @property
    def lattice_velocity(self) -> float:
        """Reference velocity in lattice units, ``velocity dt / dx``."""
        return self._need("velocity", "lattice_velocity") * self.dt / self.dx

    @property
    def lattice_viscosity(self) -> float:
        """Kinematic viscosity in lattice units, ``viscosity dt / dx²``."""
        return self._need("viscosity", "lattice_viscosity") * self.dt / self.dx ** 2

    @property
    def tau(self) -> float:
        """Relaxation time, ``1/2 + 3 lattice_viscosity`` (the ``tau`` of :class:`Solver`)."""
        return 0.5 + self.lattice_viscosity / _CS2

    @property
    def mach(self) -> float:
        """Lattice Mach number, ``lattice_velocity / c_s`` with ``c_s = 1/sqrt(3)``."""
        return self.lattice_velocity / _math.sqrt(_CS2)

    @property
    def reynolds(self) -> float:
        """Reynolds number ``velocity length / viscosity``."""
        return (self._need("velocity", "reynolds") * self._need("length", "reynolds")
                / self._need("viscosity", "reynolds"))

    # ---- conversion ---------------------------------------------------------
    def factor(self, quantity: str) -> float:
        """Physical value of one lattice unit of ``quantity``.

        quantity: "length" (m), "time" (s), "velocity" (m/s), "acceleration"
        (m/s²), "viscosity" (m²/s), "density" (kg/m³), "pressure" (Pa),
        "force_density" (N/m³, also a pressure gradient in Pa/m), "force" (N,
        3D) or "force_per_length" (N/m, the force on a body in 2D).
        """
        if quantity not in _QUANTITIES:
            raise ValueError(f"unknown quantity '{quantity}' (use one of {sorted(_QUANTITIES)})")
        a, b, c = _QUANTITIES[quantity]
        return self.dx ** a * self.dt ** b * self.rho0 ** c

    def to_physical(self, value, quantity: str):
        """Lattice ``value`` (number or array) of ``quantity`` in SI units
        (the names and units of :meth:`factor`). Pressure: ``value`` is the
        lattice pressure difference ``(rho - 1) / 3``; from a lattice density
        use :meth:`pressure`."""
        return _np.asarray(value, dtype=_np.float64) * self.factor(quantity)

    def to_lattice(self, value, quantity: str):
        """SI ``value`` (number or array) of ``quantity`` in lattice units
        (the names and units of :meth:`factor`)."""
        return _np.asarray(value, dtype=_np.float64) / self.factor(quantity)

    def pressure(self, lattice_density):
        """Pressure difference ``p - p0`` (Pa) from the lattice density:
        ``rho0 c_s² (lattice_density - 1) dx² / dt²``; p0 is the pressure at
        lattice density 1."""
        return (_np.asarray(lattice_density, dtype=_np.float64) - 1.0) * (
            _CS2 * self.factor("pressure"))

    def lattice_density(self, pressure):
        """Lattice density that gives the pressure difference ``pressure``
        (Pa, relative to p0); the inverse of :meth:`pressure`."""
        return 1.0 + _np.asarray(pressure, dtype=_np.float64) / (_CS2 * self.factor("pressure"))

    def steps(self, time: float) -> int:
        """Number of time steps nearest to ``time`` (s)."""
        return int(round(float(time) / self.dt))

    # ---- limits ---------------------------------------------------------------
    def check(self) -> None:
        """Check the lattice velocity and the relaxation time (those that are known).

        Lattice velocity above 0.3: ``ValueError``; above 0.1:
        :class:`UnitsWarning` (the compressibility error grows like its
        square). Relaxation time ``tau <= 0.5``: ``ValueError``; below 0.51
        (unstable unless the flow is well resolved) or above 2 (bounce-back
        walls move, accuracy falls): :class:`UnitsWarning`.
        """
        if self.velocity is not None:
            u = abs(self.lattice_velocity) * (1 - 1e-12)  # a limit itself passes, also when rounded up
            if u > self.U_MAX:
                raise ValueError(
                    f"lattice velocity {u:.3g} is above {self.U_MAX} (Mach {u * 3 ** 0.5:.2f}): "
                    f"the run would be unstable. Lower lattice_velocity (0.05 is a good value), "
                    f"that is, use a time step {u / 0.05:.3g} times smaller.")
            if u > self.U_WARN:
                _warnings.warn(
                    f"lattice velocity {u:.3g} is above {self.U_WARN}: the compressibility "
                    f"error grows like its square. Lower lattice_velocity (0.05 is a good "
                    f"value) unless speed matters more than accuracy.", UnitsWarning, stacklevel=3)
        if self.viscosity is not None:
            tau = self.tau
            if not tau > 0.5:
                raise ValueError("the viscosity must be positive (relaxation time tau > 0.5)")
            if tau < self.TAU_WARN:
                _warnings.warn(
                    f"relaxation time tau = {tau:.5g} is closer to 0.5 than {self.TAU_WARN}: "
                    f"the run can become unstable. Use more cells or a higher lattice_velocity "
                    f"(both raise tau), or a collision model made for this (collision='hrr', "
                    f"or smagorinsky=0.17).", UnitsWarning, stacklevel=3)
            elif tau > self.TAU_LARGE:
                _warnings.warn(
                    f"relaxation time tau = {tau:.4g} is above {self.TAU_LARGE:g}: the result "
                    f"loses accuracy and BGK walls move. Lower lattice_velocity or use fewer "
                    f"cells (both lower tau).", UnitsWarning, stacklevel=3)

    def __repr__(self) -> str:
        s = f"Units(dx={self.dx:.6g} m, dt={self.dt:.6g} s, rho0={self.rho0:.6g} kg/m^3"
        if self.viscosity is not None:
            s += f", tau={self.tau:.6g}"
        if self.velocity is not None:
            s += f", lattice velocity={self.lattice_velocity:.4g} (Mach {self.mach:.3g})"
            if self.viscosity is not None and self.length is not None:
                s += f", Re={self.reynolds:.6g}"
        return s + ")"


_FACES = ("x-", "x+", "y-", "y+", "z-", "z+")
_FREE_SLIP = ("free_slip", "symmetry", "stress_free")  # the kind and its other names


def _interpolate(values, pts):
    """Linear interpolation of an array on the level-0 cells at the cell coordinates ``pts``."""
    low, part = [], []
    for q, n in zip(pts, values.shape):
        q = _np.clip(_np.asarray(q) - 0.5, 0, n - 1)
        i = _np.minimum(q.astype(int), max(n - 2, 0))
        low.append(i), part.append(q - i)
    out = 0.0
    for corner in _np.ndindex(*(min(2, n) for n in values.shape)):
        w = 1.0
        for c, f in zip(corner, part):
            w = w * (f if c else 1 - f)
        out = out + w * values[tuple(i + c for i, c in zip(low, corner))]
    return out


def _faces(shape, scale, offset, fluid, dim):
    """Middle, normal into the fluid and area of the faces of a shape: triangles, in 2D the sides of a polygon."""
    if dim == 2:
        p = _np.asarray(shape, dtype=_np.float64) * scale + offset
        p = p[:-1] if _np.array_equal(p[0], p[-1]) else p
        q = _np.roll(p, -1, axis=0)
        n = _np.stack([(q - p)[:, 1], (p - q)[:, 0]], axis=1)       # outside, for points counter-clockwise
        middle, turn = (p + q) / 2, _np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1])
    else:
        mesh = load_stl(shape) if isinstance(shape, (str, _os.PathLike)) else shape
        v, t = mesh if isinstance(mesh, tuple) else (mesh.vertices, mesh.triangles)
        a, b, c = _np.moveaxis((_np.asarray(v, dtype=_np.float64) * scale + offset)[_np.asarray(t)], 1, 0)
        n = _np.cross(b - a, c - a) / 2
        middle, turn = (a + b + c) / 3, _np.sum((a - a.mean(axis=0)) * n)
    area = _np.linalg.norm(n, axis=1)
    side = 1 if (turn > 0) == (fluid == "outside") else -1
    return middle, side * n / _np.where(area > 0, area, 1)[:, None], area


# ---- start pressure of two fluids -----------------------------------------------
def _open_faces(fluid, periodic):
    """Per axis: whether fluid can go from each cell to the next one."""
    faces = []
    for a, per in enumerate(periodic):
        f = fluid & _np.roll(fluid, -1, a)
        if not per:
            f[(slice(None),) * a + (-1,)] = False
        faces.append(f)
    return faces


def _net_outflow(flux):
    """Sum of what leaves each cell; ``flux[a]``: from each cell to the next one along axis a."""
    return sum(f - _np.roll(f, 1, a) for a, f in enumerate(flux))


def _balancing_pressure(rho, force, faces, periodic):
    """Pressure p that makes ``(force - grad p) / rho``, the first acceleration of a fluid
    at rest, free of divergence, with no flow through the closed ``faces``. ``force[a]``
    (per volume) lies on the faces towards the next cell along axis a.

    Conjugate gradients. The preconditioner scales with sqrt(rho) on both sides of the
    equation for a constant density, which is solved by FFT: 7 to 35 steps at density
    ratios from 10 to 1000, against hundreds without the scaling."""
    axes = tuple(range(rho.ndim))
    mobility = [f * 2 / (rho + _np.roll(rho, -1, a)) for a, f in enumerate(faces)]
    root = _np.sqrt(rho)
    # an axis that is not periodic: mirror the field, then nothing flows through its ends
    size = [n if per else 2 * n for n, per in zip(rho.shape, periodic)]
    k = sum(_np.meshgrid(*[2 - 2 * _np.cos(2 * _np.pi * _np.arange(n // 2 + 1 if a == axes[-1] else n) / n)
                           for a, n in enumerate(size)], indexing="ij", sparse=True))
    k.flat[0] = k.flat[1]  # the mean of p is free

    def precondition(r):
        r = root * r
        for a, per in enumerate(periodic):
            if not per:
                r = _np.concatenate([r, _np.flip(r, a)], a)
        r = _np.fft.irfftn(_np.fft.rfftn(r) / k, s=size, axes=axes)
        return root * r[tuple(map(slice, rho.shape))]

    p, d, rz = _np.zeros_like(rho), 0.0, 1.0
    r = -_net_outflow([m * f for m, f in zip(mobility, force)])
    stop = 1e-4 * _np.linalg.norm(r)
    for _ in range(200):
        if _np.linalg.norm(r) <= stop:
            break
        z = precondition(r)
        rz, before = (r * z).sum(), rz
        d = z + rz / before * d
        q = -_net_outflow([m * (_np.roll(d, -1, a) - d) for a, m in enumerate(mobility)])
        step = rz / (d * q).sum()
        p, r = p + step * d, r - step * q
    return p


class Simulation:
    """A flow in a box, set up and read in physical (SI) units.

    Parameters
    ----------
    x, y, z : (min, max)
        Extent of the fluid domain along each axis (m), e.g. ``x=(0, 0.2),
        y=(-0.025, 0.025)``. Without ``z`` the simulation is 2D. Positions
        (bodies, :meth:`coordinates`) are in these coordinates.
    size : (Lx, Ly) or (Lx, Ly, Lz)
        The other way to give the domain: its side lengths (m), with the
        corner at 0 on every axis. Give either ``size`` or ``x, y[, z]``.
    ref_length : float
        Reference length (m), e.g. a channel height or a body diameter: the
        length that ``cells`` resolves and that the Reynolds number uses.
        ``length`` is the older name of the same argument.
    cells : int
        Number of cells across ``ref_length``: the resolution. The cell size is
        ``ref_length / cells`` (m) and every side of ``size`` must be a whole
        number of cells.
    ref_velocity : float
        Reference velocity (m/s): a typical or the largest speed you expect.
        It fixes the time step; it does not drive the flow. ``velocity`` is the
        older name of the same argument.
    viscosity : float
        Kinematic viscosity (m²/s).
    density : float
        Density of the fluid (kg/m³), default 1. It scales pressures and
        forces; the velocity depends on it only with grains and free bodies.
    lattice_velocity : float
        ``ref_velocity`` in lattice units (no unit), default 0.05; see
        :meth:`Units.from_flow`.
    periodic : sequence of bool, optional
        For each axis, whether the flow leaving one side enters at the other.
        Default: every axis periodic. The two faces of a non-periodic axis are
        resting walls until :meth:`set_boundary` changes them.
    refine : list of (lower, upper, level) or "adaptive", optional
        Grid refinement, the one extra input of a refined run: boxes with
        their ``lower`` and ``upper`` corners in metres, in the coordinates
        of the domain, and the level wanted inside. Level 1 halves the cell
        size, level 2 halves it again, and so on; each level also halves its
        time step, so the viscosity and the velocities are the same
        everywhere. ``cells`` then counts the cells of the coarsest level
        (level 0) across ``ref_length``. The grid is made of blocks of 16 coarse
        cells per edge and every block that a box touches is refined, so the
        refined region is the box rounded outwards to blocks; ``print(sim)``
        shows the region of each level. ``refine="adaptive"`` gives no boxes:
        the finer levels follow the flow during the run, as after ``refine=[]``
        and :meth:`set_adaptive_refinement` with its defaults. Without
        ``refine`` (default) the grid is uniform. Everything else is given as
        on a uniform grid;
        :meth:`velocity` and the other fields come on the uniform grid of the
        finest level. docs/user-guide/grid-refinement.md lists the calls
        that a refined grid does not have yet (they raise an error that says
        so).
    background_velocity : function or sequence of float, optional
        A steady flow U that the simulation starts from and that a force
        keeps from being smoothed by viscosity, e.g. a shear layer
        ``lambda x, z: (np.tanh(z), 0.0)``: a function of position (m), given
        arrays, that returns the velocity components (m/s); or one vector.
        The solver still computes the total velocity. The force is
        ``-viscosity`` times the Laplacian of U, so U must be a steady
        solution otherwise (a parallel flow is), be smooth, and repeat along
        periodic axes. A moving wall must be given its speed by
        :meth:`set_boundary`; an inlet and a sponge take U unless they are
        given another velocity. ``velocity(total=False)`` and
        ``set_velocity(..., total=False)`` count from U.
        With :meth:`set_stokes_drift` the force, the walls and the default
        target of a sponge take U as the Eulerian mean; the start,
        ``total=False`` and an inlet without ``velocity`` take it as the
        velocity that is solved. So start with
        ``set_velocity(lambda x, y, z: (u_s(z), v_s(z), 0 * z), total=False)``
        and give an inlet its velocity.
    **solver_options
        Passed to :class:`Solver` unchanged: ``device``, ``precision``,
        ``lattice``, ``collision``, ``trt_lambda``, ``smagorinsky``,
        ``hrr_sigma``, ``equilibrium`` ("corrected": D3Q19 on a regular grid),
        ``forcing`` ("first_order": a larger time step for steady flow,
        convection and salt fingers); with ``refine`` also ``block_size``.

    Attributes
    ----------
    units : Units
        The conversion in use.
    solver : Solver
        The underlying solver, in lattice units, for everything not wrapped
        here. Its grid has one extra layer of boundary cells on each side of
        a non-periodic axis: the lower corner of the domain is the corner of
        the first fluid cell, at lattice position ``origin``. With ``refine``
        it is the :class:`RefinedSolver` that ``Solver(..., refine=...)``
        returns, in level-0 lattice units.
    lower : tuple of float
        Position (m) of the domain's lower corner: the ``min`` of each axis.
    origin : tuple of int
        Lattice position of the domain's lower corner in ``solver``: 1 along
        a non-periodic axis, 0 along a periodic one. With ``refine`` a
        non-periodic axis has more boundary layers where the grid is filled
        up to whole blocks, and ``origin`` counts them.
    shape : tuple of int
        Number of fluid cells along each axis (without the boundary layers);
        with ``refine``, cells of the coarsest level.
    levels : int
        Number of refinement levels wanted: 1 without ``refine``.

    The front end checks the lattice velocity and the relaxation time when it
    is built (:meth:`Units.check`). Faces are named "x-", "x+", "y-", "y+",
    "z-", "z+". Boundaries sit half a cell outside the first fluid cell centre,
    exactly on the faces of ``size``.
    """

    def __init__(self, size=None, length: float = None, cells: int = None,
                 velocity: float = None, viscosity: float = None, density: float | None = None,
                 lattice_velocity: float = 0.05, periodic=None, *, x=None, y=None, z=None,
                 ref_length: float = None, ref_velocity: float = None,
                 refine=None, background_velocity=None, **solver_options):
        for new, a, old, b in (("ref_length", ref_length, "length", length),
                               ("ref_velocity", ref_velocity, "velocity", velocity)):
            if a is not None and b is not None:
                raise TypeError(f"give {new} or {old}, not both: they are the same argument")
        length = length if ref_length is None else ref_length
        velocity = velocity if ref_velocity is None else ref_velocity
        missing = [k for k, v in (("ref_length", length), ("cells", cells),
                                  ("ref_velocity", velocity), ("viscosity", viscosity))
                   if v is None]
        if missing:
            raise TypeError("Simulation needs " + ", ".join(missing))
        if (size is None) == (x is None and y is None and z is None):
            raise TypeError("give the domain either as x=(min, max), y=(min, max)[, z=(min, max)] "
                            "or as size=(Lx, Ly[, Lz]), in metres")
        if size is None:
            if x is None or y is None:
                raise TypeError("the domain needs x=(min, max) and y=(min, max); z is optional")
            extent = [tuple(float(v) for v in a) for a in (x, y, z) if a is not None]
            if any(len(a) != 2 or a[1] <= a[0] for a in extent):
                raise ValueError("x, y and z must each be (min, max) with max > min, in metres")
            self.lower = tuple(a[0] for a in extent)
            size = tuple(a[1] - a[0] for a in extent)
        else:
            size = tuple(float(s) for s in size)
            self.lower = (0.0,) * len(size)
        if len(size) not in (2, 3):
            raise ValueError("size must be (Lx, Ly) or (Lx, Ly, Lz), in metres")
        if "tau" in solver_options:
            raise TypeError("tau follows from the viscosity; give viscosity (m^2/s), not tau")
        periodic = (True,) * len(size) if periodic is None else tuple(bool(p) for p in periodic)
        if len(periodic) != len(size):
            raise ValueError(f"periodic needs one entry per axis ({len(size)})")
        self._density_given = density is not None
        self.units = Units.from_flow(length, cells, velocity, viscosity, 1.0 if density is None else density,
                                     lattice_velocity)
        n = [s / self.units.dx for s in size]
        if any(round(v) < 1 or abs(v - round(v)) > 1e-6 for v in n):
            near = ", ".join(f"{max(1, round(v)) * self.units.dx:.6g}" for v in n)
            raise ValueError(
                f"size {size} m is not a whole number of cells of {self.units.dx:.6g} m "
                f"(= ref_length / cells) on every axis. Nearest sizes: ({near}) m; or change cells.")
        self.shape = tuple(int(round(v)) for v in n)
        self.size, self.periodic = size, periodic
        self.origin = tuple(0 if p else 1 for p in periodic)
        adaptive = isinstance(refine, str)  # "adaptive": no boxes, and _adapt() below
        if adaptive and refine != "adaptive":
            raise ValueError('refine must be a list of boxes (lower, upper, level) or "adaptive", '
                             f"got {refine!r}")
        self._refined = refine is not None
        self.levels = 1
        self._shape_level = 0  # the largest max_level of add_geometry
        if self._refined:
            self._build_refined([] if adaptive else refine, solver_options)
        else:
            self.solver = Solver(tuple(s + 2 * o for s, o in zip(self.shape, self.origin)),
                                 tau=self.units.tau, **solver_options)
            self._pads = [(o, o) for o in self.origin]  # boundary layers below and above
        self._inner = tuple(slice(o, o + s) for s, o in zip(self.shape, self.origin))
        self._faces = {}       # face -> (boundary id, kind) where set_boundary was called
        self._flat_ice = set()  # the faces of add_ice()
        self._bodies = False
        self._zones = False    # add_geometry made a porous zone
        self._acceleration = False    # the uniform body force was given as an acceleration
        self._fluids = None    # add_phase_field: its arguments in SI units
        self._freezes = False  # add_ice
        self._phase_rest = False  # the start pressure of set_phase holds the fluids up
        # refined grid: the arguments of set_adaptive_refinement, add_phase_field and set_phase; what
        # counts in cells of the finest level is made again when a later call changes that level
        self._following = self._fluids_given = self._phase_given = None
        self._profiled = set()  # faces that were an inlet with a profile
        self._stressed = set()  # faces with a wind stress that take the edges from the walls
        self._slips = set()    # free-slip faces without wind stress: they leave edges to open faces
        self._springs = []     # bodies that the flow moves: on a spring or free
        self._free = False     # a free body (density=)
        self._moving = set()   # bodies and porous shapes that can change their place
        self._surfaces = {}    # shapes at rest: (shape, scale, offset, fluid) for surface_shear_stress
        self._openings = []    # ids of add_opening
        self._buoyancy = None      # the first buoyancy= vector of add_scalar
        self._background = {}      # scalar index -> background_gradient of add_scalar
        self._names = []           # the name of each scalar, None without one
        self._sources = {}         # scalar index -> the source set, in words (for print)
        self._gravity_set = False  # set_gravity was called
        self._wall = None      # id shared by the faces left as resting walls
        self._flow = None      # background_velocity as a function of position, or None
        self._hold = False     # the background needs a force (_hold_force)
        self._drift = None     # set_stokes_drift: (u_s, v_s) in lattice units at the solver's z
        self._coriolis = None  # f of set_rotation (1/s)
        self._field_force = None   # the force of set_body_force_field, as _put_force_field takes it
        self._force_formula = None  # or its formula and the factor to lattice units
        self._face_args = {}   # face -> the solver's arguments of set_boundary at a time t
        self._marked = False   # set_geometry was called
        self._given = {}       # boundary id -> (face or None, the arguments given), for update_boundary
        self._sponge_layer = None  # set_sponge: rate, target velocity, scalars for the solver
        if not all(periodic):
            self._wall = self.solver.add_boundary("wall")
            self._paint()
        if background_velocity is not None:
            self._set_background(background_velocity)
        if adaptive:
            self._adapt()

    # ---- background velocity ------------------------------------------------------
    def _set_background(self, velocity):
        """Keep the profile, find the force that holds it, start the flow from it."""
        if not callable(velocity):
            u = _np.asarray(velocity, dtype=_np.float64)
            if u.shape != (self.dim,):
                raise ValueError(f"background_velocity must be {self.dim} numbers, one per axis, or "
                                 f"a function of position that returns them, got {velocity!r}")
            self._flow = self._vector_function(lambda *pts: u, "background_velocity")
        else:
            self._flow = self._vector_function(velocity, "background_velocity")
        size = self.units.velocity**2 / self.units.length
        self._hold = _np.abs(self._hold_force(*self._centres())).max() > 1e-6 * size
        self.set_body_force_field()  # the holding force alone
        self.set_velocity(_np.zeros(self.dim), total=False)

    def _box(self):
        """What the functions given to the solver need of this object. The solver can keep such a function, so with
        the Simulation itself in it the two would hold each other and never be freed."""
        return _types.SimpleNamespace(dim=self.dim, periodic=self.periodic, lower=self.lower, size=self.size,
                                      origin=self.origin, units=self.units)

    def _vector_function(self, f, what):
        """``f(x, y[, z])`` in metres as a function that returns one array
        ``(dim, *shape of x)``; positions outside the domain count as on its face."""
        box = self._box()

        def fn(*pts):
            pts = Simulation._inside(box, pts)
            v = f(*pts)
            if len(v) != box.dim:
                raise ValueError(f"{what} must return {box.dim} components, got {len(v)}")
            return _np.stack([_np.broadcast_to(_np.asarray(c, dtype=_np.float64),
                                               _np.shape(pts[0])) for c in v])

        return fn

    def _inside(self, pts):
        """Positions (m), those outside a face of the domain moved onto it."""
        return [p if per else _np.clip(p, lo, lo + s)
                for p, per, lo, s in zip(pts, self.periodic, self.lower, self.size)]

    def _in_metres(self, pts):
        """The solver's cell coordinates as positions (m) in the domain."""
        return [lo + (_np.asarray(q) - o) * self.units.dx
                for q, lo, o in zip(pts, self.lower, self.origin)]

    def _cell_function(self, f, factor: float = 1.0):
        """``factor f(x, y[, z])``, one number per point and f in metres, as a
        function of the solver's cell coordinates; positions outside the
        domain count as on its face."""
        box = self._box()

        def fn(*pts):
            v = factor * _np.asarray(f(*Simulation._inside(box, Simulation._in_metres(box, pts))), dtype=_np.float64)
            return _np.broadcast_to(v, _np.shape(pts[0]))

        return fn

    def _takes_time(self, f, what):
        """Whether the function ``f`` takes the time after the position."""
        try:
            need = [p.name for p in _inspect.signature(f).parameters.values()
                    if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        except (TypeError, ValueError):  # no signature (some compiled functions)
            return False
        if len(need) == self.dim and need[-1] == "t":
            raise ValueError(f"{what}: a function of time takes all {self.dim} coordinates and "
                             f"then t, got f({', '.join(need)})")
        return len(need) == self.dim + 1

    @staticmethod
    def _only_time(f):
        """Whether the function ``f`` takes one argument, the time."""
        try:
            p = _inspect.signature(f).parameters.values()
        except (TypeError, ValueError):  # no signature (some compiled functions)
            return False
        need = [q for q in p if q.kind in (q.POSITIONAL_ONLY, q.POSITIONAL_OR_KEYWORD)]
        return (sum(q.default is q.empty for q in need) == 1 and
                not any(q.kind == q.VAR_POSITIONAL for q in p))

    def _set_timed(self, name, every, update):
        """Keep a term that depends on time up to date during the run.
        ``update(step, k)`` gives it the value for the steps ``step`` to
        ``step + k`` (k = 0: the value at ``step``, which the caller sets)."""
        k = 1 if every is None else self.units.steps(every)
        if k < 1:
            raise ValueError(f"every must be at least half a time step ({self.units.dt:.6g} s), "
                             f"got {every!r}")
        _set_timed(self.solver, name, k, update)

    def _set_timed_force(self, name, every, update):
        """:meth:`_set_timed` for a force. The stored state holds half the
        force of the step; at the start of a run it is set again, so that the
        velocity there does not depend on the order of the calls."""
        self._set_timed(name, every, update)

        def change(solver):
            if solver.time_step > 0 or self._fluids is not None:  # two fluids start from rest
                update(solver.time_step, 0)
                return
            rho, u = solver.density(), solver.velocity()
            update(0, 0)
            if self._refined:
                solver.set_fields(lambda *pts: self._finest(rho, pts),
                                  lambda *pts: self._finest(u, pts))
            else:
                solver.set_fields(rho, u)

        if self._refined:  # waits for the blocks, in the order of the calls
            self.solver._call(change, (), {}, state=True)
        else:
            change(self.solver)

    def _restart_timed(self):
        """Terms that depend on time at t = 0, before the state is set anew."""
        if self.solver.time_step > 0:
            _reset_timed(self.solver)
            for id in self._springs:  # the time of body_history() starts again too
                self.solver.body_history(id, True)
            for id in self._moving:
                if self.solver.body_displacement(id).any():
                    _warnings.warn(f"set_velocity: a new start at time 0, but body {id} has moved and "
                                   "stays where it is now; for a start from its first position build "
                                   "the Simulation again", stacklevel=4)

    def _finest(self, field, pts):
        """A field of the solver (finest grid) at its level-0 cell coordinates ``pts``."""
        k = field.shape[-1] // self.solver.shape[-1]
        return field[(Ellipsis,) + tuple(
            _np.clip(_np.floor(_np.asarray(q) * k).astype(int), 0, k * n - 1)
            for q, n in zip(pts, self.solver.shape))]

    def _hold_force(self, *pts):
        """-viscosity lap U (m/s²): what keeps the background from being smoothed."""
        h = self.units.dx / 2 ** (self.levels + 2)  # stays inside the fluid next to a wall
        lap = -2 * self.dim * self._flow(*pts)
        for axis in range(self.dim):
            for step in (-h, h):
                lap = lap + self._flow(*(q + step * (a == axis) for a, q in enumerate(pts)))
        return -self.units.viscosity / h**2 * lap

    def _background_on_face(self, face):
        """The background velocity (m/s) on a face of the box, where it must be uniform."""
        axis, side = self._face(face)
        dx = self.units.dx
        pts = _np.meshgrid(*(_np.array([lo + (n * dx if side else 0.0)]) if a == axis
                             else lo + (_np.arange(n) + 0.5) * dx
                             for a, (n, lo) in enumerate(zip(self.shape, self.lower))), indexing="ij")
        u = _np.asarray(self._flow(*pts)).reshape(self.dim, -1)
        if _np.ptp(u, axis=1).max() > 1e-9 * self.units.velocity:
            raise ValueError(f"background_velocity varies along the face {face}: a wall with "
                             "total=False needs the same velocity all over the face")
        return u[:, 0]

    def _centres(self):
        """Positions (m) of the cells of the solver's (level-0) grid, boundary layers included."""
        return _np.meshgrid(*(lo + (_np.arange(n) + 0.5 - o) * self.units.dx
                              for n, lo, o in zip(self.solver.shape, self.lower, self.origin)),
                            indexing="ij")

    def _in_lattice(self, f, kind="velocity"):
        """A function of metres (a velocity, or another ``kind`` of
        :meth:`Units.to_lattice`) as one of the solver's cell coordinates."""
        box = self._box()
        return lambda *pts: box.units.to_lattice(f(*Simulation._in_metres(box, pts)), kind)

    def _on_solver_cells(self, f, finer=1):
        """A function of the solver's cell coordinates at its (level-0) cell centres, or at those of cells
        ``finer`` times finer."""
        return f(*_np.meshgrid(*((_np.arange(finer * n) + 0.5) / finer for n in self.solver.shape), indexing="ij"))

    def _background_on_cells(self):
        """The background on the array of :meth:`velocity`: where the grid is
        coarser, its value at the centre of the coarse cell."""
        x = _np.meshgrid(*(_np.arange(n << self.levels - 1) for n in self.shape), indexing="ij")
        r = 2 ** (self.levels - 1 - _np.asarray(self.level_map()))
        h = self.cell_size()
        return self._flow(*(lo + (i // r + 0.5) * r * h for i, lo in zip(x, self.lower)))

    def _build_refined(self, refine, solver_options):
        """The solver of a refined run: the level-0 grid filled up to whole
        blocks, the boxes in level-0 cells, the check of the finest level."""
        dx, block = self.units.dx, int(solver_options.get("block_size", 16))
        pads = []
        for axis, (n, p) in enumerate(zip(self.shape, self.periodic)):
            if p:
                if n % block:
                    near = max(1, round(n / block)) * block
                    raise ValueError(
                        f"a refined grid is made of blocks of {block} coarse cells per edge: "
                        f"the periodic axis {'xyz'[axis]} has {n} cells of {dx:.6g} m, not a "
                        f"multiple of {block}. Nearest size: {near * dx:.6g} m ({near} cells); "
                        f"or change cells.")
                pads.append((0, 0))
            else:  # one boundary layer each side, and more up to whole blocks
                fill = -(n + 2) % block
                pads.append((1 + fill // 2, 1 + fill - fill // 2))
        self._pads = pads
        self.origin = tuple(lo for lo, _ in pads)
        from . import RefinedSolver  # noqa: PLC0415  (this module is imported by it)
        boxes = []
        for lo, hi, level in RefinedSolver._boxes(refine, self.dim):
            if any(b <= l0 or a >= l0 + s for a, b, l0, s in zip(lo, hi, self.lower, self.size)):
                raise ValueError(f"the refine box {lo} to {hi} m lies outside the domain")
            boxes.append((tuple((a - l0) / dx + o for a, l0, o in zip(lo, self.lower, self.origin)),
                          tuple((b - l0) / dx + o for b, l0, o in zip(hi, self.lower, self.origin)),
                          level))
        self.levels = self._box_levels = 1 + max((level for _, _, level in boxes), default=0)
        self._check_finest_tau(4)
        self.solver = Solver(tuple(s + lo + hi for s, (lo, hi) in zip(self.shape, pads)),
                             tau=self.units.tau, refine=boxes, **solver_options)

    def _check_finest_tau(self, stacklevel):
        tau = self.tau(self.levels - 1)
        if tau > Units.TAU_LARGE:
            _warnings.warn(
                f"relaxation time tau = {tau:.4g} on the finest level ({self.levels - 1}; "
                f"{self.units.tau:.4g} on the coarsest) is above {Units.TAU_LARGE:g}: the "
                f"result loses accuracy and BGK walls move there. Lower lattice_velocity, use "
                f"fewer cells or fewer levels (all lower it), or collision='trt'.",
                UnitsWarning, stacklevel=stacklevel)

    def set_adaptive_refinement(self, vorticity: float | None = None, max_level: int = 2,
                                every: float | None = None, scalars: dict | None = None) -> None:
        """Adaptive refinement (with ``refine``): the levels follow the flow.
        During the run the grid becomes finer where the velocity changes quickly
        from cell to cell, and coarser again where it no longer does, e.g. along
        the vortices of a wake::

            sim = lf.Simulation(..., refine=[])
            sim.add_geometry(lf.circle(centre=(0, 0), radius=0.05))
            sim.set_adaptive_refinement(vorticity=0.1, max_level=2)
            sim.run(time=20.0)

        ``Simulation(..., refine="adaptive")`` is ``refine=[]`` and this call
        with its defaults. Call it before the first run; a second call replaces
        the first.

        The blocks are looked at after every ``every`` seconds. Each one gets
        the coarsest level on which ``|curl u| h`` stays below
        ``vorticity * ref_velocity``, with the cell size ``h`` of that level; a
        level that is there stays until this falls below half of the limit. The
        refined region reaches further by the way that the flow goes until the
        next time, and by one coarse cell. Mass and momentum are the same before
        and after a change of the blocks.

        The boxes of ``refine`` stay refined. The blocks around a shape of
        :meth:`add_geometry` are on ``max_level`` from the first step on, with
        nothing else to give, or on the level given for that shape:
        ``sim.add_geometry(shape, max_level=3)``. Around a body that moves they
        go with it and become coarse again behind it. Those beside a face
        "pressure_extrapolated", "outflow"
        or "zero_gradient" keep the level that they have at the start, the
        coarsest one or that of a box of ``refine``: a change of the level at
        such an outlet would send sound through the whole flow.
        :meth:`velocity` and the other fields come on the uniform grid of the
        finest level, whichever levels are there; :attr:`blocks` and
        :meth:`level_map` show the grid of the moment.

        It works in 2D and 3D, with walls, inlets, outlets, free-slip and
        periodic sides, bodies at rest ("staircase", "interpolated") and moving
        bodies ("ibm": a velocity, a function of time, on springs), every
        collision model and LES, with a body force (:meth:`set_body_force`,
        also a function of time; :meth:`set_body_force_field`, one per cell),
        sponge layers, a drag and a rotation (:meth:`set_sponge`,
        :meth:`set_drag`, :meth:`set_rotation`), with scalars of every scheme
        (:meth:`add_scalar`: gravity, sources, bounds, eddy diffusivity,
        every boundary rule of a scalar) and with porous zones. Time averages
        stop the run at its start with an error. A porous shape
        (``add_geometry(shape, porosity=...)``) is treated like a body at rest:
        its blocks are on its level from the start and stay there. A moving
        body must stay away from
        blocks of another level that do not change (beside the outlets named
        above, at a shape with another ``max_level``): the run stops there
        and names the place.

        **Two fluids** (:meth:`add_phase_field`, before or after this call):
        the finest level, ``max_level``, lies around the interface and
        moves with it; each coarser block holds one fluid. Walls, periodic
        sides, gravity, a uniform body force and the collision models "bgk",
        "trt" and "mrt" work with it::

            sim = lf.Simulation(..., cells=16, refine=[])
            sim.add_phase_field(density=(100, 1000), surface_tension=24.5)
            sim.set_adaptive_refinement(max_level=3)  # interface: 8 * 16 cells across ref_length

        Parameters
        ----------
        vorticity : float, optional
            Largest change of the velocity across one cell, ``|curl u| h``,
            as a fraction of ``ref_velocity`` (no unit). A smaller value
            refines more. With 0.1, the default, a cylinder at Re = 100 has the
            drag, the lift and the frequency of a grid with the finest level
            everywhere, to 0.2 %, with 13 % of the cell updates. Not with
            two fluids: giving it is an error there.
        max_level : int
            The finest level that may be used, 1 or more. Each level halves the cell
            size and the time step.
        every : float, optional
            Time (s) from one look at the flow to the next, rounded to whole
            time steps. Default: the time in which ``ref_velocity`` crosses 2 coarse
            cells (two fluids and ice: 2 cells of the finest level).
        scalars : dict, optional
            Fine cells also where a scalar changes quickly, e.g. at thin layers of
            salt: ``scalars={"S": 0.1}`` puts them where S changes by more than 0.1
            from one cell to the next, up to ``max_level``. The keys are the names
            or numbers of :meth:`add_scalar`, the limits are in the units of the
            scalar. The rule of ``vorticity`` holds beside it; ``vorticity=1e9``
            turns that one off. Not with two fluids.
        """
        self._adapt(vorticity, max_level, every, scalars)

    def _adapt(self, vorticity=None, max_level=2, every=None, scalars=None):
        """:meth:`set_adaptive_refinement`; also what ``refine="adaptive"`` calls."""
        if not self._refined:
            raise RuntimeError("set_adaptive_refinement() needs a refined grid: give refine=[] to "
                               "Simulation, or a list of boxes that stay refined")
        if self._fluids is not None and (vorticity is not None or scalars):
            raise ValueError(_FLUID_FOLLOW)
        scalars = {self._scalar_index(s): limit for s, limit in (scalars or {}).items()}
        self._following = vorticity, max_level, every, scalars
        self._set_follow()
        self.levels = max(self._box_levels, 1 + int(max_level), 1 + self._shape_level)
        self._check_finest_tau(4)  # the user's line: two calls above this one
        if self._fluids is not None:  # its defaults count cells of the finest level
            self.add_phase_field(**self._fluids_given)

    def _set_follow(self):
        """Give the solver the rule of :meth:`set_adaptive_refinement`: the vorticity, or the
        interface."""
        vorticity, max_level, every, scalars = self._following
        u = self.units.lattice_velocity
        fast = self._fluids is not None or self._freezes  # an interface or needles of ice leave the finest level soon
        cells = 2.0 / 2 ** int(max_level) if fast else 2.0  # from look to look
        steps = max(1, round(cells / u)) if every is None else self.units.steps(every)
        if self._fluids is None:
            self.solver.set_adaptive_refinement(0.1 if vorticity is None else vorticity, u,
                                                max_level, steps, scalars)
        else:
            self.solver.set_adaptive_refinement(max_level=max_level, every=steps)

    dim = property(lambda self: len(self.shape), doc="2 or 3.")
    time = property(lambda self: self.solver.time_step * self.units.dt,
                    doc="Physical time since the start (s).")

    steps = property(lambda self: self.solver.time_step,
                     doc="Time steps since the start (refined grid: of level 0).")
    num_cells = property(lambda self: self.solver.num_cells,
                         doc="Cells of the grid, with those of the boundary layers and of solid bodies "
                             "(refined grid: on all levels).")
    num_fluid_cells = property(lambda self: self.solver.num_fluid_cells,
                               doc="Fluid cells of the grid (refined grid: on all levels).")
    mlups = property(lambda self: self.solver.mlups,
                     doc="Speed of the last :meth:`run` in million cell updates per second.")
    run_seconds = property(lambda self: self.solver.run_seconds,
                           doc="Seconds that the solver needed for the last :meth:`run`.")
    device = property(lambda self: self.solver.device, doc="'cpu' or 'gpu'.")
    precision = property(lambda self: self.solver.precision, doc="'double' or 'single'.")

    def tau(self, level: int = 0) -> float:
        """Relaxation time on a level: ``1/2 + 2**level (units.tau - 1/2)``
        (the cell size and the time step halve per level and the viscosity
        stays). Level 0 is the grid of ``cells``."""
        return 0.5 + 2.0 ** int(level) * (self.units.tau - 0.5)

    def cell_size(self, level: int | None = None) -> float:
        """Cell size (m) of a level, ``units.dx / 2**level``; default: the
        finest level, the grid of the arrays that the getters return."""
        return self.units.dx / 2 ** self._level(level)

    def _level(self, level):
        """The level asked for (default: the finest), checked."""
        if level is None:
            return self.levels - 1
        if int(level) != level or not 0 <= level < self.levels:
            raise ValueError(f"level must be an integer from 0 to {self.levels - 1} (this "
                             f"simulation has {self.levels} level(s)), got {level!r}")
        return int(level)

    def _cells(self, a, level):
        """An array of the solver on the grid of ``level``, cut to the fluid domain."""
        return a[(Ellipsis,) + tuple(slice(o << level, (o + n) << level)
                                     for n, o in zip(self.shape, self.origin))]

    @property
    def blocks(self) -> list:
        """The blocks of a refined grid: ``(level, lower corner (m), edge
        length (m))`` of each, e.g. to draw their outlines. Blocks next to a
        non-periodic face reach into the boundary layers outside the domain.
        An empty list on a uniform grid."""
        if not self._refined:
            return []
        dx = self.units.dx
        return [(level, tuple(l0 + (c - o) * dx for c, l0, o in zip(lo, self.lower, self.origin)),
                 size * dx) for level, lo, size in self.solver.blocks]

    def level_map(self, level: int | None = None) -> _np.ndarray:
        """The refinement level that covers each cell of the arrays of the
        getters: shape as :meth:`pressure`, on the uniform grid of the
        finest level or of ``level``. It shows the region that was refined.
        All zeros on a uniform grid."""
        if not self._refined:
            self._level(level)
            return _np.zeros(self.shape, dtype=_np.int32)
        level = self._level(level)
        return self._cells(self.solver.level_map(level), level)

    def __repr__(self) -> str:
        box = ", ".join(f"{a}=({lo:g}, {lo + s:g})"
                        for a, lo, s in zip("xyz", self.lower, self.size))
        if self._refined:
            text = (f"lattiflow.Simulation({box} m, cells={self.shape} on level 0, "
                    f"levels={self.levels}, {self.units!r}, device='{self.solver.device}')")
        else:
            text = (f"lattiflow.Simulation({box} m, cells={self.shape}, {self.units!r}, "
                    f"device='{self.solver.device}')")
        reactions = getattr(self.solver, "_reactions", {})
        for i in sorted(set(self._background) | set(self._sources) | set(reactions)):  # with a source
            line = f"\n  scalar {i if self._names[i] is None else self._names[i]}:"
            if i in self._background:
                line += (" the perturbation about a background with gradient "
                         f"{tuple(float(c) for c in self._background[i])} per m"
                         + (";" if self._sources.get(i) else ""))
            if self._sources.get(i):
                line += f" source: {self._sources[i]}"
            if i in reactions:
                law = getattr(reactions[i], "text", "a formula")
                line += (";" if not line.endswith(":") else "") + f" reaction: {law}"
            if line.endswith(":"):
                continue
            text += line
        if self._fluids is not None:
            f, fine = self._fluids, " on the finest level" if self.levels > 1 else ""
            text += "\n  two fluids: " + ", ".join(
                f"{name} {rho:g} kg/m^3 and {nu:g} m^2/s (tau {self._fluid_tau(nu):.4g}{fine})"
                for name, rho, nu in zip(("light", "heavy"), f["density"], f["viscosity"]))
            text += (f"; surface tension {f['surface_tension']:g} N/m; interface {f['width']:g} m "
                     f"wide ({f['width'] / self.cell_size():g} cells{fine}), mobility "
                     f"{f['mobility']:g} m^2/s")
        return text

    def __str__(self) -> str:
        """``print(sim)``: on a refined grid also a line per level (this
        creates the blocks)."""
        if not self._refined:
            return repr(self)
        u, blocks = self.units, self.blocks
        b = self.solver.block_size
        lines = [repr(self),
                 f"  refined grid: {self.solver.num_levels} level(s), {len(blocks)} blocks of "
                 f"{' x '.join([str(b)] * self.dim)} cells, {self.solver.num_cells} cells "
                 f"(the uniform grid of level {self.solver.num_levels - 1} would have "
                 f"{int(_np.prod(self.solver.shape)) << (self.dim * (self.solver.num_levels - 1))})"]
        for level in range(self.solver.num_levels):
            mine = [(lo, size) for lv, lo, size in blocks if lv == level]
            line = (f"  level {level}: cell size {u.dx / 2 ** level:.6g} m "
                    f"({u.length / u.dx * 2 ** level:g} cells across ref_length), time step "
                    f"{u.dt / 2 ** level:.6g} s, tau {self.tau(level):.6g}, "
                    f"{len(mine) * b ** self.dim} cells")
            if mine and level:
                lo = [max(min(c[a] for c, _ in mine), self.lower[a]) for a in range(self.dim)]
                hi = [min(max(c[a] + s for c, s in mine), self.lower[a] + self.size[a])
                      for a in range(self.dim)]
                line += " within " + ", ".join(f"{n}=({p:g}, {q:g})"
                                               for n, p, q in zip("xyz", lo, hi)) + " m"
            lines.append(line)
        fill = [f"{'xyz'[a]}: {lo - 1} below, {hi - 1} above"
                for a, (lo, hi) in enumerate(self._pads) if lo + hi > 2]
        if fill:
            lines.append("  boundary layers added outside the domain to fill whole blocks "
                         "(level-0 cells; they hold no fluid): " + "; ".join(fill))
        return "\n".join(lines)

    def coordinates(self, level: int | None = None, finer: int = 1) -> tuple[_np.ndarray, ...]:
        """Cell-centre positions (m) along each axis: a tuple of 1D arrays
        ``(x, y)`` or ``(x, y, z)`` matching the arrays of the getters. On a
        refined grid: of the uniform grid of the finest level, or of
        ``level``. ``finer=2`` or ``4``: the finer cells there of a scalar with this
        ``finer`` (:meth:`add_scalar`)."""
        if self._refined:
            level = self._level(level)
            return tuple(lo + (_np.arange(finer * n << level) + 0.5) * self.units.dx / (finer * 2 ** level)
                         for n, lo in zip(self.shape, self.lower))
        self._level(level)
        return tuple(lo + (_np.arange(finer * n) + 0.5) * self.units.dx / finer
                     for n, lo in zip(self.shape, self.lower))

    # ---- boundaries -----------------------------------------------------------
    def _face(self, face):
        if face not in _FACES[: 2 * self.dim]:
            raise ValueError(f"face must be one of {_FACES[: 2 * self.dim]}, got {face!r}")
        axis = "xyz".index(face[0])
        if self.periodic[axis]:
            raise ValueError(f"axis {face[0]} is periodic and has no boundary: build the "
                             f"Simulation with periodic[{axis}] = False")
        return axis, (0 if face[1] == "-" else -1)

    def _paint(self):
        """Mark the boundary layers: open faces first, so walls own the edges,
        and faces with a wind stress last: a link from an edge cell of a wall
        would lack its half of the stress, and the mass would drift. A
        free-slip face without wind leaves inlets and outlets their cells: its
        own link from there would bounce back, as at a wall at rest."""
        if self._refined:
            self._paint_refined()
            return
        ids = _np.zeros(self.solver.shape, dtype=_np.uint8)
        opened = [id for id, kind in self._faces.values() if kind in _OPEN_KINDS]
        for open_pass in (True, False):
            for face in sorted(_FACES[: 2 * self.dim], key=lambda f: f in self._stressed):
                if self.periodic["xyz".index(face[0])]:
                    continue
                id, kind = self._faces.get(face, (self._wall, "wall"))
                if (kind in _OPEN_KINDS) == open_pass:
                    axis, index = self._face(face)
                    layer = ids[(slice(None),) * axis + (index,)]
                    layer[~_np.isin(layer, opened if face in self._slips else [])] = id
        self.solver.geometry = ids

    def _paint_refined(self):
        """The same on a refined grid, as a function of the cell centres of
        any level (level-0 units): all that lies outside a face of the
        domain belongs to that face."""
        marks = []
        opened = [id for id, kind in self._faces.values() if kind in _OPEN_KINDS]
        for open_pass in (True, False):
            for face in sorted(_FACES[: 2 * self.dim], key=lambda f: f in self._stressed):
                axis = "xyz".index(face[0])
                if self.periodic[axis]:
                    continue
                id, kind = self._faces.get(face, (self._wall, "wall"))
                if (kind in _OPEN_KINDS) == open_pass:
                    marks.append((axis, face[1] == "-", id, opened if face in self._slips else []))
        lower = self.origin
        upper = tuple(o + n for o, n in zip(self.origin, self.shape))

        def ids(*points):
            out = _np.zeros(points[0].shape, dtype=_np.uint8)
            for axis, below, id, keep in marks:
                outside = points[axis] < lower[axis] if below else points[axis] > upper[axis]
                out[outside & ~_np.isin(out, keep)] = id
            return out

        self.solver.geometry = ids

    def set_boundary(self, face: str, kind: str = "wall", velocity=None,
                     pressure: float = 0.0, slip_length: float = 0.0,
                     scalar=None, scalar_bc="auto", scalar_transfer=None,
                     every: float | None = None, stress=None, total: bool = True,
                     contact_angle: float = 90.0) -> int:
        """Set what one face of the box does; returns the boundary id.

        ``velocity``, ``pressure`` and the values in ``scalar`` can be
        functions of the time t (s): an oscillating wall is
        ``velocity=lambda t: (U * np.cos(omega * t), 0.0)``, a wall whose
        temperature changes ``scalar={"T": lambda t: 1.0 + 0.1 * np.sin(omega * t)}``.

        Where two faces meet, a wall (also with partial slip) has the edge
        cells that it shares with an inlet or outlet, and an inlet or outlet
        those that it shares with a free-slip face: a uniform stream between
        free-slip faces then stays uniform. A free-slip face with a
        ``stress`` has all its edge cells. Otherwise the later axis has them.

        Call before :meth:`add_geometry`. Calling again for the same face sets
        it anew (arguments left out return to their defaults), also between
        two runs. On a refined grid that is an error after the first step if
        boundary cells would change: an inlet or outlet in place of a wall or
        a free-slip face, or one of these two in place of the other beside an
        inlet or outlet.

        With :meth:`set_stokes_drift` the faces of the vertical axis must be
        "wall" or "free_slip": the wall then moves with ``velocity`` plus the
        drift at the face, and the stress acts on the Eulerian mean.

        Parameters
        ----------
        face : str
            "x-", "x+", "y-", "y+" (3D also "z-", "z+") of a non-periodic axis.
        kind : str
            A kind of :meth:`Solver.add_boundary`: "wall" (no-slip;
            ``velocity`` moves it), "velocity" (inlet), "pressure" (outlet or
            pressure inlet), "outflow" (convective outlet), "free_slip",
            "partial_slip", "zero_gradient", "pressure_extrapolated" (a
            pressure outlet that is also stable for a relaxation time close
            to 1/2: the usual choice).
        velocity : sequence of float, optional
            Velocity vector (m/s) of an inlet or a moving wall. Default 0;
            for an inlet of a simulation with ``background_velocity``, that
            profile. Or a function that returns the vector: ``f(t)`` of the
            time (s); for an inlet also a profile ``f(x, y[, z])`` of the
            position (m), given arrays, or ``f(x, y[, z], t)`` of both.
        pressure : float or function of t
            Pressure of a "pressure", "pressure_extrapolated" or "outflow"
            face (Pa), relative to the
            reference pressure p0 (the pressure where the density is
            ``density``). Default 0.
        slip_length : float
            Slip length of "partial_slip" (m).
        scalar : float, function of t, or sequence of these, optional
            Value of the scalar on the face, in the scalar's own unit (K,
            kg/m³, ...; scalars are not rescaled). One number is for scalar
            0; with several scalars give the value by name, e.g.
            ``scalar={"T": 300.0}``, or one entry per scalar, None where
            none applies, e.g. ``scalar=[300.0, None]``. A scalar that is not
            named is left at the default of "auto" below; ``scalar_bc`` and
            ``scalar_transfer`` can be given by name too. With ``scalar_bc``
            "flux" it is the flux instead, and with "robin" the value of the
            surroundings (below).
        scalar_bc : str or sequence of str
            What the face does to the scalars, as in
            :meth:`Solver.add_boundary`. "auto" (default): a wall holds
            ``scalar`` if it is given and is insulated otherwise, an inlet
            brings in ``scalar`` (default 0), an outlet lets the scalar
            leave. Or one of "value", "zero_flux", "outflow", "flux",
            "robin"; one entry per scalar for several.

            "flux": ``scalar`` is the flux of the scalar through the face
            into the fluid, in the scalar's unit times m/s (a heat flux in
            W/m² divided by rho c_p gives K m/s). It is the diffusive flux
            ``-diffusivity dC/dn`` with n the normal of the face pointing
            into the fluid: positive adds scalar to the fluid, negative
            takes it out.

            "robin": the face exchanges with surroundings at the value
            ``scalar``: the flux into the fluid is
            ``scalar_transfer * (scalar - C_face)``, where C_face is the
            value of the fluid on the face.
        scalar_transfer : float or sequence of float, optional
            Transfer coefficient of "robin" (m/s, not negative; a heat
            transfer coefficient in W/(m² K) divided by rho c_p). One number
            for all scalars, or one entry per scalar (None or 0 where the
            scalar has no "robin" rule). Required with "robin".
        every : float, optional
            For a function of time: time (s) between two evaluations, rounded
            to whole time steps. Default: every time step, at its middle (a
            profile ``f(x, y[, z], t)`` is slow then: NumPy computes it and it
            is copied to the solver).
        stress : float or sequence of float, optional
            Only for "free_slip": the stress of a wind on this face, the force
            on the fluid per area (Pa), steady and uniform. Its components
            along the other axes, in their order: on "z+" in 3D
            ``(tau_x, tau_y)``; in 2D one number. The face then has
            ``viscosity * density * du_t/dn = stress`` with n pointing out of
            the fluid, in place of ``du_t/dn = 0``. Default: none. The face
            gives the fluid this momentum with the populations that it
            reflects (docs/source-sponge-guide.md section 8), on a refined
            grid in the cells of every level next to the face. There, let a
            refinement box reach along the whole face, or keep its edge
            parallel to the face: where a level edge crosses the face, the
            shear flow has a small error of the level coupling
            (docs/known-issues.md).
        total : bool
            False (only a wall of a simulation with ``background_velocity``):
            the wall moves with the background velocity (below). Default True:
            ``velocity`` is the whole velocity of the wall.
        contact_angle : float
            Only for "wall", with two fluids (:meth:`add_phase_field`): the
            angle in degrees, between 0 and 180, at which the interface meets
            the wall at rest, measured in the heavy fluid. Below 90 (default)
            the heavy fluid spreads on the wall, as water on clean glass;
            above 90 it draws together into drops.

        Conversion of "flux" and "robin": the solver adds the lattice flux
        ``q_l`` to a cell next to the face in every step, per face of the
        cell. In SI the cell of volume ``dx^d`` gains ``q dx^(d-1) dt``
        through its face of area ``dx^(d-1)`` in one step, so its value
        rises by ``q dt / dx``. So ``q_l = q dt / dx``, the conversion of a
        velocity. The scalar itself is not rescaled, so the same holds for
        the transfer coefficient: ``h_l = h dt / dx``.

        ``total=False`` (a wall of a simulation with ``background_velocity``):
        the wall moves with the background velocity on that face, so the
        fluctuation ``velocity(total=False)`` is zero on it; a constant
        ``velocity`` comes on top. This is the wall of the equations written
        for the fluctuation about a base flow (plane Couette flow: the linear
        profile as ``background_velocity`` and both walls with
        ``total=False``). The background must be the same all over the face.
        """
        given = _copied(dict(kind=kind, velocity=velocity, pressure=pressure, slip_length=slip_length,
                             scalar=scalar, scalar_bc=scalar_bc, scalar_transfer=scalar_transfer,
                             every=every, stress=stress, total=total,
                             contact_angle=contact_angle))
        axis, _ = self._face(face)
        if self._fluids is not None and kind.lower() != "wall":
            raise NotImplementedError(_FLUID_FACES.format(kind, face))
        # the values of this call: functions of time and set_stokes_drift give them again
        velocity, scalar, scalar_bc, scalar_transfer = _copied(
            [velocity, scalar, scalar_bc, scalar_transfer])
        slip = kind.lower() in _FREE_SLIP
        if stress is not None:
            if not slip:
                raise ValueError(f"stress= is the wind stress on a 'free_slip' face, not for "
                                 f"kind '{kind}'")
            if callable(stress):
                raise TypeError("stress must be a number or numbers (Pa), steady and uniform; a "
                                "function is not supported yet")
            stress = _np.atleast_1d(_np.asarray(stress, dtype=_np.float64))
            if stress.shape != (self.dim - 1,) or not _np.isfinite(stress).all():
                raise ValueError(
                    f"stress must be {self.dim - 1} finite number(s) (Pa): the components along "
                    f"the other ax{'e' if self.dim == 3 else 'i'}s of the face, got {stress!r}")
            stress = self.units.to_lattice(stress, "pressure")
        if self._drift is not None and face[0] == "z" and not slip and kind.lower() != "wall":
            raise ValueError(f"with a Stokes drift (set_stokes_drift) the faces of the vertical "
                             f"axis must be 'wall' or 'free_slip', got '{kind}'")
        if not total:
            if self._flow is None:
                raise ValueError("total=False needs background_velocity in the constructor")
            if kind.lower() != "wall" or callable(velocity):
                raise ValueError("total=False is for a wall (kind 'wall') with a constant "
                                 f"velocity or none, got kind {kind!r}")
            velocity = self._background_on_face(face) + (0.0 if velocity is None else
                                                         _np.asarray(velocity, dtype=_np.float64))
        if any(isinstance(a, dict) for a in (scalar, scalar_bc, scalar_transfer)):
            if not isinstance(scalar, (dict, type(None))):
                raise ValueError("with scalar_bc or scalar_transfer by name, give scalar by name "
                                 f"too, e.g. scalar={{'T': 1.0}}; got {scalar!r}")
            if isinstance(scalar, dict) and isinstance(scalar_bc, str):
                scalar_bc = dict.fromkeys(scalar, scalar_bc)    # for the scalars named only
            scalar = self._per_scalar(scalar)
            scalar_bc = self._per_scalar(scalar_bc, "auto")
            scalar_transfer = self._per_scalar(scalar_transfer)
        flux = scalar_transfer is not None or not set(
            [scalar_bc] if isinstance(scalar_bc, str) else scalar_bc).isdisjoint(("flux", "robin"))
        u, inlet = self.units, kind.lower() in ("velocity", "inlet")
        profile = callable(velocity) and not self._only_time(velocity)
        if profile and not inlet:
            raise ValueError(f"a velocity that varies along the face is for an inlet (kind "
                             f"'velocity'), not for '{kind}'")
        moving = profile and self._takes_time(velocity, "velocity")
        several = isinstance(scalar, (list, tuple, _np.ndarray))
        timed = (moving or callable(velocity) and not profile or callable(pressure)
                 or any(callable(v) for v in (scalar if several else [scalar])))

        def arguments(t):
            """The arguments for the solver with the values at time t (s)."""
            def at(v):
                return v(t) if callable(v) else v
            values, bcs, transfer = [at(v) for v in scalar] if several else at(scalar), scalar_bc, None
            if flux:
                values, bcs, transfer = self._flux_robin(values, scalar_bc, scalar_transfer)
            if profile:
                v = self._in_lattice(self._vector_function(
                    (lambda *x: velocity(*x, t)) if moving else velocity, "velocity"))
            elif velocity is not None:
                v = u.to_lattice(at(velocity), "velocity")
            else:
                v = self._in_lattice(self._flow) if inlet and self._flow else [0.0] * self.dim
            if self._drift is not None and face[0] == "z" and kind.lower() == "wall":
                # no slip for the Eulerian mean: the wall carries the drift at the face
                us = self._drift(self.origin[2] + (0 if face[1] == "-" else self.shape[2]))
                v = _np.asarray(v, dtype=_np.float64) + [us[0], us[1], 0.0]
            if inlet and not callable(v) and face in self._profiled:
                # the solver keeps an inlet's profile until it gets a new one
                v = (lambda *pts, c=tuple(v): c)
            args = dict(kind=kind, velocity=v, density=float(u.lattice_density(at(pressure))),
                        slip_length=slip_length / u.dx, scalar=values, scalar_bc=bcs,
                        contact_angle=contact_angle)
            if slip:
                args["stress"] = self._face_stress(face, stress)
            return args if transfer is None else dict(args, scalar_transfer=transfer)

        id, old = self._faces.get(face, (None, "wall"))
        edges = stress is not None and axis < self.dim - 1  # the last axis has its edges anyway
        leaves = slip and stress is None                # its edges to inlets and outlets
        paint = (id is None or (old in _OPEN_KINDS) != (kind.lower() in _OPEN_KINDS)
                 or edges != (face in self._stressed)
                 or leaves != (face in self._slips) and any(
                     k in _OPEN_KINDS and f[0] != face[0] for f, (_, k) in self._faces.items()))
        if paint and self._refined and (self.solver._started or self.solver.time_step > 0):
            raise RuntimeError("on a refined grid the boundary cells are marked before the first "
                               f"step, and making face {face} '{kind}' now would mark some of "
                               "them anew: set the faces before the first step")
        if paint and (self._zones or not self._refined and (self.solver.geometry >= 128).any()):
            raise RuntimeError("set the boundaries before adding porous zones (setting the "
                               "boundary cells removes the zones)")
        if paint and not self._refined and "ice" in self.solver._in_use:
            raise RuntimeError("set the boundaries before add_ice (setting the boundary cells "
                               "removes the marks of the ice)")
        if paint and self._bodies:
            raise RuntimeError("set the boundaries before adding bodies (setting the "
                               "boundary cells removes the bodies)")
        if paint and self._marked:
            raise RuntimeError("set the boundaries before set_geometry (setting the boundary cells "
                               "removes the ids given there)")
        args = arguments(self.solver.time_step * u.dt)
        if callable(args["velocity"]):
            self._profiled.add(face)
        if not timed:
            self._steady(("boundary", face), every)
        if id is not None:
            self.solver.update_boundary(id, **args)
        else:
            id = self.solver.add_boundary(**args)
        if timed:  # the fluid meets the face in the middle of a step
            self._set_timed(("boundary", face), every, lambda step, k: self.solver.update_boundary(
                id, **arguments((step + k / 2) * u.dt)))
        self._faces[face] = (id, kind.lower())
        self._face_args[face] = arguments
        (self._stressed.add if edges else self._stressed.discard)(face)
        (self._slips.add if leaves else self._slips.discard)(face)
        if paint:  # who owns the edges changed
            self._paint()
        self._given[id] = (face, given)
        return id

    def add_boundary(self, kind: str = "wall", velocity=None, pressure: float = 0.0,
                     slip_length: float = 0.0, scalar=None, scalar_bc="auto",
                     scalar_transfer=None, contact_angle: float = 90.0) -> int:
        """Define a boundary for cells inside the domain and return its id;
        :meth:`set_geometry` marks the cells. For the faces of the box use
        :meth:`set_boundary`, for a shape :meth:`add_geometry`. The values are
        constant in time; :meth:`update_boundary` changes them.

        Parameters
        ----------
        kind, slip_length (m), scalar, scalar_bc, scalar_transfer, contact_angle
            As in :meth:`set_boundary`.
        velocity : sequence of float or function of position, optional
            Velocity (m/s) of a moving wall or an inlet; for an inlet also a
            function ``f(x, y[, z])`` of the position (m).
        pressure : float
            Pressure (Pa) of an outlet.
        """
        given = _copied(dict(kind=kind, velocity=velocity, pressure=pressure, slip_length=slip_length,
                             scalar=scalar, scalar_bc=scalar_bc, scalar_transfer=scalar_transfer,
                             contact_angle=contact_angle))
        id = self.solver.add_boundary(**self._inner_boundary(**given))
        self._given[id] = (None, given)
        return id

    def _inner_boundary(self, kind, velocity, pressure, slip_length, scalar, scalar_bc, scalar_transfer,
                        contact_angle):
        """The arguments of :meth:`add_boundary` for the solver."""
        u = self.units
        if callable(velocity) and self._only_time(velocity) or callable(pressure):
            raise ValueError("a boundary inside the domain takes no function of time: call "
                             "update_boundary with the new value")
        if callable(velocity):
            if kind.lower() not in ("velocity", "inlet"):
                raise ValueError(f"a velocity that varies in space is for an inlet (kind 'velocity'), "
                                 f"not for '{kind}'")
            v = self._in_lattice(self._vector_function(velocity, "velocity"))
        else:
            v = [0.0] * self.dim if velocity is None else u.to_lattice(velocity, "velocity")
        if isinstance(scalar, dict) and isinstance(scalar_bc, str):
            scalar_bc = dict.fromkeys(scalar, scalar_bc)
        scalar = self._per_scalar(scalar)
        scalar_bc = self._per_scalar(scalar_bc, "auto")
        scalar_transfer = self._per_scalar(scalar_transfer)
        args = dict(kind=kind, velocity=v, density=float(u.lattice_density(pressure)),
                    slip_length=slip_length / u.dx, contact_angle=contact_angle)
        if scalar_transfer is not None or not set(
                [scalar_bc] if isinstance(scalar_bc, str) else scalar_bc).isdisjoint(("flux", "robin")):
            scalar, scalar_bc, args["scalar_transfer"] = self._flux_robin(scalar, scalar_bc,
                                                                          scalar_transfer)
        return dict(args, scalar=scalar, scalar_bc=scalar_bc)

    def update_boundary(self, id: int, **changes) -> None:
        """Change a boundary, also during a run: the id of :meth:`set_boundary`
        or :meth:`add_boundary` and the arguments of that call that change, in
        the same units. What is not named stays as it was::

            inlet = sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0), scalar={"T": 0.0})
            sim.run(10.0)
            sim.update_boundary(inlet, velocity=(2.0, 0.0))    # T of the inlet stays 0
        """
        if id not in self._given:
            raise ValueError(f"{id!r} is not a boundary of set_boundary or add_boundary")
        face, given = self._given[id]
        unknown = sorted(set(changes) - set(given))
        if unknown:
            raise TypeError(f"update_boundary: unknown argument(s) {', '.join(unknown)}; "
                            f"this boundary takes {', '.join(given)}")
        given = {**given, **changes}
        if face is not None:
            self.set_boundary(face, **given)
            return
        self.solver.update_boundary(id, **self._inner_boundary(**given))
        self._given[id] = (None, _copied(given))

    def geometry(self) -> _np.ndarray:
        """The id of every cell, shape ``shape``: 0 fluid, 1 to 127 a boundary
        or a solid shape, 128 to 255 a porous zone. Refined grid: the grid of
        ``cells`` (level 0)."""
        if self._refined:
            self.solver._ready()  # the shapes are marked with the blocks
        return self.solver.geometry[self._inner]

    def set_geometry(self, ids) -> None:
        """Mark cells inside the domain with the ids of :meth:`add_boundary`
        and :meth:`add_porous` (0: fluid): an integer array of shape
        ``shape``, for example from a picture or a scan of a porous sample::

            wall = sim.add_boundary("wall")
            sim.set_geometry(np.where(solid, wall, 0))

        Refined grid: an array on the grid of ``cells``, before the first
        step. Call it before :meth:`add_geometry`: marking the cells anew
        removes the shapes."""
        ids = _np.asarray(ids)
        if ids.shape != self.shape:
            raise ValueError(f"ids must have shape {self.shape} (the cells of the domain, as "
                             f"coordinates(0)), got {ids.shape}")
        if ids.dtype.kind not in "iu" or ids.size and not (0 <= ids.min() and ids.max() <= 255):
            raise ValueError("ids must be integers from 0 to 255: those of add_boundary and "
                             "add_porous, 0 for fluid")
        if self._bodies or self._moving or self._zones:
            raise RuntimeError("call set_geometry before add_geometry (marking the cells removes "
                               "the shapes)")
        all_cells = _np.array(self.solver.geometry)
        all_cells[self._inner] = ids
        self.solver.geometry = all_cells
        self._marked = True

    def add_porous(self, porosity: float, permeability: float,
                   forchheimer: float | None = None) -> int:
        """Define a porous medium and return its id for :meth:`set_geometry`.
        For a porous shape use :meth:`add_geometry` with ``porosity=``.

        Parameters
        ----------
        porosity : float
            Volume of the pores over the whole volume, above 0 to 1.
        permeability : float
            Permeability K (m²).
        forchheimer : float, optional
            Forchheimer coefficient (no unit). Default: Ergun's
            ``1.75 / sqrt(150 porosity**3)``; 0 gives the linear drag alone."""
        return self.solver.add_porous(porosity, permeability / self.units.dx**2, forchheimer)

    def update_porous(self, id: int, porosity: float, permeability: float,
                      forchheimer: float | None = None) -> None:
        """Change a porous medium of :meth:`add_porous` or a porous shape of
        :meth:`add_geometry`, with the arguments of :meth:`add_porous`. ``id`` is what that call returned;
        ``porosity``, ``permeability`` (m²) and ``forchheimer`` are the new values."""
        self.solver.update_porous(id, porosity, permeability / self.units.dx**2, forchheimer)

    def _face_stress(self, face, stress):
        """Stress of a free-slip face on the fluid (lattice units, one component
        per axis): the wind ``stress`` (the components along the other axes, or
        None) and, on the vertical axis with a Stokes drift, nu du_s/dn, so
        that the wind acts on the Eulerian mean."""
        axis, _ = self._face(face)
        total = _np.zeros(self.dim)
        if stress is not None:
            total[[a for a in range(self.dim) if a != axis]] = stress
        if self._drift is not None and axis == 2:
            sign = -1.0 if face[1] == "-" else 1.0
            zf = self.origin[2] + (0 if sign < 0 else self.shape[2])
            nu = (self._tau0() - 0.5) / 3.0
            h = 0.5 ** (self.levels - 1)   # the smallest cell of the grid (1 on a uniform grid)
            total[:2] += sign * nu * (self._drift(zf + 0.5 * h) - self._drift(zf - 0.5 * h)) / h
        return total

    def _flux_robin(self, scalar, scalar_bc, scalar_transfer):
        """Per-scalar lists for the solver, with the flux of "flux" entries
        and the transfer coefficients converted to lattice units (dt / dx)."""
        def seq(a):
            return isinstance(a, (list, tuple, _np.ndarray))
        given = {"scalar": scalar, "scalar_bc": scalar_bc, "scalar_transfer": scalar_transfer}
        lengths = {k: len(v) for k, v in given.items() if seq(v)}
        n = max(lengths.values(), default=1)
        if any(m != n for m in lengths.values()):
            raise ValueError(
                "scalar, scalar_bc and scalar_transfer given as lists need one entry per "
                "scalar, the same number in each: got "
                + ", ".join(f"{m} in {k}" for k, m in lengths.items()))
        values, bcs, transfer = (list(v) if seq(v) else [v] * n for v in given.values())
        velocity = self.units.factor("velocity")
        for s, bc in enumerate(bcs):
            if bc not in _SCALAR_BCS:
                raise ValueError(f"scalar_bc must be one of {_SCALAR_BCS}, got {bc!r}")
            if bc in ("flux", "robin") and values[s] is None:
                raise ValueError(
                    f"scalar_bc '{bc}' needs scalar=: "
                    + ("the flux into the fluid (the scalar's unit times m/s)" if bc == "flux"
                       else "the value of the surroundings (the scalar's unit)")
                    + (f", entry {s} of the list" if n > 1 else ""))
            if bc == "flux":
                values[s] = float(values[s]) / velocity
            if bc == "robin" and transfer[s] is None:
                raise ValueError(
                    "scalar_bc 'robin' needs scalar_transfer=: the transfer coefficient in m/s"
                    + (f", entry {s} of the list" if n > 1 else "")
                    + " (0 gives an insulated face)")
            h = 0.0 if transfer[s] is None else float(transfer[s])
            if not h >= 0.0:
                raise ValueError(f"scalar_transfer must not be negative (m/s), got {h:g}")
            transfer[s] = h / velocity
        return values, bcs, transfer

    # ---- forcing, initial state, bodies ----------------------------------------
    def set_body_force(self, acceleration=None, pressure_gradient=None,
                       every: float | None = None) -> None:
        """Uniform body force on the fluid. Give exactly one of the two, as a
        vector or as a function of the time t (s) that returns the vector,
        e.g. ``lambda t: (A * np.cos(omega * t), 0.0)``.

        Parameters
        ----------
        acceleration : sequence of float or function, optional
            Vector (m/s²), e.g. gravity ``(0, -9.81)``.
        pressure_gradient : sequence of float or function, optional
            Vector (Pa/m = N/m³), the pressure drop per metre that the force
            stands for: ``(80, 0)`` drives the flow towards +x like a
            pressure falling by 80 Pa per metre along x (the usual way to
            drive a periodic channel).
        every : float, optional
            For a function of time: time (s) between two evaluations, rounded
            to whole time steps; the force is constant in between, with its
            value at the middle. Default: every time step.

        Notes
        -----
        A force that depends on time is second order in the time step (and in
        ``every``), on every level of a refined grid. The start velocity is the same whether the function
        is given before or after :meth:`set_velocity`. Not with
        ``run_probes``, the adjoint or ``lattiflow.ecs``.
        """
        if (acceleration is None) == (pressure_gradient is None):
            raise ValueError("give exactly one of acceleration (m/s^2) or pressure_gradient (Pa/m)")
        value, kind = ((acceleration, "acceleration") if acceleration is not None
                       else (pressure_gradient, "force_density"))
        if kind == "acceleration" and self._fluids is not None:
            raise ValueError(_USE_GRAVITY)
        self._acceleration = kind == "acceleration" and (callable(value) or bool(_np.any(value)))
        if callable(value):
            def update(step, k):
                self.solver.body_force = self.units.to_lattice(value(self._force_time(step, k)), kind)

            self._set_timed_force("body force", every, update)
        else:
            self._steady("body force", every)
            self.solver.body_force = self.units.to_lattice(value, kind)
        self._renew_rest_pressure()

    def _force_time(self, step, k):
        """Time (s) of the force for the steps ``step`` to ``step + k``: their
        middle, counted at the ends of the steps, on every level
        (docs/source-sponge-guide.md section 1.4); ``step`` itself for k = 0."""
        return (step + (k + 1) / 2 if k else step) * self.units.dt

    def _steady(self, name, every):
        """The term ``name`` no longer depends on time."""
        if every is not None:
            raise ValueError("every= is for a function of the time t")
        _drop_timed(self.solver, name)

    def set_body_force_field(self, acceleration=None, pressure_gradient=None,
                             every: float | None = None) -> None:
        """Body force that varies in space, and in time if you like, added to
        the uniform one of :meth:`set_body_force`. Give one of the two;
        without any the force is removed. Call it before :meth:`set_velocity`
        (with a function of time the order does not matter).

        Parameters
        ----------
        acceleration : function or array, optional
            Force per unit mass (m/s²): a function ``f(x, y[, z])`` of
            position (m), given arrays, that returns the ``dim`` components,
            evaluated on every level of a refined grid; or an array of shape
            ``(dim, *shape)`` on the fluid cells (on a refined grid the
            level-0 cells, interpolated linearly in finer ones). A function
            with one more argument, ``f(x, y[, z], t)``, also depends on the
            time t (s); parameters come from the surrounding code, e.g.
            ``lambda x, y, t: (A * np.sin(k * y) * np.cos(omega * t), 0.0)``.
            :func:`lattiflow.formula` around the function lets the solver
            evaluate it, much faster than Python for a
            function of time, and with the velocity ``u, v, w`` and the
            scalars as further arguments::

                sim.set_body_force_field(acceleration=lf.formula(
                    lambda u, v, c: (-a * c * u, -a * c * v)))
        pressure_gradient : function or array, optional
            The same as a force per unit volume (Pa/m = N/m³), see
            :meth:`set_body_force`.
        every : float, optional
            For a function of time: time (s) between two evaluations, rounded
            to whole time steps; the force is constant in between, with its
            value at the middle. Default: every time step, which is exact to
            second order but slow on a GPU (the values are computed by NumPy
            and copied); docs/source-sponge-guide.md has the cost and the
            error. A uniform force is much cheaper in :meth:`set_body_force`.

        Notes
        -----
        A drag ``-k u`` in a formula is explicit in time: the run can blow up
        above ``k dt = 0.33`` (0.2 with a relaxation time above 1.5; with
        ``collision="bgk"`` at most ``6 nu dt / dx²``, with "trt" and "mrt" at
        most ``0.2 + 120 nu dt / dx²``). :meth:`run` warns once, and
        :func:`lattiflow.check` has it under ``drag``.

        A constant part in a formula, such as the 10 in ``10 + T``, changes only
        the pressure between two walls, but on the lattice pressure is density.
        :meth:`run` warns once when this changes the density by more than 5 %
        across the box, and says what to subtract (``constant_force`` in
        :func:`lattiflow.check`).

        Replaces the field set before. The force that holds a curved
        ``background_velocity`` is separate and stays. Not stored in a
        checkpoint. Not with a phase field or the adjoint: the run raises an
        error.
        """
        if acceleration is not None and pressure_gradient is not None:
            raise ValueError("give one of acceleration (m/s^2) or pressure_gradient (Pa/m)")
        value, kind = ((acceleration, "acceleration") if pressure_gradient is None
                       else (pressure_gradient, "force_density"))
        self._force_formula = None
        if isinstance(value, _Formula):
            self._steady("body force field", every)
            self._force_formula = (value, float(self.units.to_lattice(1.0, kind)))
            self._put_force_field(None)
            return
        if callable(value) and self._takes_time(value, kind.replace("_", " ")):
            def update(step, k):
                t = self._force_time(step, k)
                self._put_force_field(self._in_lattice(self._vector_function(
                    lambda *x: value(*x, t), kind.replace("_", " ")), kind))

            self._set_timed_force("body force field", every, update)
            return
        self._steady("body force field", every)
        if callable(value):
            force = self._in_lattice(self._vector_function(value, kind.replace("_", " ")), kind)
        elif value is not None:
            force = self.units.to_lattice(self._pad(value, "a force per cell", lead=(self.dim,)), kind)
        else:
            force = None
        self._put_force_field(force)

    def _put_force_field(self, force):
        """Give the solver ``force`` (lattice units: a function of its cell
        coordinates, an array or None) plus the force that holds the background
        and the viscous force of the Stokes drift."""
        self._field_force = force
        if self._hold:
            hold = self._in_lattice(self._hold_force, "acceleration")
            add = force
            if add is None:
                force = hold
            elif callable(add):
                def force(*pts):
                    return hold(*pts) + add(*pts)
            else:
                def force(*pts):
                    return hold(*pts) + _np.stack([_interpolate(c, pts) for c in add])
        if callable(force) and not self._refined:
            force = self._on_solver_cells(force)
        if self._drift is not None and self._refined:
            force = self._drift_force_on_levels(force)
        elif self._drift is not None:
            force = self._drift_force() + (0.0 if force is None else force)
        self.solver.set_body_force_field(force)
        if self._force_formula is not None:
            formula, factor = self._force_formula
            names, axes = self._formula_inputs()
            self.solver._set_force_formula(formula, names.index, names, axes, factor, self.units.dt,
                                           self.units.dx / self.units.dt, self.units.lattice_velocity)

    def _formula_inputs(self):
        """The names of the scalars and the positions (m) for the formulas of reactions.py."""
        names = [f"c{k}" if n is None else n for k, n in enumerate(self._names)]
        dx = self.units.dx  # the solver counts the cells, the refined one gives their centres
        half = 0.0 if self._refined else 0.5
        return names, {a: (lo + (half - pad[0]) * dx, dx)
                       for a, lo, pad in zip("xyz", self.lower, self._pads) if a not in names}

    def _tau0(self):
        """Relaxation time of the solver (of level 0 on a refined grid)."""
        return self.solver.tau(0) if self._refined else self.solver.tau

    def _cell_size(self, z):
        """Size (in level-0 cells) of the cells of a refined grid whose centres are at the
        heights ``z`` of the solver's grid: the centres of level L are at (k + 1/2) 2^-L."""
        h = _np.ones(_np.shape(z))
        for level in range(1, self.levels):
            h[(z * 2 ** level) % 1.0 == 0.5] = 0.5 ** level
        return h

    def _in_fluid(self, z):
        """The heights ``z`` of the solver's grid that are inside the box."""
        return (z > self.origin[2]) & (z < self.origin[2] + self.shape[2])

    def _drift_force_on_levels(self, add):
        """As :meth:`_drift_force` on a refined grid, plus ``add``: a function of the
        solver's cell coordinates. Every level takes the difference on its own cell size."""
        def force(x, y, z):
            h = self._cell_size(z)
            lap = (self._drift(z + h) - 2.0 * self._drift(z) + self._drift(z - h)) / h**2
            out = _np.zeros((3,) + z.shape)
            out[:2] = _np.where(self._in_fluid(z), -(self._tau0() - 0.5) / 3.0 * lap, 0.0)
            if callable(add):
                out = out + add(x, y, z)
            elif add is not None:
                out = out + _np.stack([_interpolate(c, (x, y, z)) for c in add])
            return out

        return force

    def _drift_force(self):
        """The force per cell -nu u_s'' of the Stokes drift (lattice units, on
        the solver's grid) in every fluid cell; its part at a free-slip face
        is in :meth:`_face_stress`."""
        force = _np.zeros((self.dim,) + self.solver.shape)
        z = self.origin[2] + _np.arange(self.shape[2]) + 0.5  # the fluid planes
        lap = self._drift(z + 1.0) - 2.0 * self._drift(z) + self._drift(z - 1.0)
        nu = (self.solver.tau - 0.5) / 3.0
        force[:2, :, :, self._inner[2]] -= nu * lap[:, None, None, :]
        return force

    def set_gravity(self, gravity) -> None:
        """Set ``gravity``, a vector (m/s²), e.g. ``(0, -9.81)``. With two
        fluids (:meth:`add_phase_field`) it is the weight of each fluid, the
        force ``density * gravity`` with the density of the cell. Otherwise it
        is for the buoyancy of scalars and acts only through ``expansion`` in
        :meth:`add_scalar`, and for the weight of free bodies (``density`` of
        :meth:`add_geometry`) and of grains (:meth:`add_particles`); a uniform force on all the fluid is
        :meth:`set_body_force`."""
        if self._buoyancy is not None:
            raise ValueError("this simulation gives the buoyancy of its scalars with "
                             "buoyancy= in add_scalar, which already holds gravity; use "
                             "either that or set_gravity with expansion=, not both")
        self._gravity_set = True
        self.solver.gravity = self.units.to_lattice(gravity, "acceleration")
        self._renew_rest_pressure()

    # ---- two fluids --------------------------------------------------------------
    def add_phase_field(self, density, surface_tension: float, viscosity=None,
                        width: float | None = None, mobility: float | None = None,
                        scheme="lattice") -> None:
        """Two fluids that do not mix, a light and a heavy one, with a surface
        tension between them, e.g. bubbles, drops or layers. Call it after
        :meth:`set_boundary`, then :meth:`set_gravity` and :meth:`set_phase`,
        which puts the fluids in place::

            sim = lf.Simulation((0.02, 0.04), ref_length=5e-3, cells=40, ref_velocity=0.1,
                                viscosity=1e-5, periodic=(True, False))
            sim.add_phase_field(density=(900, 1000), viscosity=(5e-5, 1e-5), surface_tension=0.03)
            sim.set_gravity((0, -9.81))
            sim.set_phase(distance=lambda x, y: np.hypot(x - 0.01, y - 0.01) - 2.5e-3)  # a drop of oil
            sim.run(time=0.2)
            phi, u = sim.phase(), sim.velocity()

        The phase ``phi`` is 0 in the light fluid and 1 in the heavy one and
        changes smoothly across the interface, over a few cells
        (docs/multiphase-guide.md). Density and dynamic viscosity follow it.

        Parameters
        ----------
        density : sequence of 2 floats
            Densities (light, heavy) in kg/m³. The ``density`` of the
            constructor is then only a scale and does not change the results.
        surface_tension : float
            Surface tension (N/m).
        viscosity : float or sequence of 2 floats, optional
            Kinematic viscosities (light, heavy) in m²/s, or one number for
            both. Default: the ``viscosity`` of the constructor for both.
        width : float, optional
            Width of the interface (m), default 4 cells; on a refined grid
            cells of the finest level. Bubbles and drops should be at least 10
            times as large.
        mobility : float, optional
            Coefficient (m²/s) that keeps the profile of the interface sharp;
            a numerical parameter. Default: 0.02 cells² per time step; on a
            refined grid cells and time steps of the finest level.
        scheme : str, optional
            How the interface is moved. ``"lattice"`` (default): by lattice
            Boltzmann populations of its own. ``"weno5"``: by finite volumes,
            for the same equation, while the flow stays lattice Boltzmann. It
            needs about 40 % fewer values per cell, keeps the amount of each
            fluid to round-off, and takes more time per step.

        Notes
        -----
        A time step that is too long for the surface tension, or a viscosity
        too small for the density ratio, gives a :class:`UnitsWarning`. The
        interface meets a wall (resting or moving) at the ``contact_angle`` of
        :meth:`set_boundary`, default 90 degrees. A second call changes the
        parameters and keeps the state. Not with scalars, porous
        zones, bodies other than method="staircase", faces other than walls
        and periodic ones, a sponge or a large-eddy model.

        On a refined grid the interface must lie in the finest
        level: ``refine=[]`` with :meth:`set_adaptive_refinement` moves that level with it, and
        a box of ``refine`` that is large enough holds it in one place. The run
        stops with an error if the interface comes to the edge of the level.
        The result is that of a uniform grid with the cells of the finest
        level.
        """
        _combinations.adding(self.solver, "two_fluids")
        if self._flow is not None:
            raise NotImplementedError("two fluids (add_phase_field) start from rest: they cannot "
                                      "be used with background_velocity yet")
        if self._acceleration:
            raise ValueError(_USE_GRAVITY)
        for face, (_, kind) in self._faces.items():
            if kind != "wall":
                raise NotImplementedError(_FLUID_FACES.format(kind, face))
        u, dx = self.units, self.units.dx
        rho = _np.atleast_1d(_np.asarray(density, dtype=_np.float64))
        if rho.shape != (2,) or not 0 < rho[0] <= rho[1]:
            raise ValueError("density must be the densities of the two fluids (kg/m^3), the "
                             f"light fluid first, got {density!r}")
        nu = _np.atleast_1d(_np.asarray(u.viscosity if viscosity is None else viscosity,
                                        dtype=_np.float64))
        if nu.shape not in ((1,), (2,)) or not (nu > 0).all():
            raise ValueError("viscosity must be the kinematic viscosities of the two fluids "
                             f"(m^2/s), the light fluid first, or one number, got {viscosity!r}")
        nu = _np.broadcast_to(nu, (2,))
        if self._following is not None and (self._following[0] is not None or self._following[3]):
            raise ValueError(_FLUID_FOLLOW)
        self._fluids_given = dict(density=density, surface_tension=surface_tension,
                                  viscosity=viscosity, width=width, mobility=mobility, scheme=scheme)
        up, dx = 2 ** (self.levels - 1), self.cell_size()  # cells and time steps of the finest level
        width = 4 * dx if width is None else float(width)
        mobility = 0.02 * dx**2 / (u.dt / up) if mobility is None else float(mobility)
        self.solver.add_phase_field(
            *u.to_lattice(rho, "density"), *u.to_lattice(nu, "viscosity"),
            sigma=u.to_lattice(surface_tension, "force_per_length"), width=width / dx,
            mobility=u.to_lattice(mobility, "viscosity"), scheme=scheme)
        first = self._fluids is None
        self._fluids = dict(density=tuple(rho.tolist()), viscosity=tuple(nu.tolist()),
                            surface_tension=float(surface_tension), width=width, mobility=mobility)
        if first and self._following is not None:
            self._set_follow()
        if not self._refined:  # else at the start of the run, when the finest level is known
            self._check_fluids()
        self._renew_rest_pressure()

    def _check_fluids(self):
        """Warn about a time step or a viscosity that the two-phase solver does not hold
        (docs/multiphase-guide.md section 6.6); refined grid: on the finest level, where the
        interface is."""
        u, f = self.units, self._fluids
        up = 2 ** (self.levels - 1)
        dx, dt = u.dx / up, u.dt / up
        # a capillary wave of two cells must not travel half a cell in a time step
        limit = _math.sqrt(sum(f["density"]) * dx**3 / (4 * _math.pi * f["surface_tension"])) \
            if f["surface_tension"] else _math.inf
        if dt > 0.7 * limit:
            _warnings.warn(
                f"the time step {dt:.3g} s is long for this surface tension: the capillary limit "
                f"is {limit:.3g} s and the run can blow up near it. Use "
                f"lattice_velocity={0.5 * u.lattice_velocity * limit / dt:.2g} or less.",
                UnitsWarning, stacklevel=3)
        nu = up * float(u.to_lattice(min(f["viscosity"]), "viscosity"))
        ratio = f["density"][1] / f["density"][0]
        if self.solver.collision == "bgk" and ratio > 10 and nu < 0.03:
            _warnings.warn(
                f"collision='bgk' is unstable at a density ratio of {ratio:.3g} with a viscosity of "
                f"{nu:.2g} in lattice units (it needs about 0.03): use collision='trt' or 'mrt', or more "
                f"cells or a higher lattice_velocity.", UnitsWarning, stacklevel=3)
        for v in set(f["viscosity"]) - {u.viscosity}:
            for k in {1, up}:
                Units(u.dx / k, u.dt / k, u.rho0, viscosity=v)  # warns about its relaxation time

    def _fluid_tau(self, viscosity):
        return 0.5 + 2 ** (self.levels - 1) * float(self.units.to_lattice(viscosity, "viscosity")) / _CS2

    def set_phase(self, phi=None, distance=None, pressure=None) -> None:
        """Put the two fluids of :meth:`add_phase_field` in place, at rest, and
        set the time to 0. Give ``distance`` or ``phi``, as a function of the
        position (m), given arrays, or an array of shape ``shape`` (refined
        grid: on the uniform grid of the finest level, as :meth:`coordinates`).

        Parameters
        ----------
        phi : function or array, optional
            The phase: 0 in the light fluid, 1 in the heavy one.
        distance : function or array, optional
            Distance to the interface (m), positive in the heavy fluid and
            negative in the light one, e.g.
            ``lambda x, y: np.hypot(x - xc, y - yc) - R`` for a bubble of the
            light fluid, or ``lambda x, y: y - h`` for the heavy fluid above
            the height h. It sets the smooth profile of the interface,
            ``phi = 1/2 + 1/2 tanh(2 distance / width)``.
        pressure : float, function or array, optional
            Start pressure (Pa). Default: the pressure that the fluids at rest
            take at once under gravity (:meth:`set_gravity`), the uniform body
            force (:meth:`set_body_force`) and surface tension, zero on average
            at the interface. From any other pressure
            the run starts with sound waves, which the fluids hardly damp. The
            error of the method grows with the size of the pressure at the
            interface; at a density ratio of 1000 a large one gives a wrong
            flow. On a refined grid it is computed on the uniform grid of
            the finest level.
        """
        given = dict(phi=phi, distance=distance, pressure=pressure)
        if self._fluids is None:
            raise RuntimeError("set_phase: call add_phase_field first")
        if (phi is None) == (distance is None):
            raise TypeError("set_phase needs one of phi (0 in the light fluid, 1 in the heavy one) "
                            "and distance (m, positive in the heavy fluid)")
        if distance is not None:
            phi = 0.5 + 0.5 * _np.tanh(2 * self._on_fluid_cells(distance, "distance")
                                       / self._fluids["width"])
        else:
            phi = self._on_fluid_cells(phi, "phi")
            if not (phi.min() > -0.1 and phi.max() < 1.1):
                raise ValueError(f"phi goes from 0 (light fluid) to 1 (heavy fluid), got values from "
                                 f"{phi.min():.3g} to {phi.max():.3g}; a distance is distance=")
        self._restart_timed()
        self._phase_rest = pressure is None
        self._put_phase(phi, None if pressure is None else self.units.to_lattice(
            self._on_fluid_cells(pressure, "pressure"), "pressure"))
        self._phase_given = given

    def _on_fluid_cells(self, value, what):
        """A number, an array on the fluid cells or a function of the position (m)
        as an array on the solver's grid (refined: on the fluid cells of the finest level)."""
        if callable(value):
            value = value(*_np.meshgrid(*self.coordinates(), indexing="ij"))
        shape = tuple(n << self.levels - 1 for n in self.shape)
        if _np.ndim(value) == 0:
            value = _np.full(shape, float(value))
        if not self._refined:
            return self._pad(value, what)
        value = _np.asarray(value, dtype=_np.float64)
        if value.shape != shape:
            raise ValueError(f"{what} must have shape {shape} (the cells of the finest level, as "
                             f"coordinates(); call set_adaptive_refinement() before set_phase), "
                             f"got {value.shape}")
        return value

    def _on_levels(self, a):
        """An array on the fluid cells of the finest level as a function of the solver's cell
        coordinates: its mean over each cell of the level that is asked for."""
        grids = [a]
        for _ in range(self.levels - 1):
            pairs = [k for n in grids[0].shape for k in (n // 2, 2)]
            grids.insert(0, grids[0].reshape(pairs).mean(tuple(range(1, len(pairs), 2))))

        def values(*pts):  # the cells of one level: their centres are odd multiples of h/2
            first = float(_np.ravel(pts[0])[0])
            level = next(k for k in range(len(grids)) if first * 2 ** (k + 1) % 2 == 1)
            at = [_np.floor((p - o) * 2**level).astype(int) for p, o in zip(pts, self.origin)]
            return grids[level][tuple(i % n if per else _np.clip(i, 0, n - 1) for i, n, per
                                      in zip(at, grids[level].shape, self.periodic))]
        return values

    def _put_phase(self, phi, pressure=None):
        """Give the solver ``phi`` and the start pressure (lattice units, both as
        :meth:`_on_fluid_cells` gives them); without one, that of the fluids at rest."""
        if self._refined:
            self.solver.set_phase(self._on_levels(phi), self._on_levels(
                self._rest_pressure(phi) if pressure is None else pressure))
            return
        if pressure is None:
            pressure = self._pad(self._rest_pressure(phi[self._inner]), "pressure")
        self.solver.set_phase(phi, pressure)

    def _renew_rest_pressure(self):
        """The start pressure of set_phase again, after a change of the fluids or the forces."""
        if self._refined:
            if self._phase_given is not None and self.solver.time_step == 0:
                self.set_phase(**self._phase_given)
        elif self._phase_rest and self.solver.time_step == 0:
            self._put_phase(self.solver.phase())

    def _rest_pressure(self, phi):
        """The pressure (lattice units, fluid cells) that the two fluids at rest take at once
        under gravity, the uniform body force and surface tension, zero on average at the
        interface. Refined grid: on the uniform grid of the finest level, in its units (there
        the numbers of p are the same on every level)."""
        if self._refined and "body force" in self.solver._timed:  # waits for the blocks: its value at t = 0
            self.solver._timed["body force"][1](0, 0)
        to, f, up = self.units.to_lattice, self._fluids, 2 ** (self.levels - 1)
        light, heavy = to(f["density"], "density")
        rho = light + _np.clip(phi, 0, 1) * (heavy - light)  # clipped as in the solver
        sigma, width = up * to(f["surface_tension"], "force_per_length"), f["width"] / self.cell_size()
        sigma /= 1 - 4 / (3 * width**2) + 3 / width**4  # as set_interface() in phase_field.hpp
        fluid = _np.ones(phi.shape, bool) if self._refined else self.solver.geometry[self._inner] == 0
        faces = _open_faces(fluid, self.periodic)
        step = [open_ * (_np.roll(phi, -1, a) - phi) for a, open_ in enumerate(faces)]
        # surface tension: mu grad(phi), mu the chemical potential (docs/methods.md section 18)
        mu = (48 * sigma / width * phi * (phi - 1) * (phi - 0.5)
              - 1.5 * sigma * width * _net_outflow(step))
        force = [g / up * (rho + _np.roll(rho, -1, a)) / 2 + b / up
                 + (mu + _np.roll(mu, -1, a)) / 2 * step[a]
                 for a, (g, b) in enumerate(zip(self.solver.gravity, self.solver.body_force))]
        p = _balancing_pressure(rho, force, faces, self.periodic)
        weight = phi * (1 - phi)
        return p - (weight * p).sum() / weight.sum() if weight.sum() > 0 else p

    def phase(self, level: int | None = None) -> _np.ndarray:
        """The phase of :meth:`add_phase_field`, shape ``shape``: 0 in the light
        fluid, 1 in the heavy one, 1/2 at the interface. Also ``sim["phi"]``.
        Refined grid, and ``level``: as :meth:`velocity`."""
        level = self._level(level)
        if self._refined:
            return self._cells(self.solver.phase(level), level)
        return self.solver.phase()[self._inner]

    def set_reference_state(self, remove: bool = False) -> None:
        """Take the current state (flow and scalars) as the reference state:
        from now on the state that ``lattiflow.ecs`` works on
        (``solver.populations()``, ``ecs.FlowMap.state()``) is the difference
        from it, the fluctuation about a base flow, and the base flow is
        exactly the state 0 (:meth:`Solver.set_reference` has the details).
        The current state must be the steady base flow: bring the simulation
        to it first (plane Couette flow: the moving walls, then a run or
        ``ecs.newton`` until it no longer changes), call this, then make the
        ``ecs.FlowMap``. Call it again after a change of the viscosity, a
        force or a boundary. :meth:`velocity`, :meth:`pressure` and all other
        results stay those of the total flow. ``remove=True`` removes the
        reference. Not on a refined grid, and not with a finite-volume scalar."""
        if self._refined:
            raise NotImplementedError("a reference state is not available on a refined grid yet")
        self.solver.set_reference(None)
        if not remove:
            fields = range(-1, self.solver.num_scalars)
            for field, f in [(i, self.solver.populations(i)) for i in fields]:  # all read, then set
                self.solver.set_reference(f, field)

    def set_velocity(self, velocity, total: bool = True) -> None:
        """Initial velocity (m/s) at the reference density: one vector for
        all cells, an array of shape ``(dim, *shape)`` (on a refined grid
        the level-0 cells, as ``coordinates(level=0)``: finer cells take the
        value of the level-0 cell that holds them), or a function
        ``f(x, y[, z])`` of position (m) that returns the ``dim`` components,
        evaluated on every level. ``total=False``: ``velocity`` (a vector, a
        function or, on a uniform grid, an array) comes on top of
        ``background_velocity``. After a run the time starts again at 0;
        bodies that have moved stay where they are, with a warning."""
        if self._fluids is not None:
            raise NotImplementedError("two fluids (add_phase_field) start from rest: an initial "
                                      "velocity is not available yet")
        if not total:
            if self._flow is None:
                raise ValueError("total=False needs background_velocity in the constructor")
            if (not callable(velocity) and not self._refined
                    and _np.shape(velocity) == (self.dim, *self.shape)):
                self.set_velocity(_np.asarray(velocity) + self._background_on_cells())
                return
            if not callable(velocity) and _np.shape(velocity) != (self.dim,):
                raise ValueError("with total=False give a vector, a function of position or, on "
                                 "a uniform grid, an array of shape (dim, *shape)")
            add = self._vector_function(velocity if callable(velocity) else lambda *pts: velocity,
                                        "velocity")
            self.set_velocity(lambda *pts: self._flow(*pts) + add(*pts))
            return
        self._restart_timed()
        if callable(velocity):
            f = self._in_lattice(self._vector_function(velocity, "velocity"))
            if not self._refined:
                f = self._on_solver_cells(f)
            self.solver.set_fields(1.0, f)
            return
        v = self.units.to_lattice(velocity, "velocity")
        if v.shape == (self.dim,):
            self.solver.set_uniform(1.0, v)
            return
        self.solver.set_fields(1.0, self._pad(v, "velocity", lead=(self.dim,)))

    def add_geometry(self, shape, scale: float = 1.0, offset=0.0, method: str = "auto",
                     velocity=None, angular_velocity=None, spring=None,
                     porosity: float | None = None, permeability: float | None = None,
                     forchheimer: float | None = None, max_level: int | None = None,
                     contact_angle: float = 90.0, fluid: str = "outside", scalar=None,
                     scalar_bc="auto", density: float | None = None) -> int:
        """Add a solid body and return its id (for :meth:`force`). It rests,
        moves as prescribed (``velocity``, ``angular_velocity``), hangs on a
        spring and moves under the force of the fluid (``spring``), or falls
        and rises freely (``density``). With
        ``porosity`` the shape is a porous zone instead: fluid flows through
        it and feels a drag.

        Call after :meth:`set_boundary`. The same call was named ``add_body``
        before; that name still works.

        On a refined grid the methods are the same and "auto" is
        "interpolated" too: the wall distances come from the shape with the
        cell size of the level around the body. The body must then lie inside
        one level, its surface at least 2 cells of that level away from the
        other levels (with "ibm": 3 cells); the first run reports the place
        otherwise. Put the finest level around the body, or use "staircase",
        which may cross a level edge along the cell faces. On a refined grid
        add the bodies before the first run. The level around a moving body
        must cover its whole path (the run stops otherwise and names the
        place in level-0 cells of ``solver``). With adaptive refinement
        (``refine="adaptive"``, :meth:`set_adaptive_refinement`) there is
        nothing to give: the blocks around every shape are on its level from
        the first step on, and those around a moving body go with it.

        Parameters
        ----------
        shape : array, path or mesh
            2D: a polygon, array of shape (n, 2), e.g.
            ``lattiflow.circle(centre, radius)``; 3D: an STL file path, a
            :class:`Mesh` or ``(vertices, triangles)``. Coordinates in metres
            after ``position = scale * coordinates + offset``, in the
            coordinates of the domain (``x``, ``y``, ``z`` of the constructor).
        scale : float
            Metres per unit of the shape's coordinates (1e-3 for an STL file
            in millimetres). Default 1: the shape is in metres.
        offset : float or sequence of float
            Shift (m), a number or one value per axis.
        method : str
            "auto" (= "interpolated": wall at its exact position),
            "staircase" or "ibm", as in :meth:`Solver.add_geometry`. A moving
            body is always "ibm" (markers on the surface force the fluid).
        velocity : sequence of float or function of t, optional
            Velocity of the body (m/s), constant until
            :meth:`set_body_motion` changes it, or a function ``f(t)`` of the
            time (s) that returns it, e.g.
            ``lambda t: (0.0, A * omega * np.cos(omega * t))`` for the
            displacement ``A sin(omega t)``. Along a free axis of
            ``spring``: the velocity at the start, no function.
        angular_velocity : float, sequence of 3 floats or function of t, optional
            Rotation about the centre of the body (rad/s), positive
            counter-clockwise in 2D; a vector in 3D; or a function ``f(t)``.
        spring : dict, optional
            Mounts the body on a spring: along its free axes it obeys
            ``m x'' + c x' + k x = F`` with x the displacement from where it
            was added and F the force of the fluid. In 2D a body stands for a
            cylinder, and m, c, k and F are per metre of depth. Keys:

            - ``mass`` m (3D: kg; 2D: kg/m), or ``mass_ratio``, m over the
              mass of the fluid that the body displaces;
            - ``stiffness`` k (3D: N/m; 2D: N/m per metre of depth = N/m²),
              or ``reduced_velocity`` ``U / (f_n D)`` with the flow speed
              ``U`` (m/s) and the size ``D`` (m), ``f_n = sqrt(k/m) / (2 pi)``;
            - ``damping``, the ratio ``c / (2 sqrt(k m))`` (no unit), or
              ``damping_coefficient`` c (3D: kg/s; 2D: kg/(m s)), which needs
              ``mass`` and ``stiffness``. Default: no damping;
            - ``dof``: the free axes, "y" (default), "x", "xy", ...;
            - ``inertia`` I (2D: kg m² per metre of depth = kg m): the flow
              turns the body about its centre too, ``I a'' + c_t a' + k_t a =
              T`` with the angle ``a`` (rad) since it was added and the torque
              T of the fluid; ``c_t = 2 damping sqrt(k_t I)``. For now in 2D;
            - ``torsion`` k_t (2D: N m per rad and metre of depth = N): the
              spring against turning. Default 0, nothing holds it back.

            A flap that only turns (none of the keys for a shift)::

                flap = sim.add_geometry(shape, spring=dict(inertia=0.5, torsion=2.0))
                sim.run(time=5.0)
                angle = sim.body_history(flap)["angle"]

            It turns about the centre of its surface; ``angular_velocity`` is
            the value at the start.
            The motion is returned by :meth:`body_history`. Checked in 2D
            for a mass ratio of 0.5 and above: docs/methods.md section 13.1.
        density : float, optional
            A free body of this density (kg/m³), the same everywhere in it: it
            falls or rises by its weight less that of the fluid it displaces,
            and shifts and turns by the force and torque of the fluid, in 3D
            about every axis. Give the gravity with :meth:`set_gravity`::

                sim.set_gravity((0, 0, -9.81))
                ball = sim.add_geometry(lf.sphere((0, 0, 0.1), 0.0075), density=1120.0)
                sim.run(time=1.0)
                path = sim.body_history(ball)

            ``velocity`` and ``angular_velocity`` are the values at the start.
            There is no model for a contact: the run stops with a message when
            the body comes within about two cells of a wall or three of another body.
            On a refined grid its level must cover the way, or the blocks go
            with it (``refine="adaptive"``). Not with ``spring``, ``porosity``
            or a scalar with ``buoyancy=`` (give that one ``expansion=``).
        porosity : float, optional
            Fraction eps of the volume that holds fluid, above 0 and at most 1.
            The cells with their centre in the shape become a porous zone:
            the fluid in them feels the force per mass
            ``-eps viscosity / K u - eps F / sqrt(K) |u| u``, with u the
            velocity averaged over solid and fluid. Give
            each zone its own call, before or after the bodies. With
            ``velocity``, ``angular_velocity`` or ``spring`` the porous shape
            moves like a body: the medium then fills the covered part of
            every cell, the drag acts on the velocity relative to the body,
            and the mass of ``spring`` is that of the solid matrix (the fluid
            in the pores is carried by the drag). On a refined grid a zone
            lies inside one level, and a shape that moves follows the rules
            of a moving body (its level covers its path, or the blocks go
            with it with ``refine="adaptive"``). The id is for
            ``solver.update_porous`` (lattice units).
        permeability : float, optional
            Permeability K (m²) of the porous zone; needed with ``porosity``.
        forchheimer : float, optional
            Coefficient F of the drag that is quadratic in u (no unit), 0 for
            none. Default: ``1.75 / sqrt(150 eps**3)`` (Ergun, a bed of spheres).
        max_level : int, optional
            With adaptive refinement: the level of the blocks around this
            shape, 0 (the grid of ``cells``) or more; each level halves the
            cell size. The blocks around the shape are on exactly this level
            all the time, whatever the shape is (a body at rest or moving, a
            porous zone)::

                sim = lf.Simulation(..., refine="adaptive")
                wing = sim.add_geometry(shape, max_level=3)   # 8 times the cells across it
                post = sim.add_geometry(other, max_level=1)

            Default: the ``max_level`` of :meth:`set_adaptive_refinement`, or
            the level of a finer box of ``refine`` that the shape lies in. A
            box that is finer than a ``max_level`` given here is an error at
            the start of the run, and so is ``max_level`` without adaptive
            refinement.
        contact_angle : float
            With two fluids (:meth:`add_phase_field`), as in
            :meth:`set_boundary`; only for ``method="staircase"``, the bodies
            that work with them.
        fluid : {"outside", "inside"}
            "inside": the shape is a vessel, not a body. The fluid is inside
            it and everything outside it is solid, so the surface of an
            artery from a scan can be used as it is::

                sim.set_boundary("x-", "velocity", velocity=(0.2, 0, 0))
                sim.set_boundary("x+", "pressure")
                wall = sim.add_geometry("artery.stl", scale=1e-3, fluid="inside")

            The surface must be closed, but its ends may be open where they
            are cut flat. Where blood enters or leaves through a face of the
            box, let the vessel reach beyond that face; the condition of the
            face then acts on the part inside the vessel. For an end anywhere
            else, in any direction, see :meth:`add_opening`.
            The wall is at its exact position between the cells
            (``method="staircase"``: in steps of one cell). It does not move
            and is not porous. On a refined grid (``refine=[]`` is enough)
            the blocks without fluid are not made: a thin vessel in a large
            box then costs about as much as the vessel, not the box.
        scalar : float, dict or sequence, optional
            Value of the scalars on the surface of a shape at rest, by name as
            in :meth:`set_boundary`; add the scalars first::

                body = sim.add_geometry(cylinder, scalar={"T": 1.0})
                chip = sim.add_geometry(square, scalar={"T": 500.0}, scalar_bc="flux")
                q = sim.scalar_flux(body, "T")       # the heat that leaves it

            A scalar that is not named does not pass the surface. Constant in
            time. Not for a shape that moves, a porous one or ``method="ibm"``.
            For the scalars the surface follows the cell faces, with every
            ``method``: between two circles the largest error was up to 2.4
            and 1.5 per cent of the temperature difference with an inner
            radius of 7 and 15 cells.
        scalar_bc : str, dict or sequence of str
            "auto" (default, the same as "value" for a scalar that is given),
            "value", "zero_flux" or "flux". With "flux" ``scalar`` is the flux
            through the surface into the fluid, in the scalar's unit times
            m/s, positive into the fluid, as in :meth:`set_boundary`. It is
            per area of the shape itself, although the cell faces of a slanted
            surface have more. The heat of a circle was up to 3 per cent too
            large with a radius of 7 to 10 cells and up to 1.2 per cent from
            12 cells on, but 4 to 7 per cent where the centres of cells lay
            exactly on the circle: move it by a small part of a cell then.
            :meth:`scalar_flux` gives the heat of the run. "flux" needs
            ``method="auto"``.
        """
        if max_level is not None and not self._refined:
            raise ValueError("add_geometry: max_level is the level of the blocks around a shape with "
                             'adaptive refinement: give refine="adaptive" to Simulation (or refine=[] '
                             "and call set_adaptive_refinement())")
        given = scalar is not None or scalar_bc != "auto"
        if given:
            if porosity is not None or permeability is not None or forchheimer is not None:
                raise NotImplementedError("add_geometry: scalar= is for a solid shape; fluid flows through a "
                                          "porous one (porosity=), which has no surface that holds a value")
            if (velocity is not None or angular_velocity is not None or spring is not None or density is not None
                    or method.lower() == "ibm"):
                raise NotImplementedError("add_geometry: scalar= is for a shape at rest, not yet for one that "
                                          'moves (velocity=, angular_velocity=, spring=) or has method="ibm"')
        if density is not None:
            self._check_free_body(True)
        dx = self.units.dx
        if self._drift is not None:
            raise NotImplementedError("bodies (add_geometry) cannot be used together with a "
                                      "Stokes drift (set_stokes_drift) yet")
        off = _np.broadcast_to(_np.asarray(offset, dtype=_np.float64), (self.dim,))
        place = dict(scale=scale / dx, offset=list((off - self.lower) / dx + self.origin),
                     method=method)
        if max_level is not None:
            place["max_level"] = max_level
        if contact_angle != 90:
            place["contact_angle"] = contact_angle
        if fluid != "outside":
            place["fluid"] = fluid
        if density is not None:
            self._warn_density("add_geometry", density)
            place["density"] = density / self.units.rho0
        if porosity is not None or permeability is not None or forchheimer is not None:
            if porosity is not None and permeability is None:
                raise ValueError("add_geometry: a porous zone needs permeability (m^2) together with "
                                 "porosity")
            motion, timed = {}, callable(velocity) or callable(angular_velocity)
            if timed and spring is not None:
                raise ValueError("a body on a spring takes the velocity at the start, not a function")
            if velocity is not None or angular_velocity is not None:  # a porous shape that moves
                motion = self._motion(velocity, angular_velocity)
            if spring is not None:
                motion["spring"] = self._spring(spring)
            id = self.solver.add_geometry(
                shape, **place, **motion, porosity=porosity, forchheimer=forchheimer,
                permeability=None if permeability is None else permeability / dx**2)
            self._zones = True
            if motion:
                self._moving.add(id)
            self._shape_levels(max_level)
            if spring is not None:
                self._springs.append(id)
            if timed:
                self.set_body_motion(id, velocity, angular_velocity)
            return id
        surface = self._shape_scalar(scalar, scalar_bc, method, contact_angle) if given else None
        motion, timed = {}, callable(velocity) or callable(angular_velocity)
        moved = spring is not None or density is not None  # by the flow
        if timed and moved:
            raise ValueError("a body on a spring or a free one takes the velocity at the start, not a function")
        if velocity is not None or angular_velocity is not None:
            motion = self._motion(velocity, angular_velocity)
            if method.lower() == "auto":  # also when it starts from rest
                place["method"] = "ibm"
        if spring is not None:
            motion["spring"] = self._spring(spring)
        id = self.solver.add_geometry(shape, **place, **motion)
        if surface is not None:
            _set_boundary(self.solver, id, **surface)
        self._bodies = True
        if place["method"].lower() == "ibm" or moved:
            self._moving.add(id)
        else:
            self._surfaces[id] = shape, scale, off, fluid
        self._shape_levels(max_level)
        self._free = self._free or density is not None
        if moved:
            self._springs.append(id)
        if timed:
            self.set_body_motion(id, velocity, angular_velocity)
        return id

    def add_opening(self, centre, normal, radius: float, velocity=None, pressure=None, profile: str = "flat",
                    scalar=None, every: float | None = None) -> int:
        """Let fluid in or out of a vessel (``fluid="inside"`` of
        :meth:`add_geometry`, added before) through a flat cut in any
        direction. Returns the id of the opening. An artery that branches::

            sim = lf.Simulation(..., refine=[])
            wall = sim.add_geometry("artery.stl", scale=1e-3, fluid="inside")
            sim.add_opening(centre=(0, 0, 0), normal=(1, 0, 0), radius=2e-3,
                            velocity=lf.bio.pulse(mean=0.2, period=0.8), profile="parabolic")
            sim.add_opening(centre=(0.04, 0.01, 0), normal=(-0.8, -0.6, 0), radius=1e-3, pressure=0.0)
            sim.add_opening(centre=(0.04, -0.01, 0), normal=(-0.8, 0.6, 0), radius=1e-3, pressure=0.0)

        Give either ``velocity`` or ``pressure``.

        Parameters
        ----------
        centre : sequence of float
            Middle of the cut (m).
        normal : sequence of float
            Direction across the cut that points into the vessel, at an
            outlet too; of any length.
        radius : float
            The cut is a disc of this radius (m), in 2D a line of twice this
            length. With "flat" it may be larger than the vessel there.
        velocity : float or function of time, optional
            Mean speed (m/s) through the cut along ``normal``: positive lets
            fluid in, negative takes it out. A function ``f(t)`` of the time
            (s), e.g. :func:`lattiflow.bio.pulse`, changes during the run.
        pressure : float or function of time, optional
            Pressure (Pa) at the cut; the flow through it follows.
        profile : {"flat", "parabolic"}
            How the velocity varies over the cut: the same everywhere, or as
            in a long round tube (2D: channel) of this radius, 0 at the edge
            and 2 times (2D: 1.5 times) the mean in the middle.
        scalar : optional
            Values that the fluid brings in, as in :meth:`set_boundary`; also
            functions of time. A pressure opening lets scalars leave.
        every : float, optional
            For functions of time: time (s) between two evaluations. Default:
            every time step.

        The cut is a staircase of cells unless it lies along an axis: its place
        is right to about half a cell. On a refined grid call it before the
        first step.
        """
        if (velocity is None) == (pressure is None):
            raise ValueError("add_opening: give velocity (fluid is let in or taken out at this speed) or "
                             "pressure, one of them")
        if profile not in ("flat", "parabolic") or profile != "flat" and velocity is None:
            raise ValueError(f'add_opening: profile is "flat" or "parabolic" for a velocity, got {profile!r}')
        c, n = (_np.asarray(v, dtype=_np.float64) for v in (centre, normal))
        if c.shape != (self.dim,) or n.shape != (self.dim,) or not _np.any(n) or not radius > 0:
            raise ValueError(f"add_opening: centre and normal have {self.dim} components, the normal is not "
                             f"zero and the radius is above 0; got {centre!r}, {normal!r}, {radius!r}")
        n = n / _np.linalg.norm(n)
        u, parabolic = self.units, profile == "parabolic"
        # the solver gets the speed `unit` and a factor that can vary in time
        unit = 0.05 * u.factor("velocity") if callable(velocity) or not velocity else float(velocity)

        def parabola(*x):
            d = [p - q for p, q in zip(x, c)]
            r2 = sum(a * a for a in d) - sum(a * b for a, b in zip(d, n))**2
            s = unit * (2.0 if self.dim == 3 else 1.5) * _np.maximum(1 - r2 / radius**2, 0.0)
            return [a * s for a in n]

        def at(v, t):
            if isinstance(v, dict):
                return {k: at(w, t) for k, w in v.items()}
            if isinstance(v, (list, tuple)):
                return [at(w, t) for w in v]
            return v(t) if callable(v) else v

        def arguments(t, first=False):
            inlet = velocity is not None
            v = None if not inlet else unit * n if not parabolic else parabola if first else None  # it stays
            args = self._inner_boundary("velocity" if inlet else "pressure", v, at(pressure, t) if not inlet else 0.0,
                                        0.0, at(scalar, t), "auto", None, 90.0)
            return dict(args, amplitude=at(velocity, t) / unit) if inlet else args

        id = self.solver.add_boundary(**arguments(self.solver.time_step * u.dt, first=True))
        self.solver.mark_opening(id, (c - self.lower) / u.dx + self.origin, n, radius / u.dx)
        self._openings.append(id)
        values = scalar.values() if isinstance(scalar, dict) else scalar if isinstance(scalar, (list, tuple)) else [scalar]
        if any(callable(v) for v in (velocity, pressure, *values)):
            self._set_timed(("opening", id), every, lambda step, k: self.solver.update_boundary(
                id, **arguments((step + k / 2) * u.dt)))
        return id

    def _shape_scalar(self, scalar, scalar_bc, method, contact_angle):
        """``scalar`` and ``scalar_bc`` of :meth:`add_geometry` as arguments of ``solver._set_boundary``."""
        def entries(a):
            return list(a.values()) if isinstance(a, dict) else a if isinstance(a, (list, tuple, _np.ndarray)) else [a]
        for bc in entries(scalar_bc):
            if bc not in ("auto", "value", "flux", "zero_flux"):
                raise ValueError(f"add_geometry: scalar_bc must be 'value', 'flux' or 'zero_flux', got {bc!r}")
        if any(callable(v) for v in entries(scalar)):
            raise TypeError("add_geometry: the scalar of a shape is constant in time, not a function yet")
        flux = "flux" in entries(scalar_bc)
        if flux and method.lower() == "staircase":
            raise NotImplementedError("add_geometry: scalar_bc='flux' takes the slope of the surface from its exact "
                                      "place between the cells, which method=\"staircase\" does not keep: leave "
                                      "method out")
        args = self._inner_boundary("wall", None, 0.0, 0.0, scalar, scalar_bc, None, contact_angle)
        return dict(args, amplitude=1.0, stress=(0.0, 0.0, 0.0), flux_by_area=flux,
                    scalar_transfer=args.get("scalar_transfer", 0.0))

    def _shape_levels(self, max_level):
        """A shape with ``max_level`` was added: the levels that the fields are given on."""
        if max_level is not None and max_level > self._shape_level:
            self._shape_level = int(max_level)
            if self.solver._follow:
                self.levels = max(self.levels, 1 + self._shape_level)
                self._check_finest_tau(4)  # the user's line: two calls above this one

    add_body = add_geometry  # the earlier name of the same call

    def _motion(self, velocity, angular_velocity, t=None):
        """``velocity`` (m/s) and ``angular_velocity`` (rad/s) per time step of
        the solver; functions of time at ``t`` (s), default now."""
        t = self.time if t is None else t
        v, w = (f(t) if callable(f) else f for f in (velocity, angular_velocity))
        return {"velocity": None if v is None else self.units.to_lattice(v, "velocity"),
                "angular_velocity": None if w is None
                else _np.asarray(w, dtype=_np.float64)[()] * self.units.dt}

    def _check_free_body(self, free):
        """A free body weighs with the gravity of :meth:`set_gravity`, which buoyancy= of a scalar takes for itself."""
        if free and self._buoyancy is not None:
            raise ValueError("a free body (density= of add_geometry) falls with the gravity of set_gravity(), and a "
                             "scalar with buoyancy= sets another one: give the scalar expansion= and call set_gravity()")

    def _spring(self, spring):
        """The ``spring`` of :meth:`add_geometry` in lattice units."""
        sp, u = dict(spring), self.units
        mass = u.rho0 * u.dx ** self.dim  # kg, 2D: kg per metre of depth
        c = sp.pop("damping_coefficient", None)
        if c is not None:
            if "damping" in sp or not (sp.get("mass", 0) > 0 and sp.get("stiffness", 0) > 0):
                raise ValueError("spring: 'damping_coefficient' needs 'mass' and 'stiffness' "
                                 "(both > 0) and takes the place of 'damping', the ratio")
            sp["damping"] = float(c) / (2 * _math.sqrt(sp["mass"] * sp["stiffness"]))
        for key, unit in (("mass", mass), ("stiffness", mass / u.dt**2),
                          ("U", u.factor("velocity")), ("D", u.dx),
                          ("inertia", mass * u.dx**2), ("torsion", mass * (u.dx / u.dt) ** 2)):
            if key in sp:
                sp[key] = float(sp[key]) / unit
        return sp

    def set_body_motion(self, id: int, velocity=None, angular_velocity=None) -> None:
        """Change the prescribed motion of body ``id``: ``velocity`` (m/s) and
        ``angular_velocity`` (rad/s) as in :meth:`add_geometry`, constant until
        the next call or functions ``f(t)`` of the time (s), evaluated at the
        middle of every time step. What is left out becomes 0."""
        if callable(velocity) or callable(angular_velocity):
            self._set_timed(("body", id), None, lambda step, k: self.solver.set_body_motion(
                id, **self._motion(velocity, angular_velocity, (step + k / 2) * self.units.dt)))
        else:
            self._steady(("body", id), None)
        self.solver.set_body_motion(id, **self._motion(velocity, angular_velocity))
        self._moving.add(id)

    def add_particles(self, start, diameter: float | None = None, density: float | None = None) -> Particles:
        """Particles that follow the flow (tracers) from the points ``start``
        (m), an array of shape ``(n, dim)``, or with a diameter (m) and a
        density (kg/m³) grains that settle or rise in it::

            dye = sim.add_particles(start)
            sim.set_gravity((0, -9.81))
            sand = sim.add_particles(start, diameter=1e-4, density=2650.0)
            sim.run(time=10.0)
            x = dye.positions()                    # (n, dim), m

        **Tracers.** They have no weight and no size and do not act on the flow. They move
        after every time step with the velocity between the cell centres
        (linear), second order in time. On a refined grid they move in the
        steps of the level they are on; the blocks may be fixed or follow the
        flow. Call it once or several times, at any time of the run, after the
        walls and shapes: a point in a wall or a body, or outside the domain,
        is an error.

        - Periodic side: they go through, and :meth:`positions
          <lattiflow.particles.Particles.positions>` counts the crossings.
        - Wall and body at rest: they do not enter it. Near a wall that does
          not slip the velocity goes to that of the wall; at a free-slip wall
          they slide along it. A curved wall of radius ``R`` lies for them about
          ``dim * dx**2 / (8 R)`` too deep (0.05 cells in 2D for ``R`` of 5 cells),
          and a sharp edge of a shape with an interpolated wall is
          rounded over about one cell.
        - Outlet: one that gets there has left the flow and stays where it is,
          just outside the domain. The same at a velocity boundary with a
          velocity through its face.
        - Immersed body (``method="ibm"``, every body that moves): it has no
          cells of its own, so they follow the velocity there, and a few may
          get into the body.

        **Grains.** Small spheres that the flow carries and that do not act on
        it or on each other. The forces are the drag, the weight less that of
        the displaced fluid, and the force of the fluid that speeds up or
        slows down, with the added mass::

            m dv/dt = 3 pi mu d (u - v) (1 + 0.15 Re**0.687) + (m - m_f) g
                      + m_f Du/Dt + m_f/2 (Du/Dt - dv/dt),    Re = |u - v| d / nu

        ``m_f`` is the mass of the displaced fluid: give its density to the
        constructor (water: ``density=1000.0``; without it there is a warning
        and the density is 1). ``g`` is
        that of :meth:`set_gravity`; without it they have inertia but no
        weight. The term with ``Re`` is the law of Schiller and Naumann for
        ``Re`` up to 800. They start with the velocity of the flow. The time
        step may be much longer than the time a grain needs to reach its speed.

        - Wall and body at rest: a grain that meets one stays there for good,
          also under a ceiling, on a free-slip side or on a wall that moves.
          At a velocity boundary it stays on the face.
        - Range: a diameter of at most half a cell, ``Re`` up to 800, less than
          one cell per time step. Beyond it there is a warning, for the last
          two at the end of :meth:`run`.
        - Left out: the change of the density of the fluid with temperature or
          salt, lift, the slower fall near a wall, and the history of the
          motion (Basset force), which makes grains of about the density of
          the fluid slower to reach their speed.
        - Not with two fluids, :meth:`set_viscosity`, :meth:`set_rotation` and
          ``buoyancy=`` of :meth:`add_scalar` (give ``expansion=`` there, with
          :meth:`set_gravity`).

        In the files of a :class:`~lattiflow.runner.Runner`:
        ``NpzSeries("out/dye", {"dye": lambda s: dye.positions()})``; for ParaView
        :meth:`write_vtk <lattiflow.particles.Particles.write_vtk>`. A
        checkpoint holds the positions and the velocities of the grains: add the same particles before
        :meth:`load_checkpoint`.

        Not with porous zones or porous shapes, ``set_brinkman``, the adjoint
        and ``lattiflow.ecs``, which raise an error."""
        x = _np.asarray(start, dtype=_np.float64)
        if x.ndim == 2 and x.shape[1] == self.dim:  # the solver checks the shape
            slack = 1e-9 * self.units.dx
            for a in range(self.dim):
                out = (x[:, a] < self.lower[a] - slack) | (x[:, a] > self.lower[a] + self.size[a] + slack)
                if not self.periodic[a] and out.any():
                    k = int(_np.argmax(out))
                    raise ValueError(f"add_particles: point {k}, {tuple(x[k].tolist())}, is outside the domain, "
                                     f"{tuple(self.lower)} to {tuple(lo + s for lo, s in zip(self.lower, self.size))} m")
            x = (x - _np.asarray(self.lower)) / self.units.dx + _np.asarray(self.origin)
        if diameter is None and density is None:
            return Particles(self, self.solver.add_particles(x))
        if self._buoyancy is not None:
            raise ValueError(_GRAIN_GRAVITY)
        if density is not None:
            self._warn_density("add_particles", density)
        id = self.solver.add_particles(x, None if diameter is None else diameter / self.units.dx,
                                       None if density is None else density / self.units.rho0)
        return Particles(self, id, diameter, density)

    def _warn_density(self, name, density):
        if not self._density_given:
            _warnings.warn(
                f"{name}: density={density:g} is compared with a fluid of density 1, the default, because Simulation got no "
                "density. Give that of the fluid there, e.g. density=1000.0 for water in kg/m^3, or density=1.0 if 1 is meant.",
                stacklevel=3)

    def body_position(self, id: int) -> _np.ndarray:
        """Centre (m) of the body ``id`` (from :meth:`add_geometry`; method "ibm",
        as every moving body) now, in the
        coordinates of the domain; it is not wrapped on a periodic axis."""
        return _np.array(self._in_metres(self.solver.body_position(id)))

    def body_history(self, id: int, clear: bool = False) -> dict:
        """Motion of the body ``id`` on a spring or of a free body (from :meth:`add_geometry`),
        one row per time step since it was added (or since the last ``clear=True``), as a dict of arrays:

        - ``time`` (s), shape ``(steps,)``: the end of each step;
        - ``displacement`` (m) from where the body was added and
          ``velocity`` (m/s) at that time, shape ``(steps, dim)``;
        - ``force`` of the fluid on the body during the step, in N (3D) or
          N per metre of depth (2D), the unit of :meth:`force`;
        - ``angle`` (rad) turned since the body was added, ``angular_velocity``
          (rad/s), and ``torque`` of the fluid about the centre of the body
          during the step (3D: N m; 2D: N m per metre of depth). 2D: shape
          ``(steps,)``, 3D: ``(steps, 3)``, the angle as axis times angle
          (0 to pi).

        The force on a free body does not hold the lift of the fluid that it
        displaces (hydrostatic): the pressure of the solver has none.

        On a refined grid a time step is that of the coarsest level, and force
        and torque are the mean over the step.
        """
        h, u = self.solver.body_history(id, clear), self.units
        n = len(h["force"])
        return {"time": (self.solver.time_step - n + 1 + _np.arange(n)) * u.dt,
                "displacement": u.to_physical(h["displacement"], "length"),
                "velocity": u.to_physical(h["velocity"], "velocity"),
                "force": u.to_physical(h["force"], self._force_unit),
                "angle": h["angle"], "angular_velocity": h["angular_velocity"] / u.dt,
                "torque": u.to_physical(h["torque"], self._force_unit) * u.dx}

    # ---- scalars -----------------------------------------------------------------
    def add_scalar(self, diffusivity: float, initial: float = 0.0,
                   expansion: float = 0.0, reference: float = 0.0,
                   buoyancy=None, background_gradient=None, source=None,
                   name: str | None = None, scheme="lattice", bounds=None,
                   turbulent_prandtl: float | None = None, finer: int = 1) -> int:
        """Add a scalar carried by the flow (temperature, concentration,
        dye): dC/dt + u.grad C = diffusivity lap C + source. Give it a
        ``name`` to write ``sim["T"]`` for its field. Returns its index
        (0, 1, ...; at most 4). Every call that takes a scalar takes the
        name or the index.

        The scalar keeps the unit you give its values in (K, kg/m³, ...): it
        is not rescaled.

        Parameters
        ----------
        diffusivity : float
            Diffusivity (m²/s).
        initial : float
            Value everywhere at the start. Default 0.
        expansion, reference : float
            Buoyancy (Boussinesq). With :meth:`set_gravity`, the fluid feels
            the acceleration ``-gravity * expansion * (C - reference)``:
            ``expansion`` in 1 over the scalar's unit (1/K for temperature,
            positive: warm fluid rises; negative for salinity), ``reference``
            in the scalar's unit. 0 (default) keeps the scalar passive.
            Give ``reference`` for every scalar with a large constant part
            (300 K, 35 g/kg), passive or not: the scheme then carries the
            difference to it, and small changes of the density do not act on
            the constant. The values you set and read stay the full ones.
        buoyancy : sequence of float or function, optional
            The other way to give the buoyancy, without :meth:`set_gravity`:
            the vector in front of this scalar in the momentum equation. The
            fluid feels the acceleration ``buoyancy * (C - reference)``, so
            the unit is m/s² per unit of the scalar. ``(0, 9.81 * beta)`` is
            the same as gravity ``(0, -9.81)`` with ``expansion=beta``; with
            equations made dimensionless it is the coefficient itself, e.g.
            ``(0, 1)`` for temperature in free-fall units and ``(0, Ra * Pr)``
            in diffusive units. The vectors of all scalars must lie on one
            line (same or opposite direction). Or a function ``f(x, y[, z])``
            of position (m) that returns the components, e.g. for gravity
            towards the centre of an annulus; it may point anywhere for each scalar.
        background_gradient : sequence of float, optional
            A uniform background gradient G, one number per axis, in the
            scalar's unit per metre. The scalar is then the perturbation C'
            about the linear background: the whole field is C = G . x + C',
            and the solver carries C' with

                dC'/dt + u.grad C' = diffusivity lap C' - G . u + source,

            where -G . u is what the flow does to the background. Use it
            with periodic faces or sponge layers, where the whole field
            could not be periodic. ``initial``, :meth:`set_scalar`, the
            ``scalar`` values of :meth:`set_boundary`, ``reference`` and the
            targets of :meth:`set_sponge` are values of C';
            ``scalar(i, total=True)`` returns G . x + C'. The gradient stays
            for the whole run.
        source : float, array or function, optional
            Source of the scalar, in the scalar's unit per second: a number
            (the same rate everywhere), an array of shape ``shape`` (the
            rate in each cell), or a function ``f(x, y[, z])`` of position
            (m) or ``f(x, y[, z], t)`` of position and time (s).
            :meth:`set_scalar_source` changes it during a run.
        name : str, optional
            Name of the scalar, e.g. ``"T"``: then ``sim["T"]`` is its
            field, and ``{"T": value}`` gives a value for it in
            :meth:`set_boundary`, :meth:`add_noise` and :meth:`set_sponge`.
            Not ``"u"``, ``"p"`` or ``"rho"``, the fields of the flow.
        scheme : str or FiniteVolume
            ``"lattice"`` (default): D2Q5 / D3Q7 populations, the cheapest,
            for a cell Peclet number ``|u| dx / D`` up to about 20. The others
            are finite volumes, for a sharp scalar of lower diffusivity, e.g.
            salt beside heat. ``"weno5"``: fifth-order WENO-Z face values,
            the most accurate, with small over- and undershoots unless
            ``bounds`` are given. ``"fv"``: second order with a limiter; a
            scalar that starts in [0, 1] stays there (unless a source or a
            face with a given flux takes it out), but small waves that the
            flow carries through the grid are damped: to lose less than 1 %
            per wavelength travelled it needs about 50 cells per wavelength,
            ``"weno5"`` 13.
            :class:`lattiflow.FiniteVolume` chooses the face values. Regular and
            refined grids; equations and limits in
            :meth:`lattiflow.Solver.add_scalar`.
        bounds : (float, float), optional
            Limits ``(lower, upper)`` for the values of a finite-volume scalar, in
            the scalar's unit, None on one side for no limit there: ``(0, 1)`` for
            a dye, ``(0, None)`` for a concentration. The flow and the diffusion
            then take no value out of them, also with ``"weno5"``. Nothing is cut
            off: ``initial`` values outside, or what a ``source``, a wall with
            a given flux or a value outside at a face brings there, stay until
            the flow mixes them. With ``background_gradient`` they are limits
            for C', which its source can take outside.
        turbulent_prandtl : float, optional
            Turbulent Prandtl number Pr_t of a scalar in a large-eddy
            simulation (``smagorinsky`` > 0); for salt or a dye it is the
            turbulent Schmidt number. The scalar then diffuses with
            ``diffusivity + nu_t / Pr_t``, where nu_t = (Cs dx)² |S| is the
            eddy viscosity of the Smagorinsky model in the same cell. No
            unit; 0.4 to 1 are common. None (default): the scalar keeps its
            ``diffusivity`` alone, also with ``smagorinsky``.
        finer : int, optional
            2 or 4: this scalar on cells that many times finer in each direction
            than those of the flow, with ``scheme="weno5"``. For salt beside
            heat: its layers are much thinner, and finer cells for the salt
            alone cost far less than finer cells for everything::

                T = sim.add_scalar(kappa, name="T")
                S = sim.add_scalar(kappa / 100, name="S", scheme="weno5", finer=2)

            The flow, the other scalars and ``sim["S"]`` get the mean over the
            finer cells; ice (:meth:`add_ice`) takes the values beside it.
            ``sim.scalar("S", finer=True)`` gives the values on the finer cells,
            :meth:`coordinates` with ``finer=2`` their positions. On a refined
            grid the scalar is that much finer on every level, also with
            :meth:`set_adaptive_refinement`; ice of a region is not possible there. With
            walls, free-slip or periodic sides, without ``bounds`` and
            ``turbulent_prandtl``; all scalars with ``finer`` have the same one.
            Default 1: the cells of the flow.

        On a refined grid an array for ``source`` has a value per cell of
        the coarsest level (shape ``shape``).
        """
        if name is not None:
            if not isinstance(name, str) or not name or name in _FIELDS:
                raise ValueError(f"name must be a text other than {', '.join(_FIELDS)} (the "
                                 f"fields of the flow), got {name!r}")
            if name in self._names:
                raise ValueError(f"this simulation already has a scalar named {name!r}")
        if background_gradient is not None:
            gradient = _np.asarray(background_gradient, dtype=_np.float64)
            if gradient.shape != (self.dim,) or not _np.all(_np.isfinite(gradient)):
                raise ValueError(f"background_gradient must be {self.dim} finite numbers, one "
                                 f"per axis, got {background_gradient!r}")
        if source is not None and not callable(source) and _np.ndim(source) != 0 \
                and _np.shape(source) != self.shape:
            raise ValueError(f"source must be a number or an array of shape {self.shape} (the "
                             f"fluid cells, as coordinates()), got shape {_np.shape(source)}")
        around = buoyancy if callable(buoyancy) else None  # a direction that changes with the position
        if around is not None:
            if expansion != 0.0:
                raise ValueError("give either expansion= (with set_gravity) or buoyancy=, not both")
            _combinations.adding(self.solver, "buoyancy_field")
            around = self._in_lattice(self._vector_function(around, "buoyancy"), "acceleration")
            if not self._refined:
                around = self._on_solver_cells(around)
            if not self._refined and not _np.all(_np.isfinite(around)):
                raise ValueError("buoyancy must be finite in every cell: its function divides by zero, "
                                 "e.g. at a centre that lies on a cell centre")
        elif buoyancy is not None:
            expansion = self._expansion_from(buoyancy, expansion)
        i = self.solver.add_scalar(float(self.units.to_lattice(diffusivity, "viscosity")),
                                   expansion=float(expansion), reference=float(reference),
                                   scheme=scheme, bounds=bounds, turbulent_prandtl=turbulent_prandtl, finer=finer)
        self._names.append(name)
        if initial != 0.0:
            self.solver.set_scalar(float(initial), i)
        if around is not None:
            self.solver._set_buoyancy_field(i, around, float(reference))
        if background_gradient is not None:
            self._background[i] = gradient
        if background_gradient is not None or source is not None:
            if source is None or not callable(source) and _np.ndim(source) == 0:
                self.set_scalar_source(i, rate=0.0 if source is None else float(source))
            else:
                self.set_scalar_source(i, field=source)
        return i

    def _expansion_from(self, buoyancy, expansion):
        """Set the solver's gravity from the first ``buoyancy`` vector and
        return the expansion that gives this one."""
        if expansion != 0.0:
            raise ValueError("give either expansion= (with set_gravity) or buoyancy=, not both")
        if self._gravity_set:
            raise ValueError("set_gravity was called on this simulation: give expansion= to "
                             "add_scalar, or drop set_gravity and use buoyancy= for every scalar")
        b = _np.asarray(buoyancy, dtype=_np.float64)
        if b.shape != (self.dim,) or not _np.all(_np.isfinite(b)):
            raise ValueError(f"buoyancy must be {self.dim} finite numbers, one per axis, "
                             f"got {buoyancy!r}")
        if not b.any():
            return 0.0
        if "grains" in self.solver._in_use:
            raise ValueError(_GRAIN_GRAVITY)
        if self._buoyancy is None:  # the first one fixes the direction
            self._buoyancy = b
            self._check_free_body(self._free)
            self.solver.gravity = self.units.to_lattice(-b, "acceleration")
            return 1.0
        ref = self._buoyancy
        factor = float(b @ ref) / float(ref @ ref)
        if not _np.allclose(b, factor * ref, rtol=1e-12, atol=0.0):
            raise ValueError(f"buoyancy {tuple(b)} is not along the buoyancy of the earlier "
                             f"scalar {tuple(ref)}: the solver has one direction of gravity")
        return factor

    def _scalar_index(self, i):
        """The number of a scalar given by name or number."""
        if isinstance(i, str):
            if i not in self._names:
                known = ", ".join(a for a in self._names if a is not None)
                raise KeyError(f"no field {i!r}: the named scalars are {known or '(none)'}; "
                               "give a name with add_scalar(..., name=...)")
            return self._names.index(i)
        n = self.solver.num_scalars
        if n == 0:
            raise IndexError("this simulation has no scalar: call add_scalar first")
        if isinstance(i, bool) or not isinstance(i, (int, _np.integer)) or not 0 <= i < n:
            raise IndexError(f"scalar index must be an integer from 0 to {n - 1} (this "
                             f"simulation has {n}; add_scalar adds one), got {i!r}")
        return int(i)

    def _per_scalar(self, values, missing=None):
        """A dict {name or number: value} as a list with one entry per scalar."""
        if not isinstance(values, dict):
            return values
        out = [missing] * self.solver.num_scalars
        for key, v in values.items():
            out[self._scalar_index(key)] = v
        return out

    def __getitem__(self, name: str) -> _np.ndarray:
        """A field by its name: ``sim["u"]`` the velocity, ``sim["p"]`` the
        pressure, ``sim["rho"]`` the density, ``sim["T"]`` the scalar added
        with ``name="T"``. The same arrays as :meth:`velocity`,
        :meth:`pressure`, :meth:`density` and :meth:`scalar`, which also take
        ``level`` and ``total``."""
        if not isinstance(name, str):
            raise TypeError(f"sim[...] takes the name of a field, got {name!r}")
        if name == "phi" and self._fluids is not None:
            return self.phase()
        return getattr(self, _FIELDS[name])() if name in _FIELDS else self.scalar(name)

    def set_scalar(self, values, i: int | str = 0) -> None:
        """Set scalar ``i`` (its number or its name) to ``values``: one number for all cells,
        an array of shape ``shape`` (on a refined grid the level-0 cells, as
        ``coordinates(level=0)``: finer cells take the value of the level-0
        cell that holds them), or a function ``f(x, y[, z])`` of position (m),
        given arrays, e.g. ``lambda x, y: 1.0 - y``, evaluated on every level. A scalar with
        ``finer`` takes the function on its finer cells, on a regular grid also an array with their shape.
        The same argument order as :meth:`Solver.set_scalar`."""
        i = self._scalar_index(i)
        if callable(values):
            f = self._cell_function(values)
            self.solver.set_scalar(f if self._refined else self._on_solver_cells(f, self._finer(i)), i)
            return
        if _np.ndim(values) == 0:
            self.solver.set_scalar(float(values), i)
            return
        v = _np.asarray(values, dtype=_np.float64)
        r = self._finer(i)
        if r > 1 and not self._refined and v.shape == tuple(r * n for n in self.shape):
            self.solver.set_scalar(_np.pad(v, [(r * a, r * b) for a, b in self._pads], mode="edge"), i)
            return
        if v.shape != self.shape:
            raise ValueError(f"scalar field must have shape {self.shape} (the fluid cells"
                             + (" of level 0, as coordinates(level=0)" if self._refined
                                else ", as coordinates()") + f"), got {v.shape}")
        # the boundary layers take the value of the nearest fluid cell
        self.solver.set_scalar(_np.pad(v, self._pads, mode="edge"), i)

    def add_ice(self, region, temperature: int | str = 0, *, latent_heat: float, melting_point=0.0,
                conductivity: float = 1.0, heat_capacity: float = 1.0, salt: int | str | None = None) -> None:
        """Put ice into the water. It melts where heat arrives and water freezes where heat is taken
        away, so its shape follows from the run. The ice does not move and is a no-slip wall for the
        flow; heat goes through it.

        With the name of a face in place of ``region`` the ice is flat and stays there (below).

        Parameters
        ----------
        region : function or str
            Where the ice is at the start: a function of the position (m), given arrays, that is
            true in the ice, e.g. ``lambda x, y: y > 0.8``, or the share of ice in each cell, 0 to 1.
            An array of shape ``shape`` works too. Or one face of the box, e.g. ``"z+"``: flat ice.
        temperature : int or str
            The scalar that is the temperature (its number or its name), added with
            :meth:`add_scalar` with the lattice scheme. Its diffusivity is that of the water.
            Set its start with :meth:`set_scalar`, before or after this call: ice cannot be
            warmer than the melting point and water not colder.
        latent_heat : float
            Heat to melt the ice, divided by the heat capacity of the water, both per volume, so
            in the unit of the temperature. Water: 334 kJ/kg / (4.2 kJ/kg/K) = 80 K.
        melting_point : float or function
            Temperature at which ice melts and water freezes. With ``salt`` also a function of the
            salinity that is a straight line and falls, e.g. ``lambda S: -0.057 * S``.
        conductivity, heat_capacity : float
            Of the ice, divided by those of the water (heat capacity per volume). 1: as the water.
        salt : int or str, optional
            The scalar that is the salinity, added with a finite-volume scheme
            (``scheme="weno5"`` or ``"fv"``). Without it the water is fresh. Freezing leaves the salt in
            the water, melting makes it fresher; the ice at the start holds no salt. Water freezes beside
            ice or a wall, elsewhere it can be colder than its melting point.

        Notes
        -----
        See also :meth:`liquid_fraction`. ``solver.total_scalar(i)`` of the temperature is the heat of
        water and ice with the latent heat; without heat through the walls it stays the same. That of the
        salinity is the salt of both. :meth:`scalar` gives the salt that a cell of ice holds, per volume.

        On a refined grid with ``refine="adaptive"`` the finest level follows the surface of the
        ice; if strong freezing leaves it, :meth:`run` stops, then give a shorter ``every`` to
        :meth:`set_adaptive_refinement`. With boxes refine the whole region where ice melts or water freezes, because the surface must stay on
        the finest level (:meth:`run` stops with an error where it does not). Ice works without other scalars, and not with two fluids, moving bodies,
        interpolated walls, porous zones, sources of the temperature or the adjoint. Water and ice have the same
        density. A cell is ice or water for the flow, so the surface is known to about half a cell there; the
        melting itself uses the share of water in the cell. With a conductivity other than 1 the front is
        first-order accurate. Water that is densest near 4 °C: give the buoyancy with
        :meth:`set_body_force_field` and :func:`lattiflow.formula` (regular grid), e.g. in free-fall units
        ``lf.formula(lambda T, S: (0.0, (T - 0.4) ** 2 - R * S))``. Strong freezing of salt water makes needles of ice that the grid does not
        resolve; :meth:`run` warns then, and only averages over them are useful.

        **Flat ice.** ``sim.add_ice("z+", temperature="T", salt="S", latent_heat=80.0, melting_point=lambda S: -0.057 * S)``
        makes that wall the surface of ice that melts so slowly that it does not move. In every cell beside it the
        temperature and the salinity on the surface follow from the melting there: the surface is at the
        melting point, the heat from the water melts the ice, and the melt water has no salt.
        :meth:`melting_rate` gives the speed of the melting, :meth:`scalar_flux` with the id that
        ``sim.set_boundary("z+", "wall")`` returns the heat and the salt that the wall gives. One call per
        face. The face stays a wall at rest without a value or a flux for these two scalars.

        - Good for water up to about 1 K above the melting point. In warmer water the ice moves too
          fast for this, then give a ``region``.
        - The volume of the melt water is not added, and no heat goes into the ice
          (``conductivity`` and ``heat_capacity`` stay 1).
        - The layer of fresh water at the ice is much thinner than that of the heat, and the grid must
          resolve it: compare two grids. ``finer=`` of :meth:`add_scalar` helps.
        - Prefer ``precision="double"``: in single precision the heat and the salt of a run were off by
          0.01 to 0.3 % in tests.
        - Not with ``turbulent_prandtl``, ice of a region, two fluids or the adjoint.
        """
        slope = 0.0
        if callable(melting_point):
            at = [float(melting_point(s)) for s in (0.0, 1.0, 40.0)]
            melting_point, slope = at[0], at[0] - at[1]
            if abs(at[2] - at[0] + 40 * slope) > 1e-6 * abs(40 * slope) or slope < 0:
                raise ValueError("add_ice: melting_point must be a number or a falling straight line of the salinity, "
                                 "e.g. lambda S: -0.057 * S")
        if isinstance(region, str):
            self._face(region)
            _combinations.adding(self.solver, "flat_ice")
            if region not in self._faces:
                self.set_boundary(region, "wall")  # its own id: the walls that nobody set share one
            self.solver.add_flat_ice(self._faces[region][0], self._scalar_index(temperature), latent_heat=latent_heat,
                                     melting_point=melting_point, conductivity=conductivity, heat_capacity=heat_capacity,
                                     salt=None if salt is None else self._scalar_index(salt), melting_slope=slope)
            self._flat_ice.add(region)
            return
        if self._refined:
            self._freezes = True
            if self._following is not None:
                self._set_follow()
            share = self._cell_function(region) if callable(region) else _np.pad(
                _np.asarray(region, dtype=_np.float64), self._pads, mode="edge")
            self.solver.add_ice(share, self._scalar_index(temperature), latent_heat=latent_heat,
                                melting_point=melting_point, conductivity=conductivity, heat_capacity=heat_capacity,
                                salt=None if salt is None else self._scalar_index(salt), melting_slope=slope)
            return
        share = region(*_np.meshgrid(*self.coordinates(), indexing="ij")) if callable(region) else region
        share = _np.broadcast_to(_np.asarray(share, dtype=_np.float64), self.shape)
        self.solver.add_ice(_np.pad(share, self._pads, mode="edge"), self._scalar_index(temperature),
                            latent_heat=latent_heat, melting_point=melting_point,
                            conductivity=conductivity, heat_capacity=heat_capacity,
                            salt=None if salt is None else self._scalar_index(salt), melting_slope=slope)

    def melting_rate(self, face: str) -> _np.ndarray:
        """How fast the flat ice at ``face`` (:meth:`add_ice` with the name of a face) melts now: the thickness that
        it loses per time (m/s), negative where water freezes, in every cell of the face. The array has the shape of
        the box without the axis of the face; refined grid: in the cells of the finest level::

            sim.add_ice("z+", temperature="T", salt="S", latent_heat=80.0, melting_point=lambda S: -0.057 * S)
            ...
            rate = sim.melting_rate("z+")       # (nx, ny)
            mean = rate.mean() * 86400          # m per day"""
        if face not in self._flat_ice:
            raise ValueError(f"melting_rate: no flat ice at {face!r}; call add_ice({face!r}, ...) first")
        axis, at = self._face(face)
        rate = self._cells(self.solver.melting_rate(self._faces[face][0]), self.levels - 1)
        return rate.take(at, axis=axis) * self.units.dx / self.units.dt

    def liquid_fraction(self, level: int | None = None) -> _np.ndarray:
        """The share of water in each cell, shape ``shape``: 1 water, 0 ice (:meth:`add_ice`).
        Refined grid, and ``level``: as :meth:`velocity`."""
        level = self._level(level)
        if self._refined:
            return self._cells(self.solver.liquid_fraction(level), level)
        return self.solver.liquid_fraction()[self._inner]

    def _finer(self, i):
        return self.solver._c.scalar_finer(int(i))

    def scalar(self, i: int | str = 0, level: int | None = None, total: bool = False,
               finer: bool = False) -> _np.ndarray:
        """Scalar ``i`` (its number or its name) in its own unit, shape
        ``shape`` (refined grid, and ``level``: as :meth:`velocity`).

        For a scalar added with ``background_gradient=G`` this is the
        perturbation C' that the solver carries. ``total=True`` adds the
        background: ``G . x + C'`` with x the cell centres of
        :meth:`coordinates`, so the background is zero at the origin of the
        coordinates of the domain. Without a background gradient ``total``
        changes nothing.

        ``finer=True``: on its own cells, for a scalar added with ``finer=2`` or
        ``4``; :meth:`coordinates` with the same ``finer`` gives their positions."""
        i, r = self._scalar_index(i), 1
        if finer:
            r = self._finer(i)
            if r == 1:
                raise ValueError(f"scalar {i} is on the cells of the flow (finer= of add_scalar)")
            level = self._level(level)
            k = r << level if self._refined else r
            c = self.solver.scalar(i, *[level] * self._refined, finer=True)[
                tuple(slice(k * a.start, k * a.stop) for a in self._inner)]
            level = level if self._refined else None
        elif self._refined:
            level = self._level(level)
            c = self._cells(self.solver.scalar(i, level), level)
        else:
            self._level(level)
            level = None
            c = self.solver.scalar(i)[self._inner]
        if total and i in self._background:
            for axis, (g, x) in enumerate(zip(self._background[i], self.coordinates(level, r))):
                c = c + (g * x).reshape([-1 if a == axis else 1 for a in range(self.dim)])
        return c

    # ---- random noise on the start ------------------------------------------------
    def add_noise(self, velocity: float = 0.0, scalars=None, seed: int = 0) -> None:
        """Add random noise to the start, so that an instability can grow.
        It comes on top of what :meth:`set_velocity` and :meth:`set_scalar`
        have set; call it after them and before the first :meth:`run`.

        Parameters
        ----------
        velocity : float
            Size of the velocity noise (m/s): its root mean square over the
            domain. The noise has no divergence, so it starts (almost) no
            sound waves.
        scalars : float or sequence, optional
            The same for the scalars, each in its own unit: one number for
            all of them, by name (``{"T": 1e-3}``: the others get none), or
            one entry per scalar (``None``: no noise). Every scalar gets its
            own noise.
        seed : int
            The same seed and ``cells`` give the same noise, with ``refine``
            and without.

        Notes
        -----
        The noise is smooth over about four level-0 cells and fades to zero at
        the faces that are not periodic. A refined grid gets the same field on
        every level. The populations are set to equilibrium, so after a
        :meth:`run` the call restarts the flow from its present velocity.
        """
        n = self.solver.num_scalars
        scalars = self._per_scalar(scalars)
        if scalars is None or _np.ndim(scalars) == 0:
            scalars = [scalars] * n if scalars is None or n else [scalars]
        if len(scalars) != n:
            raise ValueError(f"scalars needs one entry per scalar ({n}), got {len(scalars)}")
        sizes = [float(a or 0.0) for a in (velocity, *scalars)]
        if not all(0 <= a < _np.inf for a in sizes):
            raise ValueError(f"the size of the noise must be a number >= 0, got {velocity!r} for "
                             f"the velocity and {scalars!r} for the scalars")
        rng, fade = _np.random.default_rng(int(seed)), 1.0
        for x, lo, size, p in zip(_np.meshgrid(*self.coordinates(0), indexing="ij"),
                                  self.lower, self.size, self.periodic):
            if not p:
                fade = fade * _np.sin(_np.pi * (x - lo) / size)

        def smooth_noise():
            a = rng.standard_normal(self.shape)
            for axis in range(self.dim):
                for _ in range(4):
                    a = (_np.roll(a, 1, axis) + 2 * a + _np.roll(a, -1, axis)) / 4
            return a - a.mean()

        at = self._finest

        def on_top(field, noise, size):
            """``field`` of the solver plus the components ``noise``, scaled to ``size``."""
            noise = noise * (size / _np.sqrt((noise**2).sum(0).mean()))
            noise = [_np.pad(_np.pad(c, self._pads), 1, mode="wrap") for c in noise]

            def fn(*pts):
                add = [_interpolate(c, [q + 1 for q in pts]) for c in noise]
                return at(field, pts) + (add[0] if field.ndim == self.dim else _np.stack(add))

            return fn if self._refined else fn(*_np.meshgrid(
                *(_np.arange(n) + 0.5 for n in self.solver.shape), indexing="ij"))

        def d(a, axis):
            return (_np.roll(a, -1, axis) - _np.roll(a, 1, axis)) / 2

        if sizes[0]:  # the curl of a random vector potential
            a = [fade**2 * smooth_noise() for _ in range(1 if self.dim == 2 else 3)]
            curl = [d(a[0], 1), -d(a[0], 0)] if self.dim == 2 else \
                [d(a[2], 1) - d(a[1], 2), d(a[0], 2) - d(a[2], 0), d(a[1], 0) - d(a[0], 1)]
            rho = self.solver.density()
            u = on_top(self.solver.velocity(), _np.stack(curl),
                       float(self.units.to_lattice(sizes[0], "velocity")))
            self._restart_timed()
            self.solver.set_fields((lambda *pts: at(rho, pts)) if self._refined else rho, u)
        for i, size in enumerate(sizes[1:]):
            c, r = self.solver.scalar(i), self._finer(i)
            if r > 1 and self._refined:
                if size:
                    fine, more = self.solver.scalar(i, finer=True), on_top(0 * c, (fade * smooth_noise())[None], size)
                    self.solver.set_scalar(lambda *pts: at(fine, pts) + more(*pts), i)
            elif r > 1:  # the same noise in all finer cells of a cell
                new = self.solver.scalar(i, finer=True)
                if size:
                    more = on_top(c, (fade * smooth_noise())[None], size) - c
                    for axis in range(self.dim):
                        more = _np.repeat(more, r, axis)
                    new = new + more
                self.solver.set_scalar(new, i)
            elif size:
                self.solver.set_scalar(on_top(c, (fade * smooth_noise())[None], size), i)
            elif sizes[0]:  # the same values, in equilibrium with the new velocity
                self.solver.set_scalar((lambda *pts: at(c, pts)) if self._refined else c, i)

    # ---- source terms and sponge layers -------------------------------------------
    def _pad(self, field, what, lead=()):
        """A field on the fluid cells, extended to the solver's grid: the
        boundary layers take the value of the nearest fluid cell."""
        v = _np.asarray(field, dtype=_np.float64)
        if v.shape != tuple(lead) + self.shape:
            raise ValueError(f"{what} must have shape {tuple(lead) + self.shape} (the fluid "
                             f"cells, as coordinates()), got {v.shape}")
        return _np.pad(v, [(0, 0)] * len(lead) + list(self._pads), mode="edge")

    def set_scalar_source(self, i: int | str = 0, rate: float = 0.0, velocity=None,
                          field=None, every: float | None = None) -> None:
        """Source term of scalar ``i``: dC/dt + u.grad C = diffusivity lap C + Q
        with

            Q = rate + velocity . u + field(x)

        in the scalar's unit per second.

        Parameters
        ----------
        i : int or str
            Index or name of the scalar.
        rate : float or function
            Uniform source (scalar unit / s): a number, or a function of the
            time t (s).
        velocity : sequence of float, optional
            A vector g (scalar unit / m): the term g . u. It is the effect of
            a uniform background gradient taken out of the scalar: with
            C = Cb + C' and grad Cb = G, the part C' has ``velocity=-G``.
        field : array or function, optional
            Source per cell (scalar unit / s): an array of shape ``shape``, a
            function ``f(x, y[, z])`` of position (m), given arrays and
            evaluated on every level of a refined grid, or a function
            ``f(x, y[, z], t)`` of position and time (s). With
            :func:`lattiflow.formula` around it the solver evaluates it in
            every step, much faster (lattice scalars). A
            source that depends on a scalar is a :meth:`set_reaction`.
        every : float, optional
            For a function of time: time (s) between two evaluations, rounded
            to whole time steps, as in :meth:`set_body_force_field`. Default:
            every time step.

        Notes
        -----
        Replaces the source set before, also the ``source`` given to
        :meth:`add_scalar`; the defaults remove it. A
        ``background_gradient`` of :meth:`add_scalar` is not a source and
        stays: its term -G . u is kept in every call, and ``velocity`` here
        comes on top of it (``-G`` is the same as ``velocity=-G`` on a scalar
        without a background). Not stored in a checkpoint.
        """
        i = self._scalar_index(i)
        dt, dx = self.units.dt, self.units.dx
        g = (0.0,) * self.dim if velocity is None else _np.asarray(velocity, dtype=_np.float64)
        if _np.shape(g) != (self.dim,):
            raise ValueError(f"velocity must be {self.dim} numbers, one per axis, got {velocity!r}")
        formula = field if isinstance(field, _Formula) else None
        if formula is not None:
            if callable(rate):
                raise ValueError("rate= must be a number next to a formula: put its time in the formula")
            if every is not None:
                raise ValueError("a formula is evaluated in every step: every= is for a function without it")
            formula, field = record(formula, None, None, [], self._formula_inputs()[1], dt, "source",
                                    {"t": ("Time", dt)}), None
        changes = callable(field) and self._takes_time(field, "source field")  # the field, with time
        timed = callable(rate) or changes
        parts = (["uniform rate, a function of time"] if callable(rate)
                 else [f"uniform rate {float(rate):g}"] if rate else []) \
            + ([f"velocity term {tuple(float(c) for c in g)}"] if _np.any(g) else []) \
            + (["a rate per cell"] if field is not None else []) \
            + (["a formula"] if formula is not None else [])
        if i in self._background:
            g = g - self._background[i]
        values = field if field is None or callable(field) \
            else self._pad(field, "source field") * dt

        sent = []  # not empty: the solver has the velocity term and the field, only the rate changes

        def update(step, k):
            t, f = (step + k / 2) * dt, values  # the middle of the steps
            if sent and step > 0 and callable(rate) and not changes and self.solver._sources.get(i):
                self.solver._set_source_rate(i, float(rate(t)) * dt)
                return
            if callable(f):
                f = self._cell_function(
                    (lambda *x: field(*x, t)) if changes else field, dt)
                f = f if self._refined else self._on_solver_cells(f)
            # g . u: u in lattice units is u dt/dx, and the term is per step (times dt)
            self.solver.set_scalar_source(i, rate=float(rate(t) if callable(rate) else rate) * dt,
                                          velocity=[float(c) * dx for c in g], field=f)
            if formula is not None:
                self.solver._set_source_formula(i, *formula)
            sent.append(True)

        if timed:
            self._set_timed(("source", i), every, update)
        else:
            self._steady(("source", i), every)
        update(self.solver.time_step, 0)
        self._sources[i] = ", ".join(parts)

    def set_reaction(self, i: int | str, reaction) -> None:
        """Reaction of scalar ``i``: a source that follows from the values of the scalars in each
        cell, dC/dt + u.grad C = diffusivity lap C + R, e.g. growth, decay or a + b -> p::

            sim.add_scalar(1e-3, name="c")
            sim.set_reaction("c", lambda c: 2.0 * c * (1 - c))

        Parameters
        ----------
        i : int or str
            Index or name of the scalar.
        reaction : function, law or None
            The rate R in the scalar's unit per second. A function has as arguments the names of the
            scalars that it reads (``c0`` to ``c3`` for scalars without a name) and, if needed, the
            position ``x``, ``y``, ``z`` (m). A law of ``lattiflow.reactions`` (``decay``,
            ``logistic``, ``michaelis_menten``, ``second_order``) costs less time per step. None
            removes the reaction.

        Notes
        -----
        The function is called once, here, to record its operations; the solver then evaluates them
        in every cell, on the GPU too, without Python. So its constants are those of this call: call
        ``set_reaction`` again after a change. It can use ``+ - * / **``, comparisons with ``<`` and
        ``>``, ``np.where``, ``np.minimum``, ``np.maximum``, ``np.exp``, ``np.log``, ``np.sqrt``,
        ``np.sin``, ``np.cos``, ``np.tanh`` and ``np.abs``, but no ``if``, no arrays, no time and no
        velocity. The reactions of all scalars together have at most 64 operations.

        Second order in time. The change in one time step must stay small: rate times ``units.dt``
        well below 1; a run gives a warning above 1. The reaction is added to the source of
        :meth:`set_scalar_source`, and neither removes the other. It is not stored in a checkpoint: set
        it again before :meth:`load_checkpoint`. Lattice and finite-volume scalars can react, but a
        solver with both kinds only the finite-volume ones, with each other. Not with the adjoint or
        ``lattiflow.ecs``.
        """
        i = self._scalar_index(i)
        names, axes = self._formula_inputs()

        def index(name):
            return names.index(name) if name in names else self._scalar_index(name)

        self.solver._set_reaction(i, reaction, index, names, axes, self.units.dt)

    def set_viscosity(self, viscosity, lowest: float | None = None, highest: float | None = None) -> None:
        """Viscosity of each cell from a formula, for a fluid whose viscosity depends on the shear rate
        (blood, polymer solutions), on a scalar (temperature) or on the position::

            sim.set_viscosity(lambda shear_rate: 1e-6 + 1e-5 / (1 + 2.0 * shear_rate))
            sim.set_viscosity(lambda T: 1e-6 * np.exp(-0.02 * T))
            sim.set_viscosity(lambda x, y: np.where(y < 0.5, 1e-6, 5e-6))

        Parameters
        ----------
        viscosity : function or None
            The kinematic viscosity in m²/s. Its arguments, all optional: ``shear_rate`` (1/s), the
            names of the scalars (``c0`` to ``c3`` for scalars without a name) and the position ``x``,
            ``y``, ``z`` (m). None goes back to the ``viscosity`` of the constructor.
        lowest, highest : float, optional
            Limits (m²/s): a lower or higher value of the formula is set to the limit. Default: the
            range in which this time step is safe (relaxation time 0.505 to 2, on every level of a
            refined grid); a warning says so when the formula leaves it.

        Notes
        -----
        The momentum equation then has ``div(nu (grad u + grad u^T))``. The shear rate is
        ``sqrt(2 S:S)`` with ``S`` the symmetric part of the velocity gradient (``du/dy`` in a channel),
        taken from the step before. What a formula can use: see :meth:`set_reaction`; at most 64
        operations. The ``viscosity`` of the constructor still sets ``units.reynolds`` and the relaxation
        time that ``str(sim.units)`` shows: give a typical value.

        The dissipation, the wall shear stress and the forces on bodies take the viscosity of the cell;
        :meth:`viscosity_field` returns it. The formula is not stored in a checkpoint: set it again
        before :meth:`load_checkpoint`. Not with a Smagorinsky model, the HRR collision, finite-volume scalars, porous zones, two fluids, the adjoint or ``lattiflow.ecs``.
        """
        names, axes = self._formula_inputs()
        dx, dt = self.units.dx, self.units.dt
        self.solver._set_viscosity(viscosity, lowest, highest, names.index, names, axes, dt / dx**2, dt)

    def viscosity_field(self, level: int | None = None) -> _np.ndarray:
        """Viscosity of each cell now (m²/s), shape ``shape``: that of :meth:`set_viscosity`, or one
        value everywhere. Refined grid, and ``level``: as :meth:`velocity`."""
        level = self._level(level)
        nu = (self._cells(self.solver.viscosity_field(level), level) if self._refined
              else self.solver.viscosity_field()[self._inner])
        return nu * self.units.dx**2 / self.units.dt

    def sponge_ramp(self, widths, rate: float) -> _np.ndarray:
        """Rate field for :meth:`set_sponge`: layers next to faces of the
        domain. ``widths``: thickness (m) per face, e.g. ``{"x+": 2.0,
        "y-": 1.0}``; ``rate``: the peak rate (1/s), reached at the face. In
        a layer the rate is ``rate * (1 - d / width)**2`` with d the distance
        from the face, so it is zero at the inner edge. Returns an array of
        shape ``shape`` in 1/s."""
        from . import sponge_ramp
        cells = {face: float(w) / self.units.dx for face, w in dict(widths).items()}
        return sponge_ramp(self.shape, cells, float(rate))

    def set_sponge(self, rate, velocity=None, scalars=None) -> None:
        """Sponge (relaxation) layer: where ``rate`` > 0 the flow and the
        chosen scalars are pulled towards targets at that rate,

            du/dt = ... - rate (u - velocity),   dC_i/dt = ... - rate (C_i - scalars[i]).

        Parameters
        ----------
        rate : array or None
            Rate (1/s) per cell, shape ``shape``; :meth:`sponge_ramp` builds
            the usual layers. ``rate * dt`` must stay below 2. ``None``
            removes the sponge.
        velocity : sequence of float or array, optional
            Target velocity (m/s): a vector, or a profile of shape
            ``(dim, *shape)``. Default: ``background_velocity``, or rest
            without one.
        scalars : optional
            One entry per scalar: a number, a profile of shape ``shape``, or
            ``None`` for a scalar that is not relaxed; or by name,
            ``{"T": 0.0}``, and the others are not relaxed. Default: none is.

        Notes
        -----
        A difference to the target decays as exp(-rate t). Not stored in a
        checkpoint; not with moving bodies. For a drag in the equations
        themselves use :meth:`set_drag`.

        In 3D it can be used together with
        :meth:`set_rotation` and :meth:`set_stokes_drift`, in any order of the
        calls: du/dt = ... - rate (u - target) - f x u, solved together with
        the velocity. With a Stokes drift the sponge relaxes the Eulerian
        mean, like the walls: ``velocity`` is the target of
        ``velocity() - stokes_drift()``, so the flow is pulled towards
        ``velocity + u_s(z)``. Not together with :meth:`set_drag`.
        """
        if rate is None:
            self._sponge_layer = None
            self.solver.set_sponge(None)
            return
        r = self._pad(rate, "sponge rate") * self.units.dt
        if velocity is None:
            u = (0.0,) * self.dim if self._flow is None else self._in_lattice(self._flow)
            if callable(u) and not self._refined:
                u = self._on_solver_cells(u)
        else:
            u = _np.asarray(velocity, dtype=_np.float64)
            if u.ndim > 1:
                u = self._pad(u, "a target velocity profile", lead=(self.dim,))
            elif u.shape != (self.dim,):
                raise ValueError(f"velocity must be {self.dim} numbers, one per axis, or a "
                                 f"profile of shape {(self.dim,) + self.shape}, got {velocity!r}")
            u = self.units.to_lattice(u, "velocity")
        scalars = self._per_scalar(scalars)
        if scalars is not None:
            if _np.isscalar(scalars):
                scalars = [scalars]
            scalars = [t if t is None or _np.ndim(t) == 0
                       else self._pad(t, "a scalar target profile") for t in scalars]
        layer, self._sponge_layer = self._sponge_layer, (r, u, scalars)
        try:
            self._put_sponge()
        except Exception:
            self._sponge_layer = layer
            raise

    def _put_sponge(self):
        """Give the solver the sponge layer of :meth:`set_sponge`. With a Stokes
        drift the target is the one of the Eulerian mean: the drift at the cell
        centres is added to it."""
        if self._sponge_layer is None:
            return
        r, u, scalars = self._sponge_layer
        if self._drift is not None and self._refined:
            given = u

            def u(x, y, z):   # at the cell centres of every level
                target = _np.zeros((3,) + z.shape)
                target[:2] = _np.where(self._in_fluid(z), self._drift(z), 0.0)
                if callable(given):
                    return target + given(x, y, z)
                if _np.ndim(given) > 1:
                    return target + _np.stack([_interpolate(c, (x, y, z)) for c in given])
                return target + _np.reshape(given, (3, 1))
        elif self._drift is not None:
            target = _np.zeros((self.dim,) + self.solver.shape)
            target += u if _np.ndim(u) > 1 else _np.reshape(u, (self.dim, 1, 1, 1))
            z = self.origin[2] + _np.arange(self.shape[2]) + 0.5  # the fluid planes
            target[:2, :, :, self._inner[2]] += self._drift(z)[:, None, None, :]
            u = target
        self.solver.set_sponge(r, velocity=u, scalars=scalars)

    def set_drag(self, rate) -> None:
        """Drag on the velocity in the whole domain, one rate per component:

            du_a/dt = ... - rate[a] u_a.

        Parameters
        ----------
        rate : sequence of float, float or None
            Rates (1/s), one per axis, or one number for all. ``rate * dt``
            must stay below 2. ``None`` removes the drag.

        Notes
        -----
        ``set_drag((Q * nu, 0))`` is the magnetic force on a conducting fluid
        in a strong field along y in 2D, in units with the length 1 (the
        quasi-static limit; Q is the Chandrasekhar number). With a
        ``background_velocity`` the drag acts on the whole velocity. Set it
        before the initial state. Not together with :meth:`set_sponge`, moving
        bodies or (with different rates) porous zones; not stored in a
        checkpoint.
        """
        if rate is not None and _np.any(rate) and self._drift is not None:
            raise NotImplementedError("a drag (set_drag) cannot be used together with a Stokes "
                                      "drift (set_stokes_drift) yet")
        self.solver.set_drag(None if rate is None else _np.multiply(rate, self.units.dt))

    def set_rotation(self, f) -> None:
        """Coriolis force of a rotating frame, in the whole domain:

            du/dt = ... - f x u.

        Parameters
        ----------
        f : float, sequence of 3 floats or None
            Coriolis parameter (1/s), twice the rotation rate. One number: the
            rotation is about z, so that du_x/dt = ... + f u_y and
            du_y/dt = ... - f u_x. In 3D also the vector ``(f_x, f_y, f_z)``,
            e.g. ``(0, f, 0)`` when y is the vertical. ``f * dt`` must stay
            below 2. ``None`` removes it.

        Notes
        -----
        The centrifugal force is left to the pressure. In 2D an incompressible
        flow between walls or in a periodic box does not feel a constant ``f``:
        the pressure balances the force. Set it before the initial state. Can
        be used with :meth:`set_drag`, and in 3D with
        :meth:`set_sponge` (not with both); not with moving bodies or porous
        zones; not stored in a checkpoint. With :meth:`set_stokes_drift` the
        two add: the vortex force of the drift is the Coriolis force of
        ``(dv_s/dz, -du_s/dz, 0)``.
        """
        old, self._coriolis = self._coriolis, None if f is None else _rotation_vector(f, self.dim)
        try:
            self._put_rotation()
        except Exception:  # refused by the solver: as before the call
            self._coriolis = old
            raise

    def _put_rotation(self):
        """Give the solver the Coriolis parameter: f of :meth:`set_rotation`,
        with a Stokes drift f + (dv_s/dz, -du_s/dz, 0) in every fluid plane."""
        f = None if self._coriolis is None else _np.multiply(self._coriolis, self.units.dt)
        if self._drift is None:
            self.solver.set_rotation(f)
            return
        if self._refined:
            def planes(z):   # at the cell centres of every level, on its own cell size
                h = self._cell_size(z)
                shear = (self._drift(z + 0.5 * h) - self._drift(z - 0.5 * h)) / h
                out = _np.zeros(z.shape + (3,))
                out[:, 0], out[:, 1] = shear[1], -shear[0]
                if f is not None:
                    out += f
                out[~self._in_fluid(z)] = 0.0
                return out

            self.solver.set_rotation(planes)
            return
        z = self.origin[2] + _np.arange(self.shape[2]) + 0.5  # the fluid planes
        shear = self._drift(z + 0.5) - self._drift(z - 0.5)   # per time step
        planes = _np.zeros((self.solver.shape[2], 3))
        planes[self._inner[2], 0], planes[self._inner[2], 1] = shear[1], -shear[0]
        if f is not None:
            planes[self._inner[2]] += f
        self.solver.set_rotation(planes)

    def set_stokes_drift(self, profile) -> None:
        """Stokes drift of surface waves on a flat surface (Craik-Leibovich
        equations), 3D with z the vertical axis. The drift is steady and
        horizontal, ``u_s = (u_s(z), v_s(z), 0)``. The velocity that is
        solved, set and returned is the Lagrangian mean ``u = u_E + u_s``
        (:meth:`stokes_drift` gives u_s on the grid, so the Eulerian mean is
        ``velocity() - stokes_drift()``):

            du/dt + u.grad u = -grad p / rho - f_eff x u + nu lap u - nu d²u_s/dz² + ...
            f_eff = f + (dv_s/dz, -du_s/dz, 0)

        with f the vector of :meth:`set_rotation` (zero without it) and the
        other terms as without the drift. The scalars are carried by u; their
        equations do not change.

        Parameters
        ----------
        profile : function or None
            ``profile(z)`` returns the pair ``(u_s, v_s)`` (m/s) at the
            heights ``z`` (m, in the coordinates of the box), given a NumPy
            array; each of the two is an array like ``z`` or one number, e.g.
            ``lambda z: (Us * np.exp(2 * k * (z - Lz)), 0.0)``. ``None``
            removes the drift.

        Notes
        -----
        The derivatives are taken by the solver with centred differences on
        the cell size D: at a cell centre ``du_s/dz = [u_s(z + D/2) -
        u_s(z - D/2)] / D`` and ``d²u_s/dz² = [u_s(z + D) - 2 u_s(z) +
        u_s(z - D)] / D²``, on a face the first formula. So ``profile`` is
        also called up to half a cell outside the box and must be defined
        there.

        Faces of the vertical axis, which must not be periodic: a "wall" has
        no slip for the Eulerian mean, ``u = velocity of the wall + u_s`` at
        the face; a "free_slip" face has ``nu du/dz = stress / rho +
        nu du_s/dz`` with the wind stress of :meth:`set_boundary` (zero
        without one). Other kinds raise an error. A wall of another axis
        holds u itself, not u_E.

        Call it before :meth:`set_velocity`: the flow starts from the
        velocity given there (the Lagrangian mean; ``u = u_s`` is the fluid
        at rest in the Eulerian mean), from zero without it. The vortex
        force is solved together with the velocity like the Coriolis force,
        so it does no work. The body forces, gravity and buoyancy add to it.
        A sponge layer (:meth:`set_sponge`) relaxes the Eulerian mean: its
        target velocity is the one of ``velocity() - stokes_drift()``.
        With ``smagorinsky`` the eddy viscosity acts on u, the drift
        included; only ``viscosity`` acts on u_E alone. After
        ``sim.solver.set_tau()`` call it again.
        On a refined grid every level takes the differences on its own cell
        size and the faces on the smallest one of the grid at the time of the
        call.
        Not in 2D, with :meth:`set_drag`, bodies
        (:meth:`add_geometry`), porous zones, a phase field or the adjoint.
        Not stored in a checkpoint.
        """
        if profile is None:
            if self._drift is None:
                return
        else:
            if self.dim != 3:
                raise NotImplementedError("the Stokes drift needs a 3D simulation, with z the "
                                          "vertical axis")
            if self.periodic[2]:
                raise ValueError("the Stokes drift needs faces on the vertical axis z: build "
                                 "the Simulation with periodic[2] = False")
            if self._bodies:
                raise NotImplementedError("a Stokes drift (set_stokes_drift) cannot be used "
                                          "together with bodies (add_geometry) yet")
            if self.solver._drag is not None:
                raise NotImplementedError("a Stokes drift (set_stokes_drift) cannot be used "
                                          "together with set_drag yet")
            for face in ("z-", "z+"):
                kind = self._faces.get(face, (None, "wall"))[1]
                if kind != "wall" and kind not in _FREE_SLIP:
                    raise ValueError(f"with a Stokes drift the faces of the vertical axis must "
                                     f"be 'wall' or 'free_slip'; face {face} is '{kind}'")
            if not callable(profile):
                raise TypeError("the Stokes drift is a function of z that returns (u_s, v_s), "
                                "e.g. lambda z: (Us * np.exp(2 * k * (z - Lz)), 0.0)")

        def drift(z):
            """(u_s, v_s) in lattice units at the solver's cell coordinate z."""
            z = _np.asarray(z, dtype=_np.float64)
            # the profile gets an array of 3 heights or more: a pair is then not mistaken
            zs = _np.resize(z, max(z.size, 3))
            v = profile(self.lower[2] + (zs - self.origin[2]) * self.units.dx)
            if not isinstance(v, (tuple, list, _np.ndarray)) or len(v) != 2:
                raise ValueError("the Stokes drift profile must return the two horizontal "
                                 "components (u_s, v_s)")
            v = _np.stack([_np.broadcast_to(_np.asarray(c, dtype=_np.float64), zs.shape)
                           for c in v])
            if not _np.isfinite(v).all():
                raise ValueError("the Stokes drift profile must be finite, also half a cell "
                                 "outside the box")
            return self.units.to_lattice(v[:, :z.size].reshape((2,) + z.shape), "velocity")

        if profile is not None:  # every height that is used, so that the errors come now
            drift(self.origin[2] - 0.5 + 0.5 * _np.arange(2 * self.shape[2] + 3))
        old, self._drift = self._drift, None if profile is None else drift
        try:
            self._put_drift()
        except Exception:  # refused by the solver: as before the call
            self._drift = old
            self._put_drift()
            raise

    def _put_drift(self):
        """Give the solver what depends on the Stokes drift."""
        self._put_rotation()  # first: the solver may refuse it
        now = self.solver.time_step * self.units.dt
        for face in ("z-", "z+"):  # the faces carry the drift or its stress
            if face in self._faces:
                self.solver.update_boundary(self._faces[face][0], **self._face_args[face](now))
            elif self._drift is not None:
                self.set_boundary(face, "wall")  # its own id: the resting walls share one
        self._put_force_field(self._field_force)
        self._put_sponge()

    def stokes_drift(self, level: int | None = None) -> _np.ndarray:
        """The Stokes drift of :meth:`set_stokes_drift` at the cell centres
        (m/s), shape ``(dim, *shape)`` like :meth:`velocity`; zero without a
        drift. The Eulerian-mean velocity is ``velocity() - stokes_drift()``.
        On a refined grid: on the uniform grid of the finest level, or of
        ``level``, like :meth:`velocity`."""
        level = self._level(level)
        us = _np.zeros((self.dim,) + tuple(n << level for n in self.shape))
        if self._drift is not None:
            z = self.origin[2] + (_np.arange(self.shape[2] << level) + 0.5) / 2 ** level
            us[:2] = self.units.to_physical(self._drift(z), "velocity")[:, None, None, :]
        return us

    def force(self, id: int) -> _np.ndarray:
        """Force of the fluid on boundary or body ``id``, ``dim`` components.

        3D: newtons (N). 2D: newtons per metre of depth (N/m), because a 2D
        body stands for a cylinder of any length. Torque: :meth:`torque`.

        A porous shape (the id of ``add_geometry(..., porosity=)``): the drag
        of the fluid on the solid matrix and the pressure on it, summed over
        the shape. For a shape
        that accelerates this holds the reaction to the inertia of the fluid
        in the pores, which the matrix carries along; the inertia of the
        matrix itself is not a force of the fluid. So the mass of a porous
        shape on springs is the mass of the matrix alone.

        For walls, bodies, velocity and pressure boundaries. A free-slip or
        partial-slip face, an outflow and an extrapolated pressure boundary
        raise an error. With an opening (:meth:`add_opening`) the pressure in
        the force is that of :meth:`pressure`, 0 at rest. With a Stokes drift the force on a
        wall of the vertical axis is the one of u: it includes the viscous
        stress of u_s.
        """
        f, _ = self.solver.boundary_force(id)
        return self.units.to_physical(f, self._force_unit)

    def torque(self, id: int, centre=None):
        """Torque of the fluid on boundary or body ``id`` about ``centre`` (m;
        default: the origin of the coordinates). 3D: 3 components (N m). 2D:
        one number (N m per metre of depth), positive counter-clockwise.
        A body that moves: without the turning inertia of the fluid inside it. The torque that turns a body with
        ``density=`` or ``spring=`` is ``body_history(id)["torque"]``."""
        u = self.units
        c = _np.zeros(self.dim) if centre is None else _np.asarray(centre, dtype=_np.float64)
        _, t = self.solver.boundary_force(id, tuple((c - self.lower) / u.dx + self.origin))
        return u.to_physical(t, self._force_unit)[()] * u.dx

    _force_unit = property(lambda self: "force" if self.dim == 3 else "force_per_length")

    def flow_rate(self, id: int) -> float:
        """Volume of fluid that enters through ``id`` per second (m³/s; 2D:
        m²/s), below 0 where it leaves. ``id``: an opening of
        :meth:`add_opening`, or a velocity or pressure boundary of
        :meth:`set_boundary`; for another boundary see :meth:`flux_through`.

        This is the exact flow of the simulation. It differs a little from
        speed times area, because the cut consists of whole cells: by about 1
        per cent with 16 cells across a round vessel. Curved walls at their
        exact place lose a little fluid on the way, about 1 per cent in such a
        vessel; ``add_geometry(..., method="staircase")`` loses nothing."""
        return self.solver.flow_rate(id) * self.units.dx**self.dim / self.units.dt

    def scalar_flux(self, id: int, i: int | str = 0) -> float:
        """Heat, or amount of scalar ``i`` (its name or number), that leaves
        shape ``id`` of :meth:`add_geometry` into the fluid per unit time:
        positive if the shape gives scalar to the fluid, negative if it takes
        it. In the scalar's unit times m³/s, in 2D times m²/s (per metre of
        depth); a temperature in K times density and heat capacity gives W::

            body = sim.add_geometry(cylinder, scalar={"T": 1.0})
            ...
            q = sim.scalar_flux(body, "T")
            nusselt = q / (np.pi * diffusivity * (T_body - T_stream))   # cylinder, 2D

        It is what the time step itself gives to the cells beside the shape,
        not a slope from the output: the mean over the last two time steps, in a
        closed box the change of the scalar in them, to rounding. The flux of
        one step alone can jump up and down, most of all with gravity and a
        small diffusivity. With a finite-volume scalar in the run it is the
        mean over the last window of its steps (``sim.solver.fv_window``). The
        first call takes the last and the next step; from then on every
        :meth:`run` keeps its last ones, so call it once before the run. A run
        without this call has no extra cost.

        Also for the id of a wall at rest of :meth:`set_boundary` or
        :meth:`add_boundary`. Not for a shape that moves, a porous one or
        ``method="ibm"``. For a finite-volume scalar the little fluid that a
        curved wall at its exact place loses (:meth:`flow_rate`) takes its
        scalar with it, and this is not counted; ``method="staircase"`` loses
        none."""
        s = self._scalar_index(i)
        if id in self._moving:
            raise NotImplementedError(f"scalar_flux: shape {id} moves or has method \"ibm\"; the flux is known "
                                      "for a shape at rest only")
        return self.solver.scalar_flux(id, s) * self.units.dx**self.dim / self.units.dt

    # ---- running and results -----------------------------------------------------
    def run(self, time: float | None = None, steps: int | None = None) -> "Simulation":
        """Advance by ``time`` (s, rounded to whole time steps) or by
        ``steps`` time steps. Give exactly one."""
        if (time is None) == (steps is None):
            raise ValueError("give exactly one of time (s) or steps")
        if self._refined and self._fluids is not None and self.solver.time_step == 0:
            self._check_fluids()
        self.solver.run(self.units.steps(time) if steps is None else int(steps))
        return self

    def velocity(self, level: int | None = None, total: bool = True) -> _np.ndarray:
        """Velocity (m/s), shape ``(dim, *shape)``. ``total=False``: without
        the ``background_velocity`` of the constructor (zero inside bodies).

        On a refined grid: on the uniform grid of the finest level over the
        whole domain, shape ``(dim, *(n * 2**(levels - 1) for n in shape))``,
        matching :meth:`coordinates`. Where the grid is coarser, each coarse
        value is repeated. ``level`` gives the uniform grid of another level
        instead (0: the grid of ``cells``; finer cells are averaged)."""
        if not total and self._flow is not None:
            n = 2 ** (self.levels - 1 - self._level(level))    # finest cells per cell, per axis
            ids = self._cells(self.solver._cell_ids(), self.levels - 1) if self._refined \
                else self.solver.geometry[self._inner]
            u = _np.where((ids > 0) & (ids < 128), 0.0,
                          self.velocity() - self._background_on_cells())
            for axis in range(1, self.dim + 1):
                u = u.reshape(*u.shape[:axis], -1, n, *u.shape[axis + 1:]).mean(axis + 1)
            return u
        if self._refined:
            level = self._level(level)
            return self.units.to_physical(self._cells(self.solver.velocity(level), level),
                                          "velocity")
        self._level(level)
        u = self.solver.velocity()[(slice(None),) + self._inner]
        return self.units.to_physical(u, "velocity")

    def pressure(self, level: int | None = None) -> _np.ndarray:
        """Pressure (Pa) relative to the reference pressure p0, shape
        ``shape``: ``p - p0 = c_s² (rho - density)``, with the lattice speed
        of sound c_s = dx / (sqrt(3) dt). Refined grid, and ``level``: as
        :meth:`velocity`. With two fluids (:meth:`add_phase_field`) the
        pressure is known up to a constant; the start of :meth:`set_phase`
        fixes it."""
        if self._refined:
            level = self._level(level)
            if self._fluids is not None:
                return self.units.to_physical(self._cells(self.solver.pressure(level), level), "pressure")
            return self.units.pressure(self._cells(self.solver.density(level), level))
        self._level(level)
        if self._fluids is not None:
            return self.units.to_physical(self.solver.pressure()[self._inner], "pressure")
        return self.units.pressure(self.solver.density()[self._inner])

    def density(self, level: int | None = None) -> _np.ndarray:
        """Density (kg/m³), shape ``shape``. It varies a little with the
        pressure (the method is weakly compressible). Refined grid, and
        ``level``: as :meth:`velocity`. With two fluids
        (:meth:`add_phase_field`): the density of the fluid in each cell."""
        if self._refined:
            level = self._level(level)
            return self.units.to_physical(self._cells(self.solver.density(level), level),
                                          "density")
        self._level(level)
        return self.units.to_physical(self.solver.density()[self._inner], "density")

    def mass(self) -> float:
        """Mass of the fluid (kg; 2D: kg per metre of depth)."""
        return self.solver.mass() * self.units.rho0 * self.units.dx**self.dim

    # ---- saved state ----------------------------------------------------------------
    def save_checkpoint(self, path) -> None:
        """Write all that changes in time to the file ``path``: flow, scalars,
        bodies, running averages. The setup is not in it. ``Runner`` does this
        at intervals."""
        self.solver.save_checkpoint(path)

    def load_checkpoint(self, path) -> None:
        """Go on with the run that wrote ``path``. Set up the simulation with
        the same script, then call this in place of the initial condition: the
        run continues as if it had not stopped. An error says what does not
        fit (grid, precision, ...)."""
        self.solver.load_checkpoint(path)

    # ---- averages in time -----------------------------------------------------------
    def _average_name(self, name):
        if name == "velocity":
            return name
        if name == "pressure" and self._fluids is None:  # linear in the density
            return "density"
        if name in ("density", "pressure"):
            return name
        return f"scalar:{self._scalar_index(name)}"

    def start_averaging(self, fields=("velocity",), every: float | None = None,
                        products: bool = True) -> None:
        """Average fields in time from now on, during :meth:`run`.

        Parameters
        ----------
        fields : str or sequence of str
            "velocity", "pressure", "density" and names of scalars, e.g.
            ``("velocity", "T")``.
        every : float, optional
            Time between two samples (s). Default: every time step.
        products : bool
            Also average the products of all components, for
            :meth:`reynolds_stress`. Not on adaptive grids.

        Notes
        -----
        The results: :meth:`time_average`, :meth:`reynolds_stress`. Calling again
        with the same arguments goes on; other arguments start anew."""
        fields = (fields,) if isinstance(fields, str) else tuple(fields)
        names = list(dict.fromkeys(self._average_name(f) for f in fields))
        steps = 1 if every is None else self.units.steps(every)
        if steps < 1:
            raise ValueError(f"every must be at least half a time step ({self.units.dt:.6g} s), "
                             f"got {every!r}")
        self.solver.start_averaging(names, steps, products)

    def stop_averaging(self) -> None:
        """Stop :meth:`start_averaging`; the averages stay."""
        self.solver.stop_averaging()

    def _on_grid(self, method, level, *args, **kwargs):
        """An array of a method of the solver on the fluid cells of a level."""
        lvl = self._level(level)
        if self._refined:
            return self._cells(_np.asarray(getattr(self.solver, method)(*args, level=lvl, **kwargs)), lvl)
        return _np.asarray(getattr(self.solver, method)(*args, **kwargs))[(Ellipsis,) + self._inner]

    def time_average(self, name: str = "velocity", level: int | None = None) -> _np.ndarray:
        """Time average of a field of :meth:`start_averaging`, in the unit and
        shape of :meth:`velocity`, :meth:`pressure`, :meth:`density` or
        :meth:`scalar`. ``name``: one of the fields given there. ``level``, on a refined grid: the uniform
        grid of that level (default: the finest)."""
        mean = self._on_grid("time_average", level, self._average_name(name))
        if name == "velocity":
            return self.units.to_physical(mean, "velocity")
        if name == "pressure":
            return (self.units.pressure(mean) if self._fluids is None
                    else self.units.to_physical(mean, "pressure"))
        return mean * self.units.rho0 if name == "density" else mean

    def reynolds_stress(self, level: int | None = None) -> _np.ndarray:
        """Averages of the products of the velocity fluctuations,
        ``<u_i' u_j'>`` (m²/s²), shape ``(dim, dim, *shape)``. Needs
        :meth:`start_averaging` of the velocity with ``products=True``. ``level``, on a refined grid: the
        uniform grid of that level (default: the finest)."""
        return self._on_grid("reynolds_stress", level) * self.units.factor("velocity")**2

    # ---- quantities from the fields -------------------------------------------------
    def vorticity(self, level: int | None = None) -> _np.ndarray:
        """Vorticity (1/s): shape ``shape`` in 2D, ``(3, *shape)`` in 3D
        (refined grid, and ``level``: as :meth:`velocity`)."""
        return self._on_grid("vorticity", level) / self.units.dt

    def dissipation(self, level: int | None = None) -> _np.ndarray:
        """Viscous dissipation ``2 nu S_ij S_ij`` per unit mass (m²/s³) in each
        cell, with the viscosity of the constructor or of :meth:`set_viscosity`. ``level``, on a refined grid: the uniform grid of that
        level (default: the finest)."""
        u = self.units
        return self._on_grid("dissipation", level) * u.dx**2 / u.dt**3

    def kinetic_energy(self) -> float:
        """Kinetic energy of the fluid at the reference density (J; 2D: J per
        metre of depth): the integral of ``rho |u|^2 / 2``."""
        u = self.units
        return self.solver.kinetic_energy() * u.rho0 * u.factor("velocity")**2 * u.dx**self.dim

    def enstrophy(self) -> float:
        """Enstrophy, the integral of ``|vorticity|^2 / 2`` (m³/s²; 2D: m²/s²)."""
        return self.solver.enstrophy() * self.units.dx**self.dim / self.units.dt**2

    def nusselt(self, i: int | str = 0, axis: int = -1, delta: float | None = None,
                height: float | None = None) -> dict:
        """Nusselt number of a scalar between the two walls normal to ``axis``
        (default: the last axis).

        Parameters
        ----------
        i : int or str
            Number or name of the scalar.
        delta : float, optional
            Value at the lower wall minus value at the upper wall. Default:
            from the values of :meth:`set_boundary`.
        height : float, optional
            Distance of the walls (m). Default: that of the domain.

        Returns
        -------
        dict
            "wall" (from the gradient at the walls), "volume" (from the flux in
            the fluid), "dissipation_u" and "dissipation_t" (from the
            dissipation), equal in a steady state; also "delta", "height" (m),
            "rayleigh" and "prandtl". Both walls need a fixed value of the scalar.
            With several buoyant scalars the work of the others is left out of
            "dissipation_u". It is NaN without a uniform buoyancy of this
            scalar and with a viscosity per cell, and holds only for a flow
            that buoyancy alone drives.
        """
        out = self.solver.nusselt(self._scalar_index(i), axis, delta,
                                  None if height is None else height / self.units.dx)
        return {**out, "height": out["height"] * self.units.dx}

    def sherwood(self, i: int | str = 0, axis: int = -1, delta: float | None = None,
                 height: float | None = None) -> dict:
        """Sherwood number of a concentration: :meth:`nusselt` with the same
        ``i``, ``axis``, ``delta`` and ``height``."""
        return self.nusselt(i, axis, delta, height)

    def buoyancy_flux(self) -> float:
        """Mean work of the buoyancy on the flow per unit mass (m²/s³): in a
        statistically steady state the mean of :meth:`dissipation`. Not with
        a buoyancy that is a function of position."""
        if self.solver._buoyancy_fields:
            raise NotImplementedError("buoyancy_flux() needs a uniform gravity: the buoyancy of a scalar "
                                      "is a function of position here")
        return self.solver.buoyancy_flux() * self._unit("buoyancy_flux")

    def thermal_dissipation(self, i: int | str = 0, level: int | None = None) -> _np.ndarray:
        """Dissipation of scalar ``i`` (number or name) in each cell, diffusivity
        times the square of its gradient (its unit squared per second).
        ``level``, on a refined grid: as :meth:`velocity`."""
        return self._on_grid("thermal_dissipation", level, self._scalar_index(i)) / self.units.dt

    def reynolds_number(self, length: float) -> float:
        """Reynolds number of the flow now: the root mean square of the speed
        times ``length`` (m) over the viscosity."""
        return self.solver.reynolds_number(float(length) / self.units.dx)

    # A `field` argument below is the name of a field ("velocity", "pressure", "density", "phase",
    # a scalar, "vorticity" and the other names of _FIELD_UNITS, "avg:<name>" and "rms:<name>" of an
    # average), the number of a scalar, or an array on the fluid cells, in any unit.
    def gradient(self, objective, time: float | None = None, *, final=None, average: bool = True,
                 average_from: float = 0.0, max_steps: int = 200000, tolerance: float = 1e-10,
                 checkpoints: int = 20) -> dict:
        """Gradient of one number J (drag, flow rate, losses, mean temperature, ...) with respect to
        many inputs at once, by the discrete adjoint of the time step.

        Without ``time``: J of a steady flow. Run to the steady state first. With ``time``: J of the
        next ``time`` seconds from the present state::

            J = 1/(T - t0) * integral of j(t) from t0 to T  +  final(T)

        Parameters
        ----------
        objective : lattiflow.adjoint.Objective or None
            J, or j(t) with ``time``, in the units of the simulation: the builders of
            :mod:`lattiflow.adjoint` with the simulation in place of the solver.
        time : float, optional
            T (s), rounded to whole time steps. The state does not change.
        final : lattiflow.adjoint.Objective, optional
            An objective of the state at T alone.
        average : bool
            False: the integral itself, not divided by T - t0.
        average_from : float
            t0 (s), counted from now.
        max_steps, tolerance : int, float
            Steady: the end of the iteration, as :meth:`Solver.adjoint`.
        checkpoints : int
            With ``time``: states kept in memory, as :meth:`Solver.unsteady_adjoint`.

        Returns
        -------
        dict
            ``objective``: J. ``gradient``: dJ/d(rate) per cell, shape ``shape``, for a drag
            ``-rate * u`` with the rate in 1/s. :meth:`Solver.set_brinkman` takes ``rate * sim.units.dt`` on the
            grid of the solver, which has one more cell at each side that is not periodic: with
            boundaries on all sides ``sim.solver.set_brinkman(np.pad(rate * sim.units.dt, 1))``.
            ``boundary_gradient``: shape (256, 4), for the boundary with the number i
            ``[i, :3]`` dJ/d(velocity, m/s) and ``[i, 3]`` dJ/d(pressure, Pa). Steady with scalars
            also ``diffusivity_gradient``, dJ/d(diffusivity, m²/s) per cell, shape
            ``(scalars, *shape)``, and ``scalar_boundary_gradient``, shape (256, 4): dJ/d(value of scalar s
            at boundary i). Steady: ``converged``, ``steps``, ``residual``, ``mass_mode``; with
            ``time``: ``forward_steps``, ``checkpoints``.

        Notes
        -----
        J takes the density and velocity that the next time step uses: with ``time`` these are the values
        that the outputs show one time step later. In a steady flow there is no difference.

        The gradient is exact for the time step as it is, not an approximation by differences. What
        the adjoint does not know raises an error (docs/adjoint-guide.md): refined grids, immersed
        bodies, and with ``time`` the scalars, among others. The gradient with respect to the initial
        populations is in lattice units only: :meth:`Solver.unsteady_adjoint`.

        Examples
        --------
        ::

            from lattiflow import adjoint

            losses = sim.gradient(adjoint.dissipation())
            print(losses["objective"], "W/m")
            best = losses["gradient"].argmin()       # the cell where a little drag helps most
        """
        if self._refined:
            raise NotImplementedError("Simulation.gradient: the adjoint does not work on a refined grid yet")
        from .adjoint import Objective, _to_lattice  # noqa: PLC0415
        u = self.units
        j, constant = _to_lattice(objective or Objective(), self)
        if time is None:
            if final is not None or average_from or not average:
                raise ValueError("Simulation.gradient: final, average and average_from need time")
            r = self.solver.adjoint(j, max_steps=max_steps, tolerance=tolerance)
        else:
            steps, first = u.steps(time), u.steps(average_from) + 1
            if not 1 <= first <= steps:
                raise ValueError(f"Simulation.gradient: time must be at least one time step ({u.dt:.6g} s) "
                                 f"after average_from, got time = {time}, average_from = {average_from}")
            if not average:  # the integral: the sum over the steps times dt
                j, constant = j.scaled(u.dt), constant * u.dt * (steps - first + 1)
            end, rest = _to_lattice(final or Objective(), self)
            constant += rest
            r = self.solver.unsteady_adjoint(j, steps, average_from=first, average=average, final=end,
                                             checkpoints=checkpoints)
            del r["initial"]
        r["objective"] += constant
        r["gradient"] = r["gradient"][self._inner] * u.dt
        r["boundary_gradient"][:, :3] /= u.factor("velocity")
        r["boundary_gradient"][:, 3] /= _CS2 * u.factor("pressure")
        if "diffusivity_gradient" in r:
            r["diffusivity_gradient"] = r["diffusivity_gradient"][(...,) + self._inner] / u.factor("viscosity")
        return r

    def _unit(self, name):
        """The factor of a field of _FIELD_UNITS from lattice to SI units."""
        a, b, c = _FIELD_UNITS[name]
        return self.units.dx ** a * self.units.dt ** b * self.units.rho0 ** c

    def _averaged(self, name):
        """The solver's name of an averaged field, and the factor of its fluctuations to SI units."""
        factor = self._field_name(name)[1]
        if name == "pressure" and self._fluids is None:   # averaged as the density
            factor *= _CS2
        return self._average_name(name), factor

    def _field_name(self, name):
        """(name, factor, offset) of a field in the solver: factor * value + offset is in SI units."""
        if isinstance(name, str):
            head, _, rest = name.partition(":")
            if head in ("avg", "rms") and rest:
                rest = int(rest) if rest.isdigit() else rest
                inner, factor = self._averaged(rest)
                shifted = head == "avg" and inner == "density" and rest == "pressure"
                return f"{head}:{inner}", factor, -factor if shifted else 0.0
            name = "phase" if name == "phi" and self._fluids is not None else _FIELDS.get(name, name)
            if name in _FIELD_UNITS:
                return name, self._unit(name), 0.0
        return f"scalar:{self._scalar_index(name)}", 1.0, 0.0

    def _level_solver(self, level):
        """The solver, or on a refined grid the same calls on the uniform grid of a level."""
        return _LevelGrid(self.solver, level) if self._refined else self.solver

    def _on_solver_grid(self, a, level):
        """An array on the fluid cells of a level, extended by zeros to the grid of the solver."""
        a, shape = _np.asarray(a), tuple(n << level for n in self.shape)
        if a.shape[max(a.ndim - self.dim, 0):] != shape:
            raise ValueError(f"an array must have shape (..., {', '.join(map(str, shape))}), the fluid "
                             f"cells as coordinates(), got {a.shape}")
        full = _np.zeros(a.shape[:a.ndim - self.dim] + tuple(n << level for n in self.solver.shape))
        self._cells(full, level)[...] = a
        return full

    def _given_field(self, field, level):
        """A field argument as the solver takes it, and the factor of its values to SI units."""
        if isinstance(field, (str, int, _np.integer)):
            name, factor, offset = self._field_name(field)
            if offset == 0.0:
                return name, factor
            field = self.time_average("pressure", level)
        return self._on_solver_grid(field, level), 1.0

    def _cells_at(self, x, axes, level):
        """The cells of the solver, along ``axes``, that hold the coordinates ``x`` (m)."""
        axes = list(axes)
        n = _np.array(self.shape)[axes] << level
        c = (_np.asarray(x, dtype=_np.float64) - _np.array(self.lower)[axes]) / self.units.dx * 2**level
        if not _np.all((c >= -1e-9) & (c <= n + 1e-9)):
            raise ValueError(f"the position {x!r} m is outside the domain, from {self.lower} to "
                             f"{tuple(lo + s for lo, s in zip(self.lower, self.size))} m")
        return _np.clip(_np.floor(c + 1e-9).astype(int), 0, n - 1) + (_np.array(self.origin)[axes] << level)

    def _region(self, region, level):
        """The ``region`` argument of :meth:`integrate` in cells of the solver."""
        if region is None:
            return None
        if not (isinstance(region, tuple) and len(region) == 2 and not hasattr(region[0], "shape")):
            return self._on_solver_grid(region, level)
        box = []
        for corner, default in zip(region, (self.lower, [lo + s for lo, s in zip(self.lower, self.size)])):
            x = _np.array([d if c is None else c for c, d in zip(corner, default)], dtype=_np.float64)
            first = _np.ceil((x - self.lower) / self.units.dx * 2**level - 0.5 - 1e-9).astype(int)
            first = _np.clip(first, 0, _np.array(self.shape) << level) + (_np.array(self.origin) << level)
            box.append(tuple(int(i) for i in first))
        return tuple(box)

    def _reduced(self, method, field, region, level, *args):
        """A reduction of the solver, and the factor of the field to SI units."""
        level = self._level(level)
        f, factor = self._given_field(field, level)
        return getattr(self._level_solver(level), method)(f, *args, region=self._region(region, level)), factor

    def integrate(self, field, region=None, level: int | None = None):
        """Integral of a field over the fluid (its unit times m³; 2D: times m²).

        Parameters
        ----------
        field : str, int or array
            A name: "velocity", "pressure", "density", the name of a scalar,
            "phase" (two fluids), "vorticity", "dissipation", "q_criterion" and
            the other fields with a method of their own here,
            "kinetic_energy_density" (m²/s²), "enstrophy_density" (1/s²), and
            "avg:<name>", "rms:<name>" of :meth:`start_averaging`. Or the
            number of a scalar, or an array on the fluid cells (its last axes
            as those of :meth:`velocity`), in any unit.
        region : tuple or array, optional
            Part of the domain: a box ``(lower, upper)`` with its corners in m
            (None: to the end), which holds the cells with their centre inside,
            or an array on the fluid cells, true where a cell counts.
        level : int, optional
            On a refined grid: compute on the uniform grid of this level
            (default: the finest).

        Returns
        -------
        float or array
            A number; for a vector field one per component.
        """
        r, factor = self._reduced("integrate", field, region, level)
        return r * (factor * self.units.dx**self.dim)

    def mean(self, field, region=None, level: int | None = None):
        """Mean of a field over the fluid, a number or one per component;
        ``field``, ``region`` and ``level`` as in :meth:`integrate`."""
        r, factor = self._reduced("mean", field, region, level)
        return r * factor

    def rms(self, field, region=None, level: int | None = None) -> float:
        """Root mean square of a field (of its magnitude, for a vector) over the
        fluid; ``field``, ``region`` and ``level`` as in :meth:`integrate`."""
        r, factor = self._reduced("rms", field, region, level)
        return r * factor

    def norm(self, field, ord=2, region=None, level: int | None = None) -> float:  # noqa: A002
        """Norm of a field over the fluid. ``ord=2``: the square root of the
        integral of ``|f|²``; ``1``: the integral of ``|f|``; ``inf``: the
        largest ``|f|``, the magnitude of a vector. ``field``, ``region`` and
        ``level`` as in :meth:`integrate`."""
        r, factor = self._reduced("norm", field, region, level, ord)
        return r * factor * self.units.dx ** (self.dim / float(ord))

    def _extreme(self, method, field, region, level):
        level = self._level(level)
        (value, cell), factor = self._reduced(method, field, region, level)
        h = self.units.dx / 2**level
        return value * factor, tuple(lo + (c - (o << level) + 0.5) * h
                                     for lo, c, o in zip(self.lower, cell, self.origin))

    def max(self, field, region=None, level: int | None = None) -> tuple[float, tuple[float, ...]]:
        """``(value, position)`` of the largest value of a field in the fluid (of
        its magnitude, for a vector), the position (m) at the centre of the
        cell; ``field``, ``region`` and ``level`` as in :meth:`integrate`."""
        return self._extreme("max", field, region, level)

    def min(self, field, region=None, level: int | None = None) -> tuple[float, tuple[float, ...]]:
        """As :meth:`max`, the smallest value of ``field`` (``region``, ``level``)."""
        return self._extreme("min", field, region, level)

    def plane_average(self, field, axis: int = -1, region=None, level: int | None = None) -> _np.ndarray:
        """Profile along ``axis`` (default: the last): the average over the fluid
        of each plane normal to it, at the positions ``coordinates()[axis]``;
        for a vector one profile per component. NaN where a plane has no
        fluid. ``field``, ``region`` and ``level`` as in :meth:`integrate`."""
        level, axis = self._level(level), axis % self.dim
        r, factor = self._reduced("plane_average", field, region, level, axis)
        first = self.origin[axis] << level
        return r[..., first:first + (self.shape[axis] << level)] * factor

    def surface_integral(self, field, axis: int, position: float, region=None, level: int | None = None):
        """Integral of a field over the plane normal to ``axis`` through
        ``position`` (m), in the cells that hold it: its unit times m² (2D:
        times m); one number per component of a vector. ``field``, ``region``
        and ``level`` as in :meth:`integrate`."""
        level, axis = self._level(level), axis % self.dim
        cell = int(self._cells_at([position], [axis], level)[0])
        r, factor = self._reduced("surface_integral", field, region, level, axis, cell)
        return r * (factor * self.units.dx ** (self.dim - 1))

    def flux_through(self, axis: int, position: float, field="velocity", region=None,
                     level: int | None = None) -> float:
        """Flux of a vector field through the plane normal to ``axis`` at
        ``position`` (m), positive along the axis. Default: of the velocity, the
        volume flow rate (m³/s; 2D: m²/s). ``field``, ``region`` and ``level`` as in
        :meth:`integrate`."""
        return float(self.surface_integral(field, axis, position, region, level)[axis % self.dim])

    # ---- derivatives and vortices ---------------------------------------------------
    def _derivative(self, method, field, level, order=1, power=1, args=()):
        """A derivative of a field on the fluid cells, a product of ``power`` derivatives of ``order``."""
        level = self._level(level)
        f, factor = self._given_field(field, level)
        a = self._cells(_np.asarray(getattr(self._level_solver(level), method)(*args, f)), level)
        return a * (factor / self.units.dx**order) ** power

    def grad(self, field, level: int | None = None) -> _np.ndarray:
        """Gradient of ``field`` (as in :meth:`integrate`), its unit per metre:
        shape ``(dim, *shape)`` for a scalar field, ``g[j] = df/dx_j``;
        ``(dim, dim, *shape)`` for a vector, ``g[i, j] = du_i/dx_j``. Second order;
        next to walls and bodies from the fluid side. ``level``, on a refined
        grid: as :meth:`velocity`."""
        return self._derivative("grad", field, level)

    def div(self, field="velocity", level: int | None = None) -> _np.ndarray:
        """Divergence of a vector ``field``, its unit per metre (``level``: as :meth:`grad`)."""
        return self._derivative("div", field, level)

    def curl(self, field="velocity", level: int | None = None) -> _np.ndarray:
        """Curl of a vector ``field``, its unit per metre: ``(3, *shape)`` in 3D,
        ``dv/dx - du/dy`` in 2D (``level``: as :meth:`grad`)."""
        return self._derivative("curl", field, level)

    def laplacian(self, field, level: int | None = None) -> _np.ndarray:
        """Laplacian of ``field``, of each component of a vector, its unit per
        square metre (``level``: as :meth:`grad`)."""
        return self._derivative("laplacian", field, level, order=2)

    def strain_rate(self, field="velocity", level: int | None = None) -> _np.ndarray:
        """Strain rate ``S_ij = (du_i/dx_j + du_j/dx_i) / 2`` (1/s), shape
        ``(dim, dim, *shape)``. ``field``: another velocity (m/s), e.g.
        "avg:velocity" (``level``: as :meth:`grad`)."""
        return self._derivative("strain_rate", field, level, args=("fd",))

    def q_criterion(self, field="velocity", level: int | None = None) -> _np.ndarray:
        """Q criterion (1/s²): half of the square of the rotation rate minus that
        of the strain rate, positive in vortices (Hunt et al. 1988).
        ``field``, ``level``: as :meth:`strain_rate`."""
        return self._derivative("q_criterion", field, level, power=2)

    def lambda2(self, field="velocity", level: int | None = None) -> _np.ndarray:
        """Lambda-2 criterion (1/s²), negative in vortices (Jeong & Hussain
        1995); 3D only. ``field``, ``level``: as :meth:`strain_rate`."""
        return self._derivative("lambda2", field, level, power=2)

    def omega_criterion(self, field="velocity", level: int | None = None) -> _np.ndarray:
        """Omega criterion, the share of the rotation, between 0 and 1: vortices
        above 0.52 (Liu et al. 2016). ``field``, ``level``: as :meth:`strain_rate`."""
        return self._derivative("omega_criterion", field, level, power=0)

    def delta_criterion(self, field="velocity", level: int | None = None) -> _np.ndarray:
        """Delta criterion (1/s⁶), positive in vortices (Chong, Perry & Cantwell
        1990). ``field``, ``level``: as :meth:`strain_rate`."""
        return self._derivative("delta_criterion", field, level, power=6)

    def liutex(self, field="velocity", level: int | None = None) -> _np.ndarray:
        """Liutex vector (1/s), the part of the vorticity that is a rigid
        rotation (Liu et al. 2018): ``(3, *shape)``; in 2D its signed size.
        ``field``, ``level``: as :meth:`strain_rate`."""
        return self._derivative("liutex", field, level)

    def liutex_magnitude(self, field="velocity", level: int | None = None) -> _np.ndarray:
        """Magnitude of :meth:`liutex` (1/s), twice the angular speed of the
        rotation. ``field``, ``level``: as :meth:`strain_rate`."""
        return self._derivative("liutex_magnitude", field, level)

    def liutex_omega(self, field="velocity", level: int | None = None) -> _np.ndarray:
        """The share of the rotation in terms of :meth:`liutex`, between 0 and 1:
        vortices above 0.52 (Dong et al. 2019). ``field``, ``level``: as :meth:`strain_rate`."""
        return self._derivative("liutex_omega", field, level, power=0)

    def stream_function(self, level: int | None = None) -> _np.ndarray:
        """Stream function (m²/s) of a 2D flow, ``u = dpsi/dy``, ``v = -dpsi/dx``,
        zero in the first cell (``level``: as :meth:`grad`)."""
        psi = self._on_grid("stream_function", level) * self._unit("stream_function")
        return psi - psi[0, 0]

    def wall_shear_stress(self, level: int | None = None) -> _np.ndarray:
        """Shear stress of the fluid on the walls (Pa), shape ``(dim, *shape)``, in
        the fluid cells next to a wall; 0 in the other cells, and at open
        and free-slip faces (``level``: as :meth:`grad`)."""
        return self._on_grid("wall_shear_stress", level) * self._unit("wall_shear_stress")

    def surface_shear_stress(self, id: int) -> dict:
        """Shear stress of the fluid on shape ``id`` of :meth:`add_geometry` (at rest), at the
        middle of each of its faces: the triangles of the mesh, in 2D the sides of the polygon.
        It follows a curved wall, where :meth:`wall_shear_stress` sees steps::

            artery = lf.load_stl("artery.stl")
            wall = sim.add_geometry(artery, scale=1e-3, fluid="inside")
            ...
            s = sim.surface_shear_stress(wall)
            print(np.nanmax(np.linalg.norm(s["stress"], axis=1)), "Pa")

        Returns a dict of arrays, one row per face in the order of the shape: "stress" (Pa,
        ``dim`` components along the wall), "position" (m) and "area" (m²; 2D: length, m).

        The slope of the velocity at the wall comes from points 1.75, 3 and 4.25 cells above the
        face (the first two where the third is not in the fluid). ``nan`` where there is no fluid:
        at an opening, and in a gap narrower than about 5 cells. Fluid that a vessel holds behind an
        opening is at rest, with the stress 0: leave it out of a mean by ``position``. A viscosity from
        :meth:`set_viscosity` is taken at the shear rate on the wall.

        In a round pipe the mean stress was 6, 2 and 1 per cent too small with 8, 16 and 32 cells
        across. In a flow that beats, the layer ``sqrt(2 nu / omega)`` needs about 3 cells: the
        stress was then right to 2 per cent, and 3 degrees late."""
        if int(id) not in self._surfaces:
            raise ValueError(f"surface_shear_stress: {id} is not a shape at rest from add_geometry (not "
                             "porous, moving or on a spring)")
        x, normal, area = _faces(*self._surfaces[int(id)], self.dim)
        stress = _np.full(x.shape, _np.nan)
        lower, upper = _np.array(self.lower), _np.array(self.lower) + self.size
        here = _np.flatnonzero(_np.all((x >= lower) & (x <= upper), axis=1))
        level = _np.zeros(len(here), dtype=int)
        if self._refined:
            top = self.levels - 1
            cell = self._cells_at(x[here], range(self.dim), top) - (_np.array(self.origin) << top)
            level = self.level_map()[tuple(cell.T)]
        for lev in _np.unique(level):
            f = here[level == lev]
            n, h = normal[f], self.units.dx / 2**lev
            u, c, ok, fit = [], [], [], []                # u = a s + b s^2 + c s^3 at the distance s (cells)
            for s in (1.75, 3.0, 4.25):
                v, scalars, fluid, part = self._between_cells(x[f] + s * h * n, int(lev))
                more = _np.sum(n**2 * part * (1 - part), axis=1)  # the straight lines between cells add this to s^2
                u.append(v), c.append(scalars), ok.append(fluid)
                fit.append(_np.stack([s + 0 * more, s**2 + more, s**3 + 3 * s * more], axis=1))
            u, ok, fit = _np.stack(u, axis=1), _np.stack(ok, axis=1), _np.stack(fit, axis=1)
            slope = _np.full(n.shape, _np.nan)
            for m in (2, 3):
                g = ok[:, :m].all(axis=1)
                slope[g] = _np.linalg.solve(fit[g][:, :m, :m], u[g][:, :m])[:, 0] / h
            slope -= _np.sum(slope * n, axis=1)[:, None] * n
            nu = self._wall_viscosity(_np.linalg.norm(slope, axis=1), c[0], x[f])
            stress[f] = (self.units.rho0 * nu * slope.T).T
        behind = _np.clip(x[here] - (self.units.dx / 2.0**level)[:, None] * normal[here], lower, upper)
        top, ids = (self.solver.num_levels - 1, self.solver._cell_ids()) if self._refined else (0, self.solver.geometry)
        opening = _np.isin(ids[tuple(self._cells_at(behind, range(self.dim), top).T)], self._openings)
        stress[here[opening]] = _np.nan
        return {"stress": stress, "position": x, "area": area}

    def _between_cells(self, x, level):
        """Velocity (m/s) and scalars at the points ``x`` (m), one row each, by linear interpolation between
        the cells of ``level``, whether these are all fluid, and the place between them (0 to 1)."""
        grid = self._level_solver(level)
        ids = _np.asarray(grid.geometry)
        shape, wrap = _np.array(ids.shape), _np.array(self.periodic)
        c = (x - self.lower) / self.units.dx * 2**level + (_np.array(self.origin) << level) - 0.5
        low = _np.floor(c).astype(int)
        cells, weights, ok = [], [], _np.ones(len(x), dtype=bool)
        for corner in _np.ndindex(*(2,) * self.dim):
            i = low + corner
            ok &= _np.all(wrap | (i >= 0) & (i < shape), axis=1)
            i %= shape
            wall = ids[tuple(i.T)]
            ok &= (wall == 0) | (wall > 127)
            cells.append(i)
            weights.append(_np.prod(_np.where(corner, c - low, 1 - c + low), axis=1))
        one, back = _np.unique(_np.ravel_multi_index(_np.concatenate(cells).T, ids.shape), return_inverse=True)
        v = self.solver.probe(_np.stack(_np.unravel_index(one, ids.shape), axis=1), **({"level": level} if self._refined else {}))
        w = _np.array(weights)
        u, s = (_np.einsum("ck,ack->ka", w, v[k][:, back.reshape(w.shape)]) for k in ("velocity", "scalar"))
        return self.units.to_physical(u, "velocity"), s, ok, c - low

    def _wall_viscosity(self, rate, scalars, x):
        """Viscosity (m²/s) at the shear rate ``rate`` (1/s), with the ``scalars`` and positions there."""
        law = getattr(self.solver, "_viscosity", None)
        if law is None:
            return self.units.viscosity
        known = {"shear_rate": rate, **dict(zip("xyz", x.T)), **dict(zip(self._formula_inputs()[0], scalars.T))}
        nu = law(**{k: known[k] for k in _inspect.signature(law).parameters if k in known})
        return _np.clip(nu, *self.solver._viscosity_limits)

    # ---- statistics -----------------------------------------------------------------
    def _values(self, field, level):
        """A field argument as an array on the fluid cells, a name in SI units."""
        f, factor = self._given_field(field, level)
        if isinstance(f, str):
            f = _np.asarray(self._level_solver(level).derived("value", f))
        return self._cells(f, level) * factor

    def _in_region(self, region, level):
        """True in the fluid cells of ``region``."""
        return self._cells(self._level_solver(level)._fluid_region(self._region(region, level)), level)

    def pdf(self, field, bins=50, range=None, region=None, level: int | None = None):  # noqa: A002
        """Probability density of a scalar field over the fluid: ``(centres,
        density)`` with ``sum(density * width) = 1``. ``bins`` and ``range``: as
        in ``numpy.histogram``; ``field``, ``region`` and ``level`` as in :meth:`integrate`."""
        level = self._level(level)
        return _post.pdf(self._values(field, level), bins, range, self._in_region(region, level))

    def joint_pdf(self, a, b, bins=50, range=None, region=None, level: int | None = None):  # noqa: A002
        """Joint probability density of two scalar fields ``a`` and ``b`` over the
        fluid: ``(centres_a, centres_b, density)``. ``bins`` and ``range``: as in
        ``numpy.histogram2d``; ``region`` and ``level`` as in :meth:`integrate`."""
        level = self._level(level)
        return _post.joint_pdf(self._values(a, level), self._values(b, level), bins, range,
                              self._in_region(region, level))

    def skewness(self, field, region=None, level: int | None = None) -> float:
        """Skewness of a scalar field over the fluid, 0 for a symmetric
        distribution; ``field``, ``region`` and ``level`` as in :meth:`integrate`."""
        level = self._level(level)
        return _post.skewness(self._values(field, level), self._in_region(region, level))

    def flatness(self, field, region=None, level: int | None = None) -> float:
        """Flatness (kurtosis) of a scalar field over the fluid, 3 for a normal
        distribution; ``field``, ``region`` and ``level`` as in :meth:`integrate`."""
        level = self._level(level)
        return _post.flatness(self._values(field, level), self._in_region(region, level))

    def energy_spectrum(self, axis: int | None = None, field="velocity", level: int | None = None):
        """Spectrum of the kinetic energy over the periodic axes: ``(k, E)``, the
        wavenumber (rad/m) and the energy per unit mass and wavenumber (m³/s²),
        ``sum(E) * dk = mean(|u|²) / 2``.

        ``axis=None``: over shells of ``|k|``; else along ``axis`` alone. The other
        axes are averaged, and a solid cell counts as zero velocity. ``field``:
        another vector; ``level``, on a refined grid: as :meth:`velocity`."""
        level = self._level(level)
        return self._spectrum(self._values(field, level) * self._in_region(None, level), axis, level)

    def scalar_spectrum(self, i: int | str = 0, axis: int | None = None, level: int | None = None):
        """Spectrum of scalar ``i`` (number or name) without its mean, as
        :meth:`energy_spectrum` with the same ``axis`` and ``level``: ``sum(E) * dk``
        is half the variance."""
        level = self._level(level)
        c, fluid = self._values(i, level), self._in_region(None, level)
        return self._spectrum(_np.where(fluid, c - c[fluid].mean(), 0.0)[None], axis, level)

    def _spectrum(self, u, axis, level):
        axes = [a for a, periodic in enumerate(self.periodic) if periodic]
        if not axes:
            raise ValueError("no periodic axis: a Fourier spectrum needs one")
        return _post.energy_spectrum(u, self.units.dx / 2**level, axes, axis)

    def time_rms(self, name: str = "velocity", level: int | None = None) -> _np.ndarray:
        """Root mean square of the fluctuations in time of a field ``name`` of
        :meth:`start_averaging` (with ``products=True``), in the unit and shape of
        the field; ``level``, on a refined grid: as :meth:`velocity`."""
        name, factor = self._averaged(name)
        return self._on_grid("time_rms", level, name) * factor

    def time_covariance(self, a: str, b: str, level: int | None = None) -> _np.ndarray:
        """Average of the product of the fluctuations of two fields ``a`` and ``b``
        of :meth:`start_averaging` (with ``products=True``), e.g. the turbulent
        heat flux of "velocity" and "T": shape ``(components of a, components of
        b, *shape)``; ``level``, on a refined grid: as :meth:`velocity`."""
        (a, fa), (b, fb) = self._averaged(a), self._averaged(b)
        return self._on_grid("time_covariance", level, a, b) * (fa * fb)

    # ---- values at points, files ----------------------------------------------------
    def _at_points(self, out):
        """The result of the solver's probe in SI units."""
        rho = out["density"]
        return {"velocity": self.units.to_physical(out["velocity"], "velocity"), "scalar": out["scalar"],
                "density": self.units.to_physical(rho, "density"), "pressure": self.units.pressure(rho)}

    def probe(self, points, level: int | None = None) -> dict:
        """Values at a few points, without copying whole fields.

        ``points``: one position (m) or a list of them, e.g. ``[(0.1, 0.2)]``. Each
        value is that of the cell that holds the point (no interpolation);
        ``level``, on a refined grid: the cell of the uniform grid of that
        level (default: the finest). Returns a dict of arrays, the points on
        the last axis: "velocity" (m/s), "pressure" (Pa), "density" (kg/m³) and
        "scalar" (one row per scalar). Not with two fluids."""
        level = self._level(level)
        cells = self._cells_at(_np.reshape(points, (-1, self.dim)), range(self.dim), level)
        return self._at_points(self.solver.probe(cells, **({"level": level} if self._refined else {})))

    def run_probes(self, time: float, points, every: float | None = None, level: int | None = None) -> dict:
        """:meth:`run` for ``time`` (s) and record :meth:`probe` at ``points`` after
        ``every`` seconds (rounded to whole time steps; default: each time
        step), on the device. Returns the dict of :meth:`probe` with the
        samples on the first axis of each array, and their "time" (s).
        ``level``: as in :meth:`probe`."""
        level, steps = self._level(level), 1 if every is None else self.units.steps(every)
        if steps < 1:
            raise ValueError(f"every must be at least half a time step ({self.units.dt:.6g} s), got {every!r}")
        cells = self._cells_at(_np.reshape(points, (-1, self.dim)), range(self.dim), level)
        out = self.solver.run_probes(self.units.steps(time), cells, steps,
                                     **({"level": level} if self._refined else {}))
        return {**self._at_points(out), "time": out["time_step"] * self.units.dt}

    def _vtk(self, fields, precision, extra):
        """The arguments of the solver's file writers for files in SI units."""
        fields, extra = ((f,) if isinstance(f, str) else tuple(f) for f in (fields, extra))
        units = [(f, "", *self._field_name(f)[1:]) for f in fields if f in ("velocity", "pressure", "density")]
        if "scalar" in fields:
            n = len(self._names)
            units += [(name or ("scalar" if n == 1 else f"scalar{i}"), *self._field_name(i))
                      for i, name in enumerate(self._names)]
            units += [("phase", *self._field_name("phase"))] * (self._fluids is not None)
        labels = [u[0] for u in units if u[1]]
        units += [(e, *self._field_name(e)) for e in extra]
        shift = 0.0 if self._refined else 0.5    # refined: cell data, else points at the cell centres
        origin = [lo + (shift - o) * self.units.dx for lo, o in zip(self.lower, self.origin)]
        return *_vtk_args([f for f in fields if f != "scalar"], precision, self.units.dx, origin,
                          (*labels, *extra)), units

    def write_vtk(self, path, fields=_VTK_FIELDS, precision: str = "single", extra=()) -> str:
        """Write the fields now to a file for ParaView, positions in m, time in s
        and values in SI units. A series in time: :meth:`vtk_series`.

        Parameters
        ----------
        path : str
            The file: ``path.vti``; on a refined grid ``path.vtm`` and one file
            per level in the folder ``path``, each level with its own cells.
        fields : str or sequence of str
            Any of "velocity" (m/s), "pressure" (Pa), "density" (kg/m³), "scalar"
            (every scalar under its name, and with two fluids the phase) and
            "cell_id" (0 in the fluid). Default: all but the density.
        precision : str
            "single" (default) or "double".
        extra : str or sequence of str
            Other fields by the names of :meth:`integrate`, e.g.
            ``("vorticity", "q_criterion", "avg:velocity")``. A ":" is written as "_".

        Returns
        -------
        str
            The path of the file. It has the layer of boundary cells around
            the domain too, with ``cell_id`` above 0.
        """
        args = self._vtk(fields, precision, extra)
        if self._refined:
            self.solver._ready()
        return self.solver._c.write_vtk(str(path), *args[:-1], self.time, args[-1])

    def vtk_series(self, prefix, fields=_VTK_FIELDS, precision: str = "single", extra=()):
        """A series in time of files for ParaView in SI units, for
        :meth:`Runner.add_output <lattiflow.runner.Runner.add_output>`::

            run.add_output(sim.vtk_series("out/flow"), runner.EveryTime(0.1))

        or by hand, ``out.write(sim)``. Open ``prefix.pvd`` in ParaView. ``fields``,
        ``precision`` and ``extra`` as in :meth:`write_vtk`; add the scalars
        first. ``lf.VtkSeries`` writes lattice units."""
        fields, single, spacing, origin, units = self._vtk(fields, precision, extra)
        return VtkSeries(prefix, (), precision, spacing, origin, self.units.dt, fields, units)

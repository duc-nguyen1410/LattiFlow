"""Lattiflow: a lattice Boltzmann solver for GPUs and CPUs.

Quick start::

    import numpy as np
    import lattiflow

    sim = lattiflow.Solver((400, 100), tau=0.6, device="gpu", precision="single")

    wall = sim.add_boundary("wall")
    inlet = sim.add_boundary("velocity", velocity=(0.05, 0.0))
    outlet = sim.add_boundary("pressure", density=1.0)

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
import os as _os

# Must be set before the OpenMP runtime loads (it is loaded with _core).
_os.environ.setdefault("OMP_PROC_BIND", "spread")
_os.environ.setdefault("OMP_PLACES", "threads")

import numpy as _np  # noqa: E402

from . import _core  # noqa: E402

__all__ = ["Solver", "RefinedSolver", "VtkSeries", "Mesh", "load_stl", "save_stl", "sphere",
           "circle", "initialize", "finalize", "gpu_available", "FLUID",
           "__version__"]
__version__ = "0.1.0"

FLUID = 0
_LATTICES_2D = ("D2Q9",)
_LATTICES_3D = ("D3Q19", "D3Q27")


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

    Lattiflow cannot be restarted in the same process afterwards.
    """
    _core.finalize()


_atexit.register(_core.finalize)


def gpu_available() -> bool:
    """True if this build of Lattiflow includes a GPU backend."""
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
    """Write a binary STL file."""
    _core.save_stl(_np.ascontiguousarray(mesh.vertices).ravel(),
                   _np.ascontiguousarray(mesh.triangles).ravel(), str(path))


def sphere(centre=(0.0, 0.0, 0.0), radius: float = 1.0, subdivisions: int = 4) -> Mesh:
    """Triangulated sphere (subdivided icosahedron, 20 * 4^subdivisions triangles)."""
    v, t = _core.sphere_mesh([float(c) for c in centre], float(radius), int(subdivisions))
    return Mesh(v, t)


def circle(centre=(0.0, 0.0), radius: float = 1.0, points: int = 256) -> _np.ndarray:
    """Circle as a polygon, shape (points, 2)."""
    a = 2 * _np.pi * _np.arange(points) / points
    return _np.stack([centre[0] + radius * _np.cos(a), centre[1] + radius * _np.sin(a)], 1)


def _vec3(v, dim: int) -> list[float]:
    v = [float(c) for c in v]
    if len(v) not in (dim, 3):
        raise ValueError(f"expected {dim} components, got {len(v)}")
    return (v + [0.0, 0.0, 0.0])[:3]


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
_SCALAR_BCS = ("auto", "value", "zero_flux", "outflow")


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
        # A wall given a scalar value holds that value (e.g. a heated wall).
        if v is not None and bc == "auto" and kind.lower() == "wall":
            bc = "value"
        out_bc.append(bc)
        out_val.append(0.0 if v is None else float(v))
    return out_bc, out_val


def _vtk_args(fields, precision, spacing, origin):
    if isinstance(fields, str):
        fields = (fields,)
    fields = [str(f) for f in fields]
    if precision not in ("single", "double"):
        raise ValueError("precision must be 'single' or 'double'")
    sp = [float(spacing)] * 3 if _np.isscalar(spacing) else [float(s) for s in spacing]
    og = [float(origin)] * 3 if _np.isscalar(origin) else [float(o) for o in origin]
    sp, og = (sp + [1.0] * 3)[:3], (og + [0.0] * 3)[:3]
    return fields, precision == "single", sp, og


class VtkSeries:
    """A time series of VTK files for ParaView: ``prefix_<step>.vti`` + ``prefix.pvd``.

    Open the .pvd file in ParaView to get every snapshot on one time axis::

        out = lattiflow.VtkSeries("results/cavity")
        for _ in range(100):
            sim.run(500)
            out.write(sim)

    fields: any of "density", "velocity", "pressure" (= (rho - 1) / 3), "cell_id",
        "scalar" (written only when the solver has a scalar).
    precision: "single" (Float32, default) or "double".
    spacing, origin: grid placement (scalar or per axis); dt: time per lattice step.
    """

    def __init__(self, prefix, fields=_VTK_DEFAULT, precision: str = "single",
                 spacing=1.0, origin=0.0, dt: float = 1.0):
        f, single, sp, og = _vtk_args(fields, precision, spacing, origin)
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
        Single is several times faster on GeForce / workstation GPUs.
    collision : "bgk", "trt" or "mrt"
        Collision operator (docs/methods.md section 4.1). "bgk" (default):
        single relaxation time. "trt": two relaxation times; with
        ``trt_lambda=3/16`` bounce-back walls sit exactly half-way for every
        tau (BGK walls move with tau). "mrt": multiple relaxation times,
        D2Q9 and D3Q19 only.
    trt_lambda : float
        TRT magic parameter Lambda (> 0), default 3/16; also sets the odd
        moments of MRT.
    smagorinsky : float
        Smagorinsky constant Cs of the LES model (typically 0.1 - 0.2, filter
        width one cell); the relaxation time becomes local. 0 (default) = off.
        Works with all three collisions.
    """

    def __init__(self, shape, lattice: str | None = None, tau: float = 0.6,
                 device: str = "auto", precision: str = "double", collision: str = "bgk",
                 trt_lambda: float = 3.0 / 16.0, smagorinsky: float = 0.0):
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
                               collision, float(trt_lambda), float(smagorinsky))
        self._shape = shape
        self._force = (0.0,) * len(shape)
        self._gravity = (0.0,) * len(shape)
        self._open_ids = set()  # boundary ids of inlets and outlets (mass flows through)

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
    collision = property(lambda self: self._c.collision, doc="'bgk', 'trt' or 'mrt'.")
    trt_lambda = property(lambda self: self._c.trt_lambda, doc="TRT / MRT magic parameter Lambda.")
    smagorinsky = property(lambda self: self._c.smagorinsky,
                           doc="Smagorinsky constant Cs (0 = no LES).")
    viscosity = property(lambda self: self._c.viscosity,
                         doc="Kinematic viscosity (lattice units), without the LES eddy viscosity.")
    num_cells = property(lambda self: self._c.num_cells)
    num_fluid_cells = property(lambda self: self._c.num_fluid_cells)
    memory_bytes = property(lambda self: self._c.memory_bytes)
    time_step = property(lambda self: self._c.time_step, doc="Steps run since the last reset.")
    mlups = property(lambda self: self._c.last_mlups,
                     doc="Speed of the last run() in million lattice updates per second.")
    run_seconds = property(lambda self: self._c.last_run_seconds)

    def __repr__(self) -> str:
        return (f"lattiflow.Solver(shape={self.shape}, lattice='{self.lattice}', tau={self.tau}, "
                f"device='{self.device}', precision='{self.precision}')")

    # ---- initial state ----------------------------------------------------
    def set_uniform(self, rho: float = 1.0, u=(0.0, 0.0, 0.0)) -> None:
        """Set every cell to equilibrium at density ``rho`` and velocity ``u``."""
        self._c.set_uniform(float(rho), *_vec3(u, self.dim))

    def set_fields(self, rho, u) -> None:
        """Set equilibrium from fields: ``rho`` of shape ``shape`` (or a scalar),
        ``u`` of shape ``(dim, *shape)`` (or one vector for all cells)."""
        rho = _np.broadcast_to(_np.asarray(rho, dtype=_np.float64), self.shape)
        u = _np.asarray(u, dtype=_np.float64)
        if u.shape == (self.dim,):
            u = u.reshape((self.dim,) + (1,) * self.dim)
        u = _np.broadcast_to(u, (self.dim,) + self.shape)
        self._c.set_fields(_np.ascontiguousarray(rho).ravel(), _np.ascontiguousarray(u).ravel())

    # ---- geometry, boundaries, forcing ------------------------------------
    def add_boundary(self, kind: str = "wall", velocity=(0.0, 0.0, 0.0),
                     density: float = 1.0, scalar=None, scalar_bc="auto") -> int:
        """Register a boundary behaviour and return its cell id (1..127).

        kind: "wall" (no-slip; give ``velocity`` for a moving wall),
              "velocity" (inlet with ``velocity``) or
              "pressure" (outlet with ``density``).
        scalar, scalar_bc: what the boundary does to the scalars.
              "auto": walls are insulated (zero flux) unless given a ``scalar``
              value; inlets bring in ``scalar`` (default 0); outlets let it
              flow out. Or force one of "value", "zero_flux", "outflow".
              One value applies to scalar 0; with several scalars give one
              entry per scalar, e.g. ``scalar=[1.0, None]`` holds scalar 0 at
              1 and leaves scalar 1 insulated.
        """
        sbc, sval = _scalar_args(kind, scalar, scalar_bc)
        id = self._c.add_boundary(kind.lower(), _vec3(velocity, self.dim), float(density),
                                  sbc, sval)
        self._note_kind(id, kind)
        return id

    def update_boundary(self, id: int, kind: str = "wall", velocity=(0.0, 0.0, 0.0),
                        density: float = 1.0, scalar=None, scalar_bc="auto") -> None:
        """Change a registered boundary (e.g. ramp an inlet) between runs."""
        sbc, sval = _scalar_args(kind, scalar, scalar_bc)
        self._c.update_boundary(int(id), kind.lower(), _vec3(velocity, self.dim),
                                float(density), sbc, sval)
        self._note_kind(id, kind)

    def _note_kind(self, id, kind):
        if kind.lower() in ("velocity", "inlet", "pressure", "outlet"):
            self._open_ids.add(int(id))
        else:
            self._open_ids.discard(int(id))

    def add_geometry(self, shape, scale: float = 1.0, offset=0.0, method: str = "auto",
                     velocity=None, angular_velocity=None, spring=None) -> int:
        """Add a solid body and return its id.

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
        Call after setting ``geometry`` (which replaces bodies too).
        """
        off = [float(offset)] * 3 if _np.isscalar(offset) else [float(o) for o in offset]
        off = (off + [0.0] * 3)[:3]
        v, w = self._motion(velocity, angular_velocity)
        if isinstance(shape, (str, _os.PathLike)):
            shape = load_stl(shape)
        elif isinstance(shape, tuple) and len(shape) == 2:
            shape = Mesh(*shape)
        if isinstance(shape, Mesh):
            if spring is not None:  # enclosed volume (divergence theorem)
                t = _np.asarray(shape.vertices, dtype=_np.float64)[_np.asarray(shape.triangles)]
                vol = abs(_np.einsum("ij,ij->i", t[:, 0], _np.cross(t[:, 1], t[:, 2])).sum()) / 6
            sp, dof = _spring_args(spring, vol * scale**3 if spring is not None else 0.0)
            return self._c.add_geometry_mesh(_np.ascontiguousarray(shape.vertices).ravel(),
                                             _np.ascontiguousarray(shape.triangles).ravel(),
                                             float(scale), off, method, v, w, sp, dof)
        pts = _np.asarray(shape, dtype=_np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("2D shapes are polygons: an array of shape (n, 2)")
        x, y = pts[:, 0], pts[:, 1]
        area = 0.5 * abs(_np.dot(x, _np.roll(y, -1)) - _np.dot(y, _np.roll(x, -1)))
        sp, dof = _spring_args(spring, area * scale**2)
        return self._c.add_geometry_polygon(_np.ascontiguousarray(pts).ravel(), float(scale),
                                            off, method, v, w, sp, dof)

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
        """Hydrodynamic force and torque (about ``centre``) on the cells of wall
        ``id`` (e.g. a body from :meth:`add_geometry`), momentum exchange (IBM
        bodies: minus the marker forces), lattice units per step. Returns ``(force, torque)``: force has ``dim``
        components; torque is a number in 2D, a 3-vector in 3D."""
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
                   reference: float = 0.0) -> int:
        """Add a scalar (temperature, salinity, concentration, dye) carried by
        the flow: dC/dt + u.grad C = D lap C, on D2Q5 (2D) / D3Q7 (3D).
        Returns its index (0, 1, ...; at most 4 scalars). Starts at 0
        everywhere; boundaries act on it via ``scalar`` / ``scalar_bc`` in
        :meth:`add_boundary`.

        expansion, reference: buoyancy (Boussinesq). With :attr:`gravity` set,
        the flow feels the force ``-gravity * expansion * (C - reference)``:
        expansion > 0 for temperature (warm fluid rises), < 0 for salinity.
        0 (default) keeps the scalar passive.
        """
        i = self._c.add_scalar(float(diffusivity))
        if expansion != 0.0:
            self.set_buoyancy(i, expansion, reference)
        return i

    def set_buoyancy(self, i: int, expansion: float, reference: float = 0.0) -> None:
        """Change how scalar ``i`` acts on the flow (see :meth:`add_scalar`)."""
        self._c.set_buoyancy(int(i), float(expansion), float(reference))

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
        """Sum of scalar ``i`` over the fluid cells."""
        return self._c.total_scalar(int(i))

    def set_scalar_diffusivity(self, i: int, diffusivity: float) -> None:
        """Change the diffusivity of scalar ``i`` between runs."""
        self._c.set_scalar_diffusivity(int(i), float(diffusivity))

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

            sim = lattiflow.Solver(lattice="D2Q9", shape=(128, 128))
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
        self._c.set_populations(v.ravel(), int(field))

    def set_tau(self, tau: float) -> None:
        """Change the relaxation time (viscosity) between runs."""
        self._c.set_tau(float(tau))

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

    @property
    def body_force(self) -> tuple[float, ...]:
        """Uniform body force per unit volume (Guo forcing)."""
        return self._force

    @body_force.setter
    def body_force(self, f) -> None:
        f = _vec3(f, self.dim)
        self._c.set_body_force(*f)
        self._force = tuple(f[: self.dim])

    # ---- running and results ----------------------------------------------
    def run(self, steps: int) -> "Solver":
        """Advance ``steps`` time steps (other Python threads keep running)."""
        self._c.run(int(steps))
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

        ``"density"``      shape ``shape``, float64
        ``"velocity"``     shape ``(dim, *shape)``, float64
        ``"scalar"``       shape ``shape``, float64, scalar ``field`` (default 0)
        ``"populations"``  shape ``(*shape, q)``, the solver's precision; flow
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
        c = self._cells(cells)
        t0, steps, every = self.time_step, int(steps), int(every)
        v = self._c.run_probes(steps, c, every)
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

    def write_vtk(self, path, fields=_VTK_DEFAULT, precision: str = "single",
                  spacing=1.0, origin=0.0, time: float | None = None) -> str:
        """Write the current state as a VTK ImageData file (.vti) for ParaView.

        fields: any of "density", "velocity", "pressure", "cell_id", "scalar".
        Returns the path written (".vti" is appended if missing). For time
        series use :class:`VtkSeries`.
        """
        f, single, sp, og = _vtk_args(fields, precision, spacing, origin)
        return self._c.write_vtk(str(path), f, single, sp, og,
                                 -1.0 if time is None else float(time))


class RefinedSolver:
    """Lattice Boltzmann on a block-structured, statically refined grid.

    The level-0 grid (``shape``, multiples of ``block_size``) is split into
    square (2D) / cubic (3D) blocks of ``block_size`` cells per edge;
    blocks can be refined (half the cell size per level) inside boxes and
    around chosen boundaries. Each level runs with its own time step
    (a level-L cell is updated 2^L times per level-0 step) and
    tau_L = 2^L (tau - 1/2) + 1/2, so the viscosity is uniform. Velocities are
    in the same lattice units on every level::

        sim = lattiflow.RefinedSolver((512, 128), tau=0.55, device="gpu")
        wall = sim.add_boundary("wall")
        cyl = sim.add_boundary("wall")
        sim.build(geometry=lambda x, y: np.where((x - 100)**2 + (y - 64)**2 < 100, cyl, 0),
                  refine=[((80, 44), (200, 84), 1)],     # (lo, hi, level), level-0 units
                  refine_near={cyl: 2})                   # level 2 around the cylinder
        sim.run(10_000)                                   # level-0 steps
        u = sim.velocity()                                # on the finest level's grid

    block_size: cells per block edge, 16 (default), 32 or 64. Larger blocks
        have less halo overhead per cell but refine in coarser pieces; the
        level-0 shape must be a multiple of it.

    collision, trt_lambda, smagorinsky: as for :class:`Solver`, on every
        level. TRT / MRT keep ``trt_lambda`` on every level; the Smagorinsky
        filter width is the local cell size (docs/methods.md section 14).

    2D: D2Q9; 3D: D3Q19 (default) or D3Q27, with ``geometry(x, y, z)``.
    """

    def __init__(self, shape, lattice: str | None = None, tau: float = 0.6,
                 device: str = "auto", precision: str = "double", block_size: int = 16,
                 collision: str = "bgk", trt_lambda: float = 3.0 / 16.0,
                 smagorinsky: float = 0.0):
        shape = tuple(int(s) for s in shape)
        if len(shape) not in (2, 3):
            raise ValueError("shape must be (nx, ny) or (nx, ny, nz)")
        if lattice is None:
            lattice = "D2Q9" if len(shape) == 2 else "D3Q19"
        initialize()
        nz = shape[2] if len(shape) == 3 else 1
        self._c = _core.RefinedSolver(lattice.upper(), (shape[0], shape[1], nz), float(tau),
                                      device, precision, int(block_size), collision,
                                      float(trt_lambda), float(smagorinsky))
        self._shape = shape
        self._force = (0.0,) * len(shape)
        self._gravity = (0.0,) * len(shape)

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
    collision = property(lambda self: self._c.collision, doc="'bgk', 'trt' or 'mrt'.")
    trt_lambda = property(lambda self: self._c.trt_lambda, doc="TRT / MRT magic parameter Lambda.")
    smagorinsky = property(lambda self: self._c.smagorinsky,
                           doc="Smagorinsky constant Cs (0 = no LES).")
    num_levels = property(lambda self: self._c.num_levels, doc="Number of levels (after build).")
    num_cells = property(lambda self: self._c.num_cells, doc="Cells of all levels.")
    num_fluid_cells = property(lambda self: self._c.num_fluid_cells)
    memory_bytes = property(lambda self: self._c.memory_bytes)
    time_step = property(lambda self: self._c.time_step, doc="Level-0 steps run.")
    mlups = property(lambda self: self._c.last_mlups,
                     doc="Cell updates per second of the last run() (fine cells count 2^L).")
    run_seconds = property(lambda self: self._c.last_run_seconds)

    def tau(self, level: int = 0) -> float:
        """Relaxation time on a level."""
        return self._c.tau(int(level))

    @property
    def blocks(self) -> list[tuple[int, tuple[float, ...], float]]:
        """(level, lower corner, edge length) of every block, level-0 units."""
        return [(lv, tuple(lo[: self.dim]), size) for lv, lo, size in self._c.blocks()]

    def __repr__(self) -> str:
        return (f"lattiflow.RefinedSolver(shape={self.shape}, levels={self.num_levels}, "
                f"blocks={len(self._c.blocks())}, device='{self.device}', "
                f"precision='{self.precision}')")

    def add_boundary(self, kind: str = "wall", velocity=(0.0, 0.0, 0.0),
                     density: float = 1.0, scalar=None, scalar_bc="auto") -> int:
        """Register a boundary behaviour (see :meth:`Solver.add_boundary`)."""
        sbc, sval = _scalar_args(kind, scalar, scalar_bc)
        return self._c.add_boundary(kind.lower(), _vec3(velocity, self.dim), float(density),
                                    sbc, sval)

    def update_boundary(self, id: int, kind: str = "wall", velocity=(0.0, 0.0, 0.0),
                        density: float = 1.0, scalar=None, scalar_bc="auto") -> None:
        sbc, sval = _scalar_args(kind, scalar, scalar_bc)
        self._c.update_boundary(int(id), kind.lower(), _vec3(velocity, self.dim),
                                float(density), sbc, sval)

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

    def build(self, geometry=None, refine=(), refine_near=None) -> None:
        """Create the blocks (once; the refinement is static).

        geometry: function ``f(x, y)`` (2D) or ``f(x, y, z)`` of cell-centre
            coordinates in level-0 units (NumPy arrays) returning a cell id
            per point: 0 = fluid, or an id from :meth:`add_boundary`. Called
            for every level, so curved shapes follow the local resolution.
            Level-0 cell (i, j) spans [i, i+1) x [j, j+1).
        refine: list of ``(lo, hi, level)`` boxes in level-0 units; blocks
            overlapping a box are refined to that level.
        refine_near: ``{boundary_id: level}``: refine every block containing
            cells of that boundary to the level.
        Neighbouring blocks differ by at most one level (added automatically).
        """
        fn = None
        if geometry is not None:
            dim = self.dim

            def fn(x, y, z):
                ids = geometry(x, y) if dim == 2 else geometry(x, y, z)
                ids = _np.broadcast_to(_np.asarray(ids), x.shape)
                if ids.size and (ids.min() < 0 or ids.max() > 255):
                    raise ValueError("geometry ids must be in 0..255")
                return _np.ascontiguousarray(ids, dtype=_np.uint8).ravel()

        boxes = []
        for lo, hi, level in refine:
            lo = [float(v) for v in lo] + [0.0] * (3 - len(lo))
            hi = [float(v) for v in hi] + [0.0] * (3 - len(hi))
            boxes.append((lo[:3], hi[:3], int(level)))
        near = [(int(k), int(v)) for k, v in (refine_near or {}).items()]
        self._c.build(fn, boxes, near)

    def set_uniform(self, rho: float = 1.0, u=(0.0, 0.0, 0.0)) -> None:
        self._c.set_uniform(float(rho), *_vec3(u, self.dim))

    @property
    def body_force(self) -> tuple[float, ...]:
        """Uniform body force per unit volume, level-0 lattice units."""
        return self._force

    @body_force.setter
    def body_force(self, f) -> None:
        f = _vec3(f, self.dim)
        self._c.set_body_force(*f)
        self._force = tuple(f[: self.dim])

    def run(self, steps: int) -> "RefinedSolver":
        """Advance ``steps`` level-0 time steps."""
        self._c.run(int(steps))
        return self

    def _grid(self, level):
        level = self.num_levels - 1 if level is None else int(level)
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

    def level_map(self, level: int | None = None) -> _np.ndarray:
        """Refinement level covering each cell of the uniform grid of ``level``."""
        level, shape = self._grid(level)
        return self._c.level_map(level).reshape(shape)

    def device_array(self, name: str, level: int, field: int | None = None):
        """Array ``name`` of one level where the solver keeps it (GPU memory on
        a GPU), no copy; wrap it with ``cupy.from_dlpack``, ``torch.from_dlpack``
        or, for a CPU solver, ``numpy.from_dlpack``. Blocks are in the order of
        :attr:`blocks` for that level (lower corner and cell size there).

        ``"density"``      shape ``(nblocks, B, B[, B])``, float64
        ``"velocity"``     shape ``(dim, nblocks, B, B[, B])``, float64
        ``"scalar"``       like density, scalar ``field`` (default 0)
        ``"populations"``  shape ``(nblocks, B+2, B+2[, B+2], q)`` with the halo
                           cells (index 0 and B+1), the solver's precision;
                           flow (``field=-1``, default) or scalar ``field``

        B is :attr:`block_size`. ``"density"`` etc. are computed on the device
        into one buffer per quantity and level, equal to :meth:`density` at
        the cells that level owns; the next call overwrites it. ``"populations"``
        holds the state until the next :meth:`run` (the buffers swap); treat it
        as read only (halo cells are rebuilt from other levels every step).
        """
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
        c = Solver._cells(self, cells)
        t0, steps, every = self.time_step, int(steps), int(every)
        v = self._c.run_probes(steps, c, level, every)
        v = v.reshape(steps // every, len(c) // 3, 1 + self.dim + self.num_scalars)
        out = Solver._probe_dict(self, v)
        out["time_step"] = t0 + every * _np.arange(1, v.shape[0] + 1)
        return out

    def mass(self) -> float:
        """Fluid mass in level-0 cell volumes."""
        return self._c.total_mass()

    # ---- scalars and buoyancy (as in Solver) --------------------------------
    def add_scalar(self, diffusivity: float, expansion: float = 0.0,
                   reference: float = 0.0) -> int:
        """Add a scalar carried by the flow on every level (see
        :meth:`Solver.add_scalar`); diffusivity in level-0 lattice units.
        Returns its index. Before or after :meth:`build`."""
        i = self._c.add_scalar(float(diffusivity))
        if expansion != 0.0:
            self.set_buoyancy(i, expansion, reference)
        return i

    def set_buoyancy(self, i: int, expansion: float, reference: float = 0.0) -> None:
        self._c.set_buoyancy(int(i), float(expansion), float(reference))

    num_scalars = property(lambda self: self._c.num_scalars)

    def scalar_diffusivity(self, i: int = 0) -> float:
        return self._c.scalar_diffusivity(int(i))

    def set_scalar(self, values, i: int = 0) -> None:
        """Set scalar ``i`` (after :meth:`build`): a number, or a function
        ``f(x, y)`` / ``f(x, y, z)`` of cell-centre coordinates (level-0 units)
        evaluated on every level."""
        if callable(values):
            dim = self.dim

            def fn(x, y, z):
                v = values(x, y) if dim == 2 else values(x, y, z)
                v = _np.broadcast_to(_np.asarray(v, dtype=_np.float64), x.shape)
                return _np.ascontiguousarray(v).ravel()

            self._c.set_scalar(fn, int(i))
        else:
            self._c.set_scalar_uniform(float(values), int(i))

    def scalar(self, i: int = 0, level: int | None = None) -> _np.ndarray:
        """Scalar ``i`` on the uniform grid of ``level`` (default: the finest)."""
        level, shape = self._grid(level)
        return self._c.scalar(level, int(i)).reshape(shape)

    def total_scalar(self, i: int = 0) -> float:
        """Integral of scalar ``i`` over the fluid, in level-0 cell volumes."""
        return self._c.total_scalar(int(i))

    def write_vtk(self, path, fields=_VTK_DEFAULT, precision: str = "single",
                  spacing=1.0, origin=0.0, time: float | None = None) -> str:
        """Write the current state for ParaView: ``path.vtm`` (multiblock)
        plus one ImageData file per level in the directory ``path/``.

        Each level file covers the bounding box of that level's blocks with
        cell data; cells owned by another level are hidden (vtkGhostType), so
        ParaView shows each region at its own resolution. ``spacing`` is the
        level-0 cell size. Fields as for :meth:`Solver.write_vtk`; an extra
        cell array "level" is always written. Returns the .vtm path.
        """
        f, single, sp, og = _vtk_args(fields, precision, spacing, origin)
        return self._c.write_vtk(str(path), f, single, sp, og,
                                 -1.0 if time is None else float(time))

    @property
    def gravity(self) -> tuple[float, ...]:
        """Gravity vector for buoyancy (level-0 lattice units)."""
        return self._gravity

    @gravity.setter
    def gravity(self, g) -> None:
        g = _vec3(g, self.dim)
        self._c.set_gravity(*g)
        self._gravity = tuple(g[: self.dim])

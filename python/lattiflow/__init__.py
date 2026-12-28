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

import os as _os

# Must be set before the OpenMP runtime loads (it is loaded with _core).
_os.environ.setdefault("OMP_PROC_BIND", "spread")
_os.environ.setdefault("OMP_PLACES", "threads")
_cores = _os.sched_getaffinity(0) if hasattr(_os, "sched_getaffinity") else None

import numpy as _np  # noqa: E402, F401  (before _core: it brings the C++ runtime that scipy needs)

from . import _core  # noqa: E402, F401

# The OpenMP runtime has just bound this thread to one core, and every program that Python starts
# would inherit that. Its own threads stay bound.
if _cores is not None:
    _os.sched_setaffinity(0, _cores)

__all__ = ["Solver", "RefinedSolver", "VtkSeries", "Mesh", "load_stl", "save_stl", "sphere",
           "circle", "sponge_ramp", "initialize", "finalize", "gpu_available", "FLUID",
           "Units", "Simulation", "FiniteVolume", "MUSCL", "WENO", "UpwindBiased", "Centered",
           "check", "combinations", "formula", "reactions",
           "atmosphere", "bio", "chemistry", "ecology", "energy", "geo", "materials", "microfluidics",
           "ocean", "patterns", "porous", "rheology", "ExperimentalWarning", "__version__"]
__version__ = "0.5.0.dev0"

# The code is in schemes.py, solver.py and refined.py; every name is used as lattiflow.<name>.
from .schemes import FiniteVolume, MUSCL, WENO, UpwindBiased, Centered  # noqa: E402
from .solver import (FLUID, _LATTICES_2D, _LATTICES_3D, _STATUS_URL, ExperimentalWarning,
                     _experimental_seen, _experimental, initialize, finalize, gpu_available,
                     Mesh, load_stl, save_stl, sphere, sponge_ramp, circle, _damping_parts,
                     _drag_rates, _rotation_vector, _vec3, _warn_fast, _check_porous_shape,
                     _polygon_area, _mesh_volume, _spring_args, _VTK_DEFAULT, _SCALAR_BCS,
                     _OPEN_KINDS, _scalar_args, _set_boundary, _run_steps, _update_timed,
                     _set_timed, _drop_timed, _reset_timed, _load_checkpoint, _profile_values,
                     _level0_cell, _inside_mesh, _vtk_args, VtkSeries, Solver)  # noqa: E402, F401
from .refined import (_NotOnRefinedGrid, _MethodNotOnRefinedGrid, _copied, _setup,
                      RefinedSolver, _LevelCore, _LevelGrid, _on_level)  # noqa: E402, F401

for _name in __all__:  # the public names belong to the package (help(), the API pages)
    if getattr(globals().get(_name), "__module__", "").startswith(__name__ + "."):
        globals()[_name].__module__ = __name__
del _name

from .units import Simulation, Units  # noqa: E402  (needs Solver)
from .preflight import check  # noqa: E402  (needs the solvers)
from . import combinations  # noqa: E402
# add-ons for one field each: plain Python on the public calls
from . import (atmosphere, bio, chemistry, ecology, energy, geo, materials, microfluidics,  # noqa: E402
               ocean, patterns, porous, rheology)
from . import reactions  # noqa: E402
from .reactions import formula  # noqa: E402

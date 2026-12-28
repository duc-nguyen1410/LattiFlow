# Python API

The package `lattiflow` holds `Simulation` (inputs in SI or dimensionless
units, module `units`), the solvers in lattice units (`Solver`,
`RefinedSolver`), the finite-volume schemes of a scalar (`FiniteVolume`, `MUSCL`, `WENO`,
`UpwindBiased`, `Centered`), the setup check `check` (module `preflight`), bodies and VTK
output; its modules add exact coherent structures (`ecs`), adjoint
objectives (`adjoint`), topology optimization (`optimize`, `heat`), shape
sensitivities (`shape`), statistics (`post`), shapes on the grid (`geometry`),
laws of reactions (`reactions`), the table of what works together (`combinations`),
[ready formulas for twelve fields](../user-guide/ready-formulas.md),
plots (`viz`) and the run manager (`runner`: schedules, output, checkpoints). The pages below are generated
from the docstrings of `python/lattiflow`.

````{only} not have_core
```{warning}
The compiled module `lattiflow._core` was not available when this site was
built, so the package could not be imported as it is installed. The pages
below come from the Python sources alone, with `_core` replaced by a
placeholder.
```
````

```{eval-rst}
.. autosummary::
   :toctree: generated
   :recursive:

   lattiflow
```

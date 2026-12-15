# Python API

The package `lattiflow` holds the solvers (`Solver`, `RefinedSolver`), bodies
and VTK output; its modules add exact coherent structures (`ecs`), adjoint
objectives (`adjoint`), topology optimization (`optimize`, `heat`), shape
sensitivities (`shape`), statistics (`post`), shapes on the grid (`geometry`),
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

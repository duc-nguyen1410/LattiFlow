# Workflows

Beyond time stepping: computations that use the solver as a building block.

| Guide | Covers |
|---|---|
| [Exact coherent structures](../ecs-guide.md) | Newton–Krylov, Arnoldi, continuation, periodic orbits, symmetries; cylinder bifurcation diagram |
| [Discrete adjoint and optimization](../adjoint-guide.md) | adjoint of the LB step, objectives, gradient checks, topology optimization, shape sensitivities |

Short pages with the calls, the options and the points to know:
[exact coherent structures in brief](ecs-usage.md) and
[adjoint and topology optimization in brief](adjoint-usage.md).

The Python modules are {py:mod}`lattiflow.ecs`, {py:mod}`lattiflow.adjoint`,
{py:mod}`lattiflow.optimize`, {py:mod}`lattiflow.heat` and {py:mod}`lattiflow.shape`.

```{toctree}
:hidden:
:maxdepth: 1

Exact coherent structures in brief <ecs-usage>
Exact coherent structures <../ecs-guide>
Adjoint and optimization in brief <adjoint-usage>
Discrete adjoint and optimization <../adjoint-guide>
```

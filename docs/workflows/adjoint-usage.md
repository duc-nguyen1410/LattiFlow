# Adjoint and topology optimization

```{image} ../user-guide/adjoint_map.png
:alt: The loop of an optimization: design, steady flow, gradient from one adjoint solve, better design, with the call of each step, and the quantities that can be changed
:width: 100%
:target: ../_images/adjoint_map.png
```

*One turn of an optimization and the call of each step. `sim` is a `Solver`, in
lattice units, on a uniform grid.*

With a `Simulation`, one call gives the gradient in its units:

```python
from lattiflow import adjoint

r = sim.gradient(adjoint.force(body, (1.0, 0.0)))   # the drag of this body
r["gradient"]          # how it changes with a resistance in each cell
```

The derivatives with respect to the inlet and outlet values and to the
diffusivity are in `r` too, and `time=` takes the average over a time of an
unsteady flow ([guide, section 12.1](../adjoint-guide.md#121-from-simulation-in-its-units)).
The optimization below works with the `Solver`, in lattice units.

`sim.adjoint(J)` of a `Solver` returns the gradient of an objective `J` at a steady state
with respect to a Brinkman design field (`sim.set_brinkman(alpha)`) and to the
boundary values, from one adjoint solve. It covers the uniform `Solver` on one
device with BGK or TRT, walls, moving walls, velocity inlets, pressure outlets
and a body force, and with scalars and Boussinesq buoyancy; other features
raise an error.

```python
import numpy as np, lattiflow as lf
from lattiflow import adjoint as adj

sim = lf.Solver((96, 48), tau=0.8, collision="trt")
wall   = sim.add_boundary("wall")
inlet  = sim.add_boundary("velocity", velocity=(0.02, 0))
outlet = sim.add_boundary("pressure", density=1.0)
g = np.zeros(sim.shape, np.uint8)
g[:, 0] = g[:, -1] = wall; g[0, 1:-1], g[-1, 1:-1] = inlet, outlet
sim.geometry = g
alpha = np.zeros(sim.shape); alpha[40:56, 10:38] = 0.1   # a porous block: the design
sim.set_brinkman(alpha)
sim.set_uniform(1.0, (0.02, 0))
sim.run(20_000)                                          # a steady state

J = adj.pressure_drop(sim, axis=0, upstream=1, downstream=94) + adj.dissipation(10.0)
r = sim.adjoint(J, tolerance=1e-10)
r["gradient"]                                            # dJ/dalpha, shape (96, 48)
```

`lattiflow.optimize.topology_optimize` wraps it in a density-filtered
topology optimization with MMA; [`examples/adjoint_bend.py`](../../examples/adjoint_bend.py)
is a complete run. The full example, the objectives and the checks against
finite differences and the Borrvall–Petersson benchmark are in
[docs/adjoint-guide.md §12](../adjoint-guide.md#12-how-to-use-it-in-lattiflow).

For unsteady flows, `sim.unsteady_adjoint(J, steps=N, average_from=n0, checkpoints=K)`
differentiates the average of `J` over steps `n0..N` from the current state,
storing only `K` states (binomial checkpointing: about 3.6 N forward steps for
K = 10, N = 1000). `sim.tangent_steps` and `sim.adjoint_steps` are the exact
N-step Jacobian and its transpose; `lattiflow.ecs.tangent`, `vector_jacobian`
and `optimal_perturbation` use them on a `FlowMap`
([docs/adjoint-guide.md §13](../adjoint-guide.md#13-unsteady-adjoint-and-checkpointing)).

With scalars, `sim.set_diffusivity_field(D)` adds a per-cell diffusivity as a
second design field, `adjoint()` also returns `diffusivity_gradient` and
`scalar_boundary_gradient`, and `lattiflow.adjoint` has heat objectives
(`nusselt`, `boundary_flux`, `mean_scalar`, `scalar_at`, `scalar_flux`).
`lattiflow.heat.heat_topology_optimize` is a heat-transfer topology
optimization driver; on the natural-convection heat sink of Alexandersen et al.
(2014) ([docs/adjoint/heat_sink.py](../adjoint/heat_sink.py)) it does not yet
converge at large conductivity penalties. See
[docs/adjoint-guide.md §14](../adjoint-guide.md#14-scalars-buoyancy-and-heat-transfer-optimization).

`lattiflow.shape` differentiates with respect to the shape of a body, held
by IBM markers or by interpolated bounce-back links. One steady adjoint solve
gives ∂J/∂X for every marker position and weight and ∂J/∂q for every link
fraction; `FourierShape.gradient` turns them into the gradient with respect to
the Fourier coefficients of a body of fixed area, `CurveShape.gradient` with
respect to the design variables of an outline of your own.
[`docs/adjoint/shape_optimize.py`](../adjoint/shape_optimize.py) minimizes
drag with it. At Re = 0.48, C_D drops by 7.6 % and the optimization converges
to a fore-aft symmetric, elongated body with rounded ends (9 Fourier modes do
not reproduce Pironneau's 90° wedge). At Re = 40, C_D drops by 21 %, limited by
the bound on the elongation mode.
[`examples/adjoint_shape.py`](../../examples/adjoint_shape.py) optimizes a body in
a channel at Re = 40 with an outline that suits slender bodies: C_D drops by
42 % ([its page](../examples/adjoint_shape.md)). See
[docs/adjoint-guide.md §15](../adjoint-guide.md#15-shape-sensitivities).

![Borrvall–Petersson double pipe optimized with the adjoint](../adjoint/double_pipe.png)

*Borrvall–Petersson double pipe, fluid fraction 1/3 ([`docs/adjoint/double_pipe.py`](../adjoint/double_pipe.py)):
two straight pipes at L_x = 1 (φ = 22.27) and one merged pipe at L_x = 1.5
(φ = 24.15), 0.8 % and 2.5 % above the finite-element optima of Alexandersen (2023).*

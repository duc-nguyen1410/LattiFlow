# Tutorial: exact coherent structures with the lattice Boltzmann method

This guide explains how LattiFlow finds **exact coherent structures** (ECS):
steady states, travelling waves and periodic orbits of a flow, stable or
unstable, together with their linear stability and how they change with a
parameter. The tools are Newton–Krylov iterations, Arnoldi eigenvalues and
continuation, wrapped around the lattice Boltzmann time stepper.

The guide starts from the problem and builds the method step by step, with a
derivation behind every formula. Every formula is the one the code uses: each
section names the function in
[`python/lattiflow/ecs.py`](../python/lattiflow/ecs.py) that computes it. Every
number and figure comes from a script in [`docs/ecs/`](ecs/) that you can run
again. The scripts also check the key pieces numerically: the Jacobian-vector
product against its exact value, Newton's quadratic convergence, and Arnoldi's
eigenvalues against linear theory and against the growth seen in time
stepping.

Short versions of this material: [methods §17](methods.md#17-exact-coherent-structures-newton-arnoldi-continuation),
[algorithms/ecs.md](algorithms/ecs.md) and
[Steady states and stability](workflows/ecs-usage.md). The
algorithms are a serial port of `ecs_core` in
[DECS](https://github.com/duc-nguyen1410/decs); parameter names and defaults
follow DECS.

**Contents**

1. [What exact coherent structures are, and why](#1-what-exact-coherent-structures-are-and-why)
2. [The lattice Boltzmann method as a dynamical system](#2-the-lattice-boltzmann-method-as-a-dynamical-system)
3. [Newton–Krylov](#3-newtonkrylov)
4. [Arnoldi: linear stability](#4-arnoldi-linear-stability)
5. [Continuation and bifurcations](#5-continuation-and-bifurcations)
6. [Symmetries](#6-symmetries)
7. [Validation summary](#7-validation-summary)
8. [Usage](#8-usage)
9. [Pitfalls and debugging](#9-pitfalls-and-debugging)
10. [Where the code differs from the literature, and open items](#10-where-the-code-differs-from-the-literature-and-open-items)
11. [References](#11-references)

**Running the scripts.** Build LattiFlow first ([Installation](getting-started/installation.md)), then
run from the repository root inside the conda environment:

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate LattiFlow
export PYTHONPATH=$PWD/build/release/python        # the Python module of your build
python docs/ecs/check_jvp.py                       # JVP error against eps (Figure 1)
```

`build/release` is the directory that `bash scripts/build.sh` creates. If you
built elsewhere, point `PYTHONPATH` there. `check_jvp.py` compares with single
precision and needs a build with single precision (`-DLATTIFLOW_SINGLE_PRECISION=ON`, see
[Installation](getting-started/installation.md)). The scripts use the GPU if there is
one (with [CuPy](https://cupy.dev) installed the Krylov vectors stay on the
GPU too). Times below are on an RTX 2000 Ada shared with other jobs.

| Script | What it does | Time |
|---|---|---|
| [`check_jvp.py`](ecs/check_jvp.py) | Jacobian-vector product against ε, double and single precision (Fig. 1) | 3 s |
| [`newton_roll.py`](ecs/newton_roll.py) | Newton for a convection roll: residual history, cost, mass, checks without Newton (Fig. 2) | 7 s |
| [`onset_rbc.py`](ecs/onset_rbc.py) | Rayleigh–Bénard onset: Arnoldi against linear theory and against time stepping; choice of T; odd–even modes (Fig. 3) | 20 s |
| [`rbc_theory.py`](ecs/rbc_theory.py) | linear theory of the onset (Chebyshev), the reference of `onset_rbc.py` | 17 s |
| [`hopf_cylinder.py`](ecs/hopf_cylinder.py) | cylinder wake: continuation in Re with stability, the Hopf bifurcation, aliasing, time stepping (Fig. 4) | 13 min |
| [`cylinder_branches.py`](ecs/cylinder_branches.py) | cylinder wake: steady branch with Arnoldi and shedding-orbit branch in Re, Hopf point, against nekecs (Fig. 5), also on a refined grid | `--quick` 10 min; $D = 20$ on a data-centre GPU: 28 min (steady) + 59 min (orbits) |
| [`continuation_rbc.py`](ecs/continuation_rbc.py) | the roll branch followed down to the onset with the mirror symmetry imposed (Fig. 6) | 50 s |
| [`symmetry_rbc.py`](ecs/symmetry_rbc.py) | reflections and shifts: commutation, symmetric subspaces, the neutral shift mode | 30 s |
| [`scalar_schemes.py`](ecs/scalar_schemes.py) | convection rolls with each finite-volume scheme of the temperature: Newton, smoothness of the flow map, the shift mode (§2.7) | 7 min on 4 CPU threads |
| [`rbc_box.py`](ecs/rbc_box.py) | the Rayleigh–Bénard box shared by the scripts | – |

Each script that draws a figure writes a CSV (and a JSON of scalar results)
next to itself; `--plot` redraws the figure from them without running.

**Units.** Everything is in lattice units, $\Delta x = \Delta t = 1$: a flow
map of $T$ steps is a time $T$, and growth rates come out *per time step*.
The scripts convert them to the natural unit of each flow: $\kappa/H^2$ for
convection (multiply by the diffusive time $H^2/\kappa$ in steps), $U/D$ for
the cylinder (multiply by $D/U$ steps).

---

## 1. What exact coherent structures are, and why

A flow solver integrates $\partial_t \mathbf q = \mathcal N(\mathbf q)$
forward in time and shows what the flow *does*. Many questions are about
states the flow *visits* but never settles in:

- **Equilibria** (steady states): $\mathcal N(\mathbf q^*) = 0$. The
  conduction state of a fluid layer heated from below is one. Above the onset
  of convection it still exists but is unstable: time stepping leaves it and
  never comes back. The steady wake of a cylinder above Re ≈ 47 is another.
- **Travelling waves**: states that move without changing shape,
  $\mathbf q(x, t) = \mathbf q^*(x - ct)$. In a frame moving at speed $c$
  they are equilibria.
- **Periodic orbits**: $\mathbf q(t + T) = \mathbf q(t)$, for example vortex
  shedding behind a cylinder. A **relative periodic orbit** comes back to
  itself shifted: $\mathbf q(x, t + T) = \mathbf q(x - a, t)$.

These are the *exact coherent structures* (Waleffe 1998; Kawahara, Uhlmann &
van Veen 2012). The **state-space view** explains why they matter. The
discretised flow is a point $x$ in a space of very high dimension, and time
stepping moves it along a trajectory. Equilibria and periodic orbits are fixed
points and closed loops in that space. Their unstable directions (eigenvectors
with growth) and stable directions organise the trajectories nearby: a
turbulent trajectory wanders between unstable ECS, slows down near them, and
leaves along their unstable directions (Gibson, Halcrow & Cvitanović 2008).
For transition and pattern formation the ECS are the backbone: an onset is
the point where an equilibrium loses stability (§4), and the new branch that
appears there is another ECS (§5).

```{image} pictures/state_space.png
:alt: The space of states of a model of convection. Three stars mark steady states: at rest, rolls that turn one way, rolls that turn the other way. A closed loop is a periodic orbit. A run passes slowly near rest, goes round one roll and spirals slowly away from the other. At the right the three kinds: a steady state stays at its point, a periodic orbit closes after a time T, a travelling wave keeps its shape and moves
:width: 100%
:target: _images/state_space.png
```

*The space of states of a small model of convection with three unknowns (Lorenz 1963). A flow on a grid has millions of
unknowns, but the picture is the same. The steady states and the orbit are unstable: the run comes close to rest and leaves,
then it spirals slowly away from a steady roll. Click the picture to enlarge it.*

Unstable states cannot be found by time stepping. They are found by solving
an equation for them, here with Newton's method, and their stability is the
spectrum of the linearised flow. The rest of this guide builds both on top of
an unchanged lattice Boltzmann solver.

---

## 2. The lattice Boltzmann method as a dynamical system

### 2.1 The state: populations, not macroscopic fields

The lattice Boltzmann method (LBM) advances populations $f_i(\mathbf x, t)$,
$i = 0 \dots q-1$, one per lattice velocity $\mathbf c_i$ ($q = 9$ for D2Q9):

$$
f_i(\mathbf x + \mathbf c_i, t + 1) = f_i(\mathbf x, t)
  - \frac{1}{\tau}\bigl(f_i - f_i^{\rm eq}\bigr)(\mathbf x, t) + \text{force term},
$$

with $\rho = \sum_i f_i$ and $\rho\mathbf u = \sum_i \mathbf c_i f_i + \mathbf F/2$
([lbm-guide](lbm-guide.md)). Each scalar (temperature, concentration) has its
own populations $h_i$ on D2Q5 or D3Q7
([scalar-porous-guide](scalar-porous-guide.md)).

One time step is a map from the populations at step $n$ to those at step
$n+1$. The populations are therefore the natural state: they determine the
future completely. The macroscopic fields ($\rho, \mathbf u, T$) do not: two
population sets with the same $\rho, \mathbf u$ but different non-equilibrium
parts $f_i^{\rm neq} = f_i - f_i^{\rm eq}$ evolve differently for a few steps.

**What the code does.** `FlowMap` (in `ecs.py`) defines the state vector $x$ as

- the flow populations $f_i$ at every *active* cell (fluid, geometry id 0, or
  porous, id ≥ 128), then
- the populations $h_i$ of each scalar at the same cells,

flattened into one numpy (or CuPy) vector. `FlowMap.state()` reads them with
`Solver.populations(field)` and `FlowMap.set_state(x)` writes them back with
`Solver.set_populations(values, field)`. Those two calls, in C++
`populations()` and `set_populations()` in
`include/lattiflow/detail/uniform/solver_state.hpp`, are the only hooks the ECS layer
needs, together with `Solver.run(steps)`. They copy the whole population
array (in double precision) between the device and the host. Wall cells are
not in $x$; they keep the values they had when the `FlowMap` was made.
`set_populations` of a scalar also refreshes the stored scalar value $C =
\sum_i h_i$ that the buoyancy force of the next step reads, so the state $x$
is complete: nothing else carries over from one step to the next.

A [finite-volume scalar](algorithms/weno_scalar.md) (`scheme="weno5"`, `"fv"` or
another scheme of `lf.FiniteVolume`) has no populations. Its
part of $x$ is two values per active cell: $C$ now and $C$ one window ago,
read with `Solver.fv_state(i)` and written with `Solver.set_fv_state(values,
i)`. The solver advances such a scalar once per window of $m$ flow steps, and
the flow feels its buoyancy at the middle of the window, extrapolated from
these two values; that is all it carries from one window to the next, with every
scheme. A state with a D2Q9 flow, one lattice scalar and one finite-volume scalar
has $9 + 5 + 2$ numbers per active cell. `FlowMap` finds the scheme of each scalar itself
(`Solver.scalar_scheme(i)`); the call stays `ecs.FlowMap(solver)`.

A state does not say which scheme it belongs to. A state of another finite-volume scheme on
the same grid is a good first guess, but not a solution: converge it again with `newton`
before `stability` or `continuation`. `stability` warns if its state is not a fixed point.

The populations are stored as the textbook $f_i$, not shifted by the weights
([methods §3](methods.md)). So $x$ contains the macroscopic fields *and* the
non-equilibrium parts; there is no projection or lifting between populations
and macroscopic fields in the ECS layer.

**Why this matters.** A state of $q$ populations per cell has more degrees of
freedom than the $d + 1$ hydrodynamic fields ($\rho$, $\mathbf u$). The
extra ones are the **non-hydrodynamic** ("ghost") moments. With BGK collision
every non-conserved moment of a spatially uniform perturbation is multiplied
by $1 - 1/\tau$ at each step (the collision relaxes it, streaming does not
change a uniform field). For $\tau = 0.8$ that factor is $-0.25$: these modes
die out in a few steps, and they do so with a **sign change every step**.
Three consequences run through this guide:

1. A steady flow is a fixed point in population space only once the ghost
   moments have relaxed. Newton handles this by itself: it converges the
   whole vector $x$.
2. The linearised flow map has eigenvalues for the ghost modes. For
   $\tau$ well above ½ they are tiny after $T \gg 1$ steps and harmless; as
   $\tau \to ½$ the factor $1 - 1/\tau \to -1$ and they decay slowly while
   flipping sign: **odd–even modes** (§2.4, §4.3).
3. The weakly compressible LBM also has **sound waves**, density modes that
   the incompressible equations do not have. They appear in the spectrum
   (§4.6).

The linear spectrum of the lattice Boltzmann step about a uniform state,
hydrodynamic and ghost modes alike, is worked out by Sterling & Chen (1996)
and Lallemand & Luo (2000).

A state made from macroscopic fields (`Solver.set_fields` or
`set_uniform`, which set $f_i = f_i^{\rm eq}$) is a valid initial guess: its
missing non-equilibrium part is created in the first time steps, and Newton
corrects the rest.

### 2.2 The flow map

The flow map runs $T$ time steps from state $x$:

$$
F^T(x) = \underbrace{\Phi \circ \Phi \circ \cdots \circ \Phi}_{T\ \text{times}}(x),
$$

with $\Phi$ one lattice Boltzmann step. In code, `FlowMap.__call__(x, steps)`
is `set_state(x); solver.run(steps); return state()`. Every ECS is a fixed
point of a flow map:

| Structure | Equation | Unknowns |
|---|---|---|
| equilibrium | $x = F^T(x)$, any $T$ | $x$ |
| periodic orbit of period $T$ | $x = F^T(x)$ | $x$, $T$ |
| travelling wave of speed $c$ | $x = S(cT)\,F^T(x)$ | $x$, $a = cT$ |
| relative periodic orbit | $x = S(a)\,F^T(x)$ | $x$, $T$, $a$ |

$S(a)$ shifts a state by $a$ cells along a periodic axis (§3.8). The flow map
is **autonomous** only if nothing in the solver depends on the time step
number: boundary values, forces, sources and bodies must be steady. `FlowMap`
raises an error for a force, a source or an inlet that is a function of time, and
for a body that moves, because a state does not hold the place of the body.

The equations are the ones set on the solver. A steady scalar source is part
of them, so the perturbation equations about a background gradient
(`background_gradient=` of `Simulation.add_scalar`, `set_scalar_source(i,
velocity=-G)` on `Solver`) need nothing more: rest is an equilibrium, and
`ecs.stability` at rest gives the growth rate of the leading mode, 0.9 % below
the exact value for salt fingers in a periodic box of 32 x 32 cells
(`test_ecs.py::test_stability_of_rest_gives_the_finger_growth_rate`).

**The window of a finite-volume scalar.** The solver normally chooses the window $m$
of a finite-volume scalar at the start of every window, from the fastest
cell. A flow map must be the same function of $x$ at every call, so `FlowMap`
fixes $m$ when it is made: `Solver.fv_window` is set to
`Solver.fv_adaptive_window(margin=True)`, the solver's choice for the state at
that moment with a margin for faster states (or kept, if it is already set),
logged, and stored in `fmap.fv_window`. $F^T$ is then $\lfloor T/m \rfloor$ windows of $m$ steps
and one shorter window for the steps left, the rule of `Solver.run` itself, so
$T$ need not be a multiple of $m$ and can stay odd (§2.4). After a shorter last
window of $m_\text{last}$ steps the state holds the second value scaled to a
whole window, $C - (m/m_\text{last})(C - C_\text{last})$, and `set_state`
tells the solver that the last window had $m$ steps: the extrapolated buoyancy
is the same, and $x$ alone fixes the run that follows. Measured on 32 x 16
cells (`test_ecs_weno.py`): a flow map from a stored state equals the run that
was not interrupted to $3\cdot10^{-14}$ of the change of the state, with every
scheme, alone or beside a lattice scalar.

```python
import numpy as np
import lattiflow as lf
from lattiflow import ecs

s = lf.Solver((32, 32), tau=0.8, device="cpu", precision="double")   # periodic box
heat = s.add_scalar(s.viscosity, expansion=1.0)                      # lattice
salt = s.add_scalar(s.viscosity / 8, expansion=-1.0, scheme="weno5")
s.gravity = (0.0, -1e-3)
s.set_scalar_source(heat, velocity=(0.0, -2e-2))    # perturbations about uniform
s.set_scalar_source(salt, velocity=(0.0, -1e-2))    # gradients: rest is an equilibrium
fmap = ecs.FlowMap(s)
print(fmap.fv_window, fmap.size())                  # 9 steps; 32 * 32 * (9 + 5 + 2) numbers
st = ecs.stability(fmap, fmap.state(), 200, n=60, nconv=2)
print(st.growth_rate[0].real)                       # 6.376e-04 per step (exact 6.361e-04)
```

The fixed window does not follow the flow: if the flow becomes much faster along a
branch, set `Solver.fv_window = 0` and make a new `FlowMap`. The schemes that keep the
bounds of the scalar (`"fv"`, `"fv-minmod"`, `"fv-upwind1"`, and the others with `bounds`), and every scheme with an
eddy diffusivity (`turbulent_prandtl`), need
more than one step of the scalar for a window that is too long for the flow or for the eddy viscosity. `Solver.run` takes them, but their number
jumps with the state, and $F^T$ would jump with it. `FlowMap` raises `ecs.WindowTooLong`
instead, and the message names a window that fits. (The window that `FlowMap` chooses leaves room for twice the largest
$\nu_t/Pr_t$ of the last run, so with an eddy diffusivity run the solver for some steps before you make the map.) In `newton` a step to such a flow counts
as a failed step, and `continuation` ends the branch before it with a warning.

Checks of `"weno5"` against the lattice scalar on the same grid, 16 cells
across the layer: the Nusselt number of the convection rolls at Ra 3000 is 1.6518 against
1.6666, the growth rate of the conduction state at Ra 1900 is 1.4039
$\kappa/H^2$ against 1.3538 (linear theory 1.4353, §4.7), and the growth rate of
the salt fingers above is 0.24 % above the exact value against 0.86 % below. §2.7
compares the other schemes.
Not on refined grids, and not for `tangent`, `vector_jacobian` and
`optimal_perturbation`.

### 2.3 Choosing T

For an equilibrium any $T$ gives the same solutions of $x = F^T(x)$ (apart
from the odd–even caveat of §2.4), so $T$ is a numerical parameter. It sets
the conditioning of Newton's linear system:

- Newton's Jacobian is $DF^T - I$. A perturbation that decays at rate
  $\sigma$ per step has eigenvalue $e^{\sigma T}$ of $DF^T$. For $T$ long
  compared with the decay time of most modes, $DF^T \approx 0$ on them and
  $DF^T - I \approx -I$: they are "solved" at once, and GMRES only has to work
  on the few slow modes. That is why Newton with a flow map converges in far
  fewer Krylov steps than the state has unknowns (Tuckerman & Barkley 2000).
- Too short a $T$ (a few steps) keeps many slow and lightly damped modes near
  $e^{\sigma T} \approx 1$, where $DF^T - I \approx 0$: the system is badly
  conditioned and GMRES needs many vectors.
- Too long a $T$ amplifies unstable modes by $e^{\sigma T}$, so the residual
  becomes very nonlinear in $x$ and the trust region (§3.4) has to cut steps.
  Each flow map also costs more.

A good choice is a fraction of the slowest physical time scale: the scripts
use $T = 0.2\,H^2/\kappa$ (511 steps at $H = 16$) for convection and
$T = 2\,D/U$ for the cylinder. `onset_rbc.py` shows that the eigenvalues
do not depend on $T$ (§4.7).

### 2.4 Odd T and odd–even modes

Some lattice modes change sign every step (multiplier $-1$ per step). Some of
them are exactly neutral: they are spurious invariants of the lattice and
never decay. With an **even** $T$, $F^T$ maps such a mode to itself, so
$x^* + \alpha m$ is a fixed point of $F^T$ for any $\alpha$ and the
solution is not unique (a period-2 oscillation solves $x = F^T(x)$). With an
**odd** $T$ the mode is mapped to $-m$ and the fixed point is unique. **Use an
odd number of steps**; the examples write `steps = int(...) | 1`.

```{image} pictures/steps_of_map.png
:alt: Above, bars for six small changes of the state after 5, 511 and 5111 steps. After 5 steps all are nearly as large as at the start; after 511 steps the growing roll and a small rest of one other are left; after 5111 steps the roll is 18 times as large. Below, a velocity that alternates from column to column and turns round at every step: after 4 steps it looks as at the start, after 5 steps it is turned round
:width: 100%
:target: _images/steps_of_map.png
```

*Above: small changes of the conduction state at Ra = 1900 after 5, 511 and 5111 steps, from linear theory (§4.7). The roll
grows; 1 to 5 are heat that diffuses between the walls, in 1 to 5 half waves. Below: a velocity that points right in
every second column and left in the others. The solver turns it round at each step, and it is as strong as at the start
after 100,000 steps. Click the picture to enlarge it.*

### 2.5 Mass

In a closed domain (walls and periodic sides only) collision and bounce-back
conserve the total mass $M = \sum_{\rm cells}\sum_i f_i$. Then:

- every state with the same flow but a slightly different mean density is
  another equilibrium (a whole family labelled by $M$), so $DF^T$ has an
  eigenvalue 1 on the mass direction and Newton's Jacobian $DF^T - I$ is
  singular there;
- $DF^T$ maps perturbations with $\sum \delta f = 0$ to perturbations with
  $\sum \delta f = 0$.

`FlowMap.project(v)` removes the mass component, $v_{\rm flow} \leftarrow
v_{\rm flow} - \overline{v_{\rm flow}}$ (the mean over the flow entries;
this is the orthogonal projection onto $\sum \delta f = 0$). Newton projects
the residual and every Jacobian-vector product, so it works on the regular
restricted problem and should keep the mass of the initial guess. Arnoldi does
the same, which removes the neutral mass mode from the spectrum.
`FlowMap.closed` is decided from the geometry: closed unless a velocity or
pressure boundary is present (then the boundaries set the mass and nothing is
projected). Scalars are never projected: a fixed-value wall exchanges heat.
§9 shows how round-off could break this, and the fix.

**Fluctuations about a base flow (reference state).** Spectral channel codes
solve for the difference from laminar flow, and laminar flow is then exactly
the state 0. The same is available here, set on the simulation and not in
`lattiflow.ecs`: bring the simulation to the steady base flow (by time stepping
or with `ecs.newton`), call `sim.set_reference_state()`, then make the
`FlowMap`. Its state is now $h = f - f_{\rm ref}$, and the flow map is
$h \mapsto F^T(f_{\rm ref} + h) - F^T(f_{\rm ref})$: the solver still advances
the full populations, and the reference is advanced by the same steps (once
per $T$), so $h = 0$ stays 0 to the last bit even though round-off keeps a
converged $f_{\rm ref}$ from being exactly stationary. Three things to know:
$f_{\rm ref}$ must be the converged state of the solver, not the equilibrium
distribution of its velocity (a sheared flow has a non-equilibrium part), and
an error says so if it is not steady; `mass(x)` and `project` then act on the
mass of the difference, which is what Newton needs; `ecs.density_fraction`
reads the state as populations, so give it the total state (remove the
reference first). Velocity, pressure, output files and checkpoints are those
of the total flow. Set the reference again after a change of a parameter.
Newton's iterates are the same with and without a reference (the state is
shifted by a constant); what changes is that the base flow is an exact
solution and that the norm of the state measures the fluctuation.

### 2.6 Refined grids

`ecs.FlowMap` takes a [refined grid](user-guide/grid-refinement.md) as it takes
a uniform one, and `newton`, `stability` and `continuation` keep their
arguments and results. One step of the flow map is one level-0 step.

```python
import numpy as np
import lattiflow as lf
from lattiflow import ecs

n, lid = 64, 0.05                                    # cells of level 0, lid velocity
sim = lf.Solver((n, n), tau=0.6, device="cpu",
                refine=[((0, 48), (64, 64), 1)])   # finer cells below the lid
wall, top = sim.add_boundary("wall"), sim.add_boundary("wall", velocity=(lid, 0.0))
ids = np.zeros((n, n), np.uint8)
ids[0] = ids[-1] = ids[:, 0] = wall
ids[:, -1] = top
sim.geometry = ids
sim.run(2000)

fmap = ecs.FlowMap(sim)
eq = ecs.newton(fmap, fmap.state(), steps=201, tol=1e-10)
st = ecs.stability(fmap, eq.x, steps=201, n=40, nconv=2)
print(eq.success, st.growth_rate[:2])
```

What differs inside, each point backed by `python/tests/test_ecs_refined.py`:

- **The state has a second part.** The populations of a refined grid are not its
  whole state: the levels exchange moments of the populations *before* the last
  collision, which the stored populations no longer contain. A restart from
  `populations()` alone is off by about $2\times10^{-4}$ after one step of a test
  flow in which the populations change by $10^{-3}$ per step. The state vector
  therefore also holds these records (`RefinedSolver.interface_records`), and
  the restart then equals the uninterrupted run.
- **Every solved cell once.** A coarse cell that finer cells cover is not in the
  state. Each value is multiplied by the square root of its cell's volume,
  $2^{-dL/2}$ on level $L$ in $d$ dimensions, so that norms, the mass and
  `project` are sums over volume. To read populations, use `fmap.set_state(x)`
  and the outputs of the solver, not the entries of `x`.
- **Mass in a closed domain** is conserved up to the interpolation between the
  levels: in a lid-driven cavity on two levels the mass drifts by
  $-1.8\times10^{-9}$ of itself per step (round-off on the uniform grid). Newton
  projects this part out. The state it finds is steady in velocity (to
  $10^{-8}$ over 6000 steps) while the mean density follows the drift, and the
  eigenvalues are the same with and without the projection.
- **Odd–even modes of the finer levels have positive multipliers.** They change
  sign at every step of *their* level, so an even number of times per level-0
  step: an odd $T$ does not single them out. `stability` recognises them by their
  cell-to-cell pattern (`FlowMap.fine_odd_even`) and leaves them out, as it does
  those of level 0. A level that covers the whole domain has neutral ones
  (multiplier 1), and Newton's solution is then not unique; leave part of the
  domain on level 0.
- **Symmetries must be exact.** `FlowMap.shift` (travelling waves) needs a
  refinement that is uniform along the axis, `FlowMap.reflect` a block layout
  that is mirror symmetric. Otherwise they raise a `ValueError` that says so.
- **Not yet:** `tangent`, `vector_jacobian` and `optimal_perturbation`, which need
  the adjoint, and the convective outlet (`"outflow"`), whose own values are not
  in the state (refused on a uniform grid too). They raise an error.

The populations pass through an array on the grid of the finest level, so its
size, not only the number of cells, sets the memory and the cost of a call.

### 2.7 The scheme of a finite-volume scalar

**Use `"weno5"`.** Every scheme of `lf.FiniteVolume` ([list](algorithms/weno_scalar.md#face-fluxes))
works in `FlowMap`, but some are not smooth, and that matters here. For the growth of the salt fingers
from rest (§2.2) they are all the same, 0.24 % above the exact value, because the scheme acts there only
on a product of two small disturbances, velocity and scalar. For a structure of finite size they differ.
[`scalar_schemes.py`](ecs/scalar_schemes.py) finds convection rolls (Ra 3000, 16 cells across the
layer, $T = 513$) from what 5000 time steps give, with each scheme for the temperature:

| Temperature | $Nu$ (Pr 1) | Newton iterations to $10^{-12}$, Pr 1 and 4 | Kink (Pr 1) | Multiplier of a shift (Pr 1) |
|---|---|---|---|---|
| lattice | 1.6666 | 2; 3 | $1.1 \cdot 10^{-7}$ | $1 + 1.4 \cdot 10^{-8}$ |
| `"weno5"` | 1.6518 | 4; at $3.2 \cdot 10^{-10}$ after 9 | $7.4 \cdot 10^{-8}$ | $1 + 5.6 \cdot 10^{-6}$ |
| `"fv"` | 1.6496 | 4; 6 | $1.3 \cdot 10^{-3}$ | $1 - 1.8 \cdot 10^{-3}$ |
| `"fv-minmod"` | 1.6390 | 5; at $6 \cdot 10^{-8}$ after 9 | $1.2 \cdot 10^{-3}$ | $1 - 1.7 \cdot 10^{-3}$ |
| `"fv-upwind3"` | 1.6531 | 5; at $2.4 \cdot 10^{-9}$ after 9 | $6 \cdot 10^{-8}$ | $1 + 9.6 \cdot 10^{-5}$ |
| `"fv-upwind1"` | 1.5328 | 5; 8 | $7.2 \cdot 10^{-8}$ | $1 - 7.6 \cdot 10^{-3}$ |
| `"fv-centered2"` | 1.6596 | 2; 3 | $4.5 \cdot 10^{-8}$ | $1 + 2.5 \cdot 10^{-8}$ |

- **Kink.** The limiters of `"fv"` and `"fv-minmod"` compare the differences between a cell and its two
  neighbours, and are not differentiable where two cells side by side have the same value, as at a
  maximum that lies between two cells. The column gives the difference between the forward and the
  backward derivative of $F^T$ at the solution, for a disturbance of norm $10^{-6}$. It is
  proportional to this norm for a smooth scheme. With these two it stays at $10^{-3}$ for every norm, and
  the Jacobian (§3.2) and the multipliers have an error of this order.
- **`bounds`.** `"weno5"` stays smooth with `bounds`. Bounds that the scalar never reaches change no bit of
  the rolls above. Bounds that cut off the range of a passive scalar in the rolls (0.1 to 0.9, diffusivity
  $\kappa/100$) leave the kink column as it is without bounds, and Newton converges as fast.
- **The grid holds the structure.** A shift by a part of a cell is not a symmetry of a grid. The multiplier
  of a shift is 1 if the rolls can lie anywhere, as with the lattice scalar and with `"fv-centered2"`.
  The other schemes pull them to a place that the grid selects. Newton has to find this place, and most of
  its iterations go there. With `"fv"` the place is the one where the maximum lies between two cells, just at
  the kink, and the pull is 300 times that of `"weno5"`: the shift mode decays with $0.0090\,\kappa/H^2$
  instead of standing still.
- **`symmetry=` helps against both.** With the mirror symmetry imposed (§6) the rolls keep their place,
  the two cells beside the maximum stay equal, and every scheme converges in two iterations, at Pr 1 and 4.

The accuracy differs more. Four solutions for salt fingers at a diffusivity ratio of 0.01, on 80 cells
across $H$, against the spectral code
([what they are](examples/salt_fingers_unbounded.md#the-four-solutions-with-lattiflow-ecs)):

| Salt | WF: $Sh$ | TM1: speed | PO3: period | RPO2: period | RPO2: mean $Sh$ |
|---|---|---|---|---|---|
| DECS (spectral) | 330.4 | −1.2232 | 0.2152 | 0.0738 | 2304 |
| `"weno5"` | 306.5 (−7.2 %) | −1.2865 (+5.2 %) | 0.2174 (+1.0 %) | 0.0835 (+13 %) | 1821 (−21 %) |
| `"weno5"`, `forcing="first_order"` | 336.0 (+1.7 %) | −1.2845 (+5.0 %) | 0.2097 (−2.6 %) | 0.0761 (+3.1 %) | 2172 (−5.7 %) |
| `"fv-upwind3"` | 304.1 (−8.0 %) | −1.2671 (+3.6 %) | 0.2171 (+0.9 %) | 0.0835 (+13 %) | 1823 (−21 %) |
| `"fv-centered2"` | 305.7 (−7.5 %) | −1.3024 (+6.5 %) | 0.2039 (−5.3 %) | 0.0935 (+27 %) | 1502 (−35 %) |
| `"fv"` | 279.1 (−16 %) | −1.1879 (−2.9 %) | 0.2188 (+1.7 %) | 0.0975 (+32 %) | 1427 (−38 %) |
| `"fv-minmod"` | 248.8 (−25 %) | −1.0621 (−13 %) | 0.2170 (+0.8 %) | 0.1058 (+43 %) | 1274 (−45 %) |

Newton started from the solution of DECS for WF and TM1, and from the one with `"weno5"` for PO3 and
RPO2 (`salt_finger_solutions.py --scheme --forcing`). It reached a residual below $10^{-8}$ of the size of the
solution, except for PO3 with `"fv"` ($2 \cdot 10^{-7}$ after 12 iterations), `"fv-upwind3"`
($10^{-7}$ after 5) and `forcing="first_order"` ($10^{-7}$ after 14), and for both orbits with
`"fv-minmod"` ($4 \cdot 10^{-6}$ and $6 \cdot 10^{-7}$).
The fastest disturbance of WF grows with 5.28, 5.52, 5.17, 5.34, 5.10 and 4.99 $\kappa_T/H^2$, in the
order of the table (DECS 5.39). `"fv-upwind1"` has only first order and is of no use here: $Sh = 124$ for WF,
which even comes out stable, and PO3 does not converge.

The force term of the flow matters as much as the scheme (`collision="trt"` in every row).
`forcing="first_order"` leaves no false stress in steady or slowly changing flow
([methods §5.1](methods.md#51-steady-flow-and-the-time-step-forcingfirst_order)): RPO2 and the salt flux of
WF come about four times nearer to DECS. TM1 stays as it is, and the period of PO3 is now 2.6 % too short
instead of 1 % too long.

So take `"weno5"`, with `bounds` for a scalar that has to keep them, and `symmetry=` where the flow has one.
`"fv"` keeps the bounds too and converges in most cases, but its salt flux is further from the spectral one
on the same grid, and next to a kink its multipliers can be wrong by $10^{-3}$.

---

## 3. Newton–Krylov

### 3.1 The residual and Newton's step

An equilibrium solves

$$
G(x) = x - F^T(x) = 0 .
$$

Newton's method linearises $G$ about the current guess $x$:
$G(x + \delta x) \approx G(x) + (I - DF^T(x))\,\delta x$, and sets this to
zero:

$$
\bigl(DF^T(x) - I\bigr)\,\delta x = x - F^T(x) \equiv b .
$$

$DF^T(x)$ is the Jacobian of the flow map, a dense matrix of size $N\times N$
($N$ = state size: 7168 for the small convection box, 1.6 million for the
$D = 8$ cylinder). It is never formed: GMRES (§3.3) needs only products
$DF^T(x)\,v$ with vectors $v$, and each product costs one flow map (§3.2).
This is the Jacobian-free Newton–Krylov method (Knoll & Keyes 2004) applied to
a time stepper (Viswanath 2007; Sánchez et al. 2004). In code:
`ecs.newton(fmap, x0, steps, ...)`, with $b$ computed by `evaluate()`.

```{image} pictures/newton_step.png
:alt: A plane of states. A run of T steps from the state x ends at another point, and the gap between them is b. Small changes of x, each with its own run, show how the gap changes. The step goes to a new x closer to the steady state and is not longer than the radius r
:width: 100%
:target: _images/newton_step.png
```

*One step of Newton's method: the residual (1), the products with the Jacobian (2, sections 3.2 and 3.3) and the step (3, section 3.4). Click the picture to enlarge it.*

### 3.2 Jacobian-vector products by finite differences

By definition of the derivative,

$$
DF^T(x)\,v = \lim_{h\to 0}\frac{F^T(x + h v) - F^T(x)}{h}.
$$

`ecs.jacobian_vector(fmap, x, v, steps, fx, eps)` takes the forward
difference with $h = \varepsilon/\lVert v\rVert$, so that the perturbation
$h v$ has norm $\varepsilon$ whatever the size of $v$ (default
$\varepsilon = 10^{-7}$). $F^T(x)$ is computed once per Newton step and reused
(`fx`), so each product costs one flow map.

**The error.** Taylor expansion gives the truncation error,
$\tfrac{h}{2}D^2F^T(x)[v, v]$, which is $O(\varepsilon)$ relative to
$\lVert DF^T v\rVert$. Round-off adds an error: $F^T(x+hv)$ and $F^T(x)$ are
each computed with a relative error of about the unit round-off $u$, so their
difference has an absolute error of about $u\lVert F^T(x)\rVert \approx
u\lVert x\rVert$, which division by $h$ turns into a relative error of about
$u\lVert x\rVert/\varepsilon$. The sum is smallest near

$$
\varepsilon^* \sim \sqrt{u\,\lVert x\rVert / C}, \qquad C \sim \lVert D^2F\rVert,
$$

with an error of order $\sqrt{u\lVert x\rVert C}$.

**Check.** [`check_jvp.py`](ecs/check_jvp.py) takes a convection state with
growing rolls (Ra = 2500, $H = 16$, after 0.75 diffusive times; $\lVert
x\rVert = 12.9$, $N = 7168$, $T = 511$ steps) and a random direction $v$ with
zero mass. The reference is a central difference at $\varepsilon = 10^{-4}$,
whose error, $O(\varepsilon^2)$, is estimated at $10^{-10}$ by comparison with
$\varepsilon = 2\cdot10^{-4}$.

![Relative error of the forward-difference Jacobian-vector product against the perturbation size, double and single precision](ecs/check_jvp.png)

*Figure 1. Error of $DF^T v$ by a forward difference against
$\varepsilon = h\lVert v\rVert$. Double precision: slope 1.00 for
$\varepsilon \ge 10^{-4}$ (truncation) and −0.99 for $\varepsilon \le
10^{-11}$ (round-off); smallest error $9\cdot10^{-8}$ at $\varepsilon =
10^{-6}$, $5\cdot10^{-7}$ at the default $10^{-7}$. With the solver in single
precision the smallest error is $2\cdot10^{-3}$ at $\varepsilon = 3\cdot10^{-2}$,
and the default $\varepsilon$ gives an error of 260: noise.*

Two lessons:

- In double precision the default $\varepsilon = 10^{-7}$ is within a factor
  5 of the optimum here, and $5\cdot10^{-7}$ is plenty: Newton only needs
  an approximate Jacobian (inexact Newton), and the *residual* $b$, which
  decides convergence, is exact.
- **Do not use single precision for ECS work.** The stored $f_i \approx w_i$
  keep about 7 significant digits, so a perturbation of norm $10^{-7}$ spread
  over 7168 entries changes each $f_i$ by less than its last digit
  ([methods §3](methods.md)). Below $\varepsilon \approx 10^{-10}$ the
  perturbed state rounds to the same floats and the product is exactly zero
  (error 1 in Figure 1).

### 3.3 GMRES

GMRES (Saad & Schultz 1986) solves $A\,\delta x = b$ with $A = DF^T - I$ in
the Krylov space spanned by $b, Ab, A^2b, \dots$. The code
(`gmres_hookstep()`) follows DECS's sign convention: the first basis vector is
$q_0 = -b/\beta$, $\beta = \lVert b\rVert$. Arnoldi's recurrence builds an
orthonormal basis $Q_k = [q_0, \dots, q_{k-1}]$ and a $(k+1)\times k$
upper Hessenberg matrix $H_k$ with

$$
A\,Q_k = Q_{k+1} H_k .
$$

Step $k$: apply $A$ to $q_{k-1}$ (one Jacobian-vector product, then minus
$q_{k-1}$, then the mass/symmetry projection), orthogonalise the result
against $q_0 \dots q_{k-1}$, store the coefficients in column $k-1$ of $H$
and the normalised remainder as $q_k$. `_orthogonalize()` uses classical
Gram–Schmidt applied twice: as stable as modified Gram–Schmidt, and two
matrix-vector products instead of $k$ vector updates, which is what a GPU
does well.

For $\delta x = Q_k w$ the linear residual is

$$
A\,\delta x - b = Q_{k+1}H_k w + \beta q_0 = Q_{k+1}\bigl(H_k w + \beta e_1\bigr),
$$

and since $Q_{k+1}$ has orthonormal columns, $\lVert A\delta x - b\rVert =
\lVert H_k w + \beta e_1\rVert$: a least-squares problem in $k$ unknowns,
solved on the host. GMRES stops after `krylov_dim` vectors, or once at least
`krylov_dim_min` vectors are built and the *squared* linear residual is below
`gmres_min_error` (an absolute number; default $10^{-20}$), or if the space
closes ($h_{k+1,k} = 0$ exactly).

Two options make the linear solves cheaper; both are off by default.
`gmres_rel_tol` stops a solve when its residual relative to $\beta$ is below
that value (and at least `krylov_dim_min` vectors are built); $10^{-3}$ is a
usual choice, since the Newton step need not be more exact than the linear
model. `krylov_reuse=n` keeps the last $n$ directions $Z$ of the earlier
Newton iterations and their images $W = AZ$ and uses

$$
M^{-1}v = Z\,W^{+}v - \bigl(v - W\,W^{+}v\bigr)
$$

as a preconditioner: $A$ changes little from one iteration to the next, and
$A \approx -I$ on what decays over the flow map. GMRES is then flexible GMRES,
$AP = Q_{k+1}H_k$ with $P$ the orthonormalised vectors $M^{-1}q_j$ and
$\delta x = Pw$, so the residual of the linear system stays the true one. It
costs no flow map, but memory for $2n$ + `krylov_dim` more vectors. A
`ecs.KrylovReuse(n)` object given as `krylov_reuse` keeps the directions over
several calls of `newton`. The method is the one of DECS.

The Jacobian products use a perturbation of size `eps`; the default is
$10^{-7}\max(\lVert x\rVert, 1)$, relative to the state, so that round-off
in $F$ does not dominate the difference for a large state.

### 3.4 Hookstep and trust region

Far from the solution the Newton step can be too long: the linear model
$G(x) + (I - DF^T)\delta x$ is only valid nearby. DECS (after Viswanath 2007
and Dennis & Schnabel 1996) restricts the step to a trust region:

$$
\min_w \lVert H_k w + \beta e_1\rVert^2 \quad \text{subject to}\quad \lVert w\rVert \le r ,
$$

the **hookstep**. Because $Q_k$ is orthonormal, $\lVert\delta x\rVert =
\lVert w\rVert$, so $r$ bounds the step in state space. `hookstep()` solves
it with SciPy's SLSQP after every GMRES step. Then `trust_region_step()`:

1. takes $\delta x = Q_k w$ and evaluates the true residual
   $\lVert G(x + \delta x)\rVert$ (one more flow map);
2. if it has not fallen below $0.99\lVert b\rVert$, halves $r$, solves the
   hookstep again and retries, down to `trust_radius_min` (default
   $10^{-10}\lVert x_0\rVert$, at most $10^{-4}$) or until the linear model
   promises less than 0.1 %. If no step reaches this reduction, it takes the
   best one that lowers the residual at all; if there is none, `newton()` stops.
   A step that raises the residual is never taken;
3. compares the actual reduction with the one the linear model predicted,
   $\rho = (\lVert b\rVert - \lVert b_{\rm new}\rVert) /
   (\lVert b\rVert - \lVert H_k w + \beta e_1\rVert)$: the next radius is
   doubled if $\rho > 0.75$ and the step was on the boundary, halved if
   $\rho < 0.25$, and otherwise kept, never above `trust_radius_max`.

The default `trust_radius = 1.0` and `trust_radius_max = trust_radius`, so the
radius can shrink and grow back but never exceed its initial value. Steps are
measured in the units of $x$; for populations of order 0.1 and $\lVert
x\rVert \approx 10$, a step of norm 1 is already large.

### 3.5 Convergence criteria

`newton()` stops when $\lVert b\rVert$ (the projected residual) is below `tol`,
an **absolute** number (default $10^{-8}$), or after `max_iter` steps. Since
$\lVert x\rVert$ depends on the grid, set it relative to the state, as the
scripts do: `tol = 1e-11 * np.linalg.norm(x0)`. The result `NewtonResult` has
`x`, `success`, `residual` and `history` (the residual before each step).

Close to the solution Newton converges quadratically, $\lVert b_{k+1}\rVert
\approx C\lVert b_k\rVert^2$: the number of correct digits doubles each step.
So $\log\lVert b_{k+1}\rVert/\log\lVert b_k\rVert \to 2$ for relative
residuals below 1, which is the test in `newton_roll.py`. The floor is set by
the round-off of the flow map: about $10^{-14}$ relative here.

A residual below tolerance is not the whole check. A converged state should
also

- be invariant over several periods, $\lVert F^{kT}(x) - x\rVert$ small for
  $k = 2, 10$ (for an unstable state this grows like $e^{\sigma kT}$ times the
  residual);
- agree with long time stepping where time stepping converges (stable cases);
- keep the conserved quantities: `fmap.mass(x)` equal to the initial mass in a
  closed domain.

### 3.6 Example: a convection roll

[`newton_roll.py`](ecs/newton_roll.py) uses the Rayleigh–Bénard box of
[`rbc_box.py`](ecs/rbc_box.py): $2H \times H$ fluid cells ($H = 16$) between a
hot wall below ($T = 1$) and a cold wall above ($T = 0$), periodic in $x$,
Pr = 1 ($\kappa = \nu = 0.1$, $\tau = 0.8$), Ra = 2500, about 1.5 times the
onset value. Time stepping from a noisy conduction state for one diffusive
time ($H^2/\kappa = 2560$ steps) gives rolls that are still growing (Nu =
1.33). Newton then runs with $T = 511$ steps and `tol = 1e-11 * |x0|`.

![Newton residual history for four settings](ecs/newton_roll.png)

*Figure 2. Relative residual $\lVert x - F^T(x)\rVert/\lVert x\rVert$ against
the Newton iteration.*

| Run | Iterations | Flow maps (time steps) | Mass change | Residuals |
|---|---|---|---|---|
| `krylov_dim=40`, `krylov_dim_min=20` (the default minimum) | 3 | 64 (32 704) | −6e-14 | 2.4e-2, 8.0e-4, 3.5e-7, 5.2e-14 |
| `krylov_dim_min=5` | 3 | 26 (13 286) | 0 | 2.4e-2, 8.0e-4, 3.5e-7, 6.1e-14 |
| `krylov_dim=5` | 3 | 19 (9 709) | 0 | 2.4e-2, 8.0e-4, 3.5e-7, 6.6e-14 |
| `eps=1e-3` (poor JVP) | 5 | 120 (61 320) | 0 | …, 3.1e-7, 1.0e-11, 1.5e-11, 8.4e-15 |

- **Quadratic convergence.** $\log r_{k+1}/\log r_k$ = 1.91, 2.09 for the
  good runs: the digits double.
- **Cost.** The roll needs only a handful of Krylov vectors: most of the 7168
  directions decay within $T$ and $DF^T - I \approx -I$ on them (§2.3). With
  the default `krylov_dim_min=20` GMRES builds 20 vectors each step anyway;
  `krylov_dim_min=5` gives the same steps for 40 % of the work.
- **A poor JVP** ($\varepsilon = 10^{-3}$, relative error $\sim10^{-4}$ by
  Figure 1) converges at the same rate while the Newton step is large, then
  stalls near $10^{-11}$ and needs two more iterations.
- **Mass.** The total mass is $M = 512$; every run keeps it to round-off.
  Before a fix (§9), the first run changed it by $+0.21$ and so converged
  to a slightly different roll (an equilibrium with a different mean
  density).
- **Checks without Newton.** $\lVert F^{kT}(x) - x\rVert/\lVert x\rVert$ =
  6.5e-14, 7.9e-14, 3.0e-13 for $k = 1, 2, 10$. Time stepping the same box for
  30 diffusive times reaches the same roll: Nu = 1.474807 against 1.474809
  from Newton (the time-stepped state still has a residual of $2\cdot10^{-7}$),
  and the temperature fields differ by at most $5\cdot10^{-7}$.
- **Newton finds the equilibrium nearest the guess, not the one you want.**
  From an earlier snapshot (0.7 diffusive times, Nu = 1.03) Newton converges in
  4 iterations to the *conduction* state (Nu = 1.000000, $|\mathbf u| \sim
  10^{-13}$), which is unstable at this Ra. Check what you converged to.

### 3.7 Periodic orbits: the period as an unknown

A periodic orbit solves $x = F^T(x)$ with $T$ unknown and real, not an
integer number of steps. Two ingredients are needed.

**A flow map for real $T$.** `FlowMap.fractional(x, T)` runs $n_0$ steps
($n_0$ odd, $T - n_0 \in [2, 4)$) and three more pairs of steps, and
interpolates with the cubic through the four states $y_j = F^{n_0 + 2j}(x)$,
$j = 0..3$. With $s = (T - n_0)/2 \in [1, 2)$ the Lagrange weights are

$$
L_0 = -\tfrac{(s-1)(s-2)(s-3)}{6},\quad L_1 = \tfrac{s(s-2)(s-3)}{2},\quad
L_2 = -\tfrac{s(s-1)(s-3)}{2},\quad L_3 = \tfrac{s(s-1)(s-2)}{6},
$$

and $\partial F^T/\partial T = \tfrac12\sum_j L_j'(s)\,y_j$ (the code's `dw`).
Nodes 2 steps apart see an odd–even mode with the same sign at every node
(at nodes 1 step apart it would alternate and wreck the interpolation). The
interpolation error is $O((2\omega)^4)$ for a frequency $\omega$ per step,
tiny for flows resolved by hundreds of steps per period.

**A phase condition.** If $x$ is on the orbit, so is every $F^t(x)$: the
solution is a curve, and Newton's system has the extra unknown $T$. One more
equation fixes the point on the orbit: the step must be orthogonal to the
flow direction,

$$
\langle \dot x, \delta x\rangle = 0, \qquad
\dot x = \tfrac14\bigl(-3x + 4F^2(x) - F^4(x)\bigr)
$$

(`FlowMap.time_derivative`, a one-sided second-order difference with steps
of 2). The bordered Newton system is

$$
\begin{pmatrix} DF^T - I & \partial_T F^T / c \\ \hat{\dot x}^\top & 0 \end{pmatrix}
\begin{pmatrix} \delta x \\ c\,\delta T \end{pmatrix}
= \begin{pmatrix} x - F^T(x) \\ 0 \end{pmatrix},
$$

with $\hat{\dot x}$ the unit tangent. The period unknown is scaled by
$c = \lVert\dot x(x_0)\rVert$ so that $c\,T$ has the units of $x$ and the
trust region treats both alike. In code: `newton(..., search_period=True)`;
`steps` is the initial period guess, `NewtonResult.period` the result in time
steps. Start from a time-stepped state on (or near) the orbit and the period
measured from a probe signal (`examples/ecs_cylinder_orbit.py`).

### 3.8 Travelling waves: the shift as an unknown

Along a periodic axis with a geometry uniform along it, `FlowMap.shift(x, a,
axis)` moves every population field by $-a$ cells, $(S(a)x)(s) = x(s + a)$,
for any real $a$: it Fourier transforms each component along the axis,
multiplies mode $k$ by $e^{2\pi i k a/n}$ and transforms back (`_fourier`).
For an integer $a$ this equals `np.roll` to round-off (checked in
`symmetry_rbc.py`: $1.4\cdot10^{-16}$). A wave moving at speed $c$ satisfies
$x = S(cT)\,F^T(x)$. As for the period, the shift $a$ is a new unknown
(scaled by $c_s = \lVert\partial_s x_0\rVert$), with the phase condition
$\langle\partial_s x, \delta x\rangle = 0$ ($\partial_s x$ spectral,
`shift_derivative`, Nyquist mode dropped) and the column
$\partial_s(S F^T x)/c_s$. In code: `newton(..., search_shift=axis,
shift=a0)`; with `search_period=True` too, a relative periodic orbit.
`python/tests/test_ecs.py` finds convection rolls carried by moving plates
(shift ≈ plate speed × T) and a relative periodic orbit this way.

---

## 4. Arnoldi: linear stability

### 4.1 Multipliers and growth rates

Linearise the flow about an equilibrium $x^*$: a small perturbation
$\delta x$ evolves as $\delta x(T) = DF^T(x^*)\,\delta x(0)$. An eigenvector
$v$ with $DF^T v = \mu v$ is multiplied by $\mu$ every $T$ steps. If the
underlying continuous mode grows as $e^{\lambda t}$, then $\mu =
e^{\lambda T}$, so

$$
\lambda = \frac{\log \mu}{T} \quad\text{(per time step)},\qquad
\operatorname{Re}\lambda = \frac{\log|\mu|}{T},\quad
\operatorname{Im}\lambda = \frac{\arg\mu}{T}.
$$

$|\mu| > 1$ (Re λ > 0) is unstable. `ecs.stability()` returns both:
`Stability.multiplier` ($\mu$) and `Stability.growth_rate` ($\lambda$ per
step, principal logarithm, so $\operatorname{Im}\lambda \in (-\pi/T,
\pi/T]$), sorted by decreasing Re λ. Multiply λ by the number of steps per
time unit to get physical units.

### 4.2 Arnoldi's method

The leading eigenvalues of a huge matrix available only through products are
found with Arnoldi's method (Arnoldi 1951; Saad 2011): the same recurrence as
GMRES, $A Q_k = Q_{k+1}H_k$, now with $A = DF^T(x^*)$ (no $-I$) and a random
start vector. The eigenvalues of the square part $H_k[{:}k, {:}k]$, the **Ritz
values**, approximate the eigenvalues of $A$ of largest modulus first, i.e.
the most unstable or least damped modes. If $H y = \mu y$, the Ritz vector
$Q_k y$ has residual

$$
\lVert A Q_k y - \mu Q_k y\rVert = |h_{k+1,k}|\,|y_k| ,
$$

and the code reports it relative to $|\mu|$ (`_ritz()`; `Stability.residual`).
`stability(fmap, x, steps, n, tol, nconv, nmodes)` runs at most `n` Arnoldi
steps (default 60) and stops when the `nconv` leading Ritz values (default 5)
have relative residual below `tol` (default $10^{-6}$). Each step is one
Jacobian-vector product (one flow map). The modes (`Stability.modes`,
`nmodes` columns, complex) are the Ritz vectors in population space.
`guess=` warm-starts from vectors near the wanted modes.

There is no restart (unlike ARPACK's implicitly restarted Arnoldi): the basis
grows until convergence, so memory is $(n+1)N$ doubles. For the flow map this
is rarely a problem, because $DF^T$ has few eigenvalues near the unit circle
and many near zero, and Arnoldi finds the large ones first.

### 4.3 Odd–even modes and the aliasing check near π/T

A real $\mu < 0$ gives $\operatorname{Im}\lambda = \pi/T$: a mode that changes
sign over the odd number of steps $T$, a lattice odd–even mode (§2.4). The
neutral ones have $|\mu| = 1$ exactly and would rank above every decaying
physical mode. `stability()` therefore drops Ritz values with
$\operatorname{Re}\mu < 0$ and $|\operatorname{Im}\mu| \le 10^{-6}|\mu|$
(`drop_odd_even=True`; their number is `Stability.odd_even`).

Two things can still sit at $\operatorname{Im}\lambda = \pm\pi/T$:

1. **Odd–even modes the filter missed.** A double multiplier $-1$ is often
   returned by Arnoldi as a pair $-1 \pm i\delta$ with $\delta \sim 10^{-7}$,
   above the threshold of $10^{-10}$ that the runs of this guide had (it is now
   $10^{-6}$, §10). They then appeared as a neutral pair with
   $\operatorname{Re}\lambda \approx 0$ and $\operatorname{Im}\lambda T =
   \pm\pi$. In `onset_rbc.py` this happened at several Ra (printed as
   "+2 more at arg(μ) = π"). Without a second filter the $H = 32$ onset came
   out as Ra_c = 1700.0 instead of 1710.7, because a spurious neutral pair
   ranked first below the onset.
2. **Aliased physical modes.** $\arg\mu$ only determines $\omega =
   \operatorname{Im}\lambda$ modulo $2\pi/T$. A mode with $|\omega| T > \pi$ is
   reported at $\omega - 2\pi m/T$: the flow map samples the oscillation
   slower than its Nyquist rate. `hopf_cylinder.py` shows this (§4.7).

**The check.** Flag every Ritz value with $|\arg\mu|$ within $10^{-3}$ of
π (`at_pi()` in `onset_rbc.py`) and look at it. Then repeat with another
$T$: a physical eigenvalue $\lambda$ does not depend on $T$; an odd–even mode
stays at $\pi/T$ for every $T$; an aliased mode jumps. Choose $T$ such that
$\omega_{\max} T < \pi$ for the fastest physical frequency of interest.

### 4.4 Periodic orbits: Floquet multipliers, and neutral directions

For a periodic orbit $x = F^T(x)$ the eigenvalues of $DF^T(x)$ are the
**Floquet multipliers** (Barkley & Henderson 1996): a perturbation is
multiplied by $\mu$ every period. `ecs.stability(fmap, orbit.x,
orbit.period)` computes them (a non-integer `steps` uses `fractional`).

Every continuous symmetry gives a multiplier exactly 1: the shift along the
orbit ($DF^T\dot x = \dot x$, since $F^T(F^t x) = F^t x$ on the orbit), and
for a state that may slide along a periodic axis, the shift $\partial_s x$.
`stability(..., project_neutral=True)` removes them: `neutral_basis()`
collects these directions (after the mass/symmetry projection, Gram–Schmidt),
and Arnoldi runs on $P\,DF^T P$ with $P = I - UU^\top$. Since $DF^T u = u$
for each column of $U$, $DF^T$ is block triangular in the basis $(U,
U^\perp)$, and $P\,DF^T P$ has exactly the other eigenvalues. `symmetry_rbc.py`
shows this for the roll (§6).

### 4.5 Choosing n, nconv and the tolerances

- **`n`** (maximum Arnoldi steps): 30–60 for small, strongly damped problems
  (convection boxes), about 100 for open flows whose spectra have many weakly
  damped modes (the cylinder). Memory is $(n+1)N$ doubles: 6.7 GB for $n = 80$
  at $N = 10.4$ million (the $D = 20$ cylinder).
- **`nconv`**: one more than the number of modes you need, counting complex
  pairs as two (a pair converges together).
- **`tol`** (relative Ritz residual): $10^{-6}$ gives eigenvalues accurate to
  about $10^{-6}$ or better. A Ritz value with residual $10^{-1}$ is not an
  eigenvalue yet; check `Stability.residual` before using it.
- **`eps`**: the JVP perturbation, as in Newton (§3.2). Arnoldi is more
  sensitive than Newton to JVP errors, since they shift the eigenvalues
  directly: keep double precision and the default.
- **T**: long enough that the modes you do not want are small ($e^{\sigma T}
  \ll 1$), short enough that $\omega T < \pi$ for the modes you want.

### 4.6 Sound waves and other non-hydrodynamic modes

The LBM solves the weakly compressible Navier–Stokes equations, so the
linearised flow map has sound waves, which the incompressible equations do
not. In a closed box they bounce between walls; in an open domain they leave
through the boundaries, but slowly if the boundaries reflect. They are
damped only by viscosity, so at low Re they can be the least damped modes and
come out of Arnoldi first. The ghost moments of §2.1 are another family.

`ecs.density_fraction(fmap, x, modes)` tells them apart: for each mode it
computes $\delta\rho$ and $\delta\mathbf u = (\delta\mathbf j -
\mathbf u\,\delta\rho)/\rho$ from the flow populations and returns
$c_s^2|\delta\rho|^2 / (c_s^2|\delta\rho|^2 + |\delta\mathbf u|^2)$ summed
over cells: about ½ for an acoustic mode (equipartition between potential and
kinetic energy), $O(\mathrm{Ma}^2)$ for a vortical one. For the cylinder
shedding orbit the sound modes have multipliers $|\mu| \approx 0.87$–0.9,
above the physical ones ([points to know](workflows/ecs-usage.md)).

A small density share does not prove that a mode is vortical: a standing sound
wave of the box that shakes the wake has most of its norm in the wake. The
frequency gives it away. A box of length $L_x$ and height $L_y$ with a stream
$U$ along $x$, closed for sound where the velocity is given (inlet and sides)
and open where the pressure is given (outlet), has the standing waves

$$
\omega_{jn} = c_s \sqrt{\Bigl((1 - M^2)\,\frac{(2n+1)\,\pi}{2 L_x}\Bigr)^2
+ (1 - M^2)\Bigl(\frac{j \pi}{L_y}\Bigr)^2}, \qquad M = U / c_s ,
$$

antisymmetric in $y$ for odd $j$. For the cylinder wake of §4.8 on the
uniform grid ($L_x = 59\,D$, $L_y = 49\,D$, $M = 0.17$) this gives 0.394, 0.577
and 0.830 U/D for $j = 1$. Arnoldi finds 0.396, 0.577 and 0.827 at Re 40, with
decay rates of 0.017 to 0.021 U/D and density shares of only 0.02, 0.01 and
0.10.

### 4.7 Validation

**Onset of Rayleigh–Bénard convection.**
[`onset_rbc.py`](ecs/onset_rbc.py) takes the box of §3.6 at Ra = 1500 … 1900
and $H = 16$ and 32. At each Ra Newton converges the conduction state and
Arnoldi gives its leading growth rates ($T = 0.2H^2/\kappa$, `tol=1e-8`). The
reference is linear theory at the same wavenumber: the box length $2H$ gives
$k = \pi/H$, and [`rbc_theory.py`](ecs/rbc_theory.py) solves the linearised
Boussinesq equations between rigid walls,

$$
\frac{s}{\Pr}(D^2 - k^2)w = (D^2 - k^2)^2 w - \mathrm{Ra}\,k^2\theta, \qquad
s\,\theta = w + (D^2 - k^2)\theta, \qquad w = Dw = \theta = 0 \text{ at the walls},
$$

with Chebyshev collocation (Trefethen 2000), in units of $H$ and $H^2/\kappa$.
It reproduces the classical minimum, Ra_c = 1707.76 at $k_c = 3.116$
(Chandrasekhar 1961), and gives Ra_c = 1707.92 at $k = \pi$ (growth rates
converged to $10^{-6}$ in the number of points).

![Leading growth rate of the conduction state against Ra: Arnoldi at H = 16 and 32, linear theory, and time stepping](ecs/onset_rbc.png)

*Figure 3. Leading growth rate of the conduction state (units $\kappa/H^2$).*

| | Ra_c | error | growth rate at Ra 1900 |
|---|---|---|---|
| linear theory, $k = \pi$ | 1707.92 | | 1.4353 |
| Newton + Arnoldi, $H = 16$ | 1718.6 | +0.62 % | 1.3538 |
| Newton + Arnoldi, $H = 32$ | 1710.7 | +0.16 % | 1.4146 |

The error falls by 3.9 from $H = 16$ to 32: second order, the accuracy of the
lattice Boltzmann scheme, not of the ECS layer. Each growth rate comes as an
exact pair: the rolls $\cos kx$ and $\sin kx$ (§6). Further checks in the same
script:

- **Arnoldi against time stepping.** Perturb the steady state by
  $10^{-6}\lVert x\rVert$ along the leading mode, step $12T$ forward and fit
  the growth of $\lVert x(t) - x^*\rVert$: $-1.7147$ at Ra 1500 and $+1.3538$
  at Ra 1900, equal to Arnoldi's values to $8\cdot10^{-8}$ and
  $7\cdot10^{-7}$.
- **Independence of T.** At Ra 1900, $T$ = 255, 511 and 1023 steps give
  multipliers 1.1444, 1.3103, 1.7177 and the same growth rate,
  +1.353846, +1.353845, +1.353845.
- **Odd–even modes.** With `drop_odd_even=False`, 7 of the 20 Ritz values at
  Ra 1900 have $\arg\mu = \pi$, among them $\mu = -1.000000$ twice (neutral
  lattice invariants) and $\mu = -0.152$ twice.

**Hopf bifurcation of the cylinder wake.** [`hopf_cylinder.py`](ecs/hopf_cylinder.py) uses
the domain of `examples/ecs_cylinder.py` (the nekecs domain) at a coarse
$D = 8$ cells, $U = 0.1$ (Ma = 0.17), 80 steps per $D/U$ and $T = 2\,D/U$
(161 steps). It follows the steady wake from Re = 40 with
`ecs.continuation` and Arnoldi at every point (`n=100`, `tol=1e-6`),
keeps the leading mode with density share below 0.1 (§4.6), and fits the
zero of its growth rate.

![Steady cylinder wake: leading eigenvalue against Re, and the growth of a perturbation at Re 60](ecs/hopf_cylinder.png)

*Figure 4. (a) Leading vortical eigenvalue of the steady wake along the
branch, $D = 8$. (b) Re = 60: the probe signal $v - v^*$ 3 D behind the
cylinder, time stepping from the steady wake plus $10^{-6}$ of the leading
mode, against the envelope $e^{\operatorname{Re}\lambda\,t}$ from Arnoldi.*

| Re | Re λ (U/D) | Im λ (U/D) | Ritz residual |
|---|---|---|---|
| 40 | (only sound modes converged; density share 0.47) | | |
| 45.0 | +0.00073 | 0.7195 | 1e-3 |
| 50.4 | +0.02074 | 0.7244 | 5e-5 |
| 56.4 | +0.03991 | 0.7267 | 2e-6 |
| 63.2 | +0.05784 | 0.7263 | 8e-7 |

- **Hopf bifurcation.** A complex pair crosses the axis at Re_c = 44.8
  (quadratic fit; a linear fit through the first two points gives 44.8 too),
  with frequency 0.719 U/D, St = 0.114. The commonly quoted values for an
  unbounded cylinder are Re_c ≈ 46–47 (Jackson 1987; Provansal, Mathis &
  Boyer 1987) and St ≈ 0.12–0.14 at onset (from memory, unverified). This
  script tests the ECS machinery on one discretisation, not the cylinder
  physics: $D = 8$ is coarse, and the domain and Mach number are those of
  the example.
- **Sound modes first.** At Re 40 the three leading converged modes were all
  sound (density share 0.47, $-0.016 \pm 0.180i$ U/D, Ritz residual
  $8\cdot10^{-2}$): close to the onset the vortical mode is less unstable
  than the weakly damped sound waves, and Arnoldi with `nconv=2` stops before
  reaching it. The point is skipped. Raise `nconv`/`nmodes` if you need it.
- **Arnoldi against time stepping at Re 60.** Arnoldi: $+0.04973 \pm
  0.72681i$ U/D. The fit of the probe peaks between 20 and 120 $D/U$:
  growth +0.04973, frequency 0.72680, differences $-6\cdot10^{-6}$ and
  $-1.4\cdot10^{-5}$.
- **Aliasing.** With $T = 6.0125\,D/U$ (481 steps) Arnoldi returns
  $+0.04973 \pm 0.31821i$: the same growth, but the frequency is folded below
  the Nyquist limit $\pi/T = 0.5225$, since $2\pi/6.0125 - 0.7268 = 0.3182$.
  With $T = 2.0125\,D/U$ ($\pi/T = 1.561$) the frequency is right. Same
  growth, different frequency: the signature of aliasing (§4.3).

**Unstable wake at Re = 100 against nekecs.** `examples/ecs_cylinder.py
--diameter 20` (7 min on a GPU) solves the same problem as the
spectral-element code [nekecs](https://github.com/duc-nguyen1410/nekecs) on
the same domain: recirculation length 6.35 D (nekecs 6.19 D, +2.6 %), leading
eigenvalue $0.1242 \pm 0.7311i$ U/D against $0.1270 \pm 0.7407i$ (growth
−2.2 %, frequency −1.3 %) ([Steady states and stability](workflows/ecs-usage.md)). The shedding
orbit (`examples/ecs_cylinder_orbit.py`, §3.7) has period 5.9995 D/U against
5.9842 (0.26 %).

**The same wake on a refined grid.** `--refine 1` keeps the fine cells in a box
from 3 D in front of the cylinder to 20 D behind it, 6 D wide (§2.6). Both runs
have $D = 32$ cells on the finest level, the same domain and the same settings
($T = 2\,D/U$, Krylov dimension 40, 55 Arnoldi steps):

| | uniform | two levels | difference |
|---|---|---|---|
| cells | 2 960 384 | 869 120 | 29 % of the cells |
| drag coefficient | 1.1088 | 1.1089 | +0.01 % |
| recirculation length (D) | 6.331 | 6.331 | below 0.01 % |
| λ (U/D) | $0.12531 \pm 0.73337i$ | $0.12532 \pm 0.73342i$ | +0.01 %, +0.01 % |
| relative residual of Newton, 7 steps | $3.5\cdot10^{-11}$ | $2.4\cdot10^{-11}$ | |
| time of Newton | 1715 s | 413 s | 4.2 times faster |
| time of Arnoldi | 511 s | 101 s | 5.0 times faster |

The times are from one workstation GPU that other jobs used at the same time, so
they are indicative. The two grids agree with each other far better than with
nekecs (growth −1.4 %, frequency −1.0 % at this $D$), so that difference does not
come from the refinement.

```bash
python examples/ecs_cylinder.py --diameter 32 --refine 1 --period 2 --newton-iter 12 --krylov 40 --arnoldi 55
```

### 4.8 Bifurcation diagram of the cylinder wake

[`cylinder_branches.py`](ecs/cylinder_branches.py) follows both solutions of
the cylinder wake in Re: the steady wake with its leading eigenvalue, and the
shedding periodic orbit with its period. It redraws the nekecs bifurcation
diagram with LattiFlow. The grid is $D = 20$ cells, $U = 0.1$, on the nekecs
domain of `examples/ecs_cylinder.py`.

![Cylinder wake: leading eigenvalue of the steady wake against Re, and the Strouhal numbers of the linear mode and of the shedding orbit](ecs/cylinder_branches.png)

*Figure 5. Left: growth rate of the leading eigenvalue of the steady wake;
the dashed line is the Hopf point. Right: frequency of that eigenvalue,
$\omega/2\pi$ (circles), and of the shedding orbit, $D/(UT)$ (squares),
against the experimental fit of Williamson (1988). $D = 20$.*

**Method.**

- *Steady wake.* Newton at Re = 36, 40, 44, 46, 48, 50, 54, … , 100
  (17 points), with flow map $T = 2\,D/U$ (401 steps). The first point
  starts from 60 $D/U$ of time stepping. Each next point starts from the
  secant through the last two.
- *Eigenvalues.* Arnoldi (`n=100`, `nconv=4`, 16 modes, odd–even modes
  dropped) at every point, from Re 100 down. Each point is warm-started from
  the mode of the point above. Of the modes with density share below 0.1
  (§4.6) and Ritz residual below $10^{-3}$ the script keeps the one that
  continues the mode of the point above: the one with the largest overlap,
  which must be above 0.8. Neighbouring points have 0.97 or more; the sound
  waves of §4.6, which decay more slowly than the shedding mode below Re 44,
  have 0.1 to 0.5. Where there is no such mode, it runs Arnoldi again on the
  modes antisymmetric in $y$ (`symmetry=-R`, §6), as the shedding mode is.
- *Hopf point.* Re_c and St_c come from a linear interpolation of the zero
  of Re λ, as in nekecs.
- *Shedding orbit.* At Re 48 the script time-steps the steady wake plus its
  leading mode until the shedding saturates. Then Newton with
  `search_period=True` finds the orbit. Each next Re starts from the
  previous orbit, run 3 periods at the new Re, with the period
  extrapolated.
- *Limits.* At most 8 Newton iterations per point, Krylov dimension 60, and
  tolerances $10^{-10}\lVert x\rVert$ (steady) and $10^{-9}\lVert x\rVert$
  (orbit).
- *Restarts.* Every converged point is saved, so a stopped job restarts
  where it stopped.

**Against nekecs.**

| | LattiFlow, $D = 20$ | nekecs | difference |
|---|---|---|---|
| Re_c | 45.74 | 46.05 | −0.31 (−0.7 %) |
| St_c | 0.1182 | 0.1191 | −0.8 % |
| λ at Re 100 (U/D) | $0.12425 \pm 0.73111i$ | $0.127049 \pm 0.740684i$ | −2.2 %, −1.3 % |
| T at Re 100 (D/U) | not computed (branch stops at Re 95) | 5.98417 | – |
| T at Re 100, `examples/ecs_cylinder_orbit.py` | 5.9995 | 5.98417 | +0.26 % |

**Results.**

- *Steady branch.* All 17 Newton solves converged in 2 to 4 iterations, to
  relative residuals below $10^{-10}$. The eigenvalue is reported at 16 points
  (Re 40 to 100), with Ritz residuals from $4\cdot10^{-6}$ (Re 40) down to
  below $10^{-10}$ (Re ≥ 62).
- *Re 40.* Here the full-space Arnoldi found no converged vortical mode.
  The antisymmetric subspace gave $-0.02651 \pm 0.73058i$, with 14 modes
  ranked above it, the standing sound waves of §4.6.
- *Re 36: dropped.* No converged vortical mode was found in either space
  within 100 Arnoldi steps.
- *Hopf point.* Re λ changes sign between Re 44 ($-0.00770$) and Re 46
  ($+0.00115$), which gives Re_c = 45.74 and $\omega_c$ = 0.7425 U/D.
- *Re 100.* λ = $0.124248 \pm 0.731110i$, the same as
  `examples/ecs_cylinder.py --diameter 20` with $T = 1\,D/U$.
- *Aliasing check.* With $T = 3\,D/U$ (601 steps) Arnoldi gives the same λ
  to 7 digits: the frequency is below $\pi/T$ and not aliased.
- *Shedding branch.* 12 orbits, Re 48 to 95, none dropped. Each converged
  in 2 to 4 Newton iterations, to relative residuals below
  $2\cdot10^{-10}$. $\lVert F^{2T}(x) - x\rVert/\lVert x\rVert \le 4\cdot10^{-10}$
  for all of them.
- *Start of the orbit branch.* At Re 48 the shedding saturated after
  699 $D/U$ of time stepping. The period falls from 8.146 $D/U$ at Re 48
  (St 0.1228) to 6.0945 at Re 95 (St 0.1641).
- *Against experiment.* The orbit's Strouhal number lies 1.4–1.7 % above
  Williamson's fit (Re 60 to 95), close to the 1–2 % that nekecs reports.
- *Stopped at Re 95.* The orbit run was stopped there, so there is no Re 100
  orbit and no Floquet multipliers at $D = 20$. On the coarse quick grid
  ($D = 8$, Re 60, 60 Arnoldi steps) only the trivial multiplier converged
  (1.000003). The other Ritz values were sound modes (density share about
  0.47), with Ritz residuals of 0.1 to 0.2.

**On a refined grid.** With `--refine 1 --outlet pressure_extrapolated` the
script follows both branches on two levels: 20 cells across the diameter in
the box of §4.7 around the cylinder and the wake, 10 cells elsewhere. The
state has 3.17 million values instead of 10.40 million. The outlet is another
one, because `pressure` can become unstable at a relaxation time close to
1/2, and level 0 comes closer to it than the uniform grid. The domain is
rounded up to whole blocks: 59.2 × 49.6 D instead of 59 × 49 D.

![Cylinder wake on the uniform grid and on two levels: growth rate and Strouhal numbers, and their differences from nekecs](ecs/cylinder_branches_refined.png)

*Figure 5b. Top: growth rate and Strouhal numbers of nekecs (lines), of the
uniform grid (filled symbols) and of two levels (open symbols). Bottom: the
differences from nekecs. Its own points along both branches are joined by a
cubic spline.*

| | Uniform | Two levels | nekecs |
|---|---|---|---|
| Re_c | 45.74 (−0.31) | 45.87 (−0.18) | 46.05 |
| St_c | 0.1182 (−0.8 %) | 0.1186 (−0.4 %) | 0.1191 |
| Growth rate at Re 100 (U/D) | 0.12425 (−2.2 %) | 0.12426 (−2.2 %) | 0.127049 |
| Frequency at Re 100 (U/D) | 0.73111 (−1.3 %) | 0.73111 (−1.3 %) | 0.740684 |
| Period at Re 100 (D/U) | 5.9995 (+0.26 %), `examples/ecs_cylinder_orbit.py` | 5.9992 (+0.25 %) | 5.98417 |

At every point, with the difference from nekecs in brackets (growth rate and
frequency in U/D, period in D/U):

| Re | Growth rate, nekecs | uniform | two levels | Frequency, nekecs | uniform | two levels |
|---|---|---|---|---|---|---|
| 40 | −0.0281 | −0.0265 (+0.0016) | −0.0324 (−0.0042) | 0.7367 | 0.7306 (−0.8 %) | 0.7471 (+1.4 %) |
| 44 | −0.0090 | −0.0077 (+0.0013) | −0.0095 (−0.0005) | 0.7449 | 0.7396 (−0.7 %) | 0.7441 (−0.1 %) |
| 46 | −0.0002 | 0.0012 (+0.0014) | 0.0006 (+0.0009) | 0.7482 | 0.7430 (−0.7 %) | 0.7456 (−0.4 %) |
| 48 | 0.0081 | 0.0095 (+0.0014) | 0.0095 (+0.0014) | 0.7511 | 0.7457 (−0.7 %) | 0.7473 (−0.5 %) |
| 50 | 0.0161 | 0.0174 (+0.0013) | 0.0176 (+0.0015) | 0.7536 | 0.7479 (−0.8 %) | 0.7489 (−0.6 %) |
| 54 | 0.0308 | 0.0318 (+0.0010) | 0.0320 (+0.0013) | 0.7574 | 0.7512 (−0.8 %) | 0.7516 (−0.8 %) |
| 58 | 0.0440 | 0.0447 (+0.0006) | 0.0448 (+0.0008) | 0.7600 | 0.7533 (−0.9 %) | 0.7535 (−0.9 %) |
| 62 | 0.0560 | 0.0562 (+0.0003) | 0.0564 (+0.0004) | 0.7614 | 0.7543 (−0.9 %) | 0.7544 (−0.9 %) |
| 66 | 0.0668 | 0.0667 (−0.0001) | 0.0668 (−0.0001) | 0.7619 | 0.7545 (−1.0 %) | 0.7545 (−1.0 %) |
| 70 | 0.0766 | 0.0761 (−0.0005) | 0.0762 (−0.0005) | 0.7616 | 0.7538 (−1.0 %) | 0.7538 (−1.0 %) |
| 75 | 0.0877 | 0.0867 (−0.0010) | 0.0867 (−0.0009) | 0.7602 | 0.7520 (−1.1 %) | 0.7520 (−1.1 %) |
| 80 | 0.0975 | 0.0960 (−0.0014) | 0.0961 (−0.0014) | 0.7578 | 0.7492 (−1.1 %) | 0.7492 (−1.1 %) |
| 85 | 0.1062 | 0.1044 (−0.0018) | 0.1044 (−0.0018) | 0.7545 | 0.7457 (−1.2 %) | 0.7457 (−1.2 %) |
| 90 | 0.1139 | 0.1117 (−0.0022) | 0.1118 (−0.0022) | 0.7505 | 0.7414 (−1.2 %) | 0.7414 (−1.2 %) |
| 95 | 0.1209 | 0.1183 (−0.0025) | 0.1184 (−0.0025) | 0.7459 | 0.7365 (−1.3 %) | 0.7365 (−1.3 %) |
| 100 | 0.1271 | 0.1242 (−0.0028) | 0.1243 (−0.0028) | 0.7407 | 0.7311 (−1.3 %) | 0.7311 (−1.3 %) |

| Re | Period, nekecs | uniform | two levels | Two levels against uniform |
|---|---|---|---|---|
| 48 | 8.148 | 8.1461 (−0.03 %) | 8.1267 (−0.26 %) | −0.24 % |
| 50 | 7.938 | 7.9398 (+0.02 %) | 7.9095 (−0.36 %) | −0.38 % |
| 53 | 7.680 | 7.6845 (+0.05 %) | 7.6969 (+0.21 %) | +0.16 % |
| 56 | 7.471 | 7.4852 (+0.20 %) | 7.4912 (+0.28 %) | +0.08 % |
| 60 | 7.232 | 7.2444 (+0.17 %) | 7.2388 (+0.10 %) | −0.08 % |
| 65 | 6.982 | 6.9964 (+0.20 %) | 6.9971 (+0.21 %) | +0.01 % |
| 70 | 6.773 | 6.7870 (+0.21 %) | 6.7861 (+0.19 %) | −0.01 % |
| 75 | 6.595 | 6.6090 (+0.22 %) | 6.6082 (+0.20 %) | −0.01 % |
| 80 | 6.440 | 6.4547 (+0.22 %) | 6.4536 (+0.21 %) | −0.02 % |
| 85 | 6.305 | 6.3197 (+0.23 %) | 6.3169 (+0.18 %) | −0.04 % |
| 90 | 6.186 | 6.2001 (+0.23 %) | 6.1974 (+0.19 %) | −0.04 % |
| 95 | 6.080 | 6.0945 (+0.24 %) | 6.0948 (+0.25 %) | +0.00 % |
| 100 | 5.984 | – | 5.9992 (+0.25 %) | – |

- *From Re 58 on* the two grids agree to 0.0002 in the growth rate and 0.03 %
  in the frequency, and from Re 60 on to 0.08 % in the period. They have the
  same difference from nekecs, so it does not come from the refinement.
- *Below, they differ because of the outlet,* not because of the grid. On the
  same two levels with the outlet `pressure` of the uniform run the
  eigenvalues differ from the uniform grid by less than 0.0001 $U/D$, the
  periods by less than 0.01 %, and Re_c is 45.73:

  | Re | Eigenvalue, uniform | two levels, same outlet | Re | Period, uniform | two levels, same outlet |
  |---|---|---|---|---|---|
  | 40 | $-0.02651 \pm 0.73057i$ | $-0.02646 \pm 0.73065i$ | 48 | 8.1461 | 8.1458 |
  | 44 | $-0.00770 \pm 0.73965i$ | $-0.00767 \pm 0.73968i$ | 50 | 7.9398 | 7.9392 |
  | 46 | $+0.00115 \pm 0.74296i$ | $+0.00118 \pm 0.74298i$ | 53 | 7.6845 | 7.6844 |
  | 48 | $+0.00950 \pm 0.74567i$ | $+0.00953 \pm 0.74569i$ | 56 | 7.4852 | 7.4846 |

  So the value 45.87, closer to nekecs, is not a gain in accuracy.
- *The likely reason is sound.* The wake drives the standing sound waves of
  the box. Between Re 50 and 56 the shedding frequency $2\pi/T$ passes the one
  at 0.82 to 0.83 $U/D$ (§4.6). The sound, measured as the pressure at the
  corner of the inlet relative to the velocity in the wake, is strongest at
  Re 53 with both outlets, and from Re 48 to 56 it is 3 to 6 times as strong
  with `pressure_extrapolated` as with `pressure`. With the first one the
  difference from nekecs also changes its sign there. This is not a proof: runs
  with an absorbing layer or at a lower $U$ were not made.
- *Convergence.* All 13 orbits took 2 Newton iterations, and
  $\lVert F^{2T}(x) - x\rVert/\lVert x\rVert \le 1.5\cdot10^{-9}$. At Re 36
  no shedding mode converged, as on the uniform grid. With $T = 3\,D/U$ the
  eigenvalue at Re 100 is the same to 6 digits.
- *Floquet multipliers at Re 100* (`examples/ecs_cylinder_orbit.py --refine 1
  --outlet pressure_extrapolated`, 100 Arnoldi steps): 0.99999 for the shift
  along the orbit, then pairs of sound modes with $|\mu|$ = 0.955 and 0.952
  (Ritz residuals 0.003 and 0.0008). The ones below are not converged, and the
  physical ones were not reached (§10).

**Run.**

```bash
python docs/ecs/cylinder_branches.py --quick          # D = 8, 6 + 3 points, 10 min on the RTX 2000 Ada, under 3 min on an A30
python docs/ecs/cylinder_branches.py --branch eq      # steady branch, D = 20 (GPU, CuPy)
python docs/ecs/cylinder_branches.py --branch po      # orbit branch, D = 20 (GPU, CuPy)
python docs/ecs/cylinder_branches.py --plot           # redraw Figure 5 from the CSVs
python docs/ecs/cylinder_branches.py --refine 1 --outlet pressure_extrapolated    # both branches on two levels
python docs/ecs/cylinder_branches.py --plot --refine 1                            # redraw Figure 5b from the CSVs
```

The saved points go to `runs/ecs_branches/D20`, on two levels to
`runs/ecs_branches/D20_refine1_extrapolated` (`--runs` changes it). The CSVs
and the JSON summary of these two runs are copied next to the script.

**Cost.** The runs used CuPy, so the Krylov vectors stayed on the GPU.

- *Steady branch:* 27.6 min on an NVIDIA A30,
  plus 2.3 min for the antisymmetric rerun at Re 36 and 40. A steady point
  takes about 45 s of Newton and 35 s of Arnoldi.
- *Orbit branch:* 59 min for 12 orbits on an NVIDIA L40. About 5 min per
  orbit; 6.6 min for the first, including the saturation.
- *Two levels, orbits:* 3 to 9 min per orbit on the workstation GPU, shared
  with other jobs, after 21 min of time stepping from the steady wake to
  saturated shedding at Re 48. These runs used two settings that the script
  does not have: at each Re the shedding was stepped until it was periodic (36
  to 206 $D/U$ instead of 3 periods), and the linear solves stopped at a
  relative residual of $10^{-3}$ (`gmres_rel_tol`, §3.3). Each orbit then took
  2 Newton iterations with up to 46 Krylov vectors. The converged orbit does
  not depend on them. The script's own settings give the same period at Re 50
  to $3\cdot10^{-10}$, with 4 iterations of 60 vectors in 14 min, and at
  Re 100 `examples/ecs_cylinder_orbit.py` gives the same 9 digits.

---

## 5. Continuation and bifurcations

### 5.1 What `ecs.continuation` does

A branch of solutions $x(\mu)$ of $G(x, \mu) = 0$ is followed in a parameter
$\mu$ (Ra, Re, …) set by a user function `set_param(mu)`. `continuation()`
(a port of DECS's secant predictor):

1. solves Newton at $\mu_0$ and $\mu_0 + \Delta\mu$;
2. **predicts** the next point along the secant of the last two,
   $(x, \mu)_p = (x, \mu)_b + f\,[(x, \mu)_b - (x, \mu)_a]$, with $f$
   chosen so that the step has length $\Delta s$ in the scaled metric
   $$\Delta s^2 = \Bigl(\frac{\lVert\Delta x\rVert}{\lVert x\rVert}\Bigr)^2 + \Bigl(\frac{\Delta\mu}{\max(|\mu|, \mu_{\rm ref})}\Bigr)^2
   \bigl[+ (\Delta T/T)^2 + (\Delta a/\max(|a|, 1))^2\bigr];$$
   the searched period and shift are predicted along the same secant;
3. **adjusts** $\Delta s$ until the residual of the prediction lies in
   [`guess_error_min`, `guess_error_max`] (default [0.1, 10], absolute): if too
   small, $\Delta s \times 1.15$ up to `ds_max`; if too large,
   $\Delta s \times (\text{target}/\text{err})^{1/3}$ with target the geometric
   mean of the two bounds;
4. **corrects** with Newton at the *fixed* predicted $\mu$; if Newton fails,
   halves $\Delta s$ and tries again, and stops at `ds_min`.

It stops after `n_points` points or once $\mu$ has passed `mu_end` (checked
after a point is added, so the last point can lie beyond `mu_end`).

By default step 4 is **natural-parameter continuation** with a secant
predictor: $\mu$ is fixed in the corrector, so near a fold (saddle-node) the
Newton solves fail, $\Delta s$ shrinks, and the branch stops.

`arclength=True` is **pseudo-arclength continuation** (Keller 1977; DECS
`continuation_type = 'arclength'`). The parameter becomes an unknown of
Newton, and the arclength equation
$\langle \dot x, x - x_p\rangle + \dot\mu(\mu - \mu_p) = 0$ keeps the
correction orthogonal to the secant $(\dot x, \dot\mu)$ through the last two
points, $(x_p, \mu_p)$ being the predicted point. $\mu$ then moves in the
corrector and turns back at a fold, and the branch goes on along its other
side. Each Newton step costs one more flow map, for $\partial F/\partial\mu$
by a forward difference. `mu_end` stops the branch when $\mu$ passes it in
either direction, so after a fold a value behind the start ends the run.

```python
branch = ecs.continuation(fmap, set_ra, x0, 3000.0, -100.0, steps, n_points=40,
                          arclength=True)
```

`test_ecs.py::test_arclength_continuation_goes_around_a_fold` follows a map
with a known saddle-node around it; with `arclength=False` the same branch
ends before the fold.

`compute_stability=True` runs `stability()` at every point (with
`project_neutral` and the keywords in `stability_kw`), in the full space even
if `symmetry` constrains Newton, as DECS does. `symmetry`, `search_period`,
`search_shift` go to every Newton solve.

### 5.2 Detecting bifurcations

At a **bifurcation** the number of solutions changes, or their stability.
Four kinds are common.

```{image} pictures/bifurcation_kinds.png
:alt: Four small diagrams of states against a parameter, for a fold, a pitchfork, a transcritical and a Hopf bifurcation, each with its simplest equation, and below them the way of the leading growth rate from decay to growth
:width: 100%
:target: _images/bifurcation_kinds.png
```

*Each curve shows the steady states of the equation below it, for Hopf the
size of the orbit. In the lower row a growth rate is a point: left of the
black line its mode decays, right of it the mode grows, and the height is the
frequency. A new branch can also begin towards the other side of the
parameter; it is then unstable (a subcritical bifurcation). Click the picture
to enlarge it.*

`ecs.bifurcations` finds all four along a branch, and `ecs.switch_branch`
gives the first solution of the branch that begins there:

```python
newton = dict(tol=1e-10 * np.linalg.norm(x0), krylov_dim=40)
rest = ecs.continuation(fmap, set_ra, x0, 1600.0, 100.0, steps, mu_end=1850.0,
                        compute_stability=True,
                        stability_kw=dict(n=40, nconv=2, nmodes=3), **newton)
b = ecs.bifurcations(rest)[0]
print(b.kind, b.mu)                                   # pitchfork, Ra = 1718.37
first = ecs.switch_branch(fmap, set_ra, b, **newton)  # the first rolls
rolls = ecs.continuation(fmap, set_ra, first.x, first.mu, first.mu - b.mu,
                         steps, mu_end=2000.0, **newton)
```

[`find_bifurcations.py`](ecs/find_bifurcations.py) is the complete script: the
layer at rest of §5.4 with 16 cells across, then the rolls (10 s on one CPU
thread).

**What the growth rates say.**

- A real eigenvalue crosses zero (the multiplier crosses +1): a **pitchfork**
  if the mode breaks a symmetry of the state (§6), as at the onset of
  convection, else a **transcritical** bifurcation. Where the parameter turns
  back it is a **fold**, also called saddle-node.
- A complex pair crosses the imaginary axis (the multipliers leave the unit
  circle away from ±1): a **Hopf** bifurcation, the birth of a periodic orbit
  with the frequency $|\operatorname{Im}\lambda|$, as in the cylinder wake.
- On a branch of periodic orbits a Floquet multiplier crosses +1, −1 (period
  doubling), or a pair leaves the unit circle (torus).

**What the branch must contain.** A fold needs `arclength=True` (§5.1), the
other three need `compute_stability=True`. The critical mode must be among the
computed modes on both sides of the bifurcation: that is what `nmodes` and
`nconv` in `stability_kw` are for. If the number of unstable modes changes and
no mode fits, a warning says so; take more modes or smaller steps. Modes that
are neutral all along the branch, such as the shift of a pattern, are not
reported.

**How the place is found.** Each mode is followed from point to point by its
shape, because its place in the list of growth rates can change. Between the two
points around a change of sign the function adds points, each with Newton and
Arnoldi, until the parameter changes by less than `tol` (10⁻⁴ of its value).
`refine=False` draws a straight line between the two points instead and runs
nothing.

**How the new branch is reached.** `switch_branch` starts from the state of the
bifurcation plus a small step along the critical mode. Newton keeps the size of
this step and finds the parameter together with the state. So it cannot fall
back to the old branch, and you need not know to which side of the parameter the
new branch goes. It returns the first point where the parameter has changed by
1 % (`change`). `amplitude=-1e-3` steps to the other side of the mode, which at
a pitchfork gives the mirrored solution. At a Hopf bifurcation the period is
found as well. Not possible yet: the orbits with a second period that begin on a
branch of periodic orbits.

### 5.3 Example: the roll branch down to the onset

[`continuation_rbc.py`](ecs/continuation_rbc.py) finds the roll at Ra = 2500,
moves it to its mirror-symmetric phase (§6), and follows it with
`symmetry=R`, `dmu = -100`, `ds_max = 0.02`, `compute_stability=True`,
`project_neutral=True`, down to Ra = 1700.

![Roll branch: Nusselt number and leading growth rate against Ra](ecs/continuation_rbc.png)

*Figure 6. (a) Nu along the branch (21 points); the dashed line is a
straight-line fit near the onset. (b) Leading growth rate (shift mode
removed) and $-2\sigma$, $\sigma$ the growth rate of the conduction state
(from `onset_rbc.py`).*

- Near a supercritical pitchfork the roll amplitude grows like
  $\sqrt{\mathrm{Ra} - \mathrm{Ra}_c}$ and $\mathrm{Nu} - 1 \propto$
  amplitude² $\propto \mathrm{Ra} - \mathrm{Ra}_c$. A straight line through
  the points with $\mathrm{Nu} - 1 < 0.06$ gives Ra_c = 1717.9, against
  1718.6 from Arnoldi on the conduction state at the same $H = 16$. Two
  independent routes to the bifurcation agree to 0.04 %.
- The roll is stable, and its least stable mode near the onset decays at
  $-2\sigma$: −0.591 at Ra 1756.6, where $-2\sigma \approx -0.58$, and −0.132
  at Ra 1727, where $-2\sigma \approx -0.13$ (normal form of a pitchfork,
  $\dot A = \sigma A - gA^3$, linearised about $A^2 = \sigma/g$). Above
  Ra ≈ 2200 the leading decay rate is $-9.83 \approx -\pi^2$: the
  horizontally uniform temperature mode $\sin\pi z$, which decays at $\pi^2
  \kappa/H^2$.
- **Below Ra_c the branch lands on the conduction state.** At Ra 1703 and
  1681 Newton converges to Nu = 1.000000, the other branch: natural
  continuation through a pitchfork switches branch silently. The growth rate
  shows it (now $\sigma(\mathrm{Ra}) < 0$ of the conduction state, −0.118
  and −0.288).
- The mass stays exact at every point.

### 5.4 Bifurcation diagram of Rayleigh–Bénard convection

[`rbc_bifurcation.py`](ecs/rbc_bifurcation.py) draws the primary bifurcation
of a layer heated from below, starting from the conduction state: the onset,
the switch to the branch of rolls, and the rolls upward in Ra. It compares
the critical Rayleigh number with linear theory and the Nusselt number of the
rolls with a spectral code (Dedalus), on three grids for one case and two
grids for another.

![Rayleigh–Bénard convection: Nusselt number of the conduction state and of the rolls against Ra for two cases, with the spectral reference, and the grid convergence](ecs/rbc_bifurcation.png)

*Figure 7. (a) Pr = 1, $k = \pi$. (b) Pr = 0.71, $k = 3.117$. Line: Nu of
the rolls from `ecs.continuation` on the finest grid; filled circle: Ra_c;
open circles: Dedalus; squares: Clever & Busse (1974). (c) Relative
difference of Ra_c from linear theory and of Nu at the largest Ra from
Dedalus, against the number of cells across the layer $H$.*

**Cases.** Both lie between no-slip walls ($T = 1$ below, 0 above) and are
periodic in $x$.

| Case | Pr | Box length | $k$ | Ra up to | Grids, cells |
|---|---|---|---|---|---|
| A | 1 | $2H$ | $\pi$ | 5000 | 32 × 16, 64 × 32, 128 × 64 |
| B | 0.71 | $2\pi H/3.117$, rounded to whole cells | 3.1169 | $10^4$ | 127 × 63, 254 × 126 |

Case B has the wavenumber of Clever & Busse (1974).

**Method.**

- *Onset.* Newton on the conduction state at Ra = 1600, 1700, 1800, 1900,
  then Arnoldi (`n=40`, `nconv=4`) for the leading growth rate, without the
  odd–even modes (§4.3). Ra_c is the zero of a parabola through the four
  rates. The flow map is 0.2 diffusive times $H^2/\kappa$ (511 to 22 543
  steps, odd), with $\tau = 0.8$.
- *Branch switching* (§5.2). At $1.05\,\mathrm{Ra}_c$ the script adds 0.1
  times the unstable mode, scaled to a temperature amplitude of 1, to the
  conduction state. Of the two phases of the mode it takes the
  mirror-symmetric one (§6). Newton with `symmetry=R` then converges to the
  roll. The script does this step by hand; `ecs.switch_branch` does it in one
  call.
- *Roll branch.* `ecs.continuation` upward in Ra with `ds_max = 0.05`,
  `symmetry=R`, `compute_stability=True`, `project_neutral=True`.
- *Reference points.* Newton at the Rayleigh numbers of the reference, each
  started from the nearest point of the branch.
- *Limits.* Tolerance $10^{-11}\lVert x\rVert$, Krylov dimension 50, at most
  15 Newton iterations.

**Reference.**

- *Linear theory:* [`rbc_theory.py`](ecs/rbc_theory.py) (§4.7) at the $k$ of
  each box: Ra_c = 1707.92 at $k = \pi$ and 1707.76 at $k = 3.1169$.
- *Dedalus:* [`rbc_bifurcation_dedalus.py`](ecs/rbc_bifurcation_dedalus.py)
  solves the same two cases with Dedalus 3, Fourier modes in $x$ and
  Chebyshev polynomials in $z$, by time stepping until Nu changes by less
  than $10^{-10}$ over 0.5 diffusive times. Its results are in
  [`rbc_bifurcation_reference.csv`](ecs/rbc_bifurcation_reference.csv): 64 ×
  32 modes for every point. At the largest Ra of each case 96 × 48 modes give
  the same Nu to 8 digits, and Nu from the volume average and at the wall
  agree to 8 digits in every row.
- *Clever & Busse (1974)* for case B: Nu at five Rayleigh numbers, as
  tabulated by Fei et al. (2018) and stored in the script (`CLEVER_BUSSE`).
  The values were not read in the paper again.

**Onset against linear theory.**

| Case | $H$ | Ra_c | Linear theory at this $k$ | Difference |
|---|---|---|---|---|
| A | 16 | 1718.39 | 1707.92 | +0.61 % |
| A | 32 | 1710.59 | 1707.92 | +0.16 % |
| A | 64 | 1708.61 | 1707.92 | +0.040 % |
| B | 63 | 1708.32 | 1707.76 | +0.033 % |
| B | 126 | 1707.92 | 1707.76 | +0.010 % |

**Nusselt number against Dedalus, case A (Pr = 1).**

| Ra | Dedalus | $H = 16$ | $H = 32$ | $H = 64$ |
|---|---|---|---|---|
| 1750 | 1.034323 | 1.026208 (−0.78 %) | 1.032290 (−0.20 %) | 1.033816 (−0.049 %) |
| 2000 | 1.212037 | 1.207555 (−0.37 %) | 1.210883 (−0.095 %) | 1.211748 (−0.024 %) |
| 2500 | 1.474455 | 1.474809 (+0.024 %) | 1.474463 (+0.0005 %) | 1.474454 (−0.0001 %) |
| 3000 | 1.663162 | 1.666565 (+0.20 %) | 1.663893 (+0.044 %) | 1.663339 (+0.011 %) |
| 5000 | 2.111714 | 2.120504 (+0.42 %) | 2.113647 (+0.092 %) | 2.112183 (+0.022 %) |

**Nusselt number, case B (Pr = 0.71).**

| Ra | Dedalus | $H = 63$ | $H = 126$ | Clever & Busse |
|---|---|---|---|---|
| 2000 | 1.210510 | 1.210354 (−0.013 %) | 1.210470 (−0.003 %) | 1.212 |
| 2500 | 1.471730 | 1.471870 (+0.010 %) | 1.471763 (+0.002 %) | 1.475 |
| 3000 | 1.660177 | 1.660492 (+0.019 %) | 1.660252 (+0.005 %) | 1.663 |
| 5000 | 2.110260 | 2.110812 (+0.026 %) | 2.110391 (+0.006 %) | 2.116 |
| 10 000 | 2.652502 | 2.652402 (−0.004 %) | 2.652463 (−0.001 %) | 2.661 |

The differences in brackets are from Dedalus.

**Results.**

- *Onset.* On the finest grids Ra_c is 1708.6 against 1707.9 (case A) and
  1707.9 against 1707.8 (case B). The error falls with order 1.97 and 1.96
  between the grids of case A and 1.78 between those of case B.
- *Nusselt number.* On the finest grid of each case Nu differs from Dedalus
  by at most 0.049 % (case A, at Ra 1750) and 0.006 % (case B). The largest
  differences of case A are next to the onset, where Nu − 1 is small and the
  shift of Ra_c counts most.
- *Grid convergence.* The difference of Nu from Dedalus falls with order 1.8
  to 2.2 between grids. The exceptions are the points where it changes sign
  and is very small on every grid: Ra 2500 in case A and Ra $10^4$ in case B
  (order 1.3, at differences of $4\cdot10^{-5}$ and $1.5\cdot10^{-5}$).
- *Clever & Busse.* Their five values lie 0.12 to 0.32 % above Dedalus, and
  by the same amounts above LattiFlow. The two codes agree with each other
  more than ten times more closely than either does with these values.
- *Stability of the rolls.* The leading growth rate (shift mode projected
  out) is negative at every point of the five branches: the rolls are stable
  in this two-dimensional box. It is −1.35 κ/H² at the first point of case A
  and reaches −9.87 at Ra ≈ 2300 on $H = 64$, close to $-\pi^2$ (§5.3). In
  case B it reaches −7.01, close to $-0.71\,\pi^2$.
- *Newton.* The branches have 23 to 39 points, all with relative residuals
  below $10^{-11}$.

**Limits.** The box is two-dimensional and holds one pair of rolls, and
Newton keeps the mirror symmetry. Instabilities that change the wavelength or
are three-dimensional are outside it. The Nusselt reference is our own
Dedalus run, not a published table; the published values of Clever & Busse
are given to four digits.

**Run.**

```bash
python docs/ecs/rbc_bifurcation.py --case A --H 32     # one grid of case A
python docs/ecs/rbc_bifurcation.py --case B --H 63     # one grid of case B
python docs/ecs/rbc_bifurcation.py --plot              # redraw Figure 7 from the CSVs
```

Each run writes `rbc_bifurcation_<case><H>.csv` and its entry of
`rbc_bifurcation.json` next to the script. The Dedalus script needs Dedalus
3, which LattiFlow does not install; its results are stored, so the figure
does not need it.

**Cost.** Seconds that the script wrote into `rbc_bifurcation.json` for the
runs of the figure (the file does not name the device): 288 ($H = 16$), 445 ($H = 32$) and 1245
($H = 64$) for case A; 1025 ($H = 63$) and 10 804 ($H = 126$, 3 h) for
case B. The cost grows fast with $H$ because the flow map of 0.2 diffusive
times has four times the steps on twice the grid.

---

## 6. Symmetries

**Reflection.** `FlowMap.reflect(x, axis)` mirrors a state about the centre
plane of an axis: cell $i \to n - 1 - i$, and each population moves to the
direction with that velocity component reversed (`_mirror()` builds the index
map from the lattice velocities in LattiFlow's order). The mirror applies to
the flow and every scalar. $R^2 = I$, and $R$ commutes with the flow map,
$R F^T = F^T R$, when geometry, boundary conditions and forces are mirror
symmetric (the code checks that the geometry is).

**Shifts.** $S(a)$ of §3.8 commutes with $F^T$ along a periodic axis with a
uniform geometry. An integer shift such as $S(n/2)$ is a discrete symmetry of
the same kind.

**Imposing a symmetry.** With `symmetry=R`, `newton` and `stability` project
$x_0$, the residual and every Krylov vector with $v \to (v + Rv)/2$: they work
in the subspace $Rx = x$ (with `symmetry=lambda v: -R(v)`, in $Rv = -v$, for
antisymmetric modes). This halves the effective dimension, removes the
symmetry-breaking directions (and their neutral modes) from the problem, and
pins a state that could otherwise slide.

**Verifying a symmetry.** `ecs.parity(R, modes)` returns $\operatorname{Re}
\langle v, Rv\rangle/\langle v, v\rangle$ for each mode: +1 symmetric, −1
antisymmetric, in between for a mix.

[`symmetry_rbc.py`](ecs/symmetry_rbc.py) checks all of this on the
convection box ($R$: mirror in $x$), on a state with growing rolls that is
itself not symmetric ($\lVert Rx - x\rVert/\lVert x\rVert = 0.18$):

| Check | Result |
|---|---|
| $\lVert RRx - x\rVert/\lVert x\rVert$ | 0 (exact) |
| $\lVert RF^T(x) - F^T(Rx)\rVert/\lVert x\rVert$ | $5.5\cdot10^{-16}$ |
| $\lVert S(0.37)S(-0.37)x - x\rVert/\lVert x\rVert$ | $2.0\cdot10^{-15}$ |
| $S(3)x$ against `np.roll` by −3 | $1.4\cdot10^{-16}$ |
| $\lVert S(3)F^T(x) - F^T(S(3)x)\rVert/\lVert x\rVert$ | $3.3\cdot10^{-16}$ |

**The double eigenvalue at the onset.** At Ra 1900 the conduction state has
the double growth rate +1.353845. In the full space Arnoldi returns two
vectors of the 2D eigenspace with parities +0.81 and +0.05: arbitrary
combinations. With `symmetry=R` the growth rate is +1.353845 with parity
+1.000; with `-R`, +1.353846 with parity −1.000. The pair is one symmetric
and one antisymmetric roll ($\cos kx$ and $\sin kx$ about the mirror plane).

**The roll and its neutral shift mode.** The roll at Ra 2500 can sit at any
$x$-position; its shift derivative $\partial_s x$ is a neutral mode:
$\lVert DF^T\partial_s x - \partial_s x\rVert/\lVert\partial_s x\rVert =
1.1\cdot10^{-7}$ (the JVP error), parity −1.000. The leading multipliers:

| Arnoldi on | leading multipliers |
|---|---|
| full space | 1.000000, 0.140504, 0.140504 |
| `project_neutral=True` | 0.140504, 0.140504, 0.140229 |
| `symmetry=R` | 0.140504, 0.140504, 0.120726 |

Both ways remove the shift mode and leave the next multiplier unchanged
(growth rate −9.83 κ/H², the $\sin\pi z$ temperature mode).

**Getting a symmetric state.** The roll from Newton sits at an arbitrary
phase ($\lVert Rx - x\rVert/\lVert x\rVert = 0.21$). The script scans
$S(a)x$ for the shift that makes it most symmetric ($a = 6.05$ cells,
asymmetry $8\cdot10^{-4}$ on the scan grid), and Newton with `symmetry=R`
then converges in one iteration to an exactly symmetric roll. **Do not**
symmetrise a guess that is far from symmetric: $(x + Rx)/2$ of a state at an
arbitrary phase is the average of two shifted patterns, and Newton from it
(in the script, from the growing-roll state) converged to a different,
strongly unstable state (leading multiplier 2.97). (Before the fix of §9
its mass also drifted, by −0.47.)

**Finding the symmetries of a state.** `ecs.find_symmetries` does this search
for you. It tries every combination of mirrors, each with the shift that brings
the mirrored state closest to $x$, and the shifts by half a period. It lists
those that change $x$ by less than 10⁻⁶, most exact first:

```python
found = ecs.find_symmetries(fmap, first.x)   # the first rolls of §5.2
print(found)
# for example [Symmetry(mirror x, shift x by 31.8139 cells)]
again = ecs.newton(fmap, first.x, steps, symmetry=found, **newton)
```

The roll stays where it is, and Newton uses the mirror plane of the roll. Each
entry is a function like $R$ above. `symmetry` of `newton`, `stability` and
`continuation` takes one of them or a list, and then all of them are imposed.
Symmetries that change the sign of a scalar (hot and cold exchanged) are not
among them. On a refined grid only shifts by 0 and by half the length are tried.

**Is it a new solution?** Two searches often end in the same solution, once
mirrored or at another place. `ecs.symmetry_distance(fmap, x, y)` moves and
mirrors $y$ until it lies closest to $x$ and returns the distance that is left,
relative to $\lVert x\rVert$: about 0 for a copy.

---

## 7. Validation summary

| Check | Script | Result |
|---|---|---|
| JVP error vs ε (double) | `check_jvp.py` | slopes 1.00 / −0.99, minimum $9\cdot10^{-8}$ at ε = 1e-6, $5\cdot10^{-7}$ at the default 1e-7 |
| JVP in single precision | `check_jvp.py` | best $2\cdot10^{-3}$ (ε = 3e-2); default ε useless (error 260) |
| Newton, roll at Ra 2500 | `newton_roll.py` | 3 iterations, $\log r_{k+1}/\log r_k$ = 1.91, 2.09; final $6\cdot10^{-14}$; Nu 1.474809 vs time stepping 1.474807 |
| Onset Ra_c, $H = 16$ / 32 | `onset_rbc.py` | 1718.6 / 1710.7 vs theory 1707.92 (+0.62 % / +0.16 %, second order) |
| Arnoldi vs time stepping | `onset_rbc.py` | growth rates equal to $8\cdot10^{-8}$ (Ra 1500), $7\cdot10^{-7}$ (Ra 1900) |
| T independence | `onset_rbc.py` | λ = 1.353846, 1.353845, 1.353845 for T = 255, 511, 1023 |
| Ra_c from the roll branch | `continuation_rbc.py` | 1717.9 vs 1718.6 (Arnoldi, same grid) |
| Rayleigh–Bénard onset, Pr 1, $k = \pi$, $H = 16$ / 32 / 64 | `rbc_bifurcation.py` | Ra_c 1718.39 / 1710.59 / 1708.61 vs linear theory 1707.92 (+0.61 % / +0.16 % / +0.040 %, second order) |
| Rayleigh–Bénard onset, Pr 0.71, $k = 3.117$, $H = 63$ / 126 | `rbc_bifurcation.py` | Ra_c 1708.32 / 1707.92 vs linear theory 1707.76 (+0.033 % / +0.010 %) |
| The same onset with `ecs.bifurcations`, Pr 1, $H = 16$ | `find_bifurcations.py` | Ra_c 1718.37 vs 1718.39 in §5.4 |
| Roll branch from the onset, Nu vs Dedalus (§5.4) | `rbc_bifurcation.py` | finest grids: within 0.049 % (Pr 1, Ra 1750 to 5000) and 0.006 % (Pr 0.71, Ra 2000 to $10^4$); about second order |
| Symmetries | `symmetry_rbc.py` | $RF = FR$ to $6\cdot10^{-16}$; parities ±1.000; shift mode removed |
| Cylinder wake, Hopf ($D = 8$) | `hopf_cylinder.py` | Re_c = 44.8, St = 0.114 (literature ≈ 46–47, 0.12–0.14, from memory) |
| Arnoldi vs time stepping, cylinder Re 60 | `hopf_cylinder.py` | growth equal to $6\cdot10^{-6}$, frequency to $1.4\cdot10^{-5}$ U/D |
| Aliasing, cylinder Re 60 | `hopf_cylinder.py` | T = 6 D/U folds 0.7268 to 0.3182 = 2π/T − 0.7268 |
| Unstable wake Re 100 vs nekecs | `examples/ecs_cylinder.py --diameter 20` | λ = 0.1242 ± 0.7311i vs 0.1270 ± 0.7407i U/D |
| Unstable wake Re 100, two levels vs uniform | `examples/ecs_cylinder.py --diameter 32 --refine 1` | drag, recirculation length and λ equal to 0.02 %, 29 % of the cells |
| Shedding orbit Re 100 vs nekecs | `examples/ecs_cylinder_orbit.py --diameter 20` | period 5.9995 vs 5.9842 D/U |
| Hopf point, cylinder ($D = 20$) | `cylinder_branches.py` | Re_c = 45.74, St_c = 0.1182 vs nekecs 46.05, 0.1191 (−0.7 %, −0.8 %) |
| Shedding-orbit branch Re 48–95 | `cylinder_branches.py` | 12 orbits, St 1.4–1.7 % above Williamson's fit |
| Both branches on two levels vs uniform (§4.8) | `cylinder_branches.py --refine 1` | with the same outlet: λ at Re 40 to 48 equal to 0.0001 U/D, periods at Re 48 to 56 to 0.01 % |
| Both branches on two levels vs nekecs, outlet `pressure_extrapolated` | same | Re_c = 45.87 vs 46.05; periods at Re 48 to 100 within 0.36 % |
| Floquet multipliers of that orbit | same | **open**: not yet matching nekecs (§10) |

The unit tests in `python/tests/test_ecs.py` cover GMRES and the hookstep on
small linear systems, Arnoldi on maps with known eigenvalues, the fractional
flow map and periodic orbits, travelling waves and relative periodic orbits,
and continuation ([algorithms/ecs.md](algorithms/ecs.md)).

---

## 8. Usage

The ECS layer is Python only (numpy, scipy; CuPy optional). It works with any
`lattiflow.Solver`, uniform or refined (§2.6); in C++ the same hooks exist (`populations()`,
`set_populations()`, `run()`), but there is no C++ ECS layer.

```python
import numpy as np
import lattiflow as lf
from lattiflow import ecs

sim = ...                                   # any Solver, precision="double"
steps = 511                                 # flow-map time T: odd
fmap = ecs.FlowMap(sim)                     # state = populations at the active cells
x0 = fmap.state()                           # e.g. after some time stepping
nx0 = np.linalg.norm(x0)

# equilibrium
eq = ecs.newton(fmap, x0, steps, tol=1e-11 * nx0, krylov_dim=40, krylov_dim_min=5)
print(eq.success, fmap.mass(eq.x) - fmap.mass(x0))             # mass change: should be ~0

# stability: growth rates per time step, most unstable first
st = ecs.stability(fmap, eq.x, steps, n=60, tol=1e-6, nconv=4, nmodes=4)
odd = np.abs(np.abs(np.angle(st.multiplier)) - np.pi) < 1e-3    # left-over odd-even modes
print(st.growth_rate[~odd][:4], st.residual[~odd][:4])
print(ecs.density_fraction(fmap, eq.x, st.modes))               # ~0.5: sound, ~0: vortical

# continuation in a parameter
def set_ra(ra):
    sim.gravity = (0.0, -ra * nu * kappa / H**3)
branch = ecs.continuation(fmap, set_ra, eq.x, 2500.0, -100.0, steps, n_points=20,
                          compute_stability=True, project_neutral=True,
                          tol=1e-11 * nx0, krylov_dim=40, krylov_dim_min=5)

# bifurcations along it, and the first point of the branch that begins there
for b in ecs.bifurcations(branch):
    print(b.kind, b.mu)
p = ecs.switch_branch(fmap, set_ra, b, tol=1e-11 * nx0, krylov_dim=40)

# periodic orbit (period guess T0 in steps, real) and its Floquet multipliers
po = ecs.newton(fmap, x_on_orbit, T0, search_period=True, tol=1e-9 * nx0)
fl = ecs.stability(fmap, po.x, po.period, project_neutral=True)

# travelling wave along x; mirror symmetry
tw = ecs.newton(fmap, x0, steps, search_shift=0, shift=a0)
R = lambda v: fmap.reflect(v, 0)
sym = ecs.newton(fmap, x_symmetric, steps, symmetry=R)
print(ecs.parity(R, st.modes))
print(ecs.find_symmetries(fmap, sym.x))           # mirrors and shifts, for symmetry=
print(ecs.symmetry_distance(fmap, eq.x, sym.x))   # about 0: the same solution
```

To look at a result, load it into the solver and use the usual outputs:
`fmap.set_state(eq.x); u = sim.velocity()`. A mode is a direction in
population space; its velocity field is $(\mathbf u(x^* + \alpha m) -
\mathbf u(x^*))/\alpha$ for small $\alpha$ (as `examples/ecs_cylinder.py`
does). The velocity includes half the force, so set the parameter of that
point first (`set_ra(p.mu)`) when you inspect a branch point.

---

## 9. Pitfalls and debugging

**Choosing T**

- **T even.** Fixed points are not unique (§2.4). Use `int(...) | 1`.
- **T too short.** Many modes have $e^{\sigma T} \approx 1$: GMRES needs
  many vectors and stagnates; the hookstep is then limited by the trust
  region. Lengthen T.
- **T too long.** Unstable modes grow by $e^{\sigma T}$: the residual becomes
  strongly nonlinear, steps are cut, Newton may wander to another solution.
  Each flow map also costs more. For orbits the period is fixed; use a better
  initial guess instead.
- **Aliasing.** Frequencies above $\pi/T$ are folded (§4.3): pick $T$ with
  $\omega T < \pi$, and compare two values of $T$.

**Precision and the JVP**

- **Single precision.** The JVP with the default ε is noise (Figure 1, error
  260). Even with the best ε the error is $2\cdot10^{-3}$. Use
  `precision="double"`.
- **ε.** The default $10^{-7}$ suits double-precision states of norm
  $1$–$10^3$. For much larger states (fine 3D grids) the optimum grows like
  $\sqrt{\lVert x\rVert}$; repeat `check_jvp.py`'s scan on your state if
  Newton stalls at a residual far above round-off.

**The physics of the lattice**

- **Compressibility and sound.** Sound modes and ghost modes are part of
  the spectrum (§4.6). Identify them with `density_fraction`; lower the Mach
  number (smaller U in lattice units) to separate them from the vortical
  modes in time scale. They are not instabilities of the incompressible flow.
- **τ near ½.** The ghost-mode factor $1 - 1/\tau$ approaches −1: odd–even
  modes decay slowly, Newton needs more Krylov vectors, and Arnoldi lists
  many Ritz values at $\arg\mu = \pi$. Time stepping itself may become
  unstable (`examples/ecs_cylinder_orbit.py` at Re 100 with $D = 8$ has
  $\tau = 0.524$ and blows up during the warm-up). Raise the resolution
  rather than lowering τ.
- **State choice.** The state is the populations, so a "steady" macroscopic
  field with relaxing ghost moments is not yet a fixed point (§2.1). A guess
  made with `set_fields` is fine; a guess interpolated from another grid
  should be time-stepped a few dozen steps first so the non-equilibrium part
  is consistent.
- **Diagnostics need the right force.** `velocity()` subtracts $\mathbf F/2$
  with the force that belongs to the stored populations: that of the last
  step, or after `set_state` / `set_populations` the force set at that call.
  (Before December 2026 it used the force set *now*: after a continuation in
  Ra the solver held the last Ra's gravity, and Nu of the Ra 2500 roll came
  out 1.487 instead of 1.4748.) So call `set_param(p.mu)` before
  `set_state(p.x)` when evaluating a point, as the continuation does.

**Cost**

- **Per Newton step:** (Krylov vectors + 1) flow maps for GMRES, plus one per
  trust-region trial, each $T$ steps, plus two device–host copies of the state
  per flow map. With `krylov_dim_min=20` (the default) every step costs at
  least 21 flow maps even if 5 would do (§3.6); lower it for small or strongly
  damped problems.
- **Memory:** `krylov_dim + 1` (Newton) or `n + 1` (Arnoldi) state vectors:
  5.1 GB and 6.7 GB at $N = 10.4$ million ([algorithms/ecs.md](algorithms/ecs.md)).
- **Hookstep on the host:** SLSQP with $k$ unknowns after every GMRES step:
  negligible for $k \le 100$.

**Debugging Newton**

- **Newton changed the mass in a closed domain** (fixed; kept here because
  the mechanism matters for any constrained Krylov solver). Check
  `fmap.mass(res.x) - fmap.mass(x0)`. In `newton_roll.py` the defaults
  changed $M = 512$ by +0.21 before the fix. Cause: when $DF^T$ is strongly contracting,
  $A = DF^T - I \approx -I$, and each new Krylov vector is the small
  remainder after orthogonalisation, divided by $h_{k+1,k} \ll 1$. The
  round-off left by the mass projection ($10^{-16}$) is divided too, and grows
  at every step: the sum of the flow entries of the Krylov vectors grew from
  $10^{-16}$ to order 30 within 13 steps. The mass direction is in the null
  space of the projected Jacobian, so the hookstep's least-squares problem
  does not see it and $w$ picks it up freely. The fix: GMRES and Arnoldi
  apply the mass/symmetry projection to each new Krylov vector before
  normalising it (`gmres_hookstep(..., project=)` in `ecs.py`); the drift is
  now $6\cdot10^{-14}$. If you write your own Krylov loop on a constrained
  space, do the same.
- **Converged to the wrong state.** Newton finds the nearest equilibrium:
  the conduction state from a weak roll (§3.6), a strongly unstable state
  from a symmetrised guess (§6), the other branch past a pitchfork (§5.3).
  Check Nu, the flow field and the stability.
- **Residual stalls at $10^{-10}$–$10^{-11}$.** JVP error (single precision,
  ε far from optimal) or a residual floor set by round-off (unstable states
  with long T amplify round-off by $e^{\sigma T}$). Use relative tolerances
  near $10^{-11}$, not $10^{-14}$.
- **Trust radius at its minimum, no progress.** The guess is outside the
  basin. Time step closer to the state, reduce T, or improve the guess.
- **Turn on logging** to see every GMRES and trust-region step:
  `logging.basicConfig(level=logging.INFO)` (Newton and trust region) or
  `DEBUG` (each GMRES / Arnoldi step).

**Debugging Arnoldi**

- **Neutral modes on top.** μ = 1: shifts or the orbit direction
  (`project_neutral=True`), mass (check `fmap.closed`). $\arg\mu = \pi$:
  odd–even modes (§4.3).
- **Large Ritz residuals.** Raise `n`, lengthen $T$, or warm-start with
  `guess=` from a nearby parameter.
- **Eigenvalue changes with T.** Aliasing (if Im λ jumps) or a JVP problem.
- **Validate once against time stepping**, as `onset_rbc.py` and
  `hopf_cylinder.py` do: perturb along the mode and fit.

---

## 10. Where the code differs from the literature, and open items

- **Continuation is natural-parameter with a secant predictor** by default:
  the corrector keeps μ fixed, so folds stop the branch unless
  `arclength=True` is given (§5.1), and past a pitchfork Newton may land on
  the other branch (§5.3). The last point may lie beyond `mu_end`.
- **Bifurcations** are found only if the critical mode is among the computed
  ones, and the orbits with a second period that begin on a branch of periodic
  orbits cannot be followed (§5.2).
- **Odd–even filter** (fixed after this guide was written). `drop_odd_even`
  used $|\operatorname{Im}\mu| \le 10^{-10}|\mu|$; Arnoldi returns double
  multipliers −1 as $-1 \pm i\delta$ with $\delta$ up to $\sim 10^{-7}$, which
  passed (§4.3). It now drops $\mu$ with $|\arg\mu - \pi| \lesssim 10^{-6}$.
  The scripts keep their own wider test ($10^{-3}$) as a second guard; a wide
  test can also remove a genuine mode aliased to π/T, so check those by hand.
- **Mass drift in Newton** (fixed after this guide was written). In closed
  domains with strongly contracting flow maps the Krylov vectors were not
  re-projected after the division by $h_{k+1,k}$, so the mass component of
  round-off grew: +0.21 in $M = 512$ with the defaults. GMRES and Arnoldi now
  apply the constraint projection to every new basis vector; the same run
  keeps the mass to $6\times10^{-14}$.
- **Trust radius.** `trust_radius_max` defaults to the initial radius, so the
  radius never grows beyond 1.0 unless you raise it.
- **Arnoldi without restarts** (unlike ARPACK): memory grows with `n`.
- **Floquet multipliers of the cylinder orbit (open).** For the shedding
  orbit at Re 100 and $D = 20$ the period matches nekecs to 0.26 %, but the
  Floquet multipliers do not yet match nekecs. Sound modes with
  $|\mu| \approx 0.87$–0.9 lie above the physical multipliers, and Arnoldi
  finds them first; the physical multipliers below them are not yet
  resolved ([points to know](workflows/ecs-usage.md)). A sponge layer (`set_sponge`) that
  absorbs the sound at the boundaries has not been tried on this orbit.

---

## 11. References

Checked against OpenAlex (title, first author, year) with a reference-lookup
tool; volume and page numbers were not checked by the tool. Entries marked
"(from memory, unverified)" were not checked.

- Arnoldi W. E. (1951) The principle of minimized iterations in the solution
  of the matrix eigenvalue problem. *Quart. Appl. Math.* 9, 17–29.
- Barkley D. & Henderson R. D. (1996) Three-dimensional Floquet stability
  analysis of the wake of a circular cylinder. *J. Fluid Mech.* 322, 215–241.
- Chandrasekhar S. (1961) *Hydrodynamic and Hydromagnetic Stability.* Oxford
  University Press. (Ra_c = 1707.76 for rigid walls, reproduced by
  `rbc_theory.py`.)
- Dennis J. E. & Schnabel R. B. (1996) *Numerical Methods for Unconstrained
  Optimization and Nonlinear Equations.* SIAM.
- Gibson J. F., Halcrow J. & Cvitanović P. (2008) Visualizing the geometry of
  state space in plane Couette flow. *J. Fluid Mech.* 611, 107–130.
- Jackson C. P. (1987) A finite-element study of the onset of vortex shedding
  in flow past variously shaped bodies. *J. Fluid Mech.* 182, 23–45.
- Kawahara G., Uhlmann M. & van Veen L. (2012) The significance of simple
  invariant solutions in turbulent flows. *Annu. Rev. Fluid Mech.* 44, 203–225.
- Keller H. B. (1977) Numerical solution of bifurcation and nonlinear
  eigenvalue problems. In *Applications of Bifurcation Theory* (ed. P. H.
  Rabinowitz), 359–384. Academic Press.
- Knoll D. A. & Keyes D. E. (2004) Jacobian-free Newton–Krylov methods: a
  survey of approaches and applications. *J. Comput. Phys.* 193, 357–397.
- Krüger T., Kusumaatmaja H., Kuzmin A., Shardt O., Silva G. & Viggen E. M.
  (2017) *The Lattice Boltzmann Method: Principles and Practice.* Springer.
- Lallemand P. & Luo L.-S. (2000) Theory of the lattice Boltzmann method:
  dispersion, dissipation, isotropy, Galilean invariance, and stability.
  *Phys. Rev. E* 61, 6546–6562.
- Lorenz E. N. (1963) Deterministic nonperiodic flow. *J. Atmos. Sci.* 20,
  130–141.
- Provansal M., Mathis C. & Boyer L. (1987) Bénard–von Kármán instability:
  transient and forced regimes. *J. Fluid Mech.* 182, 1–22.
- Saad Y. (2011) *Numerical Methods for Large Eigenvalue Problems*, 2nd ed.
  SIAM. (from memory, unverified)
- Saad Y. & Schultz M. H. (1986) GMRES: a generalized minimal residual
  algorithm for solving nonsymmetric linear systems. *SIAM J. Sci. Stat.
  Comput.* 7, 856–869.
- Sánchez J., Net M., García-Archilla B. & Simó C. (2004) Newton–Krylov
  continuation of periodic orbits for Navier–Stokes flows. *J. Comput. Phys.*
  201, 13–33.
- Sterling J. D. & Chen S. (1996) Stability analysis of lattice Boltzmann
  methods. *J. Comput. Phys.* 123, 196–206.
- Trefethen L. N. (2000) *Spectral Methods in MATLAB.* SIAM.
- Tuckerman L. S. & Barkley D. (2000) Bifurcation analysis for timesteppers.
  In *Numerical Methods for Bifurcation Problems and Large-Scale Dynamical
  Systems* (ed. E. Doedel & L. S. Tuckerman), 453–466. Springer.
- Viswanath D. (2007) Recurrent motions within plane Couette turbulence.
  *J. Fluid Mech.* 580, 339–358.
- Waleffe F. (1998) Three-dimensional coherent states in plane shear flows.
  *Phys. Rev. Lett.* 81, 4140–4143.
- Williamson C. H. K. (1988) Defining a universal and continuous
  Strouhal–Reynolds number relationship for the laminar vortex shedding of a
  circular cylinder. *Phys. Fluids* 31, 2742–2744. (The fit
  St = −3.3265/Re + 0.1816 + 1.6·10⁻⁴ Re of Figure 5, as nekecs plots it;
  the formula itself was not checked against the paper.)

Software: DECS (github.com/duc-nguyen1410/decs), whose `ecs_core` this layer
ports; nekecs (github.com/duc-nguyen1410/nekecs), the spectral-element
reference for the cylinder.

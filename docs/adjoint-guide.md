# Tutorial: the discrete adjoint of the lattice Boltzmann method

This guide teaches how to compute **gradients of an LBM simulation with respect
to many parameters at once**, the basis of shape and topology optimization,
flow control and parameter identification. It derives the discrete adjoint
step by step for BGK, streaming, bounce-back and porous forcing. A short
runnable program, [`docs/adjoint/adjoint_demo.py`](adjoint/adjoint_demo.py),
implements every formula and checks the result against finite differences
and the complex-step derivative.

> **Status.** LattiFlow has a discrete adjoint for the uniform `Solver`
> (roadmap Wave F, steps 1–4): a Brinkman design field, the steady adjoint
> with gradients for several objectives, a topology optimization driver, and
> the unsteady adjoint with checkpointing (time-averaged objectives, the
> vector-Jacobian product of the flow map). The steady adjoint also covers
> scalars with buoyancy (§14) and shape sensitivities (§15). §12 and §13 show how to use them; [algorithms/adjoint.md](algorithms/adjoint.md)
> explains the kernels. The demo below is a stand-alone NumPy code (D2Q9,
> about 150 lines) that teaches the method; its model (collide then stream,
> a velocity-shift drag) differs in detail from LattiFlow's.

```bash
python docs/adjoint/adjoint_demo.py      # needs numpy and matplotlib; about 3 s
```

**Contents**

1. [Why adjoints](#1-why-adjoints)
2. [LBM as a discrete map](#2-lbm-as-a-discrete-map)
3. [The adjoint equations](#3-the-adjoint-equations)
4. [The adjoint of each LBM step](#4-the-adjoint-of-each-lbm-step)
5. [Worked example: sensitivity of the flow rate to porosity](#5-worked-example-sensitivity-of-the-flow-rate-to-porosity)
6. [How to check an adjoint](#6-how-to-check-an-adjoint)
7. [Memory: storing or recomputing the forward states](#7-memory-storing-or-recomputing-the-forward-states)
8. [Steady problems](#8-steady-problems)
9. [Using the gradient: topology optimization](#9-using-the-gradient-topology-optimization)
10. [Pitfalls](#10-pitfalls)
11. [Discrete vs continuous adjoint, and automatic differentiation](#11-discrete-vs-continuous-adjoint-and-automatic-differentiation)
12. [How to use it in LattiFlow](#12-how-to-use-it-in-lattiflow)
13. [Unsteady adjoint and checkpointing](#13-unsteady-adjoint-and-checkpointing)
14. [Scalars, buoyancy and heat-transfer optimization](#14-scalars-buoyancy-and-heat-transfer-optimization)
15. [Shape sensitivities](#15-shape-sensitivities)
16. [References](#16-references)

---

## 1. Why adjoints

Suppose a simulation depends on parameters $p = (p_1, \dots, p_P)$: the
porosity of every cell, the shape of a body, a wall velocity profile. We want
the gradient $dJ/dp$ of one scalar result $J$, such as drag, pressure drop,
flow rate or mixing.

```{image} pictures/adjoint_cost.png
:alt: Left, finite differences: in each run one cell of a channel is changed, and the run gives the number of this cell only. Right, the adjoint: one run forward through the flow to the result J, one run backward, and every cell has its number
:width: 100%
:target: _images/adjoint_cost.png
```

*An example: $J$ is the flow rate of a channel, and the parameters are the drag of each cell. A dark cell changes
$J$ much, a light one little. Both ways lead to the same numbers, and §6 uses that as a check. Click the picture
to enlarge it.*

| Method | Cost of the full gradient |
|---|---|
| Finite differences | $P + 1$ (or $2P$) simulations |
| Forward (tangent) sensitivities | $P$ linearized simulations |
| **Adjoint** | **one** forward simulation + **one** backward (adjoint) simulation |

For topology optimization on a $256^3$ grid, $P \approx 1.7 \times 10^7$,
one parameter per cell. Finite differences are hopeless there, while the adjoint
costs about two to three simulations, **whatever $P$ is**. The price is memory
(§7) and the work of deriving and coding the adjoint (§4).

## 2. LBM as a discrete map

One LBM time step maps the populations $f^n$ (all $Q$ populations at all
cells, a vector of length $Q N_\text{cells}$) to $f^{n+1}$:

$$
f^{n+1} = \Phi(f^n, p) = \mathcal{S}\big(\mathcal{C}(f^n, p)\big),
$$

with $\mathcal{C}$ the collision (local, nonlinear, cell by cell) and
$\mathcal{S}$ the streaming (linear, moves values between cells). Boundary
conditions are part of $\mathcal{S}$ (bounce-back) or $\mathcal{C}$ (forcing,
porous drag). The objective may depend on every step:

$$
J = \sum_{n=0}^{N} j_n(f^n, p) ,
$$

for example $j_N$ only (a final value), or $j_n = \frac{1}{N}\,\mathrm{drag}(f^n)$ (a time
average).

The **discrete** adjoint differentiates exactly this map, the code as it
runs, rather than the Navier–Stokes equations it approximates. Its gradient
is therefore the exact gradient of what the solver computes, to round-off.
That is what the checks in §6 test.

## 3. The adjoint equations

Define the **adjoint populations** as the sensitivity of $J$ to the state:

$$
\lambda^n = \frac{dJ}{df^n} \qquad (\text{same shape as } f^n).
$$

$\lambda^n_i(\mathbf{x})$ answers: *if I add a tiny amount of population $i$
at cell $\mathbf{x}$ at step $n$, how much does $J$ change?* The chain rule
through $f^{n+1} = \Phi(f^n)$ gives a recursion that runs **backwards in
time**:

$$
\boxed{\;\lambda^N = \frac{\partial j_N}{\partial f^N}, \qquad
\lambda^n = \frac{\partial j_n}{\partial f^n} + \Big(\frac{\partial \Phi}{\partial f}(f^n)\Big)^{\!T} \lambda^{n+1}
\quad (n = N-1, \dots, 0)\;}
$$

and the gradient collects the direct dependence of every step on $p$:

$$
\boxed{\;\frac{dJ}{dp} = \sum_n \frac{\partial j_n}{\partial p}
 + \sum_{n=0}^{N-1} \Big(\frac{\partial \Phi}{\partial p}(f^n)\Big)^{\!T} \lambda^{n+1}\;}
$$

**Why this is cheap:** the products with $(\partial \Phi/\partial f)^T$ and
$(\partial \Phi/\partial p)^T$ are never formed as matrices. Each is a
*kernel* that acts on $\lambda$ with the same locality and cost as one LBM
step (§4).

The same equations come from a Lagrangian
$\mathcal{L} = J - \sum_n (\lambda^{n+1})^T (f^{n+1} - \Phi(f^n, p))$:
setting $\partial \mathcal{L}/\partial f^n = 0$ gives the recursion, and
$\partial\mathcal{L}/\partial p$ gives the gradient. The $\lambda$ are its
Lagrange multipliers.

The recursion needs $f^n$ (the Jacobians are evaluated at the forward state),
but the forward run produces $f^n$ in the order $0 \to N$, while the adjoint
consumes them in the order $N \to 0$. This reversal is the main practical
difficulty (§7).

## 4. The adjoint of each LBM step

Because $\Phi = \mathcal{S}\circ\mathcal{C}$, the transposed Jacobian is the
product in reverse order, with each factor transposed:

$$
\Big(\frac{\partial \Phi}{\partial f}\Big)^T \lambda
= \Big(\frac{\partial \mathcal{C}}{\partial f}\Big)^T \big(\mathcal{S}^T \lambda\big).
$$

So one adjoint step is: **adjoint streaming, then adjoint collision**, the
reverse of the forward order.

### 4.1 Streaming → streaming backwards

Pull streaming sets $f_i(\mathbf{x}) \leftarrow f^*_i(\mathbf{x} - \mathbf{c}_i)$.
Every post-collision value goes to exactly one place, so $\mathcal{S}$ is a
**permutation matrix**, and the transpose of a permutation is its inverse:

$$
(\mathcal{S}^T \lambda)_i(\mathbf{x}) = \lambda_i(\mathbf{x} + \mathbf{c}_i).
$$

The adjoint populations travel **against** their lattice velocities, and
information flows backwards. In code it is the same kernel with
$\mathbf{c}_i \to -\mathbf{c}_i$.

### 4.2 Bounce-back → bounce-back

Half-way bounce-back sends $f^*_{\bar\imath}(\mathbf{x})$ (the population
moving into the wall) back as $f_i(\mathbf{x})$, with $\bar\imath$ the opposite
direction. It is still part of the permutation, so its transpose sends
$\lambda_i(\mathbf{x})$ back to $\lambda_{\bar\imath}(\mathbf{x})$: **the adjoint of
bounce-back is bounce-back**. Periodic boundaries map to periodic boundaries.

The demo builds the streaming step, walls included, as a single index array
`SRC` (`f_new = f_post[SRC]`). Its transpose is then a scatter,
`np.add.at(out, SRC, lam)`, with no special cases.

A moving wall adds a term that depends on the density, and an equilibrium or
pressure boundary is nonlinear. Their adjoints are no longer pure
permutations, but they are still local and cheap. Each new boundary needs its
own adjoint, and a dot-product test (§6).

### 4.3 BGK collision → a local "adjoint collision"

BGK with relaxation rate $\omega = 1/\tau$:

$$
\mathcal{C}_i(f) = f_i - \omega\big(f_i - f^\text{eq}_i(\rho, \mathbf{M})\big),
\qquad
f^\text{eq}_i = w_i\Big(\rho + 3\,\mathbf{c}_i\cdot\mathbf{M} + \tfrac{9}{2}\frac{(\mathbf{c}_i\cdot\mathbf{M})^2}{\rho} - \tfrac{3}{2}\frac{|\mathbf{M}|^2}{\rho}\Big),
$$

written with the density $\rho = \sum_j f_j$ and the momentum $\mathbf{M}$
($= \sum_j f_j \mathbf{c}_j$ for plain BGK; with forcing or damping, see §4.4).
The collision mixes only the $Q$ populations of one cell, so its Jacobian is a
$Q \times Q$ block per cell:

$$
\frac{\partial \mathcal{C}_i}{\partial f_j} = (1-\omega)\,\delta_{ij} + \omega\Big(A_i + \mathbf{B}_i\cdot\frac{\partial \mathbf{M}}{\partial f_j}\Big),
$$

$$
A_i = \frac{\partial f_i^\text{eq}}{\partial \rho} = w_i\big(1 - \tfrac{9}{2}(\mathbf{c}_i\cdot\mathbf{u})^2 + \tfrac{3}{2}|\mathbf{u}|^2\big),
\qquad
\mathbf{B}_i = \frac{\partial f_i^\text{eq}}{\partial \mathbf{M}} = w_i\big(3\mathbf{c}_i + 9(\mathbf{c}_i\cdot\mathbf{u})\,\mathbf{c}_i - 3\mathbf{u}\big),
$$

with $\mathbf{u} = \mathbf{M}/\rho$. Applying the transpose to $\mu = \mathcal{S}^T\lambda$:

$$
\Big(\big(\tfrac{\partial\mathcal{C}}{\partial f}\big)^T\mu\Big)_j
= (1-\omega)\,\mu_j + \omega\Big(a + \mathbf{b}\cdot\frac{\partial \mathbf{M}}{\partial f_j}\Big),
\qquad a = \sum_i \mu_i A_i,\;\; \mathbf{b} = \sum_i \mu_i \mathbf{B}_i
$$

For plain BGK, $\partial\mathbf{M}/\partial f_j = \mathbf{c}_j$, and this reads
$(1-\omega)\mu_j + \omega(a + \mathbf{b}\cdot\mathbf{c}_j)$. That is a BGK
relaxation of $\mu$ towards an **"adjoint equilibrium"** $a + \mathbf{b}\cdot\mathbf{c}_j$,
built from two **adjoint moments**, the scalar $a$ and the vector $\mathbf{b}$.
Its cost is about that of a forward collision. It needs the forward
$\rho$ and $\mathbf{u}$ of the same cell and step.

**TRT and MRT.** The collision is linear in $f - f^\text{eq}$ through a fixed
matrix, $\mathcal{C}(f) = f - M^{-1} S M (f - f^\text{eq})$. Its transpose is
$\mu - \big(I - \partial f^\text{eq}/\partial f\big)^T M^T S M^{-T}\mu$, still
local, with the same $A_i$ and $\mathbf{B}_i$. For TRT, the even and odd parts
keep their own rates.

### 4.4 Forcing and porous damping: where the parameters enter

The demo drives the flow with a body force $\mathbf{g}$, through a velocity
shift, and damps it with a Brinkman-type porosity field
$\alpha(\mathbf{x}) \in [0, 1]$, the design parameter:

$$
\mathbf{M} = (1-\alpha)\sum_j f_j\mathbf{c}_j + \frac{\rho\,\mathbf{g}}{\omega},
\qquad
\frac{\partial \mathbf{M}}{\partial f_j} = (1-\alpha)\,\mathbf{c}_j + \frac{\mathbf{g}}{\omega}.
$$

$\alpha = 0$ is free fluid, and $\alpha \to 1$ stops the flow (a solid). The
parameter derivative is local as well:

$$
\frac{\partial\mathcal{C}_i}{\partial\alpha(\mathbf{x})} = \omega\,\mathbf{B}_i\cdot\frac{\partial \mathbf{M}}{\partial\alpha} = -\omega\,\mathbf{B}_i\cdot\mathbf{m},
\qquad \mathbf{m} = \sum_j f_j\mathbf{c}_j,
$$

so the gradient contribution of step $n$ at cell $\mathbf{x}$ is
$-\omega\, \mathbf{b}\cdot\mathbf{m}$, using that cell's adjoint moment
$\mathbf{b}$ and forward momentum $\mathbf{m}$. This "gray" porosity
formulation is the LBM counterpart of the Borrvall–Petersson model for
Stokes flow, and Pingen et al. (2007) use the same idea with partial
bounce-back. It makes the geometry a smooth field, so it can be
differentiated (see §10).

### 4.5 The objective: where the adjoint starts

$\lambda^N = \partial j_N/\partial f^N$. For the flow rate
$J = \sum_\mathbf{x} \sum_i f_i^N c_{ix}$, it is $\lambda_i^N(\mathbf{x}) = c_{ix}$
at every fluid cell. For a drag (momentum exchange on a wall), it is nonzero
only on the links that cross the wall. For a time average, each step adds its
own $\partial j_n/\partial f^n$ as the adjoint passes it.

### 4.6 One adjoint step, in code

The backward loop of the demo is the whole algorithm:

```python
lam = dJ_df_N                                  # 4.5
grad = 0
for f in reversed(states):                     # stored forward states f^{N-1} ... f^0
    mu = stream_T(lam)                         # 4.1 + 4.2: stream backwards
    lam, dalpha = collide_T(f, alpha, mu)      # 4.3 + 4.4: local, uses f's rho and u
    grad += dalpha                             # 4.4: dJ/dalpha, all cells at once
```

## 5. Worked example: sensitivity of the flow rate to porosity

[`adjoint_demo.py`](adjoint/adjoint_demo.py) sets up:
- a D2Q9 channel of 32 × 16 fluid cells, periodic in $x$, with bounce-back
  walls at the bottom and top;
- $\tau = 0.8$, a body force $g_x = 10^{-5}$, starting from rest;
- a porous block with $\alpha = 0.2$ in the middle; elsewhere $\alpha = 0$.

The objective is the flow rate $J = \sum \rho u_x$ after $N = 400$ steps. One
forward and one adjoint run give $\partial J/\partial\alpha$ at all 512 cells.
Output (2026-12-12):

```
dot-product test, streaming:        rel. error 6.0e-16
dot-product test, collision Jacobian: rel. error 4.1e-11
J = 2.564127e-01 (flow rate after 400 steps)
 cell     adjoint dJ/dalpha     finite diff. (rel.)  complex step (rel.)
(15, 8)   -2.541906930277e-03   3.2e-07              1.9e-14
(12, 5)   -2.328569761402e-02   4.5e-08              1.5e-14
( 2, 0)   -9.481263618154e-04   8.6e-07              9.5e-15
(25,15)   -1.398228440853e-03   9.1e-07              9.4e-14
(19,10)   -2.328449605465e-02   2.5e-08              5.7e-15
random v  -6.519009625340e-01   2.4e-08              1.3e-14
PASS
```

The adjoint gradient agrees with the complex-step derivative to $10^{-14}$,
which is round-off. That is what "exact discrete gradient" means. Finite
differences agree only to about $10^{-7}$, their own truncation and
cancellation error.

![dJ/dalpha](adjoint/sensitivity.png)

**Reading the map.** Every value is negative: more damping anywhere lowers
the flow rate. The sensitivity is largest (most negative) in the fast gaps
above and below the block, where the diverted flow is fastest. It is small
next to the walls (slow fluid) and inside the block (already damped). A
gradient-based optimizer that maximizes $J$ under a volume constraint on
$\alpha$ would remove material where $|\partial J/\partial\alpha|$ is largest
and add it where it is smallest. §9 describes that loop.

## 6. How to check an adjoint

An adjoint that is slightly wrong still gives plausible-looking gradients, so
always check it in these three ways:

1. **Dot-product (transpose) test**, for each kernel $A$ separately: for
   random $x$ and $y$, $\langle A x, y\rangle = \langle x, A^T y\rangle$ to
   round-off. It finds a wrong transpose in one kernel, such as streaming,
   one boundary, or the collision, before the errors mix.
2. **Gradient vs finite differences**, along a few single parameters and
   along one random direction $v$:
   $\nabla J\cdot v \approx [J(p + \epsilon v) - J(p - \epsilon v)]/2\epsilon$.
   Expect agreement to about $10^{-6}$–$10^{-8}$ in double precision.
3. **Gradient vs complex step**, $\nabla J\cdot v \approx \operatorname{Im} J(p + i h v)/h$
   with $h = 10^{-30}$ (Squire & Trapp 1998). There is no subtraction, so no
   cancellation, and the agreement is to round-off. It works whenever the
   forward code uses only complex-safe arithmetic, as the demo does. It does
   not work through `abs`, `max`, comparisons or a library that drops the
   imaginary part.

In a real solver, tests 1 and 2 become unit tests, run on a small grid for
every collision, boundary and objective.

## 7. Memory: storing or recomputing the forward states

The adjoint step $n$ needs the forward state $f^n$. There are three options:

| Strategy | Memory | Extra compute |
|---|---|---|
| Store every $f^n$ | $N$ states | none |
| Store only $\rho$ and $\mathbf{u}$ (enough for BGK, §4.3) | $N \times (1 + d)$ values per cell instead of $N\times Q$ | none (TRT/MRT need $f$) |
| Checkpointing: store $K$ snapshots, recompute between them | $K$ states | about $\log N$ times the forward cost with the optimal *revolve* schedule (Griewank & Walther 2000) |

A sense of scale: one D3Q19 state on $256^3$ cells in double precision is
$19 \times 8 \times 256^3 \approx 2.5$ GB. Ten thousand stored steps are out
of the question, so long unsteady adjoints use checkpointing. For BGK the
adjoint needs only $\rho$ and $\mathbf{u}$, which is 4/19 of the memory in 3D.
**Steady** problems avoid the issue entirely (§8).

## 8. Steady problems

Topology optimization usually targets a steady flow $f^\infty = \Phi(f^\infty, p)$
and $J = j(f^\infty, p)$. Differentiating the fixed point gives the **steady
adjoint equation**

$$
\lambda = \Big(\frac{\partial\Phi}{\partial f}(f^\infty)\Big)^T\lambda + \frac{\partial j}{\partial f},
\qquad \frac{dJ}{dp} = \frac{\partial j}{\partial p} + \Big(\frac{\partial\Phi}{\partial p}\Big)^T\lambda .
$$

It is solved by iterating the adjoint step with the same kernels as §4, all
evaluated at the single state $f^\infty$, so **no time history is stored**.
It converges at the same rate as the forward run converges to its steady state
(the Jacobian has the same eigenvalues). Krause et al. (2013) and
Łaniewski-Wołłk & Rokicki (2016) use this approach.

**A trap: conserved quantities.** In a closed or periodic domain, mass is
conserved, so $\partial\Phi/\partial f$ has the eigenvalue 1, with the
uniform density change as eigenvector. Then the steady adjoint equation is
singular, and the iteration drifts unless $\partial j/\partial f$ has no
component along that mode. Remedies:
- fix the total mass (a pressure or density boundary somewhere);
- or project the mode out of $\lambda$ after each iteration;
- or use an objective that does not change with a uniform density shift.

The time-dependent adjoint of §3 has no such problem.

## 9. Using the gradient: topology optimization

The standard density-based loop, after Borrvall & Petersson (2003) for Stokes
flow and Pingen et al. (2007) for LBM:

1. **Design variable** $\gamma(\mathbf{x}) \in [0, 1]$ per cell (1 = fluid),
   mapped to the damping with a convex interpolation, e.g.
   $\alpha = \alpha_\text{max}\, q(1-\gamma)/(q + \gamma)$. The parameter $q$
   penalizes gray cells, so the result becomes nearly black and white.
2. **Forward** solve to steady state.
3. **Adjoint** solve (§8), then $dJ/d\gamma = (dJ/d\alpha)(d\alpha/d\gamma)$.
4. **Filter** the sensitivities, or the design, over a few cells, to avoid
   checkerboards and mesh dependence.
5. **Update** $\gamma$ with a constrained optimizer, such as MMA, the
   optimality-criteria method, or projected gradient. The usual constraint is
   on the fluid volume $\sum \gamma \le V$.
6. Repeat from step 2, starting each forward and adjoint solve from the
   previous one (warm start). Typically 50–300 iterations.

Each iteration costs about two steady LBM solves. On a GPU, a 2D design
(pipe bend, diffuser, mixer) takes minutes, and a $10^7$-cell 3D design
takes hours (Łaniewski-Wołłk & Rokicki 2016, multi-GPU).

## 10. Pitfalls

- **Chaotic flows.** For turbulent or chaotic flows, the sensitivity of a
  long-time average is well defined, but the adjoint $\lambda^n$ grows like
  $e^{\Lambda (N - n)}$, with $\Lambda$ the leading Lyapunov exponent. The
  gradient then blows up instead of converging as $N$ grows. Shadowing
  methods (least-squares shadowing: Wang, Hu & Blonigan 2014) fix this, at
  much higher cost. Laminar, periodic (e.g. a cylinder wake) and steady flows
  are fine; for periodic flows, average over whole periods.
- **Non-differentiable steps.** A bounce-back wall that moves by whole cells
  changes $J$ in jumps, so its gradient is zero almost everywhere and
  infinite at the jumps. Use a smooth description instead: gray porosity
  (§4.4), or an IBM body, whose markers move smoothly. `max`/`min`, limiters
  and $\sqrt{\cdot}$ at zero (Smagorinsky with zero strain) need care, or a
  smoothed version.
- **Precision.** Single precision is enough for many forward runs but often
  too noisy for gradient checks. Develop and test the adjoint in double.
- **Consistency.** The discrete adjoint must transpose exactly what the forward
  code does, including how boundaries are ordered within a step and the
  forcing scheme. Any change to the forward step needs the matching adjoint
  change, and the dot-product tests catch a mismatch.
- **Objective scaling.** Report $J$ and $dJ/dp$ in lattice units with the
  conversion stated. Optimizers are sensitive to scaling.

## 11. Discrete vs continuous adjoint, and automatic differentiation

- **Continuous adjoint:** derive adjoint PDEs from Navier–Stokes, then
  discretize them, possibly with an "adjoint LBM" (Tekitek et al. 2006,
  Krause et al. 2013). The gradient is consistent only as the grid is
  refined, so it does not pass a round-off-level gradient check.
- **Discrete adjoint** (this guide): transpose the discrete solver. The
  gradient is exact for the code that runs, which is what an optimizer needs,
  and it can be checked to round-off (§6). For LBM, the transposed kernels
  stay local and as cheap as the forward ones, which makes this route
  natural.
- **Automatic differentiation** (JAX, PyTorch, Enzyme, CoDiPack) produces the
  discrete adjoint mechanically. It is excellent for prototypes and for
  checking hand-written adjoints. For a Kokkos GPU code, hand-written adjoint
  kernels, at the size of the forward kernels, are usually faster and use far
  less memory than taping every operation. The small, structured adjoint of
  §4 makes hand-writing practical.

## 12. How to use it in LattiFlow

The adjoint works on the uniform `Solver` (one device; not MPI or the refined
solver) with BGK or TRT, walls, moving walls, velocity inlets, pressure
outlets and a uniform body force, and with scalars and Boussinesq buoyancy
(section 14). A phase field, IBM bodies, porous
zones, interpolated walls, LES, MRT, HRR and convective `Outflow` boundaries
raise an error. Moving walls use the local density in their momentum term
(as the forward step does, docs/algorithms/outflow.md), and so does the adjoint. The kernels are
described in [algorithms/adjoint.md](algorithms/adjoint.md).

### 12.1 From `Simulation`, in its units

`sim.gradient(J)` answers for all inputs at once: what changes this one number?
The objective J comes from `lattiflow.adjoint`, with the simulation in place of
the solver:

```python
from lattiflow import adjoint

# a steady flow; post and inlet are the numbers of these two boundaries
r = sim.gradient(adjoint.force(post, (1.0, 0.0)))
r["objective"]                     # the drag, sim.force(post)[0]
r["gradient"]                      # its change with a resistance in each cell
r["boundary_gradient"][inlet, 0]   # its change with the inlet velocity
```

![Map of a channel with a square post: blue in front of the post, red beside it](adjoint/simulation_gradient.png)

*The drag of a post at Re = 20 from [`simulation_gradient.py`](adjoint/simulation_gradient.py)
(about 30 s on a CPU). Blue: a little resistance there lowers the drag. Red: it
raises the drag. Black line: the 100 cells that lower it most. The map shows the
gradient divided by the area of a cell.*

The **resistance** r of a cell is a force $-\rho\,r\,\mathbf u$ on its fluid, with r in
1/s, as from a fine screen. In front of the post it shields the post; beside it, it
pushes more fluid against the post.

New runs confirm both numbers. A screen of r = 0.1 in the cells inside the
black line lowers the drag by 0.0256. The gradient predicts 0.0262; it is exact
only for small changes. The derivative with respect to the inlet velocity is
4.1846, and two runs with a velocity 1 % lower and 1 % higher give 4.1846.

| Entry of the result | Derivative with respect to | Unit of that input |
|---|---|---|
| `gradient` | the resistance of each cell | 1/s |
| `boundary_gradient[id, :3]` | the velocity of the boundary `id` | m/s |
| `boundary_gradient[id, 3]` | its pressure | Pa |
| `diffusivity_gradient[i]` | the diffusivity of scalar `i` in each cell | m²/s |
| `scalar_boundary_gradient[id, i]` | the value of scalar `i` at the boundary `id` | that of the scalar |

With `time=`, J is the average over the next `time` seconds of an unsteady flow
(section 13): `sim.gradient(J, time=10.0, average_from=2.0)`. The state of the
simulation does not change. To run the flow with a resistance, give it to the
solver, whose grid has one more layer of cells at each boundary:
`sim.solver.set_brinkman(np.pad(rate, 1) * sim.units.dt)`.

### 12.2 From `Solver`, in lattice units

The optimization drivers work with the `Solver`.

**Design field.** `set_brinkman(alpha)` puts a drag $-\alpha\rho\mathbf u$
on the fluid of every cell (lattice units, Guo & Zhao's implicit form; 0 =
fluid, large = solid). `run()` then uses the Brinkman step.

**Objectives** (`lattiflow.adjoint`) are sums of terms and can be added:

```python
import numpy as np
import lattiflow as lf
from lattiflow import adjoint as adj

sim = lf.Solver((96, 48), tau=0.8, collision="trt")
wall = sim.add_boundary("wall")
inlet = sim.add_boundary("velocity", velocity=(0.02, 0))
outlet = sim.add_boundary("pressure", density=1.0)
g = np.zeros(sim.shape, np.uint8)
g[:, 0] = g[:, -1] = wall
g[0, 1:-1], g[-1, 1:-1] = inlet, outlet
sim.geometry = g
alpha = np.zeros(sim.shape)
alpha[40:56, 10:38] = 0.1                       # a porous block: the design
sim.set_brinkman(alpha)
sim.set_uniform(1.0, (0.02, 0))
sim.run(20000)                                  # a steady state

J = adj.pressure_drop(sim, axis=0, upstream=1, downstream=94) + adj.dissipation(10.0)
r = sim.adjoint(J, tolerance=1e-10)
r["objective"]               # J
r["gradient"]                # dJ/dalpha, shape sim.shape
r["boundary_gradient"][inlet, 0]   # dJ/d(inlet u_x); [outlet, 3]: dJ/d(outlet density)
```

Builders: `flow_rate(sim, axis, index)` ($\sum\rho u$ through a plane),
`mean_pressure`, `pressure_drop`, `dissipation(scale)` (viscous plus
Brinkman dissipation), `force(id, direction)` (the momentum-exchange force of
`boundary_force()`), `velocity_target(target, weight)` (match a profile), or
`Objective(a=..., b=..., c=..., u_target=...)` directly. Without a pressure
boundary the mass is fixed and the adjoint has a uniform mode, which
`adjoint()` removes (`r["mass_mode"]`); $dJ/d\alpha$ is then the gradient at
fixed mass. `tangent_step(v, dalpha, dboundary)` and `adjoint_step(w)` give the
linearized step and its transpose, for checks and for your own algorithms.

**Topology optimization** (`lattiflow.optimize.topology_optimize`): density
filter, optional tanh projection, Borrvall–Petersson interpolation
$\alpha = \alpha_{\min} + (\alpha_{\max}-\alpha_{\min})\,q(1-\bar x)/(q+\bar x)$,
a fluid-fraction constraint, and MMA (Svanberg 1987). MMA with a single
constraint has a one-variable dual, solved by bisection, so the driver needs
no SciPy; a run is in [`examples/adjoint_bend.py`](../examples/adjoint_bend.py).

**Checks** (every number from the scripts named):

| check | result |
|---|---|
| dot-product tests, collision / streaming / step, D2Q9 and D3Q19, BGK and TRT, populations, $\alpha$, boundary values (`tests/test_adjoint.cpp`) | worst relative error $8.9\times10^{-14}$ (D3Q19 BGK step), most below $2\times10^{-14}$ |
| one step against a complex-step NumPy reference, channel of `adjoint_demo.py` ([adjoint_step_check.py](adjoint/adjoint_step_check.py)) | forward 400 steps $1.1\times10^{-15}$; $J^{\mathsf T}w$: $3.8\times10^{-16}$ (populations), $2.1\times10^{-16}$ ($\alpha$) |
| `Simulation.gradient`: drag of a post at Re = 20, derivative with respect to the inlet velocity, vs two runs with ±1 % ([simulation_gradient.py](adjoint/simulation_gradient.py)) | 4.1846 and 4.1846 |
| steady $dJ/d\alpha$, $dJ/du_{\text{in}}$, $dJ/d\rho_{\text{out}}$ vs fourth-order central differences, 6 objectives, 2D BGK/TRT, 3D TRT, closed channel ([gradient_check.py](adjoint/gradient_check.py)) | worst relative error $1.8\times10^{-7}$ (62 derivatives) |

**Benchmark: Borrvall–Petersson double pipe** ([double_pipe.py](adjoint/double_pipe.py)).
Domain $L_x\times1$, two parabolic inlets and outlets of height 1/6,
$\alpha_{\max} = 2.5\mu/0.01^2$, fluid fraction 1/3, $q$: 0.01 then 0.1,
objective $\phi = \tfrac12\int(2\mu S:S + \alpha|\mathbf u|^2)$. LattiFlow:
96 cells per unit length, TRT, $\mathrm{Re} = UN/\nu = 1.15$, filter radius
1.5 cells.

| $L_x$ | LattiFlow $\phi$ | Borrvall & Petersson (2003)* | Alexandersen (2023), FEM |
|---|---|---|---|
| 1 | 22.27 (two pipes) | 25.67 | 22.0956 |
| 1.5 | 24.15 (one merged pipe) | 27.64 | 23.5732 |

\*as cited by Alexandersen (2023); the original paper could not be read
here. The layouts are BP's (two straight pipes at $L_x = 1$, one merged
pipe at $L_x = 1.5$). $\phi$ is 0.8 % and 2.5 % above Alexandersen's
finite-element optima and 13 % below BP's reported values; Alexandersen's
values are themselves 14 % below BP's, so this difference is not specific to
the LBM. Remaining differences: the LBM solves weakly compressible
Navier–Stokes at Re ≈ 1 rather than Stokes flow, on a 96-cell grid with a
density filter, with BP's parabolic outflow imposed as velocity outlets.
The $L_x = 1.5$ run stopped at 150 iterations with $\phi$ steady to 7 digits
while single boundary cells still flickered.

![Double pipe](adjoint/double_pipe.png)

**Next steps.** The time-dependent adjoint is §13, scalars are §14, and shape
sensitivities through interpolated walls and IBM markers are §15. Still open:
adjoints of the porous Forchheimer zones, MRT and LES; MPI and refined grids.

## 13. Unsteady adjoint and checkpointing

§3 is the adjoint of $N$ time steps; §12 solved only its steady limit. For an
unsteady flow, a periodic wake or a transient, the objective is collected
along the run, and the adjoint has to run backwards through the stored or
recomputed forward states (§7). `Solver.unsteady_adjoint` does this.

### 13.1 The objective and its adjoint, as the code computes them

LattiFlow's state is the post-collision population $f^*$ (what `populations()`
returns), and one step is $f^*_{n+1} = \Phi(f^*_n) = C\big(P(f^*_n), \alpha\big)$,
with $P$ the streaming and boundaries and $C$ the Brinkman collision
([algorithms/adjoint.md](algorithms/adjoint.md)). From the current state
$f^*_0$ the solver runs $N$ steps and takes

$$
J = s\sum_{n=n_0}^{N} j(f^*_n) \;+\; j_T(f^*_N) \;+\; \langle w_T, f^*_N\rangle ,
\qquad s = \frac{1}{N - n_0 + 1}\ \text{(an average) or } 1\ \text{(a sum)},
$$

where $j$ and $j_T$ are objectives of §12, evaluated at the state $f^*_n$
exactly as `Solver.objective()` evaluates them after `run()`: the per-cell
terms at the pre-collision populations $P(f^*_n)$, the force term at
$f^*_n$. $w_T$ is an optional cotangent of the final populations. The
adjoint $\lambda_n = \partial J/\partial f^*_n$ obeys §3 with these pieces,

$$
\lambda_{N+1} = 0,\qquad
\nu_n = C_f^{\mathsf T}\lambda_{n+1} + g_{\text{pre},n},\qquad
\lambda_n = P_f^{\mathsf T}\nu_n + g_{\text{post},n}\qquad(n = N, \dots, 0),
$$

with the seeds $g_{\text{pre},n} = \partial j_n/\partial f$ (through $P$) and
$g_{\text{post},n} = \partial j_n/\partial f^*$ (force term, $w_T$ at
$n = N$) of the steps that carry an objective, and zero elsewhere. Each line is
one step of the steady adjoint (the same `AdjointCollide` and `AdjointStream`
kernels), but at the forward state of step $n$. The gradients collect over the
steps:

$$
\frac{dJ}{d\alpha} = \sum_n\Big(\frac{\partial j_n}{\partial\alpha} + C_\alpha^{\mathsf T}\lambda_{n+1}\Big),
\qquad
\frac{dJ}{dp} = \sum_n\Big(\frac{\partial j_n}{\partial p} + P_p^{\mathsf T}\nu_n\Big),
\qquad
\frac{dJ}{df^*_0} = \lambda_0 ,
$$

$p$ the boundary values. The last one is the sensitivity to the initial state.
With no objective and only $w_T$, $\lambda_0 = (\partial f^*_N/\partial f^*_0)^{\mathsf T} w_T$:
the **vector-Jacobian product** of the $N$-step map, the transpose of the
$N$-step tangent `tangent_steps` (the step run $N$ times with `Dual` numbers).

```{image} pictures/adjoint_order.png
:alt: Two rows: a time step runs stream and then collide; its adjoint step runs the transpose of collide and then the transpose of stream, from right to left
:width: 100%
:target: _images/adjoint_order.png
```

*One step as the code computes it, and its adjoint. §4 writes the same step from the other side, with the
collision first. Click the picture to enlarge it.*

Unlike the steady adjoint there is no fixed point to converge and no mass mode
(§8): the recursion is a finite sum, exact to round-off.

### 13.2 Checkpointing

Step $n$ of the adjoint needs $f^*_n$ (for $P(f^*_n)$, the collision Jacobian,
the moving-wall and outlet terms), and the adjoint visits $f^*_N, \dots, f^*_0$
in reverse. Storing all $N + 1$ states costs $N + 1$ population arrays, for
example 2.5 GB each for D3Q19 on $256^3$ cells (§7). With $K$ stored states,
binomial checkpointing (Griewank 1992; the *revolve* algorithm of Griewank &
Walther 2000) recomputes the others with the fewest forward steps:

1. A segment is a range of states $x_a \dots x_{a+l-1}$ still to visit, $x_a$
   stored, with $c$ free slots. If $l = 1$, visit $x_a$.
2. Otherwise run $j$ steps from $x_a$, store $x_{a+j}$, then do the segment
   $(a + j, l - j)$ with $c - 1$ free slots, then $(a, j)$ with $c$.
3. With $s = c + 1$, $\beta(s, t) = \binom{s+t}{s}$ and $t$ the smallest
   integer with $\beta(s, t) \ge l$: $j = \max\big(1, \beta(s, t-2), l - \beta(s-1, t)\big)$.
   (No free slot: run from $x_a$ to every state, $l(l-1)/2$ steps.)

The total is $t(N + 1) - \binom{K + t}{t - 1}$ forward steps, $t$ the smallest
integer with $\binom{K+t}{t} \ge N + 1$: about $tN$, where $t$ grows only
like $\log N$ for fixed memory. [`revolve_check.py`](adjoint/revolve_check.py)
checks the split rule against dynamic programming (optimal in all 2990 cases
$l \le 300$, $c \le 10$) and the solver's step counts against the formula.
For $N = 1000$:

| stored states $K$ | 2 | 5 | 10 | 20 | 50 | 1001 |
|---|---|---|---|---|---|---|
| forward steps / $N$ | 28.9 | 6.29 | 3.64 | 2.75 | 1.95 | 1.00 |

The adjoint step itself costs about two forward steps (collision and streaming
transposed, plus the pull $P(f^*_n)$), so with $K = 20$ the whole gradient costs
about five ($2.75 + 2$; on the small GPU case of §13.3 with $K = 30$ the gradient took 1.1 s, $J$ alone 0.7 s, both including set-up) forward runs. The recomputed states are bit-identical to the
stored ones (same kernels, same inputs), so the gradient does not depend on
$K$ (checked below). Memory: $K$ states plus eight work arrays of populations.

### 13.3 Checks

| check | result |
|---|---|
| forward steps of the schedule, 36 pairs $N \le 101$, $K \le 200$, CPU and GPU (`tests/test_unsteady_adjoint.cpp`, [`revolve_check.py`](adjoint/revolve_check.py)) | equal to $t(N+1) - \binom{K+t}{t-1}$ in all cases; split rule optimal in 2990 of 2990 DP cases ([output](adjoint/revolve_check.txt)) |
| $J$ with `gradient=False` against the mean of `objective()` after each `run(1)`, 38 steps | $1.3 \cdot 10^{-16}$ (CPU), 0 (GPU) |
| 12-step dot-product test $\langle J v, w\rangle = \langle v, J^T w\rangle$ for populations, $\alpha$ and boundary values; D2Q9 / D3Q19, BGK / TRT, CPU / GPU, $K = 4$ | worst $5.7 \cdot 10^{-15}$ |
| `tangent_steps(v, 1)` against the steady adjoint's `tangent_step(v)` | identical |
| $K = 3$ against $K = 61$ (all states stored), $N = 60$, every objective term plus a final objective and a final cotangent | $J$, $dJ/d\alpha$, $dJ/df^*_0$ identical; boundary values identical here (atomics: round-off in general) |
| cylinder, Re = 100, $N = 1200$, $K = 30$ ([`unsteady_check.py`](adjoint/unsteady_check.py), [output](adjoint/unsteady_check.txt)): $dJ/d\alpha$ at two plate cells and along a random direction, $dJ/du_\text{in}$, $dJ/d\rho_\text{out}$, $dJ/df^*_0$ along a random direction, against 4th-order central differences | 6 derivatives, worst $2.2 \cdot 10^{-9}$ |
| same case, $K = 30$ (3075 forward steps) against storing all 1201 states | $dJ/d\alpha$ and $dJ/df^*_0$ identical, boundary values $7.9 \cdot 10^{-16}$ |
| 2D and 3D channel with all terms, 150 steps averaged from step 50 (`python/tests/test_unsteady_adjoint.py`): $\alpha$ cells, a random $\alpha$ direction, inlet, outlet, initial state, against 4th-order differences | within $10^{-6}$ (asserted) |
| ECS: `vector_jacobian` against `tangent` (dot test, 31 steps), `tangent` against the finite-difference `jacobian_vector`, `optimal_perturbation` against the SVD of the assembled Jacobian (`python/tests/test_unsteady_adjoint.py`) | $10^{-12}$, $10^{-5}$, $10^{-8}$ (asserted) |

![Unsteady cylinder: vorticity and drag sensitivity](adjoint/unsteady_cylinder.png)

*(a) Vorticity at the start of the window. (b) $dJ/d\alpha$ for $J$ the drag
averaged over 1200 steps ([unsteady_check.py](adjoint/unsteady_check.py)); the
porous plate is outlined.* The shedding period is 525 steps (St = 0.238 with 20 % blockage), so the window covers about 2.3 periods. Porosity upstream of the cylinder lowers the averaged drag, porosity beside it (in the faster flow past the cylinder) raises it; the plate five diameters downstream, where the check differentiates, matters little.

### 13.4 Usage

```python
import numpy as np
import lattiflow as lf
from lattiflow import adjoint as adj

sim = lf.Solver((200, 50), tau=0.524, collision="trt")
wall, cyl = sim.add_boundary("wall"), sim.add_boundary("wall")
inlet = sim.add_boundary("velocity", velocity=(0.08, 0))
outlet = sim.add_boundary("pressure", density=1.0)
X, Y = np.indices(sim.shape)
g = np.zeros(sim.shape, np.uint8)
g[:, 0] = g[:, -1] = wall
g[0, 1:-1], g[-1, 1:-1] = inlet, outlet
g[(X - 50) ** 2 + (Y - 25.5) ** 2 <= 25] = cyl
sim.geometry = g
sim.set_brinkman(np.zeros(sim.shape))     # the design field (here zero)
sim.set_uniform(1.0, (0.08, 0))
sim.run(30000)                            # a periodic wake

J = adj.force(cyl, (1, 0))                # drag
r = sim.unsteady_adjoint(J, steps=1200, average_from=1, checkpoints=20)
r["objective"]            # drag averaged over steps 1..1200 from the current state
r["gradient"]             # dJ/dalpha, shape sim.shape
r["boundary_gradient"][inlet, 0]          # dJ/d(inlet u_x)
r["initial"]              # dJ/d(current populations), shape (*sim.shape, 9)
r["forward_steps"]        # forward steps including recomputation
```

With a `Simulation`, `sim.gradient(J, time=...)` is the same in its units (section
12.1). The solver state is not changed. Options: `average=False` for a sum,
`final=` an objective of the last state, `final_adjoint=` a cotangent of the
last populations, `gradient=False` for $J$ alone (one forward run, nothing
stored; this is what finite-difference checks should call). The linear maps:

```python
v = np.random.rand(*sim.shape, 9)
jv = sim.tangent_steps(v, 50)                       # (dF^50) v, exact
lam, dalpha, dbound = sim.adjoint_steps(jv, 50)     # (dF^50)^T w, w = jv
```

and, for exact coherent structures ([`lattiflow.ecs`](../python/lattiflow/ecs.py)),
on the active-cell state vector of a `FlowMap`:

```python
from lattiflow import ecs
fmap = ecs.FlowMap(sim)
x = fmap.state()
jv = ecs.tangent(fmap, x, v_state, 51)              # exact JVP (jacobian_vector is by differences)
jtw = ecs.vector_jacobian(fmap, x, w_state, 51)     # VJP, the transpose
opt = ecs.optimal_perturbation(fmap, x, 51)         # transient growth: largest singular value
opt.gain, opt.v                                     # of dF^51 by Lanczos on J^T J
```

`optimal_perturbation` uses Lanczos (`scipy.sparse.linalg.eigsh`) rather than power iteration: on the lid cavity of the test the two largest singular values of the 20-step map are 1.22731 and 1.22601, and power iteration had not converged in 300 iterations; Lanczos matches the SVD of the assembled Jacobian to $10^{-8}$ after 31 products (gain 1.227313).

**Limits.** The same features as the steady adjoint of the flow (§12): one device, BGK or
TRT, walls, moving walls, velocity inlets, pressure outlets, a uniform body
force and the Brinkman field; everything else raises. The flow only: the
unsteady adjoint does not cover scalars (the steady one does, §14), so `ecs.tangent`/`vector_jacobian` raise for a `FlowMap`
with scalars. The forward map of the adjoint is the Brinkman step in double
precision; `run()` without `set_brinkman` uses the ordinary kernel, which
agrees to round-off ($\sim 10^{-12}$ relative in velocity after 50 steps,
`tests/test_adjoint.cpp`), and a single-precision build differs from it at
single precision. Parameters are the Brinkman field, boundary values and the
initial state; $\tau$ and the body force are not differentiated. The time
window is in steps; for a periodic flow average over whole periods (§10), and
for chaotic flows the adjoint grows exponentially with $N$ (§10).
Checkpoints live in device memory; the binomial schedule here is the offline
one (the number of steps is known in advance), not the online variants for an
unknown $N$.

## 14. Scalars, buoyancy and heat-transfer optimization

LattiFlow's adjoint also covers passive or buoyant scalars (D2Q5 / D3Q7,
[algorithms/scalar.md](algorithms/scalar.md)) with value, zero-flux and
outflow boundaries and Boussinesq buoyancy. The scalar diffusivity of every
cell is a second design field. Together with the Brinkman field $\alpha$ this
is what density-based heat-transfer topology optimization needs (Yaji et al.
2016 and Dugast et al. 2018 with the LBM; Alexandersen et al. 2014 and 2016
with finite elements). Kernels:
[algorithms/adjoint.md](algorithms/adjoint.md#scalars-and-buoyancy--scalar_adjointhpp-scalar_adjoint_solverhpp).

### 14.1 The coupled step and its transpose

The state is now $(f^*, h^*_s)$: the post-collision populations of the flow
and of every scalar $s$. One step of a fluid cell does the following, in the
order the code does it:

1. Pull both sets: $f = P(f^*)$, $h_s = P_s(h^*_s)$. The scalar boundaries
   are applied in the same pull, at a fluid cell whose upstream neighbour is
   a boundary:
   - zero flux: $h_i = h^*_{\bar i}$;
   - value: $h_i = -h^*_{\bar i} + 2w_iC_w$;
   - outflow: $h_i = h^*_i$.
2. Buoyancy: $\mathbf F_b = \mathbf f_b + \sum_s \mathbf b_s C_s$, with
   $\mathbf b_s = -\mathbf g\beta_s$ and $C_s = \sum_k h^*_{s,k}$.
3. Brinkman collision of $f$ with the force $\mathbf F_b$ and drag
   $\alpha$ (section 4.4). It gives the mass flux $\mathbf j = \rho\mathbf u$.
4. Scalar BGK collision with
   $h^{\text{eq}}_k = w_kc_s(1 + \mathbf c_k\cdot\mathbf j/c_s^2)$ and rate
   $\omega_s(\mathbf x) = 1/(D_s(\mathbf x)/c_s^2 + \tfrac12)$.

So the flow feeds the scalar through $\mathbf j$ in $h^{\text{eq}}$, and the
scalar feeds the flow through $C_s$ in the force. The transpose runs these
pieces backwards, cell by cell:

- **Scalar collision.** It gives $\bar h$, a contribution $\bar{\mathbf j}$ to
  the mass-flux adjoint, and $\bar\omega_s$. Then
  $\partial J/\partial D_s = \bar\omega_s\,(-\omega_s^2/c_s^2)$.
- **$\mathbf j = \rho\mathbf u$.** This adds $\bar{\mathbf j}\cdot\mathbf u$
  to $\bar\rho$ and $\rho\bar{\mathbf j}$ to $\bar{\mathbf u}$, which then pass
  through the Brinkman moment adjoint into $\bar f$, $\bar\alpha$ and
  $\bar{\mathbf F}_b$.
- **Buoyancy.** $\bar C_s = \mathbf b_s\cdot\bar{\mathbf F}_b$ is added to
  every $\lambda_{s,k}$ of the cell.
- **Streaming.** $P_s^{\mathsf T}$ is streaming backwards, with the transposed
  boundaries:
  - zero flux: bounce the adjoint back;
  - value: bounce it back with a minus sign, and add $2w_i\nu_i$ to
    $\partial J/\partial C_w$;
  - outflow: keep it in the cell.

The steady adjoint is the fixed point of section 8 on $(\lambda, \eta_s)$.
Two kinds of uniform mode are projected out:
- the flow's mass mode, when there is no pressure boundary;
- a scalar's total, when no boundary holds that scalar at a value or lets it
  out.

A closed cavity with a porous design region also has a slowly decaying
period-2 mode (an eigenvalue near $-1$). The fixed point removes it: at each
check it averages the last two iterates and reports their two-step change as
`residual` ([algorithms/adjoint.md](algorithms/adjoint.md)).

### 14.2 Objectives

All objectives add up with `+` and scale with `.scaled(c)`, as in section 12.
The flow terms are evaluated with the buoyant force. The scalar builders in
`lattiflow.adjoint` are:

| builder | $J$ |
|---|---|
| `mean_scalar(sim, mask=None, s=0)` | mean of $C_s$ over the (masked) fluid cells |
| `scalar_at(sim, points, s=0)` | sum of $C_s$ at the given cells |
| `scalar_flux(sim, axis, index, s=0)` | flux $\sum F_{s,\text{axis}}$ through a plane, advective plus diffusive |
| `boundary_flux(id, s=0, scale=1)` | heat rate $Q$: net amount entering the fluid from boundary `id` per step |
| `nusselt(id, length, area, diffusivity, delta, s=0)` | $Q L/(A D \Delta T)$ |

### 14.3 How to use it

The example below gives the gradients of Nusselt number plus mean temperature
in a heated, buoyant channel with a porous, conducting block. Run it with
`PYTHONPATH=build/release/python` after the build in
[Installation](getting-started/installation.md). It takes about 3 s on a CPU.

```python
import numpy as np
import lattiflow as lf
from lattiflow import adjoint as adj, heat

sim = lf.Solver((40, 20), tau=0.65, collision="trt")
sim.add_scalar(0.05)                                 # temperature, diffusivity D = 0.05
wall = sim.add_boundary("wall")                      # insulated wall
hot = sim.add_boundary("wall", scalar=1.0)           # wall at T = 1
inlet = sim.add_boundary("velocity", velocity=(0.02, 0), scalar=0.0)
outlet = sim.add_boundary("pressure", density=1.0)   # the scalar flows out here
g = np.zeros(sim.shape, np.uint8)
g[:, -1] = wall
g[:, 0] = wall
g[10:30, 0] = hot
g[0, 1:-1], g[-1, 1:-1] = inlet, outlet
sim.geometry = g
sim.gravity = (0.0, -1e-3)
sim.set_buoyancy(0, 1.0, 0.0)                        # Boussinesq: F = -g beta (T - T_ref)
alpha = np.zeros(sim.shape)
alpha[15:25, 5:12] = 0.05                            # a porous block
sim.set_brinkman(alpha)
D = np.full(sim.shape, 0.05)
D[15:25, 5:12] = 0.2                                 # conducting where it is solid
sim.set_diffusivity_field(D)
sim.set_uniform(1.0, (0.02, 0))
heat.steady_coupled(sim, tol=1e-10)                  # a steady state of flow and scalar

J = adj.nusselt(hot, length=18, area=20, diffusivity=0.05, delta=1.0) + adj.mean_scalar(sim)
r = sim.adjoint(J, tolerance=1e-10)
print(r["objective"], r["converged"])
print(r["gradient"].shape)                           # dJ/dalpha, sim.shape
print(r["diffusivity_gradient"].shape)               # dJ/dD, (1, *sim.shape)
print(r["scalar_boundary_gradient"][hot, 0])         # dJ/dT_hot
```

`set_diffusivity_field(D, i)` sets the per-cell diffusivity of scalar `i`.
Without it, every cell has `add_scalar()`'s value.

`tangent_step(..., scalars=, ddiffusivity=, dscalar_boundary=)` and
`adjoint_step(w, part, scalars=)` are the linearized coupled step and its
transpose.

**Heat-transfer topology optimization.** This is
`lattiflow.heat.heat_topology_optimize`. Each design variable
$x\in[0,1]$ (1 = fluid) sets two fields:
- the drag, through Borrvall–Petersson's $\alpha(x)$ (section 12);
- the diffusivity, through the RAMP interpolation of Alexandersen et al.
  (2014), `heat.ramp_conductivity`:
  $D(x) = D_f\,\frac{x(C(1+q)-1)+1}{C(1+qx)}$ with $C = D_f/D_s$,
  which equals $D_s$ at $x=0$ and $D_f$ at $x=1$.

The design field is then filtered and projected, a solid-fraction constraint
is added, and the problem is solved with MMA. `q_alpha`, `q_k` and `beta`
can be continued (callables of the iteration). Every iteration solves the
coupled steady state with `heat.steady_coupled`, warm-started, and then the
adjoint.

### 14.4 Checks

Every number below comes from the script named.

| check | result |
|---|---|
| coupled step vs the ordinary step, $\alpha = 0$, with buoyancy; uniform $D$ field vs `add_scalar()` (`tests/test_scalar_adjoint.cpp`, CPU and GPU) | worst relative difference $7.8\times10^{-16}$; identical |
| dot-product tests: collision, streaming, step; D2Q9+D2Q5 and D3Q19+D3Q7, BGK and TRT, with and without buoyancy; perturbations of $f$, $h$, $\alpha$, $D$, boundary and scalar-boundary values (same test) | worst relative error $1.5\times10^{-14}$ (256 checks) |
| steady $dJ/d\alpha$, $dJ/dD$, $dJ/dT_{\text{wall}}$ (and $dJ/du_{\text{in}}$) vs fourth-order central differences; objectives Nusselt, mean $T$, plane heat flux, point temperatures, flow + scalar mix; forced convection 2D BGK/TRT and 3D TRT, natural convection 2D BGK/TRT ([scalar_gradient_check.py](adjoint/scalar_gradient_check.py), output in [scalar_gradient_check.txt](adjoint/scalar_gradient_check.txt)) | worst relative error $6.2\times10^{-8}$ over 140 derivatives |

### 14.5 Heat sink cooled by natural convection: not converged yet

[heat_sink.py](adjoint/heat_sink.py) sets up section 6.1 of Alexandersen et
al. (2014). The parameters below were checked against the paper (its figure 3,
table I and section 6):
- **Domain:** a closed cavity $H = 4$ high and $W = 7$ wide.
- **Thermal boundaries:** cold top and side walls; an insulated bottom with a
  heated base of width 0.2 at its centre.
- **Design domain:** $2.5\times4$ on the bottom.
- **Material:** $\mathrm{Pr} = 1$; conductivity ratio $k_f/k_s = 10^{-2}$.
- **Drag:** Darcy number $10^{-7}$; RAMP interpolations.
- **Continuation:** conductivity penalty $q_k$ = 1, 10, 100, $10^3$, $10^4$, at
  constant drag penalty.
- **Optimizer:** MMA with a 20 % move limit.
- **Constraint:** at most 50 % solid.

**This is not the paper's problem.** The paper heats the base with a fixed
flux and minimizes thermal compliance. LattiFlow has no scalar flux boundary,
so here the base is held at $T = 1$ and the heat rate $Q$ is maximized
($J = -Q$). The Grashof number is based on that temperature difference.

For pure conduction the two problems pick the same design (both maximize the
conductance). With convection they differ, so the objective values cannot be
compared with the paper's (thermal compliance $8.886\times10^{-4}$ at
$\mathrm{Gr} = 640$, its table II).

**Status: the optimization does not converge, so there is no benchmark
result.**

The run below was Gr = 640 at 20 cells per unit length (grid 142 × 82), TRT,
on the GPU, with 60 iterations per $q_k$ step. It was stopped at iteration 260
of 300, after 95 minutes. Its history is in
[heat_sink_Gr640_N20_history.csv](adjoint/heat_sink_Gr640_N20_history.csv),
taken from the run log.

![Heat rate per iteration, one colour per q_k step](adjoint/heat_sink_Gr640_N20_history.png)

*Heat rate $Q$ per design iteration, one colour per $q_k$ step
(`python docs/adjoint/heat_sink.py --plot-history docs/adjoint/heat_sink_Gr640_N20_history.csv`).*

| $q_k$ | iterations | $Q$ first → best → last | max. design change < 0.2 |
|---|---|---|---|
| 1 | 0–59 | 0.2336 → 0.2456 → 0.2456 | 15 of 60 iterations |
| 10 | 60–119 | 0.2189 → 0.2338 → 0.2338 | never |
| 100 | 120–179 | 0.1973 → 0.2179 → 0.2173 | never |
| $10^3$ | 180–239 | 0.1560 → 0.2117 → 0.2117, oscillating by up to 0.03 | never |
| $10^4$ | 240–260 | 0.1738 → 0.1850 → 0.1367, oscillating 0.07–0.19 | never |

What is known:
- **The drops in $Q$ are at the $q_k$ steps** (iterations 60, 120, 180 and
  240). A larger $q_k$ makes the grey cells conduct less, so $Q$ is only
  comparable within one step.
- **Within the steps $q_k$ = 1, 10 and 100, $Q$ rises steadily.** So the
  gradient and MMA work there.
- **At $q_k = 10^3$ and $10^4$, $Q$ oscillates within the step.** The
  largest design change stays at the 20 % move limit.
- **The adjoint is converged.** One short diagnostic run (10 cells per unit
  length, 30 iterations per $q_k$ step, move limit 5 %) recorded the adjoint
  residual. Every iteration converged to $\le 10^{-8}$; before the period-2
  fix of section 14.1 it stalled at $5\times10^{-5}$.
- **A smaller move limit does not fix it.** In the same run, $Q$ again rose
  within $q_k$ = 1, 10 and 100, and oscillated at $q_k = 10^3$
  (0.13–0.17) and $10^4$ (0.07–0.16).
- **The design is still grey at the end.** 21 % of the design cells had
  $0.05 < \bar x < 0.95$.

So the cause is not the adjoint's convergence and not the move limit alone.

Not yet tested:
- **Finite-difference check of the design gradient.** The full $dJ/dx$
  through `heat.py` (filter, RAMP and Borrvall–Petersson chain rule) has not
  been checked against finite differences. The checks of section 14.4 stop at
  $dJ/d\alpha$ and $dJ/dD$.
- **Forward tolerance.** The forward steady tolerance per iteration
  ($10^{-9}$) has not been tightened.
- **MMA settings.** The MMA asymptote settings have not been tuned.

The likeliest explanation, unverified, is that MMA's approximation breaks
down on a grey design. At $q_k = 10^4$ the RAMP conductivity falls tenfold
between $\bar x = 0$ and $\bar x = 10^{-3}$, so this explanation would fit.

### 14.6 Limits

- **Boundaries.** There is no scalar flux (Neumann) boundary, and
  `boundary_flux` counts the links of one boundary id.
- **Diffusivity interfaces.** The per-cell diffusivity is a per-cell
  relaxation rate, with no special interface treatment. The adjoint is exact
  for this step; the accuracy of the step at a jump in $D$ was not measured.
- **Uniform solver only.** Scalars on refined grids, MPI and IBM bodies are
  outside the adjoint, as for the flow.
- **Steady only.** The unsteady adjoint of section 13 does not include
  scalars yet.
- **Cost.** A buoyant closed cavity is slow to reach steady state. The first
  forward solve of the heat sink takes $2\times10^5$–$8\times10^5$ steps;
  later design iterations, warm-started, take $3\times10^4$–$2\times10^5$.
- **Heat-transfer optimization.** `heat_topology_optimize` does not yet
  converge at large conductivity penalties (section 14.5).

## 15. Shape sensitivities

Topology optimization (§9) moves a porous field; shape optimization moves a
body's boundary. In a lattice Boltzmann solver a staircase wall cannot move
smoothly, since a cell is either fluid or solid. Two boundary treatments do
depend smoothly on where the wall is, and LattiFlow differentiates both:

* **IBM markers.** The body is a set of Lagrangian markers $\mathbf X_m$ with
  weights $w_m$ (patch length in 2D, area in 3D). They enforce no-slip with a
  force spread by a smooth kernel, so the flow depends smoothly on
  $\mathbf X_m$.
* **Interpolated bounce-back.** Each wall link has a fraction $q_l$, the
  distance from the fluid cell to the wall in units of $|\mathbf c_k|$, and
  Bouzidi's rule (Bouzidi et al. 2001) interpolates with it. When the body
  moves, $q_l$ changes, as long as no cell changes between fluid and solid.

The shape parameters $p$ (Fourier coefficients of a curve, say) enter through
$\mathbf X_m(p)$, $w_m(p)$ and $q_l(p)$. The adjoint returns
$\partial J/\partial\mathbf X_m$, $\partial J/\partial w_m$ and
$\partial J/\partial q_l$, and the chain rule gives
$dJ/dp = \sum_m \bar{\mathbf X}_m\cdot\partial\mathbf X_m/\partial p +
\sum_m\bar w_m\,\partial w_m/\partial p + \sum_l\bar q_l\,\partial q_l/\partial p$.
One adjoint solve gives the derivatives with respect to every marker and every
link at once.

### 15.1 The step, as the code computes it

One step with markers is $f^*_{n+1} = C\big(P(f^*_n, q),\ \mathbf F_b +
\mathbf g\big)$. Here $P$ is streaming plus boundaries, with Bouzidi's rule on
the links:

$$
f_i(\mathbf x) = \begin{cases} 2q\,f^*_k(\mathbf x) + (1-2q)\,f^*_k(\mathbf x-\mathbf c_k), & q < \tfrac12,\\[2pt]
\dfrac{1}{2q}f^*_k(\mathbf x) + \dfrac{2q-1}{2q}f^*_i(\mathbf x), & q \ge \tfrac12,\end{cases}
\qquad i = \bar k .
$$

When $\mathbf x-\mathbf c_k$ is not fluid, plain bounce-back is used instead.
The IBM force $\mathbf g$ is multi-direct forcing with $K = 4$ iterations, the
same formulas as LattiFlow's IBM (`ibm.hpp`). At the cells near the markers:

$$
\begin{aligned}
\mathbf u_0 &= (\mathbf j + \mathbf F_b/2)/\rho, \qquad \mathbf g^0 = 0,\\
\mathbf u^k_m &= \textstyle\sum_{\mathbf x}\delta_m(\mathbf x)\,\big(\mathbf u_0 + \mathbf g^k/2\rho\big),\qquad
\Delta\mathbf F^k_m = 2\rho_m(\mathbf U - \mathbf u^k_m),\quad \rho_m = \textstyle\sum_{\mathbf x}\delta_m\rho,\\
\mathbf g^{k+1} &= \mathbf g^k + \textstyle\sum_m w_m\,\Delta\mathbf F^k_m\,\delta_m(\mathbf x),
\end{aligned}
$$

and the collision (Guo forcing) uses $\mathbf F_b + \mathbf g^K$. The kernel is
$\delta_m(\mathbf x) = \prod_a \phi(X_{m,a} - x_a)$, with $\phi$ Peskin's
4-point function (Peskin 2002). $\phi$ and $\phi'$ are continuous everywhere
(both vanish at $|r| = 2$). $\phi''$ jumps at $|r| = 1$ and $|r| = 2$, so the
step is $C^1$ in $\mathbf X$ but not $C^2$. The adjoint uses the exact
derivative. The finite-difference checks use a step small enough that the
kinks of $\phi''$ hardly affect them (§15.3). The force of the flow on the
body is $-\sum_m w_m\mathbf F_m$, with $\mathbf F_m = \sum_k\Delta\mathbf F^k_m$.

### 15.2 The adjoint

The adjoint transposes each kernel in reverse order (`shape_adjoint.hpp`,
[algorithms/adjoint.md](algorithms/adjoint.md)):

1. Adjoint collision. At the cells near the markers this also gives the
   adjoint of the cell force, $\bar{\mathbf g}^K = \sum_i\lambda_i\,\partial
   C_i/\partial\mathbf F$, plus $\partial J/\partial\mathbf F$.
2. The forcing iterations backwards, for $k = K-1, \dots, 0$:
   $$
   \overline{\Delta\mathbf F}{}^k_m = \bar{\mathbf F}_m + w_m\textstyle\sum_{\mathbf x}\delta_m\bar{\mathbf g}^{k+1},\quad
   \bar{\mathbf u}^k_m = -2\rho_m\overline{\Delta\mathbf F}{}^k_m,\quad
   \bar{\mathbf g}^k = \bar{\mathbf g}^{k+1} + \textstyle\sum_m\delta_m\bar{\mathbf u}^k_m/2\rho .
   $$
   The same loop accumulates $\bar w_m$, $\bar\rho_m$, $\bar{\mathbf u}_0$ and
   $\bar{\mathbf X}_m$. The marker adjoint collects the
   $\nabla\delta_m$ terms of spreading, interpolation and $\rho_m$:
   $$
   \bar{\mathbf X}_m \mathrel{+}= \textstyle\sum_{\mathbf x}\nabla\delta_m\,\big[w_m\Delta\mathbf F^k_m\cdot\bar{\mathbf g}^{k+1} +
   \bar{\mathbf u}^k_m\cdot(\mathbf u_0 + \mathbf g^k/2\rho)\big] .
   $$
3. Adjoint streaming, then the link correction. Plain bounce-back on each
   link is replaced by the transpose of Bouzidi's rule, and the link adjoint is
   $\bar q_l = \nu_i\,\partial f_i/\partial q$, where
   $\partial f_i/\partial q = 2\big(f^*_k(\mathbf x) - f^*_k(\mathbf x-\mathbf c_k)\big)$
   for $q < 1/2$ and $(f^*_i - f^*_k)/(2q^2)$ for $q \ge 1/2$. The rule is
   continuous at $q = 1/2$, but the two branches have different slopes there:
   this kink is the only point where the link part is not differentiable.

The steady adjoint (§8) iterates this step to its fixed point and then takes
one final step for the gradient. The objective can be any objective of §12;
its wall-force term uses the interpolated links. A marker-force term
$\mathbf e\cdot(-\sum_m w_m\mathbf F_m)$ is added for drag and lift of an IBM
body.

### 15.3 Checks

| check | result |
|---|---|
| one-step dot-product test for populations, marker positions, marker weights and link fractions; D2Q9 (circle, 36 markers, 32 links) and D3Q19 (sphere, 90 markers, 96 links), BGK and TRT, CPU and GPU (`tests/test_shape_adjoint.cpp`) | worst $2.8 \cdot 10^{-14}$ |
| shape gradient against 4th-order central differences, IBM body: 6 Fourier coefficients ($k = 2..4$) of a body of fixed area, objectives drag, lift, pressure drop, dissipation; D2Q9, BGK and TRT, 96 × 56 channel ([`shape_fd_check.py`](adjoint/shape_fd_check.py), output [`shape_fd_check.txt`](adjoint/shape_fd_check.txt)) | 48 derivatives, worst relative difference $2.4 \cdot 10^{-7}$ (BGK), $5.1 \cdot 10^{-7}$ (TRT) |
| the same body as interpolated bounce-back, 158 links on a fixed raster ($q$ from 0.025 to 0.992); drag (momentum exchange), pressure drop, dissipation | 18 derivatives; 15 within $6.3 \cdot 10^{-7}$. Three small pressure-drop components (25 to 125 times smaller than the largest) differ by $1.3$, $1.1$ and $2.8 \cdot 10^{-6}$; relative to the largest component of each gradient, the worst difference is $5.7 \cdot 10^{-8}$ |
| D3Q19, an ellipsoid of 200 markers, its 3 semi-axes; drag and dissipation | 6 derivatives, worst $2.6 \cdot 10^{-10}$ |
| `python/tests/test_shape.py`: Fourier-body Jacobians against complex step, the one-step transpose through Python (BGK, TRT), small IBM and interpolated-link gradients against finite differences, rejected inputs (bad links, plain `adjoint()` with markers, a free-slip wall) | pass |

The finite differences limit these numbers, not the adjoint. A difference
of $J$ at $h = 10^{-4}$ carries the round-off of $J$ itself. The pressure drop
is a difference of two pressures near 1/3 and is known to a few $10^{-16}$, so
a gradient component of $3 \cdot 10^{-6}$ cannot be resolved better than about
$10^{-6}$ relative. A smaller step makes these components worse, not better
($h \approx 4 \cdot 10^{-5}$ gives $9.7 \cdot 10^{-6}$ for the same component;
with $h = 2 \cdot 10^{-5}$ the IBM case grows to $4 \cdot 10^{-6}$): that is
round-off. For interpolated bounce-back the step is also limited so that no
link fraction crosses the kink at $q = 1/2$:
$h_i = \min\big(10^{-4},\ 0.2\,\min_l |q_l - \tfrac12| / |\partial q_l/\partial p_i|\big)$.

**Drag minimization at fixed area.** The body has the area of a circle of
diameter $D = 20$ and 9 symmetric Fourier modes ($a_2, \dots, a_{10}$), with
$|a_k| \le 0.3\,D/2$. L-BFGS-B starts from the circle
([`shape_optimize.py`](adjoint/shape_optimize.py), logs and shapes in
`docs/adjoint/shape_<case>.log / .npz`). Each evaluation is one steady flow
and one steady adjoint.

![Drag minimization at fixed area with the shape adjoint](adjoint/shape_optimization.png)

*Top: initial (dashed) and optimized shapes. Bottom: drag coefficient
$C_D = F/(\tfrac12\rho U^2 D)$ at each evaluation. Left: Re = 0.48, IBM;
centre: the same with interpolated bounce-back, re-rastered at every
evaluation; right: Re = 40, IBM.*

| case | $C_D$, circle → final | evaluations | status |
|---|---|---|---|
| Re = 0.48, IBM, 256 × 192, velocity on inlet, top and bottom | 39.081 → 36.125 (−7.6 %) | 15 | converged: gradient norm 1.4 → $2 \cdot 10^{-4}$, no bound active ($\vert a_2\vert$ allowed up to $0.6\,D/2$; a first run with $0.3\,D/2$ stopped on that bound at 36.265) |
| Re = 0.48, interpolated bounce-back | 39.055 → 35.982 (−7.9 %) | 51, stopped by hand | stalled: after evaluation 14, $C_D$ alternates between 35.98 and 36.02 and improves by less than 0.01 %; $a_2$ is on its bound |
| Re = 40, IBM, 400 × 200 | 1.807 → 1.425 (−21 %) | 29 | converged with $a_2$ on its bound: the optimum under that bound, not the unconstrained one |

**Compared with Pironneau.** Pironneau (1974; only the abstract was read)
finds that the unit-area profile of least drag has a front end shaped like a
90° wedge. In 3D, Pironneau (1973) finds cones of 120°. The Re = 0.48
optimum is fore-aft symmetric, as the near-reversibility of such slow flow
suggests: the odd modes are at most 0.003, while $a_2 = 3.8$. The body is elongated, with
$L/D = 1.55$ and $H/D = 0.67$. Its ends are rounded, because 9 Fourier modes
cannot make a corner. A straight-line fit to the surface between 5 % and 25 %
of the length from each tip gives 47°. That number is the slope of the end
region, not a corner angle, so this run does not reproduce the 90° wedge and
is not a quantitative benchmark. Two further differences are the flow and the
box. Re = 0.48 is Oseen rather than Stokes flow at the scale of the box (the
Oseen length $\nu/U$ is $2D$). The free-stream boundary is $4.8D$ above and
below the body, and in 2D the low-Re drag depends on the far field (the
Stokes paradox). A quantitative comparison would need a richer shape
description (more modes, or marker positions with a smoothing filter) and a
larger box.

The two Re = 0.48 routes give slightly different drags for the same circle
(39.081 and 39.055), because the diffuse IBM interface and the interpolated
wall do not put the wall at exactly the same place. With interpolated
bounce-back, each re-raster changes the discrete problem. The gradient is
exact for the current raster, but $C_D$ jumps when a cell changes between
fluid and solid, and the line searches stall. Markers have no such jumps.
For optimization use the IBM route; the links give exact gradients for a
fixed raster.

### 15.4 Usage

```python
import numpy as np
import lattiflow as lf
from lattiflow import adjoint as adj, shape as sh

sim = lf.Solver((96, 56), tau=0.8)
wall = sim.add_boundary("wall")
inlet = sim.add_boundary("velocity", velocity=(0.03, 0))
outlet = sim.add_boundary("pressure", density=1.0)
g = np.zeros(sim.shape, np.uint8)
g[:, 0] = g[:, -1] = wall
g[0, 1:-1], g[-1, 1:-1] = inlet, outlet
sim.geometry = g
sim.set_uniform(1.0, (0.03, 0))

# a cylinder-derived body: Fourier modes k = 2..4 at the area of a D = 16 circle
body = sh.FourierShape(center=(32.3, 28.1), modes=4, area=np.pi * 8**2)
p = np.zeros(body.num_params)
X, w, dX, dw = body.markers(p)
sh.set_markers(sim, X, w)             # run() now uses the shape step
sim.run(40000)                        # steady state

r = sh.adjoint(sim, marker_force=(1, 0), tolerance=1e-10)   # J = drag on the markers
print(r["objective"], body.gradient(p, r))                  # J, dJ/dp
r = sh.adjoint(sim, adj.pressure_drop(sim, 0, 1, 94))       # any objective of §12
```

In `FourierShape` the radius is a function of the angle, which suits a round
body. An optimizer that makes the body slender needs modes of high order for the
two ends; these modes also bend the long sides, in waves that can be too short
for the markers to resolve, and the outline gets ripples. `CurveShape` takes any
smooth closed curve instead, as a function of the design variables `p` and of the
position `s` along the curve, from 0 to 2π. It has the same methods. An ellipse
of fixed area, with one design variable:

```python
def outline(p, s):                    # p[0] = 0 is the circle
    c = np.sqrt(1 + p[0]**2)
    return 32.3 + 8 * (c + p[0]) * np.cos(s), 28.1 + 8 * (c - p[0]) * np.sin(s)

body = sh.CurveShape(outline, n_markers=96)   # neighbours less than a cell apart for every shape
X, w, _, _ = body.markers([0.2])
sh.set_markers(sim, X, w)
sim.run(20000)
r = sh.adjoint(sim, marker_force=(1, 0), tolerance=1e-10)
print(r["objective"], body.gradient([0.2], r))              # J, dJ/dp[0]
```

For interpolated bounce-back, `body.links(p, nx, ny)` returns the cells inside
the curve, the links around it, $q$ and $dq/dp$. Mark the cells as a wall in
the geometry, call `sh.set_links(sim, cells, dirs, q)`, and pass
`links=dq` to `body.gradient`. In C++: `Solver::set_shape_markers`,
`set_shape_links`, `shape_objective`, `shape_adjoint`, `shape_tangent_step`
and `shape_adjoint_step` (`lattiflow.hpp`).
[`docs/adjoint/shape_optimize.py`](adjoint/shape_optimize.py) is the
optimization loop: steady flow, adjoint, chain rule, then L-BFGS-B (scipy),
with the area held fixed by eliminating $r_0$.
[`examples/adjoint_shape.py`](../examples/adjoint_shape.py) does the same in a
channel with a `CurveShape` for slender bodies, with the gradient check and an
animation of the shape.

**Limits.**

* Uniform `Solver` on one device, BGK or TRT, steady adjoint only.
* No refined grids and no MPI. These are possible next steps, not started.
* Markers are fixed during a run. Their velocity $\mathbf U$ is prescribed and
  not differentiated.
* The markers and links set here replace `add_geometry`'s IBM and
  interpolated walls, which the plain `adjoint()` still refuses.
* Links are topology-fixed. A cell that changes between fluid and solid is a
  jump in the discrete problem, not a derivative. Keep the raster fixed for
  finite differences. Re-rastering between optimization steps works, but the
  jumps stall the optimizer (§15.3); markers have no such jumps.
* In a closed box without a pressure boundary, interpolated bounce-back does
  not conserve mass exactly, so use a pressure outlet with links.
* `set_brinkman` and the shape step cannot be combined.

## 16. References

- Alexandersen J. (2023) A detailed introduction to density-based topology
  optimisation of fluid flow problems with implementation in MATLAB. Struct.
  Multidisc. Optim. (online 2022). doi:10.1007/s00158-022-03420-9; arXiv:2207.13695
- Alexandersen J., Aage N., Andreasen C. S., Sigmund O. (2014) Topology
  optimisation for natural convection problems. *Int. J. Numer. Methods
  Fluids* 76, 699–721. doi:10.1002/fld.3954 (title, authors, year, DOI
  checked; section 6.1 parameters and table II read from the paper).
- Alexandersen J., Sigmund O., Aage N. (2016) Large scale three-dimensional
  topology optimisation of heat sinks cooled by natural convection. *Int. J.
  Heat Mass Transf.* 100, 876–891. doi:10.1016/j.ijheatmasstransfer.2016.05.013
  (title, authors, year, DOI checked).
- Borrvall T., Petersson J. (2003) Topology optimization of fluids in Stokes
  flow. *Int. J. Numer. Methods Fluids* 41, 77–107. doi:10.1002/fld.426
  (title, authors and DOI checked; volume and pages from memory).
- Bouzidi M., Firdaouss M., Lallemand P. (2001) Momentum transfer of a
  Boltzmann-lattice fluid with boundaries. *Phys. Fluids* 13, 3452–3459.
  doi:10.1063/1.1399290 (title, authors, year, DOI checked).
- Dugast F., Favennec Y., Josset C., Fan Y., Luo L. (2018) Topology
  optimization of thermal fluid flows with an adjoint lattice Boltzmann
  method. *J. Comput. Phys.* 365, 376–404. doi:10.1016/j.jcp.2018.03.040
  (title, authors, year, DOI checked).
- Griewank A. (1992) Achieving logarithmic growth of temporal and spatial
  complexity in reverse automatic differentiation. *Optim. Methods Softw.* 1,
  35–54. (From memory, unverified.)
- Griewank A., Walther A. (2000) Algorithm 799: revolve: an implementation of
  checkpointing for the reverse or adjoint mode of computational
  differentiation. *ACM Trans. Math. Softw.* 26, 19–45. (From memory,
  unverified.)
- Krause M. J., Thäter G., Heuveline V. (2013) Adjoint-based fluid flow
  control and optimisation with lattice Boltzmann methods. *Comput. Math.
  Appl.* 65, 945–960. doi:10.1016/j.camwa.2012.08.007 (title, year, DOI
  checked).
- Łaniewski-Wołłk Ł., Rokicki J. (2016) Adjoint lattice Boltzmann for
  topology optimization on multi-GPU architecture. *Comput. Math. Appl.* 71,
  833–848. doi:10.1016/j.camwa.2015.12.043 (title, year, DOI checked).
- Peskin C. S. (2002) The immersed boundary method. *Acta Numerica* 11,
  479–517. doi:10.1017/S0962492902000077 (title, author, year, DOI checked;
  volume and pages from memory).
- Pingen G., Evgrafov A., Maute K. (2007) Topology optimization of flow
  domains using the lattice Boltzmann method. *Struct. Multidiscip. Optim.*
  34, 507–524. doi:10.1007/s00158-007-0105-7 (title, year, DOI checked).
- Pironneau O. (1973) On optimum profiles in Stokes flow. *J. Fluid Mech.*
  59, 117–128. doi:10.1017/S002211207300145X (title, year, DOI checked).
- Pironneau O. (1974) On optimum design in fluid mechanics. *J. Fluid Mech.*
  64, 97–110. doi:10.1017/S0022112074002023 (title, year, DOI checked).
- Squire W., Trapp G. (1998) Using complex variables to estimate derivatives
  of real functions. *SIAM Rev.* 40, 110–112. doi:10.1137/S003614459631241X
  (title, year, DOI checked).
- Tekitek M. M., Bouzidi M., Dubois F., Lallemand P. (2006) Adjoint lattice
  Boltzmann equation for parameter identification. *Comput. Fluids* 35,
  805–813. doi:10.1016/j.compfluid.2005.07.015 (title, year, DOI checked).
- Wang Q., Hu R., Blonigan P. (2014) Least squares shadowing sensitivity
  analysis of chaotic limit cycle oscillations. *J. Comput. Phys.* 267,
  210–224. doi:10.1016/j.jcp.2014.03.002 (title, year, DOI checked).
- Yaji K., Yamada T., Yoshino M., Matsumoto T., Izui K., Nishiwaki S. (2016)
  Topology optimization in thermal-fluid flow using the lattice Boltzmann
  method. *J. Comput. Phys.* 307, 355–377. doi:10.1016/j.jcp.2015.12.008
  (title, authors, DOI checked; online 2015).

Volume and page numbers not marked "checked" are from memory.

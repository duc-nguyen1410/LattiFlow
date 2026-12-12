# The discrete adjoint of the lattice Boltzmann method: a tutorial

This guide teaches how to compute **gradients of an LBM simulation with respect
to many parameters at once**, the basis of shape and topology optimization,
flow control and parameter identification. It derives the discrete adjoint
step by step for BGK, streaming, bounce-back and porous forcing. A short
runnable program, [`docs/adjoint/adjoint_demo.py`](adjoint/adjoint_demo.py),
implements every formula and checks the result against finite differences
and the complex-step derivative.

> **Status.** This is background for roadmap Wave F (adjoint-based
> optimization). Lattiflow itself has **no adjoint solver yet**; the demo is
> a stand-alone NumPy code (D2Q9, about 150 lines).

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
12. [Plan for Lattiflow](#12-plan-for-lattiflow)
13. [References](#13-references)

---

## 1. Why adjoints

Suppose a simulation depends on parameters $p = (p_1, \dots, p_P)$: the
porosity of every cell, the shape of a body, a wall velocity profile. We want
the gradient $dJ/dp$ of one scalar result $J$, such as drag, pressure drop,
flow rate or mixing.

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
\boxed{\;\Big(\big(\tfrac{\partial\mathcal{C}}{\partial f}\big)^T\mu\Big)_j
= (1-\omega)\,\mu_j + \omega\Big(a + \mathbf{b}\cdot\frac{\partial \mathbf{M}}{\partial f_j}\Big),
\qquad a = \sum_i \mu_i A_i,\;\; \mathbf{b} = \sum_i \mu_i \mathbf{B}_i\;}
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

## 12. Plan for Lattiflow

Roadmap Wave F, in order; each step comes with the checks of §6 as unit tests:

1. **Steady discrete adjoint, uniform solver, BGK.** Adjoint streaming,
   bounce-back, porous drag (`add_porous`) and BGK collision as Kokkos
   kernels. Objectives: flow rate, pressure drop, dissipation, force on a
   boundary. Gradient with respect to a per-cell porosity field.
2. **Topology optimization driver** in Python (MMA or optimality criteria),
   validated on Borrvall–Petersson's 2D benchmarks (diffuser, double pipe).
3. **TRT and MRT adjoints**, and the time-dependent adjoint with
   checkpointing, for periodic flows and flow control.
4. **Shape sensitivities** through IBM marker positions, and ECS optimal
   perturbations, which reuse the same adjoint kernels.

## 13. References

- Borrvall T., Petersson J. (2003) Topology optimization of fluids in Stokes
  flow. *Int. J. Numer. Methods Fluids* 41, 77–107. doi:10.1002/fld.426
  (title, authors and DOI checked; volume and pages from memory).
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
- Pingen G., Evgrafov A., Maute K. (2007) Topology optimization of flow
  domains using the lattice Boltzmann method. *Struct. Multidiscip. Optim.*
  34, 507–524. doi:10.1007/s00158-007-0105-7 (title, year, DOI checked).
- Squire W., Trapp G. (1998) Using complex variables to estimate derivatives
  of real functions. *SIAM Rev.* 40, 110–112. doi:10.1137/S003614459631241X
  (title, year, DOI checked).
- Tekitek M. M., Bouzidi M., Dubois F., Lallemand P. (2006) Adjoint lattice
  Boltzmann equation for parameter identification. *Comput. Fluids* 35,
  805–813. doi:10.1016/j.compfluid.2005.07.015 (title, year, DOI checked).
- Wang Q., Hu R., Blonigan P. (2014) Least squares shadowing sensitivity
  analysis of chaotic limit cycle oscillations. *J. Comput. Phys.* 267,
  210–224. doi:10.1016/j.jcp.2014.03.002 (title, year, DOI checked).

Volume and page numbers not marked "checked" are from memory.

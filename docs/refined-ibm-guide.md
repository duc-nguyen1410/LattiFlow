# Immersed bodies on block-refined grids: a tutorial

This guide explains how LattiFlow runs **immersed-boundary (IBM) bodies on the
block-refined solver** (`RefinedSolver`): where the markers live, what one
time step does on every level, how the force is converted between levels,
and how the body is kept away from level interfaces. Every formula below is
the one in the code (`include/lattiflow/detail/refined/refined_ibm.hpp`), and two
runnable scripts in [`docs/refined_ibm/`](refined_ibm/) compare the refined
solver with the regular solver on a uniform fine grid.

> **Status.** Bodies with prescribed motion (translation and rotation) work in
> 2D (D2Q9) and 3D (D3Q19, D3Q27), and so do spring-mounted bodies
> (fluid–structure interaction, §4.10).

```bash
# after building (docs/getting-started/installation.md), from the repository root:
export PYTHONPATH=build/release/python
python docs/refined_ibm/oscillating_cylinder.py --out docs/refined_ibm/oscillating            # 1-5 min on a GPU
python docs/refined_ibm/cylinder_re100.py --D 20 --steps 30000 --out docs/refined_ibm/re100_D20  # ~10 min
python docs/refined_ibm/cylinder_re100.py --D 40 --steps 40000 --out docs/refined_ibm/re100_D40  # ~30 min
python docs/refined_ibm/plot_validation.py      # needs matplotlib; writes validation.png
```

**Contents**

1. [The problem](#1-the-problem)
2. [The IBM of the regular solver in one page](#2-the-ibm-of-the-regular-solver-in-one-page)
3. [One body, one level](#3-one-body-one-level)
4. [The algorithm, step by step](#4-the-algorithm-step-by-step)
5. [Validation](#5-validation)
6. [Usage](#6-usage)
7. [Limits](#7-limits)
8. [Pitfalls and debugging](#8-pitfalls-and-debugging)
9. [References](#9-references)

---

## 1. The problem

The refined solver ([methods §14](methods.md#14-grid-refinement-refinedsolver))
covers the domain with blocks of $B^d$ cells ($B$ = 16, 32 or 64). A block on
level $L$ has cells of size $\Delta x_L = 2^{-L}$ (in level-0 cells) and
advances with $\Delta t_L = 2^{-L}$: level $L+1$ makes two steps for every
step of level $L$. The fine levels are where the resolution is, so they are
where the bodies are.

An immersed body is a cloud of **markers** on its surface that force the
fluid within two cells of them (Peskin's delta function). On a refined grid
that raises three questions:

1. **Which grid do the markers talk to?** A marker near an interface would
   touch cells of two levels with different sizes, time steps and units.
2. **When is the force applied?** The fine level makes $2^L$ steps per
   level-0 step; the body must follow the fluid at every one of them.
3. **In which units does the user see position, force and torque?** The
   level-$L$ lattice units differ from level to level.

LattiFlow's answers:

1. A body lives on **one level**: the finest level that covers it. All its
   markers are made at that level's resolution, and every cell within reach
   of its markers must belong to that level (§4.9). No marker ever touches an
   interface, so the IBM never has to deal with two grid sizes at once, and
   the interface coupling (§14.5 of methods) never sees an IBM force.
2. The IBM runs **at every step of that level**, inside `step_level(L)`,
   with exactly the same kernels as the regular solver (§4.7).
3. The API uses **level-0 lattice units** everywhere (§4.8).

```{image} pictures/ibm_on_level.png
:alt: A circular body with markers on its surface inside the fine cells of level 1, which coarse cells of level 0 surround. One marker reaches four by four cells. A dashed box, the body plus three cells, lies inside level 1
:width: 100%
:target: _images/ibm_on_level.png
```

*The three answers, and the margin that the check of §4.9 asks for. Click the picture to enlarge it.*

Why the finest level? The IBM error is set by the marker spacing and the
width of the delta function, both about one cell: an IBM body is only as
well resolved as the grid it sits on. Putting the markers on a coarser level
than the finest one available near the body would throw away the resolution
the user asked for. And requiring the whole support to sit inside one level
keeps the method identical to the uniform one, which is the easiest thing to
validate: with no refinement at all the refined solver reproduces the regular
solver to round-off (§5.1).

## 2. The IBM of the regular solver in one page

This section summarises [methods §13](methods.md#13-immersed-boundary-method-moving-bodies);
all of it carries over unchanged to one level of the refined grid.

```{image} pictures/ibm_step.png
:alt: Three drawings of a marker on the surface of a body and the 4 by 4 cells around it: the marker reads the velocity of the fluid, compares it with the velocity of the body, and pushes the same cells with a force
:width: 100%
:target: _images/ibm_step.png
```

*What one marker of a body does, four times in every time step. Click the picture to
enlarge it.*

**Markers.** The surface is cut into patches about 0.7 cells wide
(`kIbmSpacing`), one marker per patch at $\mathbf X_m$ with weight $w_m$
(patch length in 2D, area in 3D), moved 0.5 cell inwards along the normal
(`kIbmRetraction`, Breugem 2012).

**Delta function** (Peskin 2002): $\delta(\mathbf r) = \prod_a \phi(r_a)$ with

$$
\phi(r) =
\begin{cases}
\tfrac18\left(3 - 2|r| + \sqrt{1 + 4|r| - 4r^2}\right), & |r| < 1,\\
\tfrac18\left(5 - 2|r| - \sqrt{-7 + 12|r| - 4r^2}\right), & 1 \le |r| < 2,\\
0, & \text{otherwise}.
\end{cases}
$$

Cell $(i,j,k)$ has its centre at $(i+\tfrac12, j+\tfrac12, k+\tfrac12)$, so
a marker touches the 4×4 (2D) or 4×4×4 (3D) cells whose centres are less
than two cells away in every direction.

**Multi-direct forcing** (Wang et al. 2008), every time step, before
stream-collide:

1. $\rho$ and $\mathbf u_0 = (\mathbf j + \mathbf F_{other}/2)/\rho$ from the
   post-streaming populations, in a box around the body ($\mathbf F_{other}$:
   uniform body force and buoyancy).
2. $\mathbf f(\mathbf x) = 0$, $\mathbf F_m = 0$. Repeat $K = 4$ times
   (`kIbmIterations`):
   $$
   \mathbf u_m = \sum_{\mathbf x}\Big(\mathbf u_0 + \frac{\mathbf f}{2\rho}\Big)\delta(\mathbf x - \mathbf X_m),\quad
   \rho_m = \sum_{\mathbf x}\rho\,\delta(\mathbf x - \mathbf X_m),\quad
   \Delta\mathbf F_m = 2\rho_m(\mathbf U_m - \mathbf u_m),
   $$
   $$
   \mathbf F_m \mathrel{+}= \Delta\mathbf F_m,\qquad
   \mathbf f(\mathbf x) \mathrel{+}= \Delta\mathbf F_m\, w_m\, \delta(\mathbf x - \mathbf X_m),
   $$
   with the surface velocity $\mathbf U_m = \mathbf V + \boldsymbol\Omega\times(\mathbf X_m - \mathbf c)$.
3. Stream-collide with $\mathbf f$ added to the cell force (Guo et al. 2002
   forcing term).
4. Move the markers rigidly:
   $\mathbf X_m \leftarrow \mathbf c + \mathbf V + R(\mathbf X_m - \mathbf c)$,
   $\mathbf c \leftarrow \mathbf c + \mathbf V$ ($R$: rotation by
   $|\boldsymbol\Omega|$ about $\boldsymbol\Omega$).

**Force on the body** (with the internal-mass correction of Uhlmann 2005):

$$
\mathbf F_{body} = -\sum_m \mathbf F_m w_m + V_b\,\frac{\Delta \mathbf V}{\Delta t},\qquad
\mathbf T_{body} = -\sum_m (\mathbf X_m - \mathbf x_c)\times\mathbf F_m w_m .
$$

The second term of $\mathbf F_{body}$ is the inertia of the fluid enclosed by
the body (volume $V_b$): the IBM forces that fluid too, and the force needed
to accelerate it is not felt by the outside flow.

Why several iterations: neighbouring markers' delta functions overlap, so one
correction pass leaves a slip velocity at the surface; each further pass
corrects what the previous ones left.

## 3. One body, one level

At `build()` (or at `add_geometry()` if the grid is already built) each body
is **placed**:

1. Its markers are made once in level-0 units to get the centre $\mathbf c_0$
   (centroid of the marker cloud) and the radius $R_0$ (largest marker
   distance from the centre, plus the retraction 0.5, so it bounds the
   surface).
2. Its level $L$ is the level of the leaf block that contains $\mathbf c_0$.
3. The markers are made again **at that level's resolution**: the placement
   (scale and offset of the polygon or mesh) is multiplied by $2^L$, so the
   spacing (0.7) and retraction (0.5) are in level-$L$ cells, exactly as on a
   uniform grid of that resolution. The enclosed volume $V_{b,L}$ is the number
   of level-$L$ cells whose centre is inside the body, counted as `Solver` does
   on a uniform grid of that resolution.
4. The region check (§4.9) runs.

From then on the body works entirely in level-$L$ lattice units: its centre
$\mathbf c_L = 2^L \mathbf c_0$, its velocity $\mathbf V$ (the same number on
every level, see §4.8) and its angular velocity
$\boldsymbol\Omega_L = 2^{-L}\boldsymbol\Omega_0$ per level-$L$ step.

## 4. The algorithm, step by step

### 4.1 Finding a level's cells: the block lookup

On a uniform grid cell $(x,y,z)$ is `f(x, y, z)`; on a refined grid a level
is an unordered list of blocks. The IBM kernels of `ibm.hpp`
(`IbmInterpolate`, `IbmSpread`, `IbmMove`) are used unchanged; only the field
access is replaced by adapters (`BlockCellField`, `BlockCellMoments`) that
find the cell through a **block lookup** (`BlockLocator`):

- level-$L$ cell $(x,y,z)$ is in block $(\lfloor x/B\rfloor, \lfloor y/B\rfloor, \lfloor z/B\rfloor)$
  (after the periodic wrap of the level, $n_L = 2^L n_0$ cells per
  direction);
- a dense table over the bounding box of the level's blocks maps that block
  coordinate to the block index, or to a **void block** (index `nblocks`)
  where the level has no block;
- the cell inside the block is `Shape::index(x mod B, y mod B, z mod B)`.

The force field `f[3]` and the moment buffer have one extra block (the void
block) so that a lookup outside the level writes somewhere harmless instead
of out of bounds. The region check (§4.9) guarantees that no marker of a
correctly placed body reaches it.

### 4.2 Step 1: moments without the IBM force (`BlockIbmMoments`)

For every cell of a box around each body, from
$\lfloor \mathbf c_L - R_L\rfloor - 4$ to $\lceil \mathbf c_L + R_L\rceil + 4$
(level-$L$ cells):

- clear the IBM force field there, $\mathbf f = 0$;
- pull-stream the populations of time $t$ (`l.cur`, halos filled) with
  bounce-back at walls, as the stream-collide kernel does;
- $\rho = \sum_i f_i$, $\mathbf u_0 = (\sum_i \mathbf c_i f_i + \mathbf F_L/2)/\rho$
  with the level's uniform force $\mathbf F_L = 2^{-L}\mathbf F_0$, its
  buoyancy and its force per cell;
- boundary cells get $\rho = 0$ and are skipped by the interpolation.

This is `IbmMoments` of the regular solver with the block lookup; it is the
only new kernel besides the accumulation.

### 4.3 Steps 2–3: interpolation, correction, spreading

`IbmInterpolate` and `IbmSpread` run $K = 4$ times, over all markers of the
level, with the formulas of §2 in level-$L$ units: $\mathbf X_m$ in
level-$L$ cells, $w_m$ in level-$L$ lengths (2D) or areas (3D), and
$\mathbf U_m = \mathbf V + \boldsymbol\Omega_L\times(\mathbf X_m - \mathbf c_L)$
per level-$L$ step. The spreading uses atomic adds, since neighbouring markers
write to the same cells.

### 4.4 The force enters the collision

`BlockStreamCollide` (`refined_step.hpp`) adds the field to the cell force
right after the body force and buoyancy:

```cpp
ib.add(p, b, Fx, Fy, Fz);  // immersed bodies (IBM force field of this level)
```

`ib` (`RefinedIbmField`) is off on levels without a body, so other levels
pay one branch per cell. Everything else (Guo forcing, the half-force
velocity, TRT/MRT/LES) is the level's normal collision.

The outputs (`velocity()`, probes, VTK, zero-copy views) compute
$\mathbf u = (\mathbf j^* - \mathbf F/2)/\rho$ from the post-collision
populations with the same total force, IBM field of the last step included
(`block_cell_values(..., ib)` in `refined_output.hpp`), exactly as the regular
solver does; without it the velocity in the band around the markers would be
off by $\mathbf f/(2\rho)$.

### 4.5 Step 4: moving the body

After stream-collide and the buffer swap, `IbmMove` moves every marker of the
level by one level-$L$ step, $\mathbf X_m \leftarrow \mathbf c_L + \mathbf V + R_L(\mathbf X_m - \mathbf c_L)$,
and the host moves the centre, $\mathbf c_L \leftarrow \mathbf c_L + \mathbf V$.
$R_L$ is the rotation by $|\boldsymbol\Omega_L| = 2^{-L}|\boldsymbol\Omega_0|$.

### 4.6 Multi-direct forcing per level: summary

| Step | Kernel | Runs over | Formula |
|---|---|---|---|
| 1 | `BlockIbmMoments` | cells of each body's box | $\rho$, $\mathbf u_0 = (\mathbf j + \mathbf F_L/2)/\rho$, $\mathbf f = 0$ |
| 2 (×4) | `IbmInterpolate` | markers | $\mathbf u_m$, $\rho_m$, $\Delta \mathbf F_m = 2\rho_m(\mathbf U_m - \mathbf u_m)$, $\mathbf F_m \mathrel{+}= \Delta\mathbf F_m$ |
| 3 (×4) | `IbmSpread` | markers | $\mathbf f \mathrel{+}= \Delta \mathbf F_m w_m \delta$ |
| 3b | `IbmAccumulate` | markers | sums for `boundary_force()` (§4.8) |
| — | `BlockStreamCollide` | all cells of the level | $\mathbf f$ added to the force |
| 4 | `IbmMove` | markers | rigid motion by one level-$L$ step |

### 4.7 Timing across levels

```{image} pictures/ibm_substeps.png
:alt: Left: a time line. One step of level 0 holds two steps of level 1 and four steps of level 2. Each step of level 2 has four parts: fill the halos, force of the body, stream and collide, move the body. A circle below moves on by a quarter of the way after each of them. Right: a table with the factors from the units of level 2 to those of level 0.
:width: 100%
:target: _images/ibm_substeps.png
```

*One step of level 0 for a body on level 2. Left: each small step has the four parts of the listing below, and the body moves on
by a quarter of the way. Right: the factors of §4.8 for this level. Click the picture to enlarge it.*

`run(n)` calls `step_level(0)` $n$ times; `step_level(L, w)` is
(`refined_impl.hpp`):

```
step_level(L, w):
    fill_halos(L, w)          coarse/fine coupling at the current time of L
    ibm_forcing(L)            only if a body lives on L: steps 1-3b above
    stream_collide(L)         IBM field added to the force
    swap buffers
    ibm_.move(L)              only if a body lives on L: step 4
    store_moments(L)          records for the other levels
    step_level(L+1, 0); step_level(L+1, 1/2)
```

So a body on level $L$ is forced and moved $2^L$ times per level-0 step, each
time at the current time of its own level, exactly as a body on a uniform grid
of that resolution would be. The forcing happens after the halos are filled,
but it never reads them: the region check keeps the IBM support at least one
cell away from every halo (§4.9).

A prescribed velocity set with `set_body_motion()` between two `run()`
calls holds over all $2^L$ substeps of the following level-0 steps.

`begin_step()` at the start of each level-0 step clears the force sums; each
`ibm_forcing(L)` adds one substep to them.

### 4.8 Force, torque and units

**Units.** The whole API uses level-0 lattice units: positions in level-0
cells, time in level-0 steps, force per level-0 step. With acoustic scaling
($\Delta x_L = \Delta t_L = 2^{-L}$) a velocity is the same number on every
level, so `set_body_motion(velocity=...)` and `body_velocity()` need no
conversion. The other quantities convert as

| Quantity | level $L$ → level 0 | code |
|---|---|---|
| position | $\mathbf x_0 = 2^{-L}\mathbf x_L$ | `to_level0()`; in 2D $z$ is not scaled |
| angular velocity | $\Omega_0 = 2^{L}\Omega_L$ | `apply_motion()` |
| force (fluid density 1) | $\mathbf F_0 = 2^{-L(d-1)}\mathbf F_L$ | `fs` in `forcing()` |
| torque | $\mathbf T_0 = 2^{-Ld}\mathbf T_L$ | `fs` × `xs` |

The force rule follows from $\mathbf F = \rho\,\Delta x^{d}\,\Delta x/\Delta t^2$:
with $\Delta x_L = \Delta t_L = 2^{-L}$ a level-$L$ force unit is
$2^{-L(d-1)}$ level-0 force units. In 2D (force per unit length) the factor
is $2^{-L}$, in 3D $4^{-L}$. A drag coefficient
$C_D = 2F/(\rho U^2 D^{d-1})$ is the same number on every level, since $D$
scales as $2^L$.

**Per substep** `IbmAccumulate` adds, for every marker,

$$
\mathbf a_m \mathrel{+}= -2^{-L(d-1)}\, \mathbf F_m w_m ,\qquad
\mathbf b_m \mathrel{+}= 2^{-L}\mathbf X_m \times \big(-2^{-L(d-1)}\, \mathbf F_m w_m\big) ,
$$

and the host adds the internal-mass term
$2^{-L(d-1)}\,V_{b,L}\,(\mathbf V - \mathbf V_{last})$
($\mathbf V_{last}$: the velocity of the previous substep).

**`boundary_force(id, centre)`** returns the average over the
$n_{sub} = 2^L$ substeps of the last level-0 step:

$$
\mathbf F = \frac{1}{n_{sub}}\Big(\sum_m \mathbf a_m + \sum_{\text{substeps}} 2^{-L(d-1)} V_{b,L}\,\Delta\mathbf V\Big),\qquad
\mathbf T = \frac{1}{n_{sub}}\Big(\sum_m \mathbf b_m - \mathbf x_c \times \sum_m \mathbf a_m\Big),
$$

where $\mathbf x_c$ is `centre` in level-0 units. The minus sign makes
$\mathbf a_m$ the force *on the body* (minus the force of the markers on the
fluid), as in the regular solver; $\mathbf X_m$ is the position used in that
substep (before the move). The torque uses
$\sum (\mathbf X - \mathbf x_c)\times\mathbf F = \sum \mathbf X\times\mathbf F - \mathbf x_c\times\sum\mathbf F$,
so any centre can be asked for afterwards. As on the uniform grid, the torque
has no internal-mass term (rotational inertia of the enclosed fluid).

A velocity change $\Delta\mathbf V$ set before a level-0 step enters at the
first substep only, so the average gives
$2^{-L} \cdot 2^{-L(d-1)} V_{b,L} \Delta\mathbf V = V_{b,0}\,\Delta\mathbf V$
per level-0 step: the same as a uniform level-0 grid.

**Positions.** `body_position()` returns $2^{-L}\mathbf c_L$,
`body_displacement()` returns $2^{-L}(\mathbf c_L - \mathbf c_{L,start})$,
both after the last completed level-0 step.

### 4.9 Placement checks and automatic refinement

**The rule.** Every block that touches the box

$$
\lfloor \mathbf c_L - R_L \rfloor - 3 \;\le\; \mathbf x \;\le\; \lceil \mathbf c_L + R_L \rceil + 3
$$

(level-$L$ cells, $R_L$ = largest marker distance from the centre) must be a
block of level $L$. The margin 3 is the delta support (2 cells) plus one cell,
so that

- no marker reaches a cell of another level, a halo cell or the void block,
- the moments of step 1 never need a cell whose populations are interpolated
  from another level.

**When it is checked** (`check_region()`):

- at placement (`build()`, or `add_geometry()` after `build()`): failure
  throws `std::invalid_argument` (Python `ValueError`), naming the body, the
  level and the box, and suggesting `Refinement::near {id, level}` or a
  `RefineBox`;
- before every substep of the run: a body that has moved too close to an
  interface stops the run with `std::runtime_error` (Python `RuntimeError`).

**Automatic refinement around a body.** `Refinement::near` (Python
`refine_near={id: level}`) accepts the id of an IBM body: every block of the
level that intersects the cube of half-width

$$
R_0 + 4\cdot 2^{-L} + \tfrac12 \quad\text{(level-0 cells)}
$$

around the body's centre is refined to that level (and the 2:1 balance adds
the intermediate levels around it). The extra 4 level-$L$ cells cover the
3-cell margin of the check; the half level-0 cell covers the sampling of the
block test. This box is fixed at `build()`. With fixed blocks a body that moves
therefore needs a `RefineBox` over its whole path. With adaptive refinement
(`set_adaptive_refinement()`) the solver makes the blocks of the body's level
around it at every look at the flow, and they go with the body
([how](algorithms/refined_follow.md#shapes-and-bodies-that-move)).

**Static bodies** are not affected by any of this: `add_geometry()` with the
default `method="auto"` gives a resting body an interpolated wall, as on
`Solver`, and only `method="ibm"` or a motion makes it an IBM body. Use
`refine_near={id: level}` around a wall too
([grid refinement](user-guide/grid-refinement.md)).
`boundary_force(id, centre)` returns the force and torque on such a body too,
by momentum exchange over its links as on `Solver`
([grid refinement](user-guide/grid-refinement.md)): the value at the end of
the last level-0 step, in level-0 units.

### 4.10 Spring-mounted bodies

Along its free axes a spring-mounted body obeys
$m\ddot x + c\dot x + kx = F$ ([methods §13.1](methods.md#131-spring-mounted-bodies-fluidstructure-interaction)).
On a refined grid this equation is advanced on the level of the body, once
per step of that level, with the force of that step: the same scheme as
`Solver` on a uniform grid of that resolution. You give mass, stiffness and
initial velocity in level-0 units; with $\Delta x_L = \Delta t_L = 2^{-L}$ they
become

| Quantity | in level-$L$ units |
|---|---|
| mass (2D: per unit length) | $m_L = 2^{dL} m$ |
| stiffness | $k_L = 2^{(d-2)L} k$ (2D: unchanged) |
| damping coefficient | $c_L = 2^{(d-1)L} c$, with $c = 2\zeta\sqrt{km}$ |
| velocity | unchanged |

`body_history(id)` has one row per level-0 step: displacement and velocity at
its end, and the force averaged over its $2^L$ substeps (what
`boundary_force()` returns after that step). The check of §4.9 runs before
every substep, so with fixed blocks the refined box must cover the whole swing
of the body.

Measured on the CPU, double precision, BGK, two levels against the uniform
grid with the fine cell size:

| Case | Quantity | Refined | Uniform |
|---|---|---|---|
| Cylinder released in fluid at rest, $D = 24$ fine cells, $m^* = 2$ (`test_refined_ibm`) | period $T/T_n$ | 1.3759 | 1.3755 |
| | logarithmic decrement | 0.5642 | 0.5647 |
| Vortex-induced vibration, Re 100, $m^* = 10$, $U^* = 5$, $D = 16$ fine cells, 100 $D/U$ (56 036 cells against 152 004) | $A/D$ | 0.5560 | 0.5561 |
| | $f/f_n$ | 0.9657 | 0.9656 |
| | $C_D$ | 2.2102 | 2.2094 |
| The same with $D = 48$ fine cells, GPU (499 876 cells against 1 377 604; 124 s against 368 s), before the change of the coupling in 0.6.0 | $A/D$ | 0.5417 | 0.5418 |
| | $f/f_n$ | 0.9735 | 0.9734 |
| | $C_D$ | 2.2175 | 2.2171 |

## 5. Validation

The scripts are in [`docs/refined_ibm/`](refined_ibm/); the CSVs they wrote
are next to them, and `plot_validation.py` rebuilds the figure from the CSVs
alone. All runs: double precision, BGK, on the CUDA device.

### 5.1 No refinement: identical to the regular solver

`tests/test_refined_ibm.cpp`, case 1: a translating and rotating cylinder
(R = 6) in a periodic 64² box, 200 steps, new motion every 50 steps. With a
single level the refined solver must reproduce `Solver` exactly.

| | double, CPU | double, GPU | single, GPU |
|---|---|---|---|
| velocity field, max difference / $u_{max}$ | 1.6·10⁻¹⁴ | 1.5·10⁻¹⁴ | 8·10⁻⁶ |
| force, max difference / $\lvert F\rvert$ | 2.1·10⁻¹³ | 8·10⁻¹⁴ | 6·10⁻⁵ |
| torque, relative difference | 3·10⁻¹⁴ | 2·10⁻¹⁴ | 1·10⁻⁵ |
| centre position | 0 | 0 | 0 |

Round-off in double precision: the block lookup, the new moments kernel, the
force accumulation and the output all reproduce the regular solver.

### 5.2 Cylinder at Re = 100, refined vs uniform

`cylinder_re100.py`: channel $24D \times 6.4D$ (blockage about 1/6.4),
cylinder at $6D$ from the inlet, slightly off-centre, $U = 0.06$,
$Re = UD/\nu = 100$, static IBM cylinder.

- **uniform**: `Solver` with $D$ fine cells everywhere;
- **refined**: `RefinedSolver`, level-0 cells twice as large, a level-1 box
  from $3D$ upstream to $12D$ downstream and $\pm 2.5D$ across, plus
  `refine_near={cyl: 1}`; the body runs on level 1, i.e. with $D$ fine cells
  as well.

$C_D$ is averaged and $C_L'$ (amplitude) and $St = fD/U$ (from the zero
crossings of $C_L$) are measured over whole shedding periods of the second
half of the run.

| $D$ (fine cells) | grid | cells | $C_D$ | $C_L'$ | $St$ |
|---|---|---|---|---|---|
| 40 | uniform 960 × 256 | 245 760 | 1.8648 | 0.4523 | 0.2185 |
| 40 | refined, 2 levels | 184 320 | 1.8649 | 0.4521 | 0.2185 |
| | refined / uniform − 1 | | +0.003 % | −0.036 % | +0.009 % |
| 20 | uniform 480 × 128 | 61 440 | 1.8571 | 0.4258 | 0.2198 |
| 20 | refined, 2 levels | 49 152 | 1.8504 | 0.4251 | 0.2183 |
| | refined / uniform − 1 | | −0.36 % | −0.15 % | −0.65 % |

$D = 40$: 40 000 level-0 steps, statistics over 12 shedding periods
(`re100_D40.csv`); $D = 20$: 30 000 steps, 18 periods (`re100_D20.csv`).
The difference between the two grids is below the 1 %
target. Both $C_D$ and $St$ are above the unconfined values
($C_D \approx 1.35$; $St \approx 0.165$, Williamson 1996) because of the
blockage $1/6.4$ and the channel walls: the comparison is between grids, not
with the unconfined cylinder.

### 5.3 Prescribed motion: oscillating cylinder

`oscillating_cylinder.py`: the in-line oscillating cylinder of Dütsch et al.
(1998), $u_c(t) = -U_m\cos(2\pi t/T)$, $Re = U_m D/\nu = 100$,
$KC = U_m T/D = 5$ ($A/D = KC/2\pi = 0.80$), in fluid at rest, periodic box
$32D \times 16D$, $D = 20$ fine cells, $U_m = 0.05$, four periods. The
velocity is ramped in over the first period,
$u_c \cdot \tfrac12(1 - \cos \pi t/T)$ for $t < T$ (see "Noise at start-up",
§8). The refined run has a level-1 box over the whole path of the body plus
$2D$ in $x$ and $\pm 2.5D$ in $y$; both runs get the same velocity once per
level-0 step. The script compares the in-line force coefficient
$C_x = 2F_x/(U_m^2 D)$ per level-0 step over the last period.

| | max $\lvert C_x\rvert$, last period | refined vs uniform, max | rms |
|---|---|---|---|
| uniform, 640 × 320 | 3.368 | | |
| refined, 2 levels (69 632 cells vs 204 800) | 3.379 | 0.37 % | 0.33 % |

The body displacement is identical (0 difference), and the result does not
depend on the refined box: with a box 5D larger, or with $D = 40$
($\tau_f = 0.56$), the differences are 0.37 % / 0.33 % and 0.35 % / 0.34 %.
(`oscillating.csv`.)

![](refined_ibm/validation.png)

*Figure 1. (a) Drag and lift of the Re 100 cylinder, refined (dashed) vs
uniform (solid). (b) In-line force of the oscillating cylinder and its
position, last two periods.*

### 5.4 Tests

`tests/test_refined_ibm.cpp` (ctest `refined_ibm`) runs, on the CPU and the
GPU:

1. no refinement vs `Solver` (double and single precision);
2. a cylinder oscillating on level 1 (D = 12 fine cells, two periods): force history
   within 3 %;
3. placement: `refine_near` with a body id, level-0 position and
   displacement, refusal of a body too close to an interface, of a body that
   moves out of its level and of `WallMethod::Staircase`;
4. 3D smoke test: a sphere (D = 10 fine cells) moving at constant speed on
   level 1 of a 32³ grid vs the uniform 64³ grid. The level-1 box touches all
   eight level-0 blocks, so the whole domain is level 1 and the two runs agree
   to round-off (mean drag $-4.328056\cdot10^{-2}$ both). A 3D body near a
   real level interface has not been compared with a uniform grid.

`python/tests/test_refined_ibm.py` checks the Python API (units, errors, a
short refined-vs-uniform force comparison).

## 6. Usage

### 6.1 Python

In your own units, with the arguments of a uniform grid:
`lattiflow.Simulation(..., refine=...)` and `add_geometry(..., velocity=...)` or
`spring=...` ([units guide](units-guide.md#moving-and-spring-mounted-bodies)).
The class behind it, in lattice units of level 0:

```python
import numpy as np
import lattiflow as lf

NX, NY, U, D0 = 256, 64, 0.06, 10.0          # level-0 grid, inflow, diameter (level-0 cells)
sim = lf.RefinedSolver((NX, NY), tau=0.518)          # level 0: nu = U D0 / Re = 0.006
wall = sim.add_boundary("wall")
inlet = sim.add_boundary("velocity", velocity=(U, 0))
outlet = sim.add_boundary("pressure_extrapolated")
cyl = sim.add_geometry(lf.circle((60, 32.5), D0 / 2), method="ibm")


def geometry(x, y):                          # level-0 coordinates of cell centres
    ids = np.zeros(x.shape, np.uint8)
    ids[(y < 1) | (y > NY - 1)] = wall
    ids[x < 1] = inlet
    ids[x > NX - 1] = outlet
    return ids


sim.build(geometry=geometry, refine=[((40, 20), (160, 45), 1)], refine_near={cyl: 1})
sim.set_uniform(1.0, (U, 0))
print("body on level", sim.body_level(cyl))
for k in range(100):
    sim.run(100)
    (fx, fy), torque = sim.boundary_force(cyl)          # level-0 units, last level-0 step
    cd, cl = 2 * fx / (U**2 * D0), 2 * fy / (U**2 * D0)
```

A moving body: give `velocity=` / `angular_velocity=` to `add_geometry()` or
call `sim.set_body_motion(cyl, velocity=(vx, vy), angular_velocity=w)` between
runs (level-0 units: $w$ in radians per level-0 step);
`sim.body_position(cyl)`, `sim.body_displacement(cyl)` and
`sim.body_velocity(cyl)` report the motion. With fixed blocks the refinement
must cover the whole path (§4.9); with adaptive refinement the blocks go with
the body ([grid refinement](user-guide/grid-refinement.md#adaptive-refinement)).
[`examples/cylinder_refined_ibm.py`](../examples/cylinder_refined_ibm.py)
is a complete example, set up with `lattiflow.Simulation`.

### 6.2 C++

```cpp
#include "lattiflow/geometry.hpp"
#include "lattiflow/refined.hpp"

lattiflow::Config cfg;
cfg.lattice = lattiflow::Lattice::D2Q9;
cfg.nx = 256; cfg.ny = 64; cfg.tau = 0.518;
auto sim = lattiflow::make_refined_solver(cfg);

lattiflow::GeometryOptions o;
o.method = lattiflow::WallMethod::IBM;
o.velocity = {0.02, 0, 0};                       // level-0 cells per level-0 step
const lattiflow::CellId cyl = sim->add_geometry(lattiflow::circle_polygon({60, 32.5}, 5.0), o);

lattiflow::Refinement r;
r.boxes.push_back({{40, 20, 0}, {200, 45, 0}, 1});   // the body's path
r.near.push_back({cyl, 1});
sim->build({}, r);                               // geometry function: none here
sim->run(1000);
const auto f = sim->boundary_force(cyl, sim->body_position(cyl));  // Fx, Fy, Fz, Tx, Ty, Tz
```

## 7. Limits

- **One level per body.** A body cannot straddle an interface; a large body
  needs a refined region larger than itself plus 3 cells (plus the 2:1 balance
  layer of blocks around it).
- **Fixed blocks do not follow the body**: cover its whole path with a
  `RefineBox`, or turn on adaptive refinement (`set_adaptive_refinement()`),
  which makes the blocks of the body's level around it and moves them with it.
- **Free rotation on a spring in 2D only**, as on the uniform grid; a free body
  (`density=`) turns in 3D too.
- **Two bodies closer than about four cells** of their level interact
  through overlapping delta functions, as on the uniform grid.
- **No MPI** for the refined solver.
- **Not together with** a sponge layer, a drag or a rotation or a Brinkman
  field (`set_brinkman`): `run()` throws. A body force per cell
  (`set_body_force_field`) works with immersed bodies.
- The internal-mass correction covers translation only (no rotational
  inertia of the enclosed fluid), as on the uniform grid.

## 8. Pitfalls and debugging

**"must lie inside level L".** The body's box plus 3 cells of its level
leaves the level. Add `refine_near={id: L}` or a larger box. If a moving
body throws during `run()`, its refinement box ends before its path does.

**The body ended up on a coarser level than expected.** The level is the one
of the leaf block containing the centre *after* the 2:1 balance; check
`body_level(id)` after `build()` and plot `sim.blocks`.

**Internal mass.** Both solvers count the cells inside the body for the
enclosed volume $V_b$, the refined one on the level of the body. Up to 0.2.0
the refined solver took the exact polygon area or mesh volume instead, so the
$V_b\Delta\mathbf V$ term of an accelerating body differed (by 0.3 % of the
largest force for a cylinder of radius 6 cells); without refinement the force
now equals that of `Solver` to round-off (`test_refined_ibm`, "accelerating").

**Force units.** `boundary_force()` is in level-0 units (2D: per level-0
cell of length). To compare with a uniform grid of the fine resolution,
multiply the uniform force by $2^{-L(d-1)}$, or compare coefficients with $D$
in the units of each grid. The uniform `Solver` reports the force of its last
step; the refined one the mean over the $2^L$ substeps of the last level-0
step: average the uniform force over the same substeps. This holds for IBM
bodies. For a bounce-back wall of the `build()` geometry the refined solver
reports the force at the end of the last level-0 step, like `Solver`: compare
it with the uniform force of the same time.

**Noise at start-up.** A sudden start or an impulsive change of velocity
sends sound waves; in a periodic or closed box they bounce around for many
periods and the coarse levels damp and disperse them differently from a fine
grid. Example (§5.3 with an impulsive start, $u_c = -U_m$ at $t = 0$): the
force in the fourth period is still dominated by acoustic oscillations above
the 10th harmonic of the motion, and refined and uniform differ by 12 % (max)
/ 7.6 % (rms); the difference falls with $\tau$ (20 % at $\tau_f = 0.515$,
0.7 % at $\tau_f = 0.65$) and barely changes with the size of the refined
box (10.5 % with a box 5D larger). With the smooth ramp the same case agrees to 0.4 %. Ramp the
velocity, or average the force over the acoustic periods.

**τ on fine levels.** $\tau_L = 2^L(\tau_0 - \tfrac12) + \tfrac12$ grows on
fine levels; choose $\tau_0$ for the resolution you want *at the body*
(the scripts set $\tau_f$ from $Re$ and $D$ in fine cells and derive
$\tau_0$).

**Debugging order.**

1. Run without refinement (`build()` with no boxes): the result must match
   `Solver` with the same body (test case 1). If not, the bug is in the block
   lookup or the force plumbing, not in the coupling between levels.
2. Then refine the whole domain to level 1 (one box covering everything) and
   compare with `Solver` on the $2\times$ grid with the placement scaled by 2:
   again round-off, since no interface is involved.
3. Only then use a local box. A difference that appears now comes from the
   interface coupling (§14.5 of methods) or from the body being too close to
   it; move the box edges away and see if it goes.
4. On the CPU device (OpenMP) `printf` works inside the kernels; the
   function `RefinedIbm::force()` is plain host code that can be stepped
   through.

## 9. References

All checked against Crossref by title (2026-12-12).

- Breugem, W.-P. (2012). A second-order accurate immersed boundary method for
  fully resolved simulations of particle-laden flows. *J. Comput. Phys.* 231,
  4469–4498. doi:10.1016/j.jcp.2012.02.026 — marker retraction.
- Dupuis, A. & Chopard, B. (2003). Theory and applications of an alternative
  lattice Boltzmann grid refinement algorithm. *Phys. Rev. E* 67, 066707.
  doi:10.1103/PhysRevE.67.066707 — the level coupling of the refined solver.
- Dütsch, H., Durst, F., Becker, S. & Lienhart, H. (1998). Low-Reynolds-number
  flow around an oscillating circular cylinder at low Keulegan–Carpenter
  numbers. *J. Fluid Mech.* 360, 249–271. doi:10.1017/S002211209800860X — the
  oscillating-cylinder case of §5.3.
- Guo, Z., Zheng, C. & Shi, B. (2002). Discrete lattice effects on the forcing
  term in the lattice Boltzmann method. *Phys. Rev. E* 65, 046308.
  doi:10.1103/PhysRevE.65.046308 — forcing term.
- Peskin, C. S. (2002). The immersed boundary method. *Acta Numerica* 11,
  479–517 — the 4-point delta function. (The title lookup matched a reprint
  with another DOI; volume and pages as cited are unverified by DOI.)
- Uhlmann, M. (2005). An immersed boundary method with direct forcing for the
  simulation of particulate flows. *J. Comput. Phys.* 209, 448–476.
  doi:10.1016/j.jcp.2005.03.017 — internal-mass correction.
- Wang, Z., Fan, J. & Luo, K. (2008). Combined multi-direct forcing and
  immersed boundary method for simulating flows with moving particles.
  *Int. J. Multiphase Flow* 34, 283–302.
  doi:10.1016/j.ijmultiphaseflow.2007.10.004 — multi-direct forcing.
- Williamson, C. H. K. (1996). Vortex dynamics in the cylinder wake. *Annu.
  Rev. Fluid Mech.* 28, 477–539. doi:10.1146/annurev.fl.28.010196.002401 —
  Strouhal number at Re 100.

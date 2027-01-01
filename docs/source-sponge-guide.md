# Scalar source terms and sponge layers

Two additions to the uniform `Solver` (2D and 3D, every lattice and collision
operator, CPU and GPU) and to `RefinedSolver` (§7):

- a **source term** in the equation of a scalar, for heating, a reaction at a
  given rate, or a background gradient that has been taken out of the scalar
  (stratified flow in perturbation form);
- a **sponge layer**: a region where the flow and the scalars are relaxed
  towards target values, so that waves and vortices leave an open domain
  without reflection, or a background profile is held.

Formulas in the code: [algorithms/scalar.md](algorithms/scalar.md) (source
term) and [algorithms/forcing.md](algorithms/forcing.md) (sponge force). All
values are in lattice units (cell size 1, time step 1).

Both take an argument called `rate`, with different meanings:

| | Source: `set_scalar_source(i, rate=q)` | Sponge: `set_sponge(rate)` |
|---|---|---|
| Term | $+q$ in the equation of $C$ | $-\sigma\,(\mathbf{u} - \mathbf{u}_t)$ for the velocity, $-\sigma\,(C - C_t)$ for the scalars you name |
| Unit | scalar per time (K/s in `Simulation`) | 1 per time (1/s) |
| Effect | adds the same amount at all times, whatever $C$ is | pulls towards a target; the difference decays as $e^{-\sigma t}$ |

## 1. Source terms

### 1.1 The equation

For scalar $i$

$$
\frac{\partial C_i}{\partial t} + \nabla\cdot(C_i\,\mathbf{u}) = D_i \nabla^2 C_i + Q_i,
\qquad
Q_i = r_i + \mathbf{g}_i\cdot\rho\mathbf{u} + q_i(\mathbf{x}) .
$$

| Part | Meaning | Argument |
|---|---|---|
| $r_i$ | a constant rate (per time step) | `rate` |
| $\mathbf{g}_i\cdot\rho\mathbf{u}$ | proportional to the velocity, with a constant vector $\mathbf{g}_i$ | `velocity` |
| $q_i(\mathbf{x})$ | a rate per cell | `field` |

```python
sim.set_scalar_source(i, rate=0.0, velocity=(0, 0, 0), field=None)
```

```cpp
lattiflow::ScalarSource src;      // rate, velocity, field (nx*ny*nz values, C order)
src.velocity = {0.0, -gamma, 0.0};
sim->set_scalar_source(i, src);
```

A new call replaces the source of that scalar; the defaults remove it. The
value of the scalar does not jump when the source changes, and it does not
matter whether the source is set before or after `set_scalar`.

### 1.2 A background gradient: the perturbation form

```{image} pictures/background_gradient.png
:alt: Three colour squares: the temperature, warm above and cold below, is the sum of a fixed background, linear in y, and a computed departure that is periodic. Right: fluid that rises keeps its temperature and is then colder than the background around it
:width: 100%
:target: _images/background_gradient.png
```

*The temperature as a fixed background and a departure T′ that is computed. T′ is small, and it can be periodic although
the full temperature is not. The fields are drawn from formulas. Click the picture to enlarge it.*

Write a stratified scalar as a fixed linear background plus a perturbation,
$T = \bar T + T'$ with $\bar T = -\gamma_T\, z$ ($z$ the vertical coordinate).
Because $\bar T$ is linear, its diffusion vanishes, and what is left of
its advection is $\mathbf{u}\cdot\nabla\bar T = -\gamma_T\, w$:

$$
\frac{\partial T'}{\partial t} + \mathbf{u}\cdot\nabla T' = \kappa \nabla^2 T' + \gamma_T\, w .
$$

This is a source proportional to the vertical velocity $w$:
`velocity=(0, gamma_T)` in 2D (y vertical), `(0, 0, gamma_T)` in 3D. In
general, a background gradient $\nabla\bar C = \mathbf{G}$ gives
`velocity = -G`. Salinity has the same form with $\gamma_S$. The buoyancy of
the perturbations, $b' = g\,(\alpha T' - \beta S')$, is the Boussinesq force
that `add_scalar(..., expansion=...)` and `gravity` already provide
([scalars](user-guide/scalars.md)); the hydrostatic part of the background
needs no force.

The perturbation form has two advantages. The domain can be periodic in the
vertical, or end in sponge layers, although the full scalar is not periodic.
And in single precision the small perturbation is not lost against a large
background value.

The source uses the mass flux $\rho\mathbf{u}$ of the flow step, with the
velocity that includes the half force: the same flux that advects the scalar
([algorithms/time_step.md](algorithms/time_step.md)). The perturbation form
is then the full equation with the background subtracted, also where the
density of the weakly compressible flow differs from 1 by $O(\mathrm{Ma}^2)$.

### 1.3 The scheme

The source enters the D2Q5 / D3Q7 collision at second order in time. With
$m = \sum_i h_i$ after streaming,

$$
C = m + \tfrac12 Q,\qquad
h_i^* = h_i - \omega\,\big(h_i - h_i^{eq}(C)\big) + \big(1 - \tfrac{\omega}{2}\big)\, w_i\, Q\,\big(1 + \mathbf{c}_i\cdot\rho\mathbf{u}/c_s^2\big).
$$

The half source in the value and the factor $1 - \omega/2$ belong together:
they are the scalar counterpart of the Guo forcing of the flow. The derivation
is in [algorithms/scalar.md](algorithms/scalar.md).

### 1.4 With `Simulation`: the source is given in `add_scalar`

`lattiflow.Simulation` ([units guide](units-guide.md)) takes the source where
the scalar is added, in your own units. Both arguments are optional; without
them the scalar has no source term at all.

| Argument of `Simulation.add_scalar` | Meaning | Unit |
|---|---|---|
| `source=` | amount of the scalar created per unit time: a number for the same everywhere, an array of shape `sim.shape` for a value per cell, a function `f(x, y[, z])` of position (m), or `f(x, y[, z], t)` of position and time (s) | scalar unit per second |
| `background_gradient=` | gradient $\mathbf{G}$ of a linear background; the scalar is then the perturbation about it (section 1.2), and the term $-\mathbf{G}\cdot\mathbf{u}$ is added for you | scalar unit per metre, one number per axis |

```python
T = sim.add_scalar(kappa, buoyancy=(0.0, b), background_gradient=(0.0, G))   # T' about T = G y
S = sim.add_scalar(kappa_s, source=heater)        # a rate per cell
perturbation = sim.scalar(T)                      # what the solver carries
whole = sim.scalar(T, total=True)                 # G . x + T', x from sim.coordinates()
```

The background is zero at the origin of the coordinates of the domain, so
`scalar(i, total=True)` is the perturbation plus $\mathbf{G}\cdot\mathbf{x}$
at the cell centres of `sim.coordinates()`. Initial values, boundary values
and sponge targets of such a scalar are values of the perturbation.
`print(sim)` names the background gradient and the source of each scalar.

`Simulation.set_scalar_source(i, rate, velocity, field, every)` is the call for
changing a source during a run. `rate` may be a function of time and `field`
the functions of `source=`. It replaces the source given before, also
the `source` of `add_scalar`. The background gradient is not a source and
stays: its term is kept in every call, and `velocity` of
`set_scalar_source` comes on top of it. The result is the same, bit for bit,
as `set_scalar_source(i, velocity=-G)` on a scalar added without a
background (`python/tests/test_scalar_background.py`).

**A source that depends on time.** The scalar that the solver stores holds half
of the source of a step, and the getters add it
([section 1.3](#13-the-scheme)). A source that is held during a step is
therefore second order in time when it is taken at the middle of the step, and
the scalar does not jump when the source changes. `Simulation` evaluates the
function at the middle of the steps for which the value holds: at
$(n + k/2)\,\Delta t$ for the steps $n$ to $n + k$, where $k$ is `every=` in
steps (1 without it). The same time serves all levels of a refined grid.

A body force is different. The velocity is read from the stored populations
(after the collision) as $\mathbf{j}^* - \mathbf{F}/2$ with the force of the last step, so the force of the step $n \to
n + 1$ must be the one at $t_{n+1}$; the velocity is then the sum of the forces
by the trapezoidal rule. With `every=` it is taken at $(n + (k+1)/2)\,\Delta
t$. The time is the same on every level of a refined grid: there a changed force
acts half a level-0 step after the last step on all levels. A force function of time sets the start
state again, so that the velocity at $t = 0$ is the given one and no half of
the first force stays behind ([known issue 22](known-issues.md)). Tests
against exact solutions: `python/tests/test_units_functions.py`; cost and use:
[units guide](units-guide.md#forces-and-sources-that-depend-on-time).

## 2. Sponge layers

### 2.1 The equations

A rate field $\sigma(\mathbf{x}) \ge 0$ (per time step), a target velocity
$\mathbf{u}_t$ and a target $C_{t,i}$ for each scalar that is to be relaxed:

$$
\mathbf{F} = -\sigma\,\rho\,(\mathbf{u} - \mathbf{u}_t)
\quad\text{in the momentum equation},\qquad
Q_i = -\sigma\,(C_i - C_{t,i})
\quad\text{in the equation of scalar } i .
$$

Where $\sigma = 0$ nothing changes. $1/\sigma$ is the relaxation time in time
steps.

```python
sim.set_sponge(rate, velocity=(0, 0, 0), scalars=None)
```

| Argument | Meaning |
|---|---|
| `rate` | array of shape `sim.shape`, $0 \le \sigma < 2$; `None` removes the sponge |
| `velocity` | target velocity: a vector, or a profile of shape `(dim, *sim.shape)` (the layout of `sim.velocity()`) |
| `scalars` | one entry per scalar: a number, a profile of shape `sim.shape`, or `None` (not relaxed). Default: no scalar is relaxed |

```cpp
lattiflow::Sponge sp;
sp.rate = lattiflow::sponge_ramp({nx, ny, nz}, {0, 60, 30, 30, 0, 0}, 0.02);  // x+, y-, y+
sp.velocity = {U, 0.0, 0.0};           // or sp.velocity_field: dim*nx*ny*nz values
sp.scalars = {0.0};                    // or sp.scalar_fields[i]: nx*ny*nz values; NaN = not relaxed
sim->set_sponge(sp);
```

There is one sponge per solver; a new call replaces it. A constant target
costs no memory; a profile is stored per cell (one value per cell and
component).

### 2.2 The usual layers: `sponge_ramp`

```python
rate = lf.sponge_ramp(sim.shape, {"x+": 60, "y-": 30, "y+": 30}, rate=0.02)
```

builds layers next to the named faces (`x-`, `x+`, `y-`, `y+`, `z-`, `z+`)
with the given thickness in cells. Inside a layer

$$
\sigma = \sigma_{max}\,(1 - d/w)^2 ,
$$

with $d$ the distance of the cell centre from the face and $w$ the thickness:
zero at the inner edge, so that a wave enters the layer without seeing a
jump, and rising to the peak `rate` at the face. Where layers overlap the
larger value is taken. Any other array works too (a mask around a region, a
uniform rate).

How strong: a wave that crosses the layer at speed $c$ is damped by
$\exp(-\int\sigma\,dx / c)$, which for this ramp is
$\exp(-\sigma_{max} w / (3c))$ one way. The exponent should be 3 or more, and
the layer at least one wavelength thick. A layer that is too strong and too
thin reflects at its inner edge.

```{image} pictures/sponge_layers.png
:alt: A domain with a cylinder and three shaded layers in which waves fade, and the rate of one layer rising from zero at its inner edge to the peak at the face
:width: 100%
:target: _images/sponge_layers.png
```

*Left: the three layers of the lee-wave example of §4, drawn to scale, with the thickness in cylinder
diameters and the rate in U/D. Right: the rate across one layer. Click the picture to enlarge it.*

### 2.3 Target profiles: holding a shear

A target may vary in space. To hold a background shear $U(y) = S\,y$ against
viscous decay, relax to the profile; an inlet with the same profile feeds it:

```python
y = np.broadcast_to(np.arange(sim.shape[1]) - 0.5, sim.shape)   # wall at y = 0
target = np.zeros((2,) + sim.shape)
target[0] = S * y
sim.set_sponge(np.full(sim.shape, 1e-3), velocity=target, scalars=[G * y])
```

The argument `scalars` holds a linear scalar profile in the same way. With a
uniform rate and nothing else acting, the difference to the target decays as
$e^{-\sigma t}$ in every cell (§4).

### 2.4 How it is computed, and the limit on the rate

The sponge force depends on the velocity, and in the forcing scheme of the
lattice Boltzmann method the velocity contains half the force,
$\rho\mathbf{u} = \sum_i \mathbf{c}_i f_i + \mathbf{F}/2$. LattiFlow solves
the two relations together in every cell instead of using the velocity of
the previous step:

$$
\mathbf{u} = \frac{\mathbf{j} + \mathbf{F}_b/2 + \sigma\rho\,\mathbf{u}_t/2}{\rho\,(1 + \sigma/2)},
$$

with $\mathbf{j} = \sum_i\mathbf{c}_i f_i$ and $\mathbf{F}_b$ the other forces
at the cell (body force, buoyancy). The scalars are treated the same way,
$C = (m + \ldots/2)/(1 + \sigma/2)$. The result is the Crank–Nicolson rule:
per time step a difference to the target is multiplied by

$$
\frac{1 - \sigma/2}{1 + \sigma/2} .
$$

- **Stability:** the factor is below 1 in magnitude for every $\sigma > 0$,
  so the sponge cannot make a run unstable.
- **Limit:** $0 \le \sigma < 2$ is required, and `set_sponge` raises an error
  otherwise. At $\sigma = 2$ the factor is zero and the velocity of a cell can
  no longer be read back from its populations; above 2 the difference would
  change sign every step.
- **Accuracy:** the decay rate is $\sigma\,(1 + \sigma^2/12 + \ldots)$, so it
  equals $\sigma$ within 1 % for $\sigma \le 0.3$. Typical sponges use
  $\sigma_{max}$ between 0.005 and 0.1.

The sponge adds to the body force and to buoyancy. In a porous zone it adds
to the Darcy drag (the drag coefficients add). The density is not relaxed:
the sponge takes momentum and scalar out, not mass.

### 2.5 A drag in the equations: `set_drag`

A sponge is a numerical tool: layers near open faces that absorb what reaches
them. A drag that belongs to the equations has its own call, with one rate per
velocity component, in the whole domain, towards zero:

```python
sim.set_drag((rate_x, rate_y))      # du_x/dt = ... - rate_x u_x,  du_y/dt = ... - rate_y u_y
```

It is computed like the sponge, so §2.4 holds for each component with its own
rate. A drag and a sponge cannot be used together yet. In C++ it is the member
`directions` of `Sponge`, a factor of the rate per component.

The use it was made for is the flow of a conducting fluid in a strong imposed
magnetic field along $y$. When the flow does not change the field (the
quasi-static limit), the magnetic force in 2D is $-Q\nu\,u_x/H^2$ along $x$ and
nothing along $y$, with $Q$ the Chandrasekhar number for the length $H$. In
`Simulation` with $H = 1$:

```python
sim.set_drag((Q * nu, 0))
```

[`examples/magnetoconvection.py`](../examples/magnetoconvection.py) is the
complete case, written for the departure T' from the conduction profile
(`background_gradient=(0, -1)` in `add_scalar`), so that the run starts without
pressure waves. In 3D the force needs the electric potential and is not this
simple drag; it is not available.

#### The limit of a drag that is a formula

`set_drag` takes one constant rate per component. A drag that depends on the place or on the speed can be a
[formula](user-guide/own-terms.md), for example `lf.formula(lambda u, v: (-k * u, -k * v))`. A formula cannot be
solved together with the velocity as in §2.4. It takes the velocities of the steps before
([algorithm](algorithms/formula.md)): with $\mathbf{G}_n = -k\,\mathbf{u}_n$, the force of the next step is

$$
\mathbf{F}_{n+1} = \mathbf{G}_n + \mathbf{G}_{n-1} - \mathbf{G}_{n-2} .
$$

What does this do to a small disturbance? In lattice units ($\rho = 1$, $k$ per time step) take one that grows by the
factor $\lambda$ per step, $u_n \propto \lambda^n$.

- **The same velocity everywhere.** A step gives $u_{n+1} = u_n + (F_n + F_{n+1})/2$, so
  $\lambda^4 = \lambda^3 - \tfrac{k}{2}(\lambda^3 + 2\lambda^2 - 1)$. All roots have $|\lambda| \le 1$ up to $k = 0.72$.
- **A velocity $u_x$ that changes its sign from cell to cell along x.** The populations carry it one cell on in every step, so it
  changes its sign in time too. Viscosity does not act on it. Now $u_{n+1} = -u_n + (F_{n+1} - F_n)/2$, and with
  $\lambda = -\mu$: $\mu^4 = \mu^3 + \tfrac{k}{2}(\mu^3 - 2\mu - 1)$. For small $k$ this is $\mu = 1 - k$, a decay as wanted, but above
  $k = 0.338$ another root is larger than 1.

The second case sets the limit. The largest stable $k$ over all wavelengths and directions, from the full equations of
D2Q9:

| $\tau$ | 0.501 | 0.505 | 0.51 | 0.55 | 0.6 | 0.7 to 1 | 1.5 | 2 |
|---|---|---|---|---|---|---|---|---|
| BGK | 0.002 | 0.010 | 0.020 | 0.10 | 0.20 | 0.34 | 0.33 | 0.22 |
| TRT, $\Lambda = 3/16$ (less near $\tau = \tfrac12$, [as in every run](collision-guide.md#32-the-magic-parameter-λ)) | 0.25 | 0.34 | 0.34 | 0.34 | 0.34 | 0.34 | 0.31 | 0.20 |

BGK close to $\tau = \tfrac12$ holds only $2\,(\tau - \tfrac12)$. Runs of 3000 steps with small noise agree, in 2D and 3D:
0.33 holds and 0.36 grows, with BGK at $\tau = 0.8$ and with TRT (in 3D also MRT) at $\tau = 0.51$. BGK at $\tau = 0.51$ holds 0.018 and fails
at 0.024, and at $\tau = 2$ (2D) it holds 0.21 and fails at 0.24. The test `test_drag_limit.py` checks that the warning comes where a run
fails.

So a run and [`lattiflow.check`](user-guide/preflight.md) warn above 0.33, or above a lower value:

- 0.2 if $\tau > 1.5$;
- $2\,(\tau - \tfrac12)$ with BGK, also with an eddy viscosity (`smagorinsky=`), because a weak flow has none;
- $0.2 + 40\,(\tau - \tfrac12)$ with TRT and MRT, which counts below $\tau = 0.5033$. At $\tau = 0.501$ runs hold 0.24 and
  fail at 0.26 (3D).

A smaller time step (a lower `lattice_velocity`) makes $k$ smaller. With BGK close to $\tau = \tfrac12$ that does not help,
because the limit becomes smaller too. Use `collision="trt"` there.

### 2.6 A rotating frame: `set_rotation`

In a frame that rotates, the Coriolis force $-\mathbf{f}\times\mathbf{u}$ acts on
the fluid. $\mathbf{f}$ is the Coriolis parameter, twice the rotation rate:

```python
sim.set_rotation(f)                 # about z: du_x/dt = ... + f u_y,  du_y/dt = ... - f u_x
sim.set_rotation((fx, fy, fz))      # 3D, any axis; (0, f, 0) when y is the vertical
```

The centrifugal force is left to the pressure. Like the sponge, the force is
solved together with the velocity it depends on, here as a 3 × 3 system in each
cell. For a uniform flow the Coriolis force then turns the velocity by the angle
$2\arctan(f\Delta t/2)$ per time step and keeps its size: it does no work, as
in the exact equations. $|f|\,\Delta t$ must stay below 2.

It can be combined with `set_drag`. In C++ it is the member `rotation` of
`Sponge`.

On a uniform 3D grid it can also be combined with a sponge layer (`set_sponge`;
not with a drag and a sponge at once). The two forces are then solved together
with the velocity,
$\mathbf{F} = -\sigma\rho\,(\mathbf{u} - \mathbf{u}_t) - \rho\,\mathbf{f}\times\mathbf{u}$:
the target belongs to the sponge alone. In a uniform flow the difference to the
velocity at which the two forces cancel,
$W_\infty = \sigma W_t / (\sigma + i f)$ for $W = u + i v$ and a rotation about
$z$, is multiplied per step by
$\big(1 - (\sigma + i f)\Delta t/2\big) / \big(1 + (\sigma + i f)\Delta t/2\big)$.
In lattice units `Solver.set_rotation` also takes one vector per plane of the
$z$ axis, an array of shape `(nz, 3)` (§8.4).

**In 2D a constant $f$ usually changes nothing.** In an incompressible flow in
the plane, between walls or in a periodic box, the pressure balances the Coriolis
force and the velocity stays the same. Rotation matters with all three velocity
components: Ekman layers, rotating convection, inertial waves. Use a 3D grid for
these.

## 3. With other features

| Combination | Status |
|---|---|
| `Solver`, 2D and 3D, D2Q9 / D3Q19 / D3Q27, BGK, TRT, MRT, HRR, Smagorinsky, CPU and GPU | supported |
| body force, gravity and buoyancy, porous zones, walls, inlets, outlets, static bodies (`add_geometry`, bounce-back) | supported |
| MPI (`Config::mpi_comm`) | supported; the results equal the one-device run bit for bit |
| probes, VTK output, post-processing (`derived`, reductions, averages) | supported; they read the velocity and the scalars with the sponge and the source taken into account |
| `RefinedSolver` | supported, see §7 |
| sponge with a rotation (`set_rotation`), 3D, uniform and refined grids | supported, also with a Stokes drift (§8) |
| sponge with a drag (`set_drag`); sponge with a rotation in 2D | not yet: the second of the two calls raises `NotImplementedError` (with `Simulation` on a refined grid: the first `run`) |
| sponge with moving (IBM) bodies | not yet: `run` raises an error |
| porous zones with a rotation, or with a drag that differs between the components | not available: `run` raises an error |
| sponge with a phase field | not yet: `run` raises an error |
| adjoint, tangent and shape functions (`adjoint`, `tangent_step`, `set_brinkman`, …) with a sponge or a source | not yet: they raise an error that names the sponge or the source |
| `lattiflow.ecs` with a drag, a rotation, or a sponge that relaxes the velocity only | supported on `Solver` and `RefinedSolver` |
| `lattiflow.ecs` with a steady source (a background gradient) | supported on `Solver` and `RefinedSolver` |
| `lattiflow.ecs` with a sponge that relaxes a scalar | not yet: `FlowMap` raises `NotImplementedError` |

**Checkpoint and restart.** The source and the sponge are part of the set-up,
like the body force, gravity and porous zones: they are not in the checkpoint
file. Build the solver with the same script, including `set_scalar_source`
and `set_sponge`, then call `load_checkpoint`. The run then continues bit for
bit (`python/tests/test_source_sponge.py`).

**When nothing is set** the solver runs the kernels without these features,
which receive the same data and do the same arithmetic as before. A rate array
of zeros, or a source with zero rate, zero vector and a zero field, counts as
nothing set. Against the version before these features, 11 of 14 test cases
(BGK, single precision, porous zones, 3D, flow only) are identical bit for
bit. TRT and MRT in double precision with buoyant scalars differ in the last
digits (10⁻¹⁵ after 200 steps): the compiler fuses multiplications and
additions differently there; compiled with `-ffp-contract=off` the two
versions are identical in these cases too.

## 4. Example: lee waves behind a cylinder

[`examples/lee_waves.py`](../examples/lee_waves.py) puts both features
together: a linearly stratified stream past a cylinder in perturbation form,
with sponge layers at the top, at the bottom and in front of the outlet.

```bash
python examples/lee_waves.py --device cpu
```

The script works in units of the cylinder diameter D and the inflow speed U,
through `lattiflow.Simulation` ([units guide](units-guide.md)). The scalar is
the temperature perturbation in units of Γ D, so the coefficients are the
dimensionless numbers themselves:

```python
# T' about the background T = y: the gradient (0, 1) gives the source Q = -v
T = sim.add_scalar(kappa, buoyancy=(0.0, 1.0 / Fr**2),   # kappa = 1 / (Re Pr); Fr = U / (N D)
                   background_gradient=(0.0, 1.0))
rate = sim.sponge_ramp({"x+": 4.0, "y-": 2.0, "y+": 2.0}, rate=6.4)   # thickness in D, rate in U / D
sim.set_sponge(rate, velocity=(1.0, 0.0), scalars=[0.0])
```

The peak rate 6.4 U/D is 0.02 per time step on the default grid.

![Lee waves behind a cylinder](lee_waves.png)

*Stratified flow past a cylinder at Re = 100 and Froude number U/(N D) = 0.4,
384 × 192 cells, 30 D/U (9 600 steps). Top: temperature
perturbation; bottom: vertical velocity. The fluid lifted by the cylinder
oscillates at the buoyancy frequency while it moves downstream. The
wavelength of the vertical velocity behind the cylinder, measured along the
line y = D, is 2.91 D; the linear estimate 2πU/N is 2.51 D (the wake is not a
linear wave, so only the order of magnitude is expected to agree). The waves
fade inside the sponge layers (dashed lines) instead of returning through the
periodic top and bottom: the vertical velocity in the last cells before the
top is 5 × 10⁻⁴ U.*

## 5. Validation

All numbers are from `tests/test_source_sponge.cpp` (C++) and
`python/tests/test_source_sponge.py`, in double precision on the CPU unless
noted; the tests run the same cases on the GPU when the build has one.

| Case | Reference | Measured | Limit in the test |
|---|---|---|---|
| Constant source, uniform flow, periodic box, 200 steps | $C = C_0 + r\,t$ in every cell | error 2 × 10⁻¹⁴ (D2Q9), 1 × 10⁻¹⁴ (D3Q19, D3Q27); single precision 1 × 10⁻⁵ | 10⁻¹² (double) |
| Velocity source, uniform flow | $C = C_0 + (\mathbf{g}\cdot\mathbf{u})\,t$ | error 4 × 10⁻¹⁴ | 10⁻¹² |
| Source set before or after `set_scalar` | same value | difference 0 | 0 |
| Uniform source between two walls at $C = 0$, N = 16 cells | parabola $q\,y(H-y)/(2D)$ | error / C_max 1.30 × 10⁻³ (2D), 6.51 × 10⁻³ (3D); ratio N = 8 to 16: 4.00 | 1.5 × 10⁻³, 7.5 × 10⁻³; ratio in 3.6–4.4 |
| Sine source switched on at t = 0, unsteady, $D k^2 t = 0.49$ | $q/(Dk^2)\,(1 - e^{-Dk^2 t})$ | error 3.6 × 10⁻³ at N = 32; ratios 16/32 and 32/64: 4.01, 4.00 | 4 × 10⁻³; ratios in 3.6–4.4 |
| Internal wave in a periodic box, $k_x = k_y$, background gradient by the source, buoyancy | $\omega = N k_x/\lvert k\rvert$, damping $\nu k^2$ ($\nu = \kappa$) | frequency error 2.6 × 10⁻², 6.6 × 10⁻³, 1.7 × 10⁻³ at n = 16, 32, 64 (ratio 3.9); damping error 4.6 × 10⁻³ at n = 64 | 8 × 10⁻³ (32), 2 × 10⁻³ (64), ratios above 3; 10⁻² |
| Sponge, uniform rate 0.05, periodic box, 100 steps | $(u - u_t)$ and $(C - C_t)$ times $\left(\frac{1-\sigma/2}{1+\sigma/2}\right)^n$ | error 3 × 10⁻¹⁷ (velocity), 4 × 10⁻¹⁶ (scalar); the same with BGK, TRT, MRT, HRR; measured rate / σ − 1 = 2.084 × 10⁻⁴ (σ²/12 = 2.083 × 10⁻⁴) | 10⁻¹²; 2.2 × 10⁻⁴ |
| Sponge with a body force | steady $u = u_t + F/(\sigma\rho)$ | error 4 × 10⁻¹⁶ | 10⁻¹² |
| Sponge in a porous zone | decay with $a = \varepsilon\nu/K + \sigma$; steady $u = \sigma u_t / a$ | relative error 9 × 10⁻¹⁵; 4 × 10⁻¹⁶ | 10⁻¹⁰ |
| Sponge towards the shear $u = S y$ and the profile $C = G y$ between walls, start: target plus a sine, 40 steps | difference times $r^n e^{-\nu k^2 n}$ in every cell | error 4.9 × 10⁻⁴ of the amplitude; measured rate 0.050962 per step against 0.050974 (σ = 0.05 plus diffusion); final state equals the profile within 10⁻¹⁰ | 2 × 10⁻³; 3 × 10⁻⁴ of σ |
| Sound wave packet between two walls, sponge layers of 80 cells, peak rate 0.08 | returning velocity amplitude without sponges | 3.2 % of the value without sponges (D2Q9 double), 3.4 % (D3Q19 single) | 5 % |
| Total scalar with a field source, insulated walls and flow | gain = steps × sum of the source | relative error 4 × 10⁻¹³ | 10⁻¹⁰ |
| Zero source and zero sponge, or both set and then set to zero | the run without them | identical bit for bit | identical |
| MPI on 1, 2 and 4 ranks (`tests/test_mpi.cpp`): source, sponge ramp, target profiles | the one-device run | density, velocity, populations, scalar and probes identical bit for bit (difference 0) | identical |

## 6. Pitfalls

- **Units of the rate.** $\sigma$ is per time step. A relaxation time of
  $t_s$ in physical units is $\sigma = \Delta t / t_s$.
- **The background is not in the output.** In perturbation form `sim.scalar()`
  returns $T'$. Add $\bar T$ yourself for plots of the full field.
- **Scalar boundaries act on the perturbation.** A wall that is insulated for
  the full scalar is not exactly a zero-flux wall for the perturbation (the
  background has a gradient through it). A fixed-value wall needs the wall
  value minus the background at the wall.
- **A sponge next to an inlet or outlet** should relax to the values that
  boundary imposes; otherwise the two work against each other.
- **Sound and mass.** The sponge acts on the velocity, not on the density. It
  stops a sound wave, but a pulse that carries net mass leaves that mass in
  the layer as a small density excess, which spreads slowly. Keep the peak
  rate below the frequency of the waves to be absorbed ($\sigma_{max} <
  \omega$): a layer that is much stronger acts like a wall and reflects. In
  the wave-packet test of §5 the returning amplitude is 3.2 % of the value
  without sponges.
- **Changing the sponge during a run.** The scalars keep their values exactly.
  The flow keeps half a time step of the force that was acting before the
  change, as it does when a body force is changed: after `set_sponge(None)`
  the velocity changes once by $-\sigma(\mathbf{u} - \mathbf{u}_t)/2$. Set the
  sponge before the initial state (`set_uniform`, `set_fields`) to start
  exactly from the given velocity.

## 7. Refined grids

`RefinedSolver` has the same two calls, with the same arguments and meaning.
Call them after `build()`.

```python
sim = lf.RefinedSolver((128, 32), tau=0.8)
T = sim.add_scalar(0.05)
sim.build(refine=[((64, 0), (112, 16), 1)])
sim.set_scalar_source(T, rate=1e-5, velocity=(0, -gamma),
                      field=lambda x, y: q0 * np.exp(-((x - 88)**2 + (y - 8)**2) / 32))
rate = lf.sponge_ramp(sim.shape, {"x+": 32}, rate=0.05)          # array on the level-0 grid
sim.set_sponge(rate, velocity=(0, 0), scalars=[0.0])
```

**Units and scaling per level.** All rates are per level-0 time step: the
sponge rate $\sigma$, the constant source, the velocity coefficient
$\mathbf{g}$ and the per-cell source. A step of level $L$ is $2^{-L}$ level-0
steps, so level $L$ uses these values times $2^{-L}$ per step of its own. This
is the scaling of the body force, and it is the only one for which a force
balanced by a sponge, $\mathbf{u} = \mathbf{u}_t + \mathbf{F}/(\sigma\rho)$,
is the same state on every level. Targets (velocity, scalar values) are not
scaled. The limit $\sigma < 2$ applies to the level-0 value. Per level-0 step
a difference to the target shrinks by $(1-\sigma/2)/(1+\sigma/2)$ on level 0
and by $\left((1-\sigma/4)/(1+\sigma/4)\right)^2$ on level 1. Both are
$e^{-\sigma}$ to second order in $\sigma$, and the finer level is closer to
it.

**Per-cell input.** A rate, a source or a target that varies in space is
either

- a function `f(x, y)` (2D) or `f(x, y, z)` of the position in level-0 cells
  (NumPy arrays in, array out; a target velocity returns `dim` components).
  It is evaluated at the cell centres of every level, so a profile is
  resolved on the grid of each level; or
- an array on the level-0 grid, as `Solver` takes it (shape `sim.shape`, a
  target velocity `(dim, *sim.shape)`; `sponge_ramp(sim.shape, ...)` gives
  one). Level-0 cells get their value. Finer cells get the value interpolated
  linearly between the level-0 cell centres, and the value of the nearest
  centre beyond the outermost ones.

In C++ the functions are `RefinedScalarSource` and `RefinedSponge`
(`ScalarFn`, `VectorFn`), and the overloads that take the `ScalarSource` and
`Sponge` of `Solver` convert the arrays with `level0_field`.

**Level interfaces.** A layer or a source region may lie on any level and may
cross level interfaces. The values a level hands to its neighbour (the moment
records, [algorithms/level_coupling.md](algorithms/level_coupling.md)) hold
the velocity and the scalar value themselves, and the halo cells get the
sponge force and the source of their own position.

**Limits.** As on `Solver`: no sponge together with immersed (IBM) bodies
(`run` raises an error). The settings are not in a
checkpoint: set them again before `load_checkpoint`. `set_scalar` before or
after `set_scalar_source` gives the same values, as on `Solver`.

**Validation** (`tests/test_refined_sources.cpp`,
`python/tests/test_refined_source_sponge.py`; CPU, double precision unless
noted):

| Case | Reference | Measured | Limit in the test |
|---|---|---|---|
| No refinement: channel with walls, body force, sponge ramp with a velocity profile and scalar targets, two scalars with rate, velocity and field sources, one source changed during the run; D2Q9 (BGK, TRT, MRT), D3Q19, D3Q27 | the regular `Solver` | velocity 1.4 to 2.6 × 10⁻¹⁴ of u_max, density and scalars below 2 × 10⁻¹⁵; single precision 8.2 × 10⁻⁶ (velocity), 8.3 × 10⁻⁷ (scalar) | 10⁻¹² (double), 10⁻⁵ (single) |
| Two levels (half of a periodic box refined), sources balanced by the sponge, no body force; D2Q9, D3Q19 | uniform steady state $C = C_t + Q/\sigma$ on both levels | velocity 9 × 10⁻¹⁵, scalars below 3 × 10⁻¹⁵ | 10⁻¹² |
| The same with a body force balanced by the sponge; D2Q9 (BGK, TRT), D3Q19, D3Q27 | $\mathbf{u} = \mathbf{u}_t + \mathbf{F}/\sigma$, $C = C_t + Q/\sigma$ | velocity 6 × 10⁻¹⁵ to 6 × 10⁻¹⁴; scalars 8.1 × 10⁻⁹ (2D, 200 steps), 2.6 × 10⁻⁷ (3D, 40 steps): `set_scalar` starts the scalar flux without the half sponge force, as on `Solver`, and that transient decays at the rate of the sponge | 10⁻¹² (velocity); 10⁻⁸, 10⁻⁶ (scalars) |
| Two levels, uniform source, 8 steps, cells more than 12 level-0 cells from the interface | $C_0 + Q\,t$ on both levels | error 1.3 × 10⁻¹³ (constant), 2.4 × 10⁻¹⁴ (velocity term) of $Q t$ | 10⁻¹² |
| The same, every cell | $C_0 + Q\,t$ | offset 0.069 $Q$ next to the interface, made once at the start; growth rate between t = 200 and 400 within 3.2 × 10⁻⁵ | 0.2 $Q$; 10⁻⁴ |
| Two levels, uniform sponge, rate 0.05, 8 steps, away from the interface | each level's factor (above) | velocity 3.9 × 10⁻¹⁵, scalar 3.1 × 10⁻¹⁵ | 10⁻¹² |
| The same, every cell, t = 40 | $e^{-\sigma t}$ | scalar 1.5 × 10⁻³, velocity 5.4 × 10⁻³ of the remaining difference (level 0 alone: 4.2 × 10⁻⁴) | 3 × 10⁻³, 10⁻² |
| Channel 128 × 32 with a refined box, body force, sponge ramp of 32 cells that starts inside the box and crosses its edge, Gaussian scalar source inside the box or on its edge, 3000 steps | the regular solver on the fine grid (256 × 64) | velocity: 2.3 × 10⁻³ of u_max inside the box (coarse grid: 4.4 × 10⁻³), 9.0 × 10⁻³ outside (the coarse grid's value); scalar: 3.4 × 10⁻³ of C_max (source inside), 7.2 × 10⁻³ (source on the edge) | 1.5 × 10⁻², closer than the coarse grid inside the box; 10⁻² and at most 1.5 × the control |
| Control for the row above: no source, the Gaussian as initial value | fine grid | 3.4 × 10⁻³, 7.2 × 10⁻³ (coarse grid: 4.5 × 10⁻⁴, 4.1 × 10⁻⁴) | printed |
| Uniform source between two walls at $C = 0$, the lower half of the channel refined (Python) | parabola | 6.8 × 10⁻³ of C_max (one level: 3.7 × 10⁻⁴); array and function input agree | 10⁻²; 5 × 10⁻⁴ |
| Sponge ramp given as a level-0 array, layer in the refined half, one step (Python) | each fine cell's factor with the interpolated rate | 3.4 × 10⁻⁵ | 2 × 10⁻⁴ |
| Checkpoint with a source and a sponge across interfaces, set again before `load_checkpoint` | the uninterrupted run | identical bit for bit | identical |
| Zero rate and zero source | nothing set | identical bit for bit | identical |

What the numbers say:

- The sources and the sponge add no error of their own at an interface: the
  scalar error with a source equals that of the control without one (ratio
  1.00 and 0.99).
- The scalar error at an interface is that of the level coupling of a
  diffusing scalar. It carries the value and the flux of the scalar, not the
  second moments of its populations. A linear profile passes exactly; a
  profile with curvature at the interface (a source makes one) has an error
  of a few 10⁻³ there, larger than that of the coarse grid alone. Keep the
  interfaces away from strong sources where the scalar matters.
- The start of a run leaves a one-time offset of 0.069 $Q$ next to an
  interface, and in the sponge test a density disturbance of 3 × 10⁻⁵. The
  likely cause (not isolated by a test) is that the first records of the
  level coupling are taken one step ahead, as with a body force that starts
  with the run; the larger velocity difference at t = 40 would then be a
  sound wave, whose velocity a sponge damps at half its rate.

## 8. Wind and waves on a flat surface

```{image} pictures/wind_and_waves.png
:alt: Left: below waves three parcels of water circle and drift along, most near the surface. Middle: a flat surface with arrows for the wind above it and the profile of the drift below. Right: rolls that turn against each other, with water sinking below lines of foam
:width: 100%
:target: _images/wind_and_waves.png
```

*Left: waves move the water along, most near the surface (the Stokes drift). Middle: the solver gets a flat surface, the
stress of the wind and this drift. Right: rolls that grow when wind and waves are strong enough (§8.6). A sketch, not a
computed flow. Click the picture to enlarge it.*

Two inputs of `Simulation` for a layer of water under a flat surface, on a
uniform or a refined grid (§8.7): the stress of the wind on a free-slip face, and the Stokes drift
of the surface waves (Craik-Leibovich equations). The surface itself stays
flat; the waves are present only through their drift.

### 8.1 Wind stress: `stress=` of `set_boundary`

```python
sim.set_boundary("z+", "free_slip", stress=(tau_x, tau_y))   # Pa: force of the wind on the fluid per area
```

A free-slip face then has, in place of $\partial u_t/\partial n = 0$,

$$\rho\,\nu\,\frac{\partial \mathbf{u}_t}{\partial n} = \boldsymbol{\tau},$$

with $n$ pointing out of the fluid. `stress` holds the components of
$\boldsymbol{\tau}$ along the other axes of the face, in their order: two
numbers in 3D, one in 2D. The unit is Pa; in a script that works in its own
units it is the unit of `pressure` (density × velocity²). It works on any face
of the box, in 2D and 3D, and needs no Stokes drift.

**How it is computed.** A free-slip face reflects the populations that hit it.
With a stress it adds to each population $i$ that comes in through the face

$$18\,w_i\,\mathbf{c}_i\cdot\boldsymbol{\tau}_l,$$

with $w_i$ and $\mathbf{c}_i$ the weight and the velocity of the lattice and
$\boldsymbol{\tau}_l$ the stress in lattice units. Over the populations that
come in through a flat face $\sum_i w_i\,c_{it}^2 = 1/18$ on D2Q9, D3Q19 and
D3Q27, so the cell next to the face gains the momentum
$\boldsymbol{\tau}_l$ per unit area and step, and nothing else: density and
normal momentum do not change. A linear shear flow under a stress is exact in
every cell, for every viscosity (§8.5; MRT has an error, also between walls,
that grows with the square of the speed: about 10⁻⁶ at a lattice speed of 0.01).
In `Solver` it is `add_boundary("free_slip", stress=...)`, in lattice units.
Where the face meets a wall, `Simulation` gives the cells of the edge to the
face with the stress: every fluid cell next to the face then gets the whole
stress. With `Solver` do the same in `geometry`. Beside an edge cell of a wall
the fluid gets only half of the component that points at the wall, and the total
mass changes in every step by half of this component per cell of the edge,
unless a wall has the opposite edge too. On a refined grid the stress acts in
the cells of every level next to the face (§8.7).

### 8.2 Stokes drift: `set_stokes_drift`

```python
sim.set_stokes_drift(lambda z: (Us * np.exp(2 * k * (z - Lz)), 0.0))   # (u_s, v_s) in m/s at the height z in m
```

The drift is steady and horizontal,
$\mathbf{u}_s = (u_s(z), v_s(z), 0)$, with $z$ the last axis (the vertical),
in a 3D simulation. The velocity that LattiFlow solves, takes in
`set_velocity` and returns in `velocity()` is the Lagrangian mean
$\mathbf{u} = \mathbf{u}_E + \mathbf{u}_s$. With constant viscosity the
Craik-Leibovich equations for it are

$$\frac{\partial \mathbf{u}}{\partial t} + \mathbf{u}\cdot\nabla\mathbf{u}
 = -\frac{\nabla p}{\rho} - \mathbf{f}_{\mathrm{eff}}\times\mathbf{u}
 + \nu\nabla^2\mathbf{u} - \nu\,\frac{d^2\mathbf{u}_s}{dz^2} + \dots,
 \qquad
 \mathbf{f}_{\mathrm{eff}} = \mathbf{f} + \Big(\frac{dv_s}{dz},\, -\frac{du_s}{dz},\, 0\Big),$$

where $\mathbf{f}$ is the vector of `set_rotation` (zero without it) and the
dots stand for the terms that are there without the drift (body forces,
buoyancy). The vortex force $(\nabla\times\mathbf{u}_s)\times\mathbf{u}$ is the
Coriolis force of the vector $(dv_s/dz, -du_s/dz, 0)$, which changes with
height. The viscous term keeps the viscosity acting on the Eulerian mean
$\mathbf{u}_E$. The scalars are carried by $\mathbf{u}$, which holds the
drift; their equations do not change.

- **The profile** is a function of the height `z` (a NumPy array, in the
  coordinates of the box) that returns the pair `(u_s, v_s)`, each an array
  like `z` or one number. `None` removes the drift.
- **Derivatives.** LattiFlow takes them with centred differences on the cell
  size $\Delta x$: at a cell centre
  $u_s' = [u_s(z + \Delta x/2) - u_s(z - \Delta x/2)]/\Delta x$ and
  $u_s'' = [u_s(z + \Delta x) - 2u_s(z) + u_s(z - \Delta x)]/\Delta x^2$, and
  on a face the first formula. So the profile is also called up to half a
  cell outside the box and must be defined there.
- **Faces of the vertical axis.** The axis must not be periodic, and its faces
  must be `"wall"` or `"free_slip"`. A wall has no slip for the Eulerian mean:
  $\mathbf{u} = \mathbf{U}_{\mathrm{wall}} + \mathbf{u}_s$ at the face. A
  free-slip face has
  $\nu\,\partial\mathbf{u}/\partial z = \boldsymbol{\tau}/\rho + \nu\,d\mathbf{u}_s/dz$
  with the wind stress of §8.1 (zero without one): the stress acts on the
  Eulerian mean. A plain `"free_slip"` face is therefore stress-free for
  $\mathbf{u}_E$, not for $\mathbf{u}$.
- **Output.** `sim.stokes_drift()` returns the drift at the cell centres in
  the shape and unit of `sim.velocity()`; the Eulerian mean is
  `sim.velocity() - sim.stokes_drift()`. On a refined grid it comes on the
  uniform grid of the finest level, or of `level=`, like `sim.velocity()`.
- **Start.** Call `set_stokes_drift` before `set_velocity`. The fluid at rest
  in the Eulerian mean is $\mathbf{u} = \mathbf{u}_s$, not zero:
  `sim.set_velocity(lambda x, y, z: (u_s(z), v_s(z), 0 * z))`.
- **Sponge layers** (`set_sponge`, §2) relax the Eulerian mean, like the walls:
  `velocity=` is the target of $\mathbf{u} - \mathbf{u}_s$, so the flow is
  pulled towards $\mathbf{u}_t + \mathbf{u}_s(z)$. The scalars are relaxed as
  without the drift. `set_sponge` and `set_stokes_drift` can be called in
  either order. A layer at the bottom stands for water that goes on below
  the box (second block of §8.3).

A model in which the viscous term and the surface stress act on $\mathbf{u}$
itself differs from this one by the term $-\nu\,d^2\mathbf{u}_s/dz^2$ and in
the surface condition.

### 8.3 Example: the Ekman layer with waves

A layer of depth $H$ under a wind along $x$, on a frame that rotates about the
vertical, with a wall at the bottom. Lengths are in $H$, velocities in
$U = \tau/(\rho\sqrt{\nu f})$, the surface speed of a deep layer under this
wind. The flow depends on the height alone, so the box is 4 cells wide.

```python
import numpy as np
import lattiflow as lf

Re, E = 4.0, 1.0 / 18.0             # U H / nu and nu / (f H^2): the layer is 3 Ekman depths deep
nu, f = 1.0 / Re, 1.0 / (E * Re)    # viscosity and Coriolis parameter
stress = (nu * f) ** 0.5            # wind stress over density
Us, k = 1.0, 2.0                    # drift at the surface and wavenumber of the waves


def drift(z):                       # (u_s, v_s) at the height z
    return Us * np.exp(2 * k * (z - 1.0)), 0.0


n = 32
# ref_length, ref_velocity: the depth and the largest speed expected (fixes the time step);
# lattice_velocity: here from a lattice viscosity of 0.2
sim = lf.Simulation((4 / n, 4 / n, 1.0), ref_length=1.0, cells=n, ref_velocity=1.0,
                    viscosity=nu, periodic=(True, True, False), lattice_velocity=0.2 * Re / n)
sim.set_boundary("z+", "free_slip", stress=(stress, 0.0))    # the wind; the bottom stays a wall
sim.set_rotation((0.0, 0.0, f))
sim.set_stokes_drift(drift)
sim.set_velocity(lambda x, y, z: (drift(z)[0], 0 * z, 0 * z))
sim.run(time=32.0)                                           # 8 viscous times H^2 / nu
u_E = sim.velocity() - sim.stokes_drift()                    # Eulerian mean
print("Eulerian mean current at the surface:", u_E[:2, 0, 0, -1].round(4))
```

It prints `Eulerian mean current at the surface: [ 0.1195 -0.9049]`; the exact steady
profile gives (0.1189, −0.9051) at that height.
[`examples/stokes_ekman.py`](../examples/stokes_ekman.py) runs the layer
without and with the drift and compares both with the exact profiles:

![Wind-driven layer without and with the Stokes drift](stokes_ekman.png)

*Eulerian mean current of the wind-driven layer at Ekman number 1/18, 32 cells
over the depth: lines exact, circles LattiFlow. Largest error
4.0·10⁻⁴ of the largest speed without the drift and 7.9·10⁻⁴ with it.*

**Deep water: a sponge layer in place of the bottom.** The same wind and waves
over water that goes on below the box. The box is 2 $H$ deep, its bottom is a
free-slip face, and a sponge layer in the lowest 0.75 $H$ pulls the Eulerian
mean $\mathbf{u} - \mathbf{u}_s$ to rest (rate 2 $U/H$ at the bottom, zero at
its upper edge):

```python
import numpy as np
import lattiflow as lf

Re, E = 4.0, 1.0 / 18.0
nu, f = 1.0 / Re, 1.0 / (E * Re)
stress = (nu * f) ** 0.5
Us, k = 1.0, 2.0
depth = 2.0                         # depth of the box


def drift(z):
    return Us * np.exp(2 * k * (z - depth)), 0.0


n = 32                              # cells per unit of length
sim = lf.Simulation((4 / n, 4 / n, depth), ref_length=1.0, cells=n, ref_velocity=1.0,
                    viscosity=nu, periodic=(True, True, False), lattice_velocity=0.2 * Re / n)
sim.set_boundary("z+", "free_slip", stress=(stress, 0.0))
sim.set_boundary("z-", "free_slip")
sim.set_rotation((0.0, 0.0, f))
sim.set_stokes_drift(drift)
sim.set_sponge(sim.sponge_ramp({"z-": 0.75}, rate=2.0))      # target: u - u_s = 0
sim.set_velocity(lambda x, y, z: (drift(z)[0], 0 * z, 0 * z))
sim.run(time=32.0)
u_E = sim.velocity() - sim.stokes_drift()
print("Eulerian mean current at the surface:", u_E[:2, 0, 0, -1].round(4))
```

It prints `Eulerian mean current at the surface: [ 0.1275 -0.9059]`; the exact steady
profile of an infinitely deep layer gives (0.1256, −0.9115) at that height.

### 8.4 How it is computed, and what it works with

The vortex force is computed like the Coriolis force (§2.6): the 3 × 3 system
of the force and the velocity is solved in each cell, so the force does no
work. The rotation vector is read from a table with one entry per plane of the
vertical axis. In lattice units this is `Solver.set_rotation(f)` with an array
of shape `(nz, 3)`, one vector per plane (C++:
`Solver::set_rotation_profile`); with the same vector in every plane the
populations equal those of `set_rotation(vector)` to round-off (§8.5). These
runs use kernels of their own. The viscous term is a body force per cell, which
`Simulation` adds to the field of `set_body_force_field`; the surface term
$\nu\,d\mathbf{u}_s/dz$ of a free-slip face is applied like the wind stress
(§8.1).

With a sponge layer of rate $\sigma(\mathbf{x})$ the force is
$-\sigma\rho\,(\mathbf{u} - \mathbf{u}_t) - \rho\,\mathbf{f}_{\mathrm{eff}}(z)\times\mathbf{u}$,
again solved together with the velocity: the same 3 × 3 system, written about
the velocity $\mathbf{u}_t'$ at which the two forces cancel,
$\sigma\mathbf{u}_t' + \mathbf{f}_{\mathrm{eff}}\times\mathbf{u}_t' = \sigma\mathbf{u}_t$,
which the solver stores per cell when the target is not zero.

| Combination | Status |
|---|---|
| uniform and refined grids (fixed boxes or adaptive refinement, §8.7), 3D, D3Q19 / D3Q27, BGK, TRT, MRT, HRR, CPU and GPU | supported |
| `set_rotation`, `set_body_force`, `set_body_force_field`, gravity and buoyancy, scalars | supported: the forces add |
| sponge layers (`set_sponge`) | supported: they relax the Eulerian mean |
| wind stress alone (`stress=`), 2D and 3D, any face; also with `set_drag` and bodies | supported |
| LES (`smagorinsky=`) | runs; the eddy viscosity acts on $\mathbf{u}$, the drift included |
| 2D (Stokes drift) | not yet: `set_stokes_drift` raises `NotImplementedError` |
| a wind stress with two fluids on a refined grid | not available (every boundary is a wall there): an error |
| `set_drag`, bodies (`add_geometry`) | not yet: the second of the two calls raises `NotImplementedError` |
| porous zones, a phase field, the adjoint (through `sim.solver`) | not available: `run` raises an error that names the Stokes drift (`set_brinkman` too, if it is called after the drift) |
| MPI | not available: `Solver::set_rotation_profile` raises an error |

Like the rotation and the sponge, the drift and the stress are part of the
set-up and are not stored in a checkpoint.

### 8.5 Validation

The numbers are from `python/tests/test_stokes_drift.py`, in double precision
with the BGK collision on the CPU. The flows depend on the height alone; $n$
is the number of cells over the depth, and the lattice viscosity is
$\nu_l = 0.2$ on every grid unless noted (the time step goes with the square
of the cell size). Errors are relative to the largest speed of the reference.

| Test | Reference | Result |
|---|---|---|
| The same rotation vector in every plane of the $z$ axis, shear flow between walls, 40 steps | `set_rotation(vector)` | populations equal bit for bit with BGK, TRT, MRT and HRR, on the CPU and on the GPU (the two runs use kernels of their own, so another build can differ in the last bits) |
| Work of the vortex force, rotation vector that turns with the height | $\mathbf{F}\cdot\mathbf{u} = 0$ | largest $\lvert\mathbf{F}\cdot\mathbf{u}\rvert$: 6·10⁻¹⁴ of $\lvert\mathbf{F}\rvert\lvert\mathbf{u}\rvert$ |
| Wind stress alone on the top of a layer over a wall, 2D and 3D, $\nu_l = 0.1$ and 0.2 | $u = \tau z/(\rho\nu)$ | largest error, in all cells: 6·10⁻¹² of the surface speed (round-off) |
| Fluid at rest in the Eulerian mean, $\mathbf{u} = \mathbf{u}_s$ with a drift that turns with the height, wall below, free slip above, $n$ = 8, 16, 32 | stays at rest | largest $\lvert\mathbf{u} - \mathbf{u}_s\rvert$: 1.1·10⁻³, 5.4·10⁻⁴, 1.7·10⁻⁴ of the largest drift |
| Ekman layer under a wind stress, 3 Ekman depths deep, $n$ = 8, 16, 32 | exact profile | largest error 7.2·10⁻³, 1.7·10⁻³, 4.0·10⁻⁴ (orders 2.12, 2.06); root mean square 5.5·10⁻³, 1.2·10⁻³, 3.0·10⁻⁴ |
| The same layer with the Stokes drift $u_s = U e^{2k(z-H)}$, $kH = 2$ | exact profile (checked by substitution and against `scipy.integrate.solve_bvp`: 1·10⁻¹³) | largest error 1.3·10⁻², 3.2·10⁻³, 7.9·10⁻⁴ (orders 2.04, 2.02); root mean square 9.8·10⁻³, 2.4·10⁻³, 5.9·10⁻⁴ |
| The same layer set in SI units (m, s, kg) and in units of its depth, drift speed and density | the same run | populations within 10⁻¹³, velocities within 10⁻¹² of the drift speed (the bounds of the test) |
| Sponge in every cell with a rotation about $z$, uniform flow in a periodic box, 4041 steps | factor $\frac{1 - (\sigma + if)\Delta t/2}{1 + (\sigma + if)\Delta t/2}$ per step for $W - W_\infty$, $W_\infty = \sigma W_t/(\sigma + if)$ | largest error 3.6·10⁻¹⁵ of $\lvert W_0 - W_\infty\rvert$; $\lvert W - W_\infty\rvert$ at the end 8·10⁻¹⁵ of $\lvert W_\infty\rvert$; the two orders of the calls, one vector or one per plane: the same populations bit for bit |
| The same with a Stokes drift without shear and free-slip faces | the same factor for the Eulerian mean, fixed point $\sigma(W_t + W_s)/(\sigma + if) - W_s$ | 2.8·10⁻¹⁵; at the end 6·10⁻¹⁵; largest vertical velocity 7·10⁻¹⁷ $U$ |
| Sheared drift, sponge in every cell, started from $\mathbf{u} = \mathbf{u}_s + \mathbf{u}_t$, $n$ = 8, 16, 24 | stays there | largest change 2.0·10⁻³, 5.4·10⁻⁴, 2.1·10⁻⁴ of the largest drift (cells next to the surface) |
| Ekman layer and Stokes-Ekman layer in a box 2 $H$ deep with a sponge layer in the lowest 0.75 $H$, 16 cells per $H$ | exact profile over a wall at the bottom of the box, in the uppermost $H$ | largest error 1.7·10⁻³ without the drift and 3.5·10⁻³ with it; over a wall with the same cell size 1.7·10⁻³ and 3.2·10⁻³ |

On the GPU the same runs give the same errors to the digits shown, apart from
those at round-off, and the same vector in every plane gives the populations of
`set_rotation` bit for bit with all four collision models. One grid further
($n$ = 16, 32, 64):

| Case | Largest error | Order | r.m.s. | Order |
|---|---|---|---|---|
| Ekman layer under a wind stress | 1.66·10⁻³, 3.99·10⁻⁴, 9.9·10⁻⁵ | 2.06, 2.02 | 1.25·10⁻³, 2.99·10⁻⁴, 7.4·10⁻⁵ | 2.06, 2.02 |
| Stokes-Ekman layer | 3.19·10⁻³, 7.85·10⁻⁴, 1.95·10⁻⁴ | 2.02, 2.01 | 2.39·10⁻³, 5.90·10⁻⁴, 1.47·10⁻⁴ | 2.02, 2.01 |
| At rest in the Eulerian mean | 5.4·10⁻⁴, 1.7·10⁻⁴, 4.8·10⁻⁵ | 1.64, 1.84 | | |

In the box 2 $H$ deep with the sponge layer the largest error in the uppermost
$H$ is 1.7·10⁻³, 8.0·10⁻⁴, 9.1·10⁻⁴ without the drift and 3.5·10⁻³, 1.3·10⁻³,
1.5·10⁻³ with it: from $n$ = 32 on it no longer falls with the cell size. The
reference is a layer over a wall and the box ends in a sponge layer, which is a
likely cause; it has not been examined further.

**Why not a body force in the cells next to the surface?** That was the first
version. For a steady flow that depends on the height alone, the BGK scheme
with a force $F_j$ in the cells of plane $j$ obeys, in lattice units,

$$\nu_l\,\delta^2 u_j + F_j - \beta\,\delta^2 F_j = 0, \qquad \beta = 6\nu_l^2 - \tfrac14,$$

where $\delta^2$ is the second difference over the planes. A force in one layer
of cells leaves the velocity of that layer off by $\beta$ cells of the velocity
gradient, an error of first order in the cell size that depends on the
viscosity. The rule of §8.1 has no such error.

### 8.6 Langmuir cells and Langmuir turbulence

The tests of §8.5 are one-dimensional flows. Two cases check the vortex force
in a flow with cells and in a turbulent one.

**Langmuir cells.** A layer of depth $d$ on a wall, with a constant wind stress
along $x$ and the drift $u_s = S z$. The wind drives the current
$u_E = U' z$, $U' = \tau/(\rho\nu)$, and rolls along the wind grow when
$R = U' S d^4/\nu^2$ is large enough: the linear equations give
$R_c = 669.01$ for the wavenumber of the box, $l d = 2.094$ (669.07 with the
fit that the script uses for both). The table shows
where the growth rate of weak rolls in LattiFlow passes through zero (TRT,
double precision), and the growth rate at $R = 1000$.

| Cells over the depth | Lattice velocity of the largest speed | $R_c$ | Difference | Growth rate at $R = 1000$, in $\nu/d^2$ (linear equations: 2.4897) |
|---|---|---|---|---|
| 12 | 0.05 | 677.30 | +1.2 % | 2.4153 |
| 16 | 0.025 | 673.10 | +0.6 % | 2.4526 |
| 32 | 0.05 | 671.81 | +0.4 % | 2.4681 |
| 32 | 0.025 | 670.30 | +0.2 % | 2.4794 |

At larger $R$ the rolls grow until they are steady. The reference is a
solution of the same equations with the spectral code Dedalus, which is the same
to 5 digits in the surface current on two grids. LattiFlow with 32 cells and the
lattice velocity 0.05:

| $R$ | Mean surface current, in $U' d$: LattiFlow, Dedalus | Largest upwelling, in $\nu/d$ | Largest downwelling, in $\nu/d$ |
|---|---|---|---|
| 800 | 0.9163, 0.9146 (+0.2 %) | 1.473, 1.488 (−1.0 %) | 2.390, 2.418 (−1.2 %) |
| 1000 | 0.8217, 0.8203 (+0.2 %) | 2.200, 2.215 (−0.7 %) | 4.164, 4.181 (−0.4 %) |
| 2000 | 0.6005, 0.5997 (+0.1 %) | 4.687, 4.694 (−0.2 %) | 9.235, 9.272 (−0.4 %) |

The velocities of LattiFlow are the largest values at the cell centres, not
interpolated. From the root of the repository:

```bash
python docs/langmuir/langmuir_cells.py growth --device gpu
python docs/langmuir/langmuir_cells.py steady --device gpu
```

Scripts: [langmuir_cells.py](langmuir/langmuir_cells.py) and, for the
reference, [langmuir_cells_dedalus.py](langmuir/langmuir_cells_dedalus.py).

**Langmuir turbulence.** The "Langmuir turbulence" example of the ocean code
Oceananigans: a box of 128 m × 128 m × 64 m with wind, waves, rotation and weak
cooling, after 4 hours, on 128 × 128 × 64 cells in both codes. Five runs of
LattiFlow (two random starts, single and double precision, two time steps)
show how much one run differs from the next. $\langle w'w' \rangle$ is the
variance of the vertical velocity, in units of the wind stress over the density:

| Largest $\langle w'w' \rangle$ | LattiFlow, five runs | Its depth | Oceananigans, one run | Its depth |
|---|---|---|---|---|
| with waves | 3.05 to 3.57, mean 3.23 | 5.5 to 9.5 m | 3.61 | 6.5 m |
| without waves | 1.41 to 1.78, mean 1.56 | 9.5 to 12.5 m | 1.45 | 5.5 m |

The waves raise the variance 2.1 times in LattiFlow and 2.5 times in
Oceananigans. With waves the mean profile of the five runs differs from the one
of Oceananigans by 3.6 % of its range (r.m.s.). Without waves it differs by 11 %,
and all five runs have the peak 4 to 7 m deeper; the cause is not known.
Set-up, profiles and run times: [Langmuir turbulence](examples/langmuir_turbulence.md).
Script: [langmuir_turbulence.py](langmuir/langmuir_turbulence.py).

### 8.7 On a refined grid

The stress, the Stokes drift, a rotation that differs from plane to plane and a
sponge layer together with a rotation work on a refined grid with the same
calls, with fixed boxes (`refine=[...]`) and with adaptive refinement
([grid refinement](user-guide/grid-refinement.md)). Every level takes the values
at the centres of its own cells. Level $L$ has cells of $2^{-L}$ level-0 cells
and steps of $2^{-L}$ level-0 steps; velocity and density are the same numbers
on every level, and the lattice viscosity of level $L$ is $\nu_L = 2^L\nu_0$.

- **Stress.** The term of §8.1 that a free-slip face adds to the reflected
  populations belongs to a shear $\partial u_t/\partial n = \gamma$ with
  $\tau_l = \nu\gamma$ in the units of the level. There
  $\gamma_L = 2^{-L}\gamma_0$ and $\nu_L = 2^L\nu_0$, so $\tau_l$ is the same
  number on every level: no level factor. In one level-0 step a cell of level
  $L$ takes the stress $2^L$ times, on $2^{-(d-1)L}$ of the area and in
  $2^{-dL}$ of the volume: the momentum per volume and step is the same.
- **Forces that depend on the velocity** (the Coriolis parameter, the rate of a
  sponge, a drag): a step of level $L$ uses $2^{-L}$ of the level-0 value, like
  the body force. The velocity $\mathbf{u}_t'$ of §8.4, at which the sponge and
  the rotation cancel, does not depend on the level.
- **Rotation per plane.** Every level takes $\mathbf{f}$ at the centres of its
  own cells. A function `f(z)` is evaluated there. An array `(nz, 3)`, one vector
  per level-0 plane, is interpolated linearly between the centres of the level-0
  planes, with the value of the nearest plane in the outer half of the first and
  of the last one.
- **Stokes drift.** On level $L$ with the cell size $h = 2^{-L}$ the vortex force
  uses $du_s/dz = [u_s(z + h/2) - u_s(z - h/2)]/h$ and the viscous force
  $-\nu\,[u_s(z + h) - 2u_s(z) + u_s(z - h)]/h^2$. The stress of the drift at a
  free-slip face is one number per face,
  $\nu\,[u_s(z_f + h/2) - u_s(z_f - h/2)]/h$ with $h$ the smallest cell of the
  grid when `set_stokes_drift` is called. A wall holds $\mathbf{u}_s(z_f)$, and a sponge relaxes to its target plus
  $\mathbf{u}_s(z)$ at the cell centres of the level.

Without boxes (`refine=[]`) each of these inputs gives the uniform solver to
round-off (within 10⁻¹⁵ in the velocity), and a box that is refined as a whole
gives the uniform grid of its cells (2 × 10⁻¹⁵). With level edges inside the
flow (`python/tests/test_refined_ocean.py`; double precision):

| Case | Result |
|---|---|
| wind stress, steady linear profile, level edge parallel to the stressed face | exact: 5.6 × 10⁻¹² of the velocity $U$ of the profile |
| the same, level edge that crosses the face | 1.5 × 10⁻⁴ of $U$ (a moving wall in place of the stress: 3.8 × 10⁻⁵) |
| rotation per plane, an array against the same profile as a function | 4 to 5 × 10⁻⁵ of a velocity of 4 × 10⁻² |
| sponge with a rotation, the fixed point | within 6 × 10⁻¹⁴ |
| Stokes drift, fluid at rest in the Eulerian mean, and the Stokes-Ekman layer of §8.3; 30 cells, a part of the box on level 1 | error 1.6 to 1.8 × 10⁻³, and 3.7 to 4.6 × 10⁻³ |
| the same two cases on uniform grids: 30 cells; 60 cells with the lattice viscosity of level 1 | 1.9 × 10⁻⁴ and 8.9 × 10⁻⁴; 1.6 × 10⁻³ and 3.8 × 10⁻³ |
| blocks that change during the run: steady shear flow under a stress; fixed point of a sponge with a rotation per plane | stay within 7.7 × 10⁻¹² of $U$ and 2 × 10⁻¹⁴ |

Two things follow for a set-up:

- With a stress, let a refinement box reach along the whole face, or keep its
  edge parallel to the face. Where a level edge crosses the face, the coupling
  of the levels leaves a small error in the shear flow
  ([known issue 44](known-issues.md)).
- The error of the Stokes drift on the finer level is that of its doubled
  lattice viscosity (the last rows on the drift): refine with a small lattice
  viscosity on level 0.

Langmuir cells at $R = 1000$ (§8.6), in a short run to $t = 2\,d^2/\nu$: the
growth rate is 2.2881 on a uniform grid of 30 cells, 2.3013 with 60 cells, and
2.2764 with 30 cells and the top half on level 1; linear theory gives 2.3094. In
this run the refined grid was not closer to the theory than the coarse uniform
one.

Still an error on a refined grid: a wind stress with two fluids, and a rotation
per plane or a Stokes drift together with immersed bodies, porous zones or two
fluids.

# Scalar source terms and sponge layers

Two additions to the uniform `Solver` (2D and 3D, every lattice and collision
operator, CPU and GPU, also with MPI):

- a **source term** in the equation of a scalar, for heating, a reaction at a
  given rate, or a background gradient that has been taken out of the scalar
  (stratified flow in perturbation form);
- a **sponge layer**: a region where the flow and the scalars are relaxed
  towards target values, so that waves and vortices leave an open domain
  without reflection, or a background profile is held.

Formulas in the code: [algorithms/scalar.md](algorithms/scalar.md) (source
term) and [algorithms/forcing.md](algorithms/forcing.md) (sponge force). All
values are in lattice units (cell size 1, time step 1).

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
| `source=` | amount of the scalar created per unit time: a number for the same everywhere, an array of shape `sim.shape` for a value per cell | scalar unit per second |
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

`Simulation.set_scalar_source(i, rate, velocity, field)` is the call for
changing a source during a run. It replaces the source given before, also
the `source` of `add_scalar`. The background gradient is not a source and
stays: its term is kept in every call, and `velocity` of
`set_scalar_source` comes on top of it. The result is the same, bit for bit,
as `set_scalar_source(i, velocity=-G)` on a scalar added without a
background (`python/tests/test_scalar_background.py`).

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
rate = lattiflow.sponge_ramp(sim.shape, {"x+": 60, "y-": 30, "y+": 30}, rate=0.02)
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

### 2.3 Target profiles: holding a shear

A target may vary in space. To hold a background shear $U(y) = S\,y$ against
viscous decay, relax to the profile; an inlet with the same profile feeds it:

```python
y = np.broadcast_to(np.arange(sim.shape[1]) - 0.5, sim.shape)   # wall at y = 0
target = np.zeros((2,) + sim.shape)
target[0] = S * y
sim.set_sponge(np.full(sim.shape, 1e-3), velocity=target, scalars=[G * y])
```

The second argument holds a linear scalar profile in the same way. With a
uniform rate and nothing else acting, the difference to the target decays as
$e^{-\sigma t}$ in every cell (§4).

### 2.4 How it is computed, and the limit on the rate

The sponge force depends on the velocity, and in the forcing scheme of the
lattice Boltzmann method the velocity contains half the force,
$\rho\mathbf{u} = \sum_i \mathbf{c}_i f_i + \mathbf{F}/2$. Lattiflow solves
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

## 3. With other features

| Combination | Status |
|---|---|
| `Solver`, 2D and 3D, D2Q9 / D3Q19 / D3Q27, BGK, TRT, MRT, HRR, Smagorinsky, CPU and GPU | supported |
| body force, gravity and buoyancy, porous zones, walls, inlets, outlets, static bodies (`add_geometry`, bounce-back) | supported |
| MPI (`Config::mpi_comm`) | supported; the results equal the one-device run bit for bit |
| probes, VTK output, post-processing (`derived`, reductions, averages) | supported; they read the velocity and the scalars with the sponge and the source taken into account |
| `RefinedSolver` | not yet: `set_scalar_source` and `set_sponge` raise `NotImplementedError` |
| sponge with moving (IBM) bodies | not yet: `run` raises an error |
| sponge with a phase field | not yet: `run` raises an error |
| adjoint, tangent and shape functions (`adjoint`, `tangent_step`, `set_brinkman`, …) with a sponge or a source | not yet: they raise an error that names the sponge or the source |
| `lattiflow.ecs` with a sponge or a source | not yet: `FlowMap` raises `NotImplementedError` |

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
384 × 192 cells, 30 D/U (9 600 steps, LEETIME on 8 CPU threads). Top: temperature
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

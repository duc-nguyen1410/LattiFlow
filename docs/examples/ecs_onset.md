# Onset of convection by Newton and Arnoldi

A layer heated from below stays at rest below a critical Rayleigh number and
convects above it. The script finds the state of rest by Newton–Krylov, also
where it is unstable, and its leading growth rate by Arnoldi. The Rayleigh
number at which the rate changes sign is compared with linear theory.

The script draws no picture. A plot of the growth rate is under
[Result](#result).

## Problem formulation

A layer of height $H$ lies between a hot bottom plate, $T = 1$, and a cold top
plate, $T = 0$. It is periodic in $x$ with length $2\,H$. The two inputs are

$$
Ra = \frac{g \beta\, \Delta T\, H^3}{\nu \kappa}, \qquad Pr = \frac{\nu}{\kappa} = 1 .
$$

With lengths in $H$, times in $H^2 / \kappa$, velocities in $\kappa / H$ and
temperatures in the difference $\Delta T$ between the plates, the equations of
a Boussinesq fluid are

$$
\begin{aligned}
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  &= -\nabla p + Pr\, \nabla^2 \mathbf u + Ra\, Pr \Bigl(T - \tfrac12\Bigr)\, \mathbf e_y,
  \qquad \nabla \cdot \mathbf u = 0, \\
\frac{\partial T}{\partial t} + \mathbf u \cdot \nabla T &= \nabla^2 T .
\end{aligned}
$$

So the script gives `lf.Simulation` the viscosity $Pr$, the diffusivity 1 and
the buoyancy coefficient $Ra\, Pr$.

The state of rest with heat conduction, $\mathbf u = 0$ and $T$ linear in $y$,
solves these equations at every $Ra$. Above the critical Rayleigh number it is
unstable, and time stepping cannot hold it. The script finds and tests it
directly, with `lattiflow.ecs`, which takes the simulation:

1. **Newton–Krylov** (`ecs.newton`) solves $x = F^T(x)$. The state $x$ holds
   the populations of all fluid cells, and $F^T$ is the flow map: $T$ time
   steps of the solver from the state $x$. This is the Jacobian-free
   Newton–Krylov method (Knoll & Keyes 2004) applied to a time stepper.
2. **Arnoldi** (`ecs.stability`, after Arnoldi 1951) finds the leading
   eigenvalues $\mu$ of the Jacobian of $F^T$ at that state. A disturbance
   that grows as $e^{\lambda t}$ has $\mu = e^{\lambda T}$, so the growth rate
   is $\lambda = \ln \mu / T$.

It does both at Ra = 1500 and Ra = 1900 and prints the growth rates in units
of $\kappa / H^2$, and the zero of the straight line through the two.

| | |
|---|---|
| Domain | $2\,H \times H$ fluid cells with $H = 16$ (`--cells`): 32 × 16, lattice D2Q9 for the flow |
| Direction $x$ | periodic, length $2\,H$: rolls of wavenumber $k = \pi / H$ fit |
| Bottom plate | wall at rest, $T = 1$ |
| Top plate | wall at rest, $T = 0$ |
| First guess for Newton | fluid at rest, $T$ linear from 1 to 0 between the plates |
| Rayleigh number | $Ra$ = 1500 and 1900 |
| Prandtl number | $Pr = 1$: equal viscosity and diffusivity |
| Time step | $0.1 / 16^2$ in units of $H^2 / \kappa$, so that the viscosity is 0.1 cells² per step (relaxation time 0.8) |
| Flow-map time | $T = 0.2\, H^2 / \kappa$ (`--time`), made an odd number of steps: 511 |
| Newton | tolerance $10^{-11}$ of the norm of the first guess, at most 40 Krylov vectors |
| Arnoldi | at most 40 steps, until the 2 leading modes have a residual below $10^{-8}$ |

The box:

```{literalinclude} ../../examples/ecs_onset.py
:language: python
:pyobject: box
```

Newton and Arnoldi at the two Rayleigh numbers:

```{literalinclude} ../../examples/ecs_onset.py
:language: python
:start-at: "rates = {}"
:end-before: "critical = 1500"
```

## Reference

The reference is linear theory: the growth rate of a small disturbance of the
state of rest between rigid walls, at the wavenumber of the box,
$k = \pi / H$. The repository computes it with
[docs/ecs/rbc_theory.py](../ecs/rbc_theory.py), which solves the linearised
Boussinesq equations by Chebyshev collocation
([ECS guide, section 4.7](../ecs-guide.md#47-validation)).

| Linear theory at $k = \pi / H$, $Pr = 1$ | Value | Stored in |
|---|---|---|
| critical Rayleigh number | 1707.92 | `docs/ecs/onset_rbc.json` (`theory_ra_c_k_pi`), table of the ECS guide |
| growth rate at Ra = 1500 | −1.6370 $\kappa / H^2$ | `docs/ecs/onset_rbc.csv`, column `theory` |
| growth rate at Ra = 1900 | +1.4353 $\kappa / H^2$ | the same file; table of the ECS guide |

The docstring of `ecs_onset.py` rounds the first value to 1708.
`rbc_theory.py` also reproduces the lowest critical Rayleigh number over all
wavenumbers, 1707.76 at $k H = 3.117$. The guides give Reid & Harris (1958)
and Chandrasekhar (1961) for this value, listed under
[References](#references); it was not read in them again for this page.

## Result

| Quantity | Grid | LattiFlow | Linear theory | Difference | Number from |
|---|---|---|---|---|---|
| growth rate at Ra = 1500, in $\kappa / H^2$ | 32 × 16, the default | −1.715 | −1.6370 | −0.078 | printed output in [Steady states and stability](../workflows/ecs-usage.md) |
| growth rate at Ra = 1900, in $\kappa / H^2$ | 32 × 16 | +1.354 | +1.4353 | −0.081 | the same |
| Rayleigh number of zero growth, line through the two rates | 32 × 16 | 1724 | 1707.92 | +0.9 % | the same |
| the same, from five Rayleigh numbers with `docs/ecs/onset_rbc.py` | 32 × 16 | 1718.6 | 1707.92 | +0.62 % | [ECS guide, section 4.7](../ecs-guide.md#47-validation) |
| the same | 64 × 32 | 1710.7 | 1707.92 | +0.16 % | the same |
| the short run of the test (`--cells 8`): the two rates and the zero | 16 × 8 | −1.928, +1.140, 1751 | | | comment in `python/tests/test_examples.py`, `test_ecs_onset` |

The differences of the first three rows are computed here from the two
columns. A run of the default command on a CPU, made for this page, printed
the same three numbers.

The error of the critical Rayleigh number falls by 3.9 from 16 to 32 cells
across the layer: second order, the accuracy of the lattice Boltzmann scheme.
The script draws its line through two rates that are 400 apart in Ra, which
adds an error of its own: it prints 1724, and the five points of the guide
give 1718.6 on the same grid.

The guide also checks Arnoldi against time stepping from the disturbed state:
−1.7147 at Ra = 1500 and +1.3538 at Ra = 1900 both ways.

![Leading growth rate of the conduction state against Ra: Arnoldi at H = 16 and 32, linear theory, and time stepping](../ecs/onset_rbc.png)

*From the ECS guide (its Figure 3), made by
[docs/ecs/onset_rbc.py](../ecs/onset_rbc.py) for the same box: the leading
growth rate of the state of rest in units of $\kappa / H^2$.*

![Temperature and velocity of the unstable disturbance of the state of rest at Ra = 1900: one pair of convection rolls](../ecs/onset_rbc_mode.png)

*The flow that grows at Ra = 1900 on the grid of this example (32 × 16
cells): the leading eigenvector of the state of rest, with the growth rate
+1.354 $\kappa / H^2$ that the example prints. Above: its temperature in
colours (largest value 1) and its velocity as arrows and streamlines, one
pair of rolls of wavelength $2 H$. Below: the profiles of the temperature and
of the two velocity components across the layer. It is an eigenvector, not a
state at one time: a small disturbance of the state of rest takes this shape
while it grows. Saved as `rbc_onset_H16/mode_Ra1900.png` by
`python examples/ecs_rbc_mode.py --H 16 --ra 1900` on a CPU (needs
`matplotlib`). The layer is periodic, so the place of the rolls along $x$ is
arbitrary and can change from one computer to another.*

## Run time

Times measured for this case, with the file that states each.

| Code | Hardware | Grid | Time simulated | Wall time | Number from |
|---|---|---|---|---|---|
| LattiFlow, `python examples/ecs_onset.py` | 8 CPU threads of a workstation that ran other jobs | 32 × 16 | none: Newton and Arnoldi at two Rayleigh numbers, with a flow map of 511 steps | about 3 s | docstring of `examples/ecs_onset.py`, card of the [examples page](index.md) |
| LattiFlow, `python docs/ecs/onset_rbc.py` | a GPU (not named) | 32 × 16 and 64 × 32 | none: Newton and Arnoldi at five Rayleigh numbers on each grid, and the checks of the guide | about 1 min | docstring of `docs/ecs/onset_rbc.py` |

The script integrates no flow in time: its work is the flow maps that Newton
and Arnoldi call.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The script needs SciPy.

```bash
python examples/ecs_onset.py
```

The docstring names no longer run. The longer script for the same box prints
the growth rate at several Rayleigh numbers, the critical one, and the
convection roll at Ra = 2500 by Newton (about a minute on a GPU,
[Steady states and stability](../workflows/ecs-usage.md)):

```bash
python examples/ecs_rbc_validation.py --H 16
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `16` | cells between the plates |
| `--time` | `0.2` | time of the flow map in diffusion times $H^2 / \kappa$ |

The default command prints three lines and writes no file:

```text
Ra 1500: Newton converged (2 iterations), leading growth rate -1.715 kappa/H^2 -> stable
Ra 1900: Newton converged (2 iterations), leading growth rate +1.354 kappa/H^2 -> unstable
growth rate zero at Ra = 1724 (straight line through the two; 1708 for rolls of wavelength 2 H)
```

## References

Arnoldi, W. E. (1951). The principle of minimized iterations in the solution
of the matrix eigenvalue problem. *Quarterly of Applied Mathematics* **9**(1),
17–29. [doi:10.1090/qam/42792](https://doi.org/10.1090/qam/42792)

Chandrasekhar, S. (1961). *Hydrodynamic and Hydromagnetic Stability.* Oxford:
Clarendon Press. A book without a DOI.

Knoll, D. A. & Keyes, D. E. (2004). Jacobian-free Newton–Krylov methods: a
survey of approaches and applications. *Journal of Computational Physics*
**193**(2), 357–397.
[doi:10.1016/j.jcp.2003.08.010](https://doi.org/10.1016/j.jcp.2003.08.010)

Reid, W. H. & Harris, D. L. (1958). Some further results on the Bénard
problem. *The Physics of Fluids* **1**(2), 102–110.
[doi:10.1063/1.1705871](https://doi.org/10.1063/1.1705871)

## See also

- Guides: [steady states and stability](../workflows/ecs-usage.md) for
  the order of the calls; the [ECS guide](../ecs-guide.md) for the flow map
  (section 2), Newton–Krylov (section 3), Arnoldi (section 4) and this
  validation (section 4.7); [heat, salt and other scalars](../user-guide/scalars.md)
  for the buoyancy force.
- API: {py:mod}`lattiflow.ecs`, {py:class}`lattiflow.ecs.FlowMap`,
  {py:func}`lattiflow.ecs.newton`, {py:func}`lattiflow.ecs.stability`,
  {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`add_scalar <lattiflow.units.Simulation.add_scalar>`.
- Related: [Rayleigh–Bénard convection](rayleigh_benard.md), the same layer
  far above the onset by time stepping; on the [examples page](index.md), the
  unstable steady wake of a cylinder and the other scripts for exact coherent
  structures.
- Source: [examples/ecs_onset.py](../../examples/ecs_onset.py)

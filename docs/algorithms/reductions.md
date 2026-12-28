# Reductions, diagnostics and time averages — `include/lattiflow/detail/output/reductions.hpp`

[← index](README.md) · physics: [methods §19](../methods.md#19-post-processing) ·
operators: [derivatives.md](derivatives.md) · spectra, PDFs: [statistics.md](statistics.md) ·
guide: [post-guide.md §4–§6](../post-guide.md#4-reductions-energy-and-dissipation)

Sums over the grid on the device (`Kokkos::parallel_reduce`), over **fluid
cells only**, accumulated in double whatever the solver's precision. Fields
are double `(c, x, y, z)` views as in [derivatives.md](derivatives.md).

```{image} ../pictures/post_map.png
:alt: Six cards. After a run: a new field such as the vorticity, a number such as the mean or the largest value, a profile from wall to wall, a spectrum. During a run, to be asked for before it starts: a mean over time, a signal in time and its frequency
:width: 100%
:target: ../_images/post_map.png
```

*What a run can tell you, and the call for each. The small plots are sketches of a made-up
flow. Click the picture to enlarge it.*

## Building blocks

### `Region<Flags, Field>`
The cells a reduction covers: the box `lo <= (x, y, z) < hi`, fluid
(`!is_boundary(id)`; porous cells count as fluid), and, if a `mask` view is
given, `mask(0, x, y, z) != 0`.

### `cell_value(f, c, x, y, z)`
Component `c`, or the magnitude $\sqrt{\sum_k f_k^2}$ for `c = -1`.

### `region_sum<Exec>(f, c, region, Accum)`
$\sum f_c$, $\sum |f_c|$, $\sum f_c^2$ or the cell count (`Accum::Sum`,
`SumAbs`, `SumSq`, `Count`) over the region.

### `region_extremum<Exec>(f, c, region, sign, value, at)`
Largest (`sign = 1`) or smallest (`-1`) value and its flat C-order cell index
(`Kokkos::MaxLoc`). NaN and −1 for an empty region.

### `plane_sums<Exec>(f, region, axis, sums, counts)`
Sum and fluid-cell count of every plane normal to `axis` (atomic adds).

### `accumulate_samples<Exec>(v, shift, sum1, sum2, products)`
Running sums for time averages of $d_k = v_k - s_k$, with the shift $s$ the
first sample: `sum1(k) += d(k)` and, with `products`,
`sum2(pair_index(i, j)) += d(i) d(j)` for i ≤ j, in double. The shift keeps
$\langle v'^2\rangle = \langle d^2\rangle - \langle d\rangle^2$ accurate when the
fluctuations are small next to the mean (density ≈ 1 with fluctuations of
1e-6: without it, the variance would lose ten digits).

## Solver operations — `Solver::reduce(op, field, options)`

$\Delta V = \Delta x^{d}$ (`options.dx`), sums over the region $\mathcal R$:

| op | result |
|---|---|
| `integrate` | $\sum f_c\,\Delta V$ per component |
| `mean` | $\sum f_c / N$ per component |
| `volume` | $N\,\Delta V$ |
| `norm1` | $\sum \lvert f\rvert\,\Delta V$ |
| `norm2` | $(\sum \lvert f\rvert^2\,\Delta V)^{1/2}$ |
| `norm_inf` | $\max \lvert f\rvert$ |
| `rms` | $(\sum \lvert f\rvert^2 / N)^{1/2}$ |
| `max`, `min` | value and cell (x, y, z); $\lvert f\rvert$ for a vector |
| `plane_average` | mean of each plane normal to `axis`, `(c, n_axis)`; NaN for planes without fluid |
| `surface_integral` | $\sum f_c\,\Delta x^{d-1}$ over the plane `index` normal to `axis` |

$|f|$ is the magnitude over components. The field is a name or an array
(see [Post-processing in brief](../user-guide/post-processing.md)); a name such as `"vorticity"` is computed first
([derivatives.md](derivatives.md)). Python: `integrate`, `mean`, `norm(ord)`,
`rms`, `max`, `min`, `plane_average`, `surface_integral`, `flux_through`,
each with `region=` a box `((x0, y0), (x1, y1))` or a mask.

## Diagnostics

| Python | definition |
|---|---|
| `kinetic_energy(dx)` | $\tfrac12\sum \lvert\mathbf u\rvert^2\,\Delta V$ (per unit density) |
| `enstrophy(dx)` | $\tfrac12\sum \lvert\boldsymbol\omega\rvert^2\,\Delta V$ |
| `reynolds_number(L)` | $u_{\rm rms} L/\nu$, $u_{\rm rms}$ over the fluid cells |
| `buoyancy_flux()` | $\langle -\mathbf g\cdot\mathbf u\,\sum_s \beta_s (c_s - c_{s,\rm ref})\rangle$ |
| `thermal_dissipation(i)` | $\varepsilon_T = \kappa \lvert\nabla T\rvert^2$ (field) |
| `nusselt(i, axis)`, `sherwood(i)` | below |

In a periodic box $\varepsilon = 2\nu\langle S{:}S\rangle = 2\nu \cdot$
enstrophy / volume, and for a statistically steady convection cell the
buoyancy flux equals the mean viscous dissipation.

### Nusselt number — `KokkosSolver::nusselt`

Scalar `i` (temperature $T$) between two walls normal to `axis` (default the
last, the usual gravity axis). Lattice units: the fluid occupies the planes
`lo .. hi` along the axis (found from the geometry), the walls sit half a
cell outside, so the height is $H = \text{hi} - \text{lo} + 1$ cells and
$\Delta T = T_{\rm low\ wall} - T_{\rm high\ wall}$ from the boundary values
(both can be overridden). With $\nu$, $\kappa$, $g$ and the expansion
coefficient $\beta$ of the solver:

$$ \mathrm{Ra} = \frac{g\beta\,\Delta T\,H^3}{\nu\kappa},\qquad \mathrm{Pr} = \frac{\nu}{\kappa}. $$

Four forms, equal for a statistically steady state (Ahlers, Grossmann &
Lohse 2009, Rev. Mod. Phys. 81, 503, eqs. 5, 9, 10):

| key | form |
|---|---|
| `wall_low`, `wall_high`, `wall` (their mean) | $-\dfrac{H}{\Delta T}\left\langle\dfrac{\partial T}{\partial z}\right\rangle_{\rm wall}$ |
| `volume` | $1 + \dfrac{\langle u_z T\rangle - \langle u_z\rangle\langle T\rangle}{\kappa\,\Delta T/H}$ |
| `dissipation_u` | $1 + \dfrac{\langle\varepsilon_u\rangle H^4}{\nu^3\,\mathrm{Ra}\,\mathrm{Pr}^{-2}}$, $\varepsilon_u = \nu\,\partial_j u_i\,\partial_j u_i$ |
| `dissipation_t` | $\dfrac{\langle\varepsilon_T\rangle H^2}{\kappa\,\Delta T^2}$, $\varepsilon_T = \kappa\lvert\nabla T\rvert^2$ |

$\langle\cdot\rangle$ is the mean over the fluid cells. The wall gradient is
the derivative at the wall of the quadratic through the wall value (half a
cell outside) and the two nearest fluid cells,
$\partial T/\partial n = (-8T_w + 9T_0 - T_1)/(3\Delta x)$
(first order $2(T_0 - T_w)$ with one fluid cell), averaged over the wall.
`dissipation_u` is NaN without gravity or expansion (Ra = 0). Sherwood:
the same for a concentration.

To convert to the usual units, divide lengths by $H$, times by the free-fall
time $H/U$ with $U = \sqrt{g\beta\Delta T H}$, temperatures by $\Delta T$;
the Nusselt numbers are already dimensionless.

Checks (tests/test_postprocess.cpp): conduction (Ra = 1000 < Ra_c) gives all
forms within 1e-4 of 1 (the LBM conduction state has spurious currents of
order 1e-7 under gravity); 2D Rayleigh–Bénard at Ra = 1e4, Pr = 0.71, aspect
ratio 2, H = 32: wall 2.654, volume 2.648, ε_u 2.638, ε_T 2.633 (spread
0.8 %), Clever & Busse (1974) 2.661.

## Time averages — `start_averaging`

`start_averaging(fields, every, products)` allocates double sums
(`Averaging` in solver_impl.hpp): for each sample, the fields (any name:
"velocity", "density", "pressure", "scalar:i", derived names) are evaluated
into a work buffer and `accumulate_samples` adds them, and with `products`
all pairwise products of their components. Samples are taken after every
`every` steps counted across `run()` calls (`advance_sampled`). Results:

- `avg:<name>` $= s + \Sigma_1 / n$, `rms:<name>` $= \sqrt{\Sigma_2/n - (\Sigma_1/n)^2}$,
- `time_covariance(a, b)` $= \langle a_i b_j\rangle - \langle a_i\rangle\langle b_j\rangle$,
- `reynolds_stress` $= \langle u_i' u_j'\rangle$.

They are fields like any other (derivatives, reductions, VTK `extra`).
When averaging is off, `run()` calls `advance()` unchanged: the time step is
bit-identical and the speed is the same. With averaging on, the run is split
into chunks of `every` steps (each costs one small kernel per sample).

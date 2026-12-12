# Scalar transport — `include/lattiflow/detail/scalar.hpp`

[← index](README.md) · physics: [methods §7](../methods.md#7-scalar-transport), [§8](../methods.md#8-buoyancy-boussinesq)

User guide with derivations and runnable validations: [scalar-porous-guide.md](../scalar-porous-guide.md).

Up to four scalars $C_s$ (temperature, salinity, dye) obey the
advection–diffusion equation

$$
\partial_t C + \nabla\cdot(C\mathbf{u}) = \nabla\cdot(D\nabla C).
$$

Each scalar has its own populations $h_i$ on a small lattice
([lattice.md](lattice.md)): D2Q5 ($c_s^2 = 1/3$) or D3Q7 ($c_s^2 = 1/4$).

## Formulas

| Quantity | Formula |
|---|---|
| value | $C = \sum_i h_i$ |
| equilibrium | $h_i^{eq} = w_i C\left(1 + \mathbf{c}_i\cdot\mathbf{j}/c_s^2\right)$, $\mathbf{j} = \rho\mathbf{u}$ |
| collision | $h_i^* = h_i - \omega_s (h_i - h_i^{eq})$ |
| diffusivity | $D = c_s^2(\tau_s - ½)$, $\omega_s = 1/\tau_s$ |

The equilibrium is linear in the flux: only the first two moments matter for
advection–diffusion ($\sum_i h_i^{eq} = C$, $\sum_i \mathbf{c}_i h_i^{eq} = C\mathbf{j}$).

## Boundary rules (pull, wall half-way)

| Condition | Rule | Physical meaning |
|---|---|---|
| zero flux | $h_i = h^*_{\bar i}$ | bounce-back: insulated wall |
| value $C_w$ | $h_i = -h^*_{\bar i} + 2 w_i C_w$ | anti-bounce-back: fixed temperature / concentration |
| outflow | $h_i = h^*_i$ (own cell) | zero normal gradient (first order) |

## Functions

### `scalar_feq<SS>(i, c, jx, jy, jz)`
$h_i^{eq}$ for value `c` and mass flux $\mathbf{j}$.

### `scalar_boundary<SS>(i, s, e, h_own)`
Incoming $h_i$ of scalar `s` at a fluid cell whose upstream neighbour is
boundary entry `e`; `h_own(k)` returns this cell's $h^*_k$. Implements the
table above.

### `ScalarSet<SS, Real, FView, CView>`
All scalars of the solver, as one struct copied into the flow kernel:

| Member | Meaning |
|---|---|
| `n` | number of scalars |
| `h_in[s]`, `h_out[s]` | input (read-only) and output population buffers |
| `c_out[s]` | per-cell value $C_s$ for buoyancy, or empty |
| `omega[s]` | $\omega_s$ |

`update(s, x, y, z, nx, ny, nz, flags, table, jx, jy, jz)` streams scalar `s`
into cell (x, y, z) (boundary rules where needed), sums $C$, stores it in
`c_out` if buoyancy needs it, and collides. It is called from the flow kernel
right after the flow at the same cell ([time_step.md](time_step.md)), so the
flux $\rho\mathbf{u}$ is passed in registers and the cell ids are read once.

### `fill_scalar<S, SS, Exec>(h, h2, c_out, f, cvals, uniform, force)`
Initial state: $h_i = h_i^{eq}(C, \rho\mathbf{u})$ with $\rho\mathbf{u}$ taken
from the stored (post-collision) flow populations `f`,
$\rho\mathbf{u} = \mathbf{j}^* - \mathbf{F}/2$ ([fields.md](fields.md)). $C$ comes
from the per-cell array `cvals`, or is the constant `uniform` if `cvals` is
empty. Fills both buffers and `c_out`.

### `cell_scalar<SS>(h, flags, table, s, x, y, z)` and `compute_scalar<SS, Exec>(h, flags, table, out, s)`
Output: $C = \sum_i h_i$ of one cell / per cell. Boundary cells report their
`scalar_value[s]`. `probe_cells` ([fields.md](fields.md)) uses the same
`cell_scalar`.

## Debugging tips

- A uniform scalar must stay exactly uniform in any steady flow (this is why
  the flux is $\rho\mathbf{u}$, see [time_step.md](time_step.md)).
- `total_scalar(s)` is conserved in a closed box with zero-flux walls.
- Diffusion check: a sine mode decays as $C = 1 + A\,e^{-Dk^2t}\sin(kx)$;
  with a uniform flow U it also travels, $\sin(k(x - Ut))$. Between a hot
  and a cold wall the steady profile is linear. All three are in
  `tests/test_scalar.cpp`.

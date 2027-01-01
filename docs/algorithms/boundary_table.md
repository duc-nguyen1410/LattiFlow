# Cell ids and the boundary table

Source: `include/lattiflow/detail/cell/boundary_table.hpp`

[← index](README.md) · physics: [methods §6](../methods.md#6-boundary-conditions), [§7](../methods.md#7-scalar-transport), [§9](../methods.md#9-porous-media-brinkmanforchheimer)

Every cell stores one byte, its **cell id** (`CellId = std::uint8_t`, in the
view `flags_`). The id says what the cell is; a 256-entry **table** says what
that id does. This keeps the per-cell memory at one byte, and changing a
boundary (for example the inlet velocity) only changes one table entry.

```{image} ../pictures/cell_ids.png
:alt: A small channel as a grid of numbers: 0 fluid, 1 wall, 2 inlet, 3 outlet, 4 body, 128 porous zone; an arrow leads to the table with one row for each number
:width: 100%
:target: ../_images/cell_ids.png
```

*The ids of a small channel with a body and a porous zone, and the rows of the table
that they point to. Click the picture to enlarge it.*

## Id ranges

| Id | Meaning | Updated by the kernel? |
|---|---|---|
| 0 (`kFluid`) | fluid | yes |
| 1 … 127 | boundary: wall, velocity inlet, pressure outlet, body | **no** — it only tells its fluid neighbours what comes out of it |
| 128 … 255 (`kFirstPorousId` …) | porous zone: fluid with a drag force | yes |

The ids are handed out by `add_boundary()`, `add_geometry()` and
`add_porous()` of the public API.

## `BcEntry<Real>`

One table entry:

| Field | Used for | Meaning |
|---|---|---|
| `type` | flow | `kBcBounceBack` (wall / velocity inlet), `kBcPressure` (outlet), `kBcOutflow`, `kBcSlip` (free / partial slip), `kBcZeroGradient`, `kBcPressureExtrapolated`, `kBcPorous` |
| `ux, uy, uz` | bounce-back | wall or inlet velocity $\mathbf{u}_w$ (inlet: times the amplitude) |
| `rho` | both | $\rho_w$: outlet density, reference density of the outflow, or the density in the momentum term of an inlet (default 1) |
| `local_rho` | moving wall | use the density of the fluid cell instead of `rho` |
| `relax` | outflow | pull of the ghost values towards `rho`, per step |
| `slip` | slip | Navier slip length in level-0 cells; < 0 for free slip |
| `wet` | wall, two fluids | cosine of the [contact angle](../multiphase-guide.md#26-walls-the-contact-angle); 0 for 90°, the default |
| `profile`, `amp` | inlet | the inlet reads a per-cell velocity profile, scaled by `amp` |
| `scalar_type[s]` | scalars | `kScZeroFlux`, `kScValue`, `kScOutflow`, `kScFlux`, `kScRobin` |
| `scalar_value[s]` | scalars | `kScValue`: $C_w$; `kScFlux`: flux $q$; `kScRobin`: $C_\infty$ |
| `scalar_transfer[s]` | scalars | `kScRobin`: transfer coefficient $h$ |
| `porosity, inv_k, fe` | porous | $\varepsilon$, $1/K$, $F_\varepsilon/\sqrt K$ |

The table is a device view of `kMaxBoundaryIds = 256` entries; kernels read
it as `table(id)`. With only a few distinct ids, those reads hit the cache.

## `is_boundary(id)`

```cpp
bool is_boundary(CellId id);   // id != 0 && id < 128
```

True for cells that are not updated. Streaming skips them as sources, and
`apply_boundaries()` replaces what would have come from them.

## `make_bc_entry<Real>(boundary, dim)`

Converts the public `lattiflow::Boundary` into a `BcEntry`:

- `BoundaryType::Pressure` → `kBcPressure`; `Wall` and `Velocity` →
  `kBcBounceBack` (both use bounce-back with the given velocity; an inlet's
  velocity is multiplied by `amplitude`); `FreeSlip` and `PartialSlip` →
  `kBcSlip` (`slip` = −1 or `slip_length`; a negative slip length throws);
  `ZeroGradient` → `kBcZeroGradient`; `Outflow` → `kBcOutflow`;
  `PressureExtrapolated` → `kBcPressureExtrapolated`;
- in 2D the z velocity is set to 0;
- scalar conditions left at `ScalarBC::Auto` become: Velocity inlet →
  `Value`, Pressure / Outflow / ZeroGradient / PressureExtrapolated outlet → `Outflow`, Wall and
  slip walls → `ZeroFlux`; `Robin` needs `scalar_transfer` ≥ 0;
- throws `std::invalid_argument` if the density is not > 0.

## `adjoint_unsupported_bc(entry)`

Returns the name of what the adjoint cannot differentiate in this entry
(slip boundaries, zero-gradient and extrapolated-pressure outlets, inlet profiles) or `""`; the
adjoint entry points throw with it.

## `make_porous_entry<Real>(zone)`

Converts a `PorousZone` into a `BcEntry` with `type = kBcPorous`. Checks
$0 < \varepsilon \le 1$ and $K > 0$. If the Forchheimer coefficient is
not given (negative), it uses Ergun's
$F_\varepsilon = 1.75/\sqrt{150\,\varepsilon^3}$. It stores
$1/K$ and $F_\varepsilon/\sqrt K$ so the kernel only multiplies.

## Debugging tips

- To see the geometry the solver uses, write the `cell_id` field to VTK
  ([vtk.md](vtk.md)) and colour by it in ParaView.
- A boundary that "does nothing": check that the id was set in the cells
  (`set_geometry`, `add_geometry`) and that the entry type is what you expect.

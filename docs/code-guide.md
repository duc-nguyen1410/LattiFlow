# Reading the Lattiflow code

A guide for someone who wants to understand (or change) the source. The
physics and formulas are in [methods.md](methods.md); this file explains where
things are and in which order to read them.

## 1. The big picture

```
Python (lattiflow package)      python/lattiflow/__init__.py              NumPy in / out, docstrings
   │
nanobind bindings               python/src/bindings.cpp                   thin layer, no logic
   │
public C++ API (no Kokkos)      include/lattiflow/lattiflow.hpp           Solver, Config, Boundary, ...
                                include/lattiflow/refined.hpp             RefinedSolver
                                include/lattiflow/geometry.hpp            Mesh, Polygon, STL
                                include/lattiflow/vtk.hpp                 VTK output
   │
library (compiled once)         src/lattiflow.cpp                         Kokkos start/stop, make_solver()
                                src/refined*.cpp                          make_refined_solver()
                                src/geometry.cpp                          STL, rasterisation
                                src/vtk.cpp                               file writers
   │
Kokkos kernels (internal)       include/lattiflow/detail/stencils.hpp     velocity sets
                                include/lattiflow/detail/solver_impl.hpp  regular solver
                                include/lattiflow/detail/ibm.hpp          immersed boundary
                                include/lattiflow/detail/refined_impl.hpp refined solver
```

Only the files in `src/` and `include/lattiflow/detail/` see Kokkos. A user
program includes `lattiflow/lattiflow.hpp` and links the library; it never needs a
CUDA compiler.

## 2. Suggested reading order

1. **`include/lattiflow/lattiflow.hpp`**: the whole API with comments. Read it first;
   it tells you what the solver can do.
2. **`include/lattiflow/detail/stencils.hpp`**: the velocity sets (short).
3. **`include/lattiflow/detail/solver_impl.hpp`**, top to bottom:
   - `geq()`: the equilibrium (methods §3);
   - `pull_cell()` → `flow_cell()`: one cell's time step, the heart of the code
     (methods §4–6, §9, §11);
   - `StreamCollide`: the kernel that calls `flow_cell()` for every cell;
   - `ScalarSet::update()`: scalar transport (methods §7);
   - `KokkosSolver`: the class behind `lattiflow::Solver`. Start at `run()` and
     `run_kernel()`; the rest are setters and getters.
4. **`src/lattiflow.cpp`**: how `make_solver()` picks the lattice, device and
   precision (one template instantiation per combination).
5. Then, depending on interest: `src/geometry.cpp` + the `add_body()` part of
   `KokkosSolver` (bodies, methods §10–12), `ibm.hpp` (methods §13),
   `refined_impl.hpp` (methods §14), `src/vtk.cpp` (methods §15).

## 3. What happens in one time step (regular solver)

`Solver::run(n)` → `KokkosSolver::run()`:

1. choose the kernel variant (fast periodic / general / with scalars);
2. `run_kernel()` loops `n` times:
   - if there are IBM bodies: `ibm_forcing()` builds the IBM force field;
   - launch `StreamCollide` over all cells:
     for each cell, `flow_cell()` pulls the populations from the neighbours
     (`pull_cell()`, with boundary rules), computes ρ and u, collides and
     writes to the second buffer; then the scalars of the same cell;
   - swap the two buffers (`std::swap(g_, g_next_)`);
   - if there are IBM bodies: `ibm_move()` moves the markers.
3. measure the time (MLUPS).

Results (`density()`, `velocity()`, ...) are computed on demand from the
populations by small kernels (`compute_moments()`, `compute_scalar()`) and
copied to the host.

## 4. Templates you will meet

The kernels are templates so that one source compiles to fast code for every
case. The template parameters are:

| Parameter | Values | Meaning |
|---|---|---|
| `S` | `D2Q9`, `D3Q19`, `D3Q27` | flow velocity set |
| `SS` | `D2Q5`, `D3Q7` | scalar velocity set (follows `S`) |
| `Exec` | `Kokkos::Cuda`, `Kokkos::OpenMP` | where the kernel runs |
| `Real` | `double`, `float` | storage / arithmetic precision |
| `General`, `Scalars` | `bool` | kernel variant (methods §4) |
| `B` | 16, 32, 64 | block size of the refined solver |

`flow_cell()` takes small lambdas (`nbr_id`, `nbr_g`, `own_g`, `store`) for its
memory access. That way the regular solver (periodic grid) and the refined
solver (blocks with halos) share the same physics code and only differ in how
they find a neighbour.

## 5. Data on the device

| Member (`KokkosSolver`) | Shape | Content |
|---|---|---|
| `g_`, `g_next_` | (nx, ny, nz, Q) | shifted populations, two buffers |
| `flags_` | (nx, ny, nz) | cell id: 0 fluid, 1–127 boundary, 128–255 porous |
| `table_` | 256 entries | `BcEntry` per id (type, velocity, density, scalar BCs, porous data) |
| `link_row_`, `link_q_` | per cell / per row | interpolated bounce-back fractions (only next to bodies) |
| `scalars_[s].h`, `.h_next` | (nx, ny, nz, Q_s) | scalar populations |
| `ib_*` | per marker | IBM marker positions, weights, forces |
| `ib_field_[3]` | (nx, ny, nz) | IBM force field |

Host-side copies: `ids_host_` (the geometry, C order) and the IBM body list
`ibm_`.

## 6. Conventions

- **Units:** lattice units everywhere (Δx = Δt = 1 on level 0).
- **Index order in user arrays:** C order, `(x, y, z)`, x slowest; vectors are
  `(dim, x, y, z)`. The device layout may differ; conversion happens in
  `copy_cells()` and the `compute_*` kernels.
- **Cell (i, j, k)** spans $[i, i+1)$ in each direction; its centre is $i + 1/2$.
- **Shifted populations:** `g = f - w` (methods §3). When you see a
  `+ w` or `- 1` that looks odd, it is usually this shift.
- **Errors:** invalid input throws `std::invalid_argument` (Python:
  `ValueError`) with a message that says what to do.

## 7. Tests and examples as documentation

Every feature has a validation test that compares with an exact solution or a
published benchmark; reading the test is often the quickest way to see how a
feature is used.

| Feature | C++ test | Python test | Example |
|---|---|---|---|
| core, all lattices/devices | `tests/test_taylor_green.cpp` | `python/tests/test_python.py` | `examples/run.cpp` |
| boundaries | `tests/test_boundaries.cpp` | | `examples/cavity.cpp`, `examples/cylinder.py` |
| scalars | `tests/test_scalar.cpp` | `test_scalar.py` | |
| buoyancy | `tests/test_convection.cpp` | `test_buoyancy.py` | `examples/convection.py` |
| porous media | `tests/test_porous.cpp` | `test_porous.py` | |
| bodies (bounce-back) | `tests/test_geometry.cpp` | `test_geometry.py` | |
| immersed boundary | `tests/test_ibm.cpp` | `test_ibm.py` | |
| refinement | `tests/test_refined.cpp`, `test_refined_3d.cpp` | `test_refined.py` | `examples/cylinder_refined.py` |
| VTK output | | `test_vtk.py` | |

## 8. Adding something new

- **A new boundary type:** add a `BcEntry` type constant, fill it in
  `make_bc_entry()`, handle it in `pull_cell()` (and in `rebuild` if it can sit
  at a refinement interface).
- **A new force:** add it to `Forcing::at()`; `flow_cell()` then applies it with
  the Guo scheme and every output includes it.
- **A new lattice:** add a struct to `stencils.hpp` (the `static_assert`
  checks it) and an instantiation in `src/lattiflow.cpp`.
- Always add a validation test against an exact solution or a benchmark.

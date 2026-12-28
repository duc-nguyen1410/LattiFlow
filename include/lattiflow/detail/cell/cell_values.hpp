// Values that only some cells of a grid need: those at the surface of a porous zone (porous_surface() in
// flow_cell.hpp) and those beside a wall with a contact angle (phase_in_wall() in phase_field.hpp). Within the
// step such a rule makes that of every other cell slower, on a GPU up to several times. So a kernel of its own
// computes the values before the step, for the cells of a list, and the step reads them. Shared by both solvers.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/grid.hpp"
#include "lattiflow/detail/cell/stencils.hpp"
#include "lattiflow/detail/cell/step_cells.hpp"

namespace lattiflow::detail {

template <class Real, class Device>
struct CellValues {
  Kokkos::View<index_t*, Device> cells;                     // the list
  Kokkos::View<int*, Device> row;                           // cell -> its place in the list, or -1
  Kokkos::View<Real**, Kokkos::LayoutLeft, Device> value;  // (place, link i)
  // The place of a cell, -1 if it is not in the list. No such cells: `row` is empty.
  KOKKOS_FORCEINLINE_FUNCTION int place(index_t cell) const { return row.data() != nullptr ? row(cell) : -1; }
  // The values of a cell, or `own` at every link if it is not in the list. One address for both cases: with a
  // choice between two reads at each link the two-fluid step was up to 26 % slower on a GPU.
  struct Links {
    const Real* first;
    size_t step;
    KOKKOS_FORCEINLINE_FUNCTION const Real& operator[](int i) const { return first[step * i]; }
  };
  KOKKOS_FORCEINLINE_FUNCTION Links links(index_t cell, const Real& own) const {
    const int k = place(cell);
    return k < 0 ? Links{&own, 0} : Links{&value(k, 0), value.extent(0)};
  }
  // Adds the values of a cell to its populations f.
  template <class S>
  KOKKOS_FORCEINLINE_FUNCTION void add_to(index_t cell, Real* f) const {
    const int k = place(cell);
    if (k < 0) return;
    LATTIFLOW_UNROLL
    for (int i = 1; i < S::Q; ++i) f[i] += value(k, i);
  }
};

// The list of the cells 0 .. cells - 1 with wanted(cell), and room for Q values of each.
template <int Q, class Exec, class Real, class Device, class Wanted>
CellValues<Real, Device> list_cell_values(index_t cells, const Wanted& wanted) {
  CellValues<Real, Device> v;
  const auto list = list_cells<Exec, Kokkos::View<index_t*, Device>>("lattiflow::value_cells", cells, wanted);
  v.cells = list;
  const int n = int(list.extent(0));
  if (n == 0) return v;
  v.value = decltype(v.value)("lattiflow::cell_values", n, Q);
  v.row = decltype(v.row)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::value_rows"), cells);
  Kokkos::deep_copy(v.row, -1);
  const auto row = v.row;
  Kokkos::parallel_for(
      "lattiflow::value_rows", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(const int k) { row(list(k)) = k; });
  return v;
}

}  // namespace lattiflow::detail

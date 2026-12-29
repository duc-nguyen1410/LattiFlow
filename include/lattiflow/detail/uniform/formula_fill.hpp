// A body force and scalar sources from formulas on a uniform grid: the kernels that fill the arrays per
// cell before every step (formula/force_formula.hpp).
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/formula/force_formula.hpp"
#include "lattiflow/detail/uniform/fields.hpp"

namespace lattiflow::detail {

// The per-cell source of a scalar from its formula. T: type of the evaluation.
template <class T, class CView, class FlagView>
struct SourceFill {
  Program<T> formula;
  double time;
  FlagView flags;
  CView q;
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    int x, y, z;
    cell_coords<typename CView::array_layout>(idx, nx, ny, nz, x, y, z);
    if (is_boundary(flags(x, y, z))) return;
    const T at[3] = {T(x), T(y), T(z)};
    q(x, y, z) = typename CView::non_const_value_type(source_value(formula, at, time));
  }
};

// The force per cell (force_in_cell()). Force: that of the last step, for the velocity in f (cell_moments).
template <class S, class T, class FView, class CView, class FlagView, class TableView, class Force>
struct ForceFill {
  ForceValue<T> value;
  bool flow;          // reads the velocity or a scalar
  bool velocity;      // reads the velocity
  bool extrapolate;   // as in force_in_cell()
  FView f;
  FlagView flags;
  TableView table;
  Force last;
  double nu;          // viscosity of the last step, for porous cells
  ForceArrays<CView> a;
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    int x, y, z;
    cell_coords<typename CView::array_layout>(idx, nx, ny, nz, x, y, z);
    if (is_boundary(flags(x, y, z))) return;
    const T at[3] = {T(x), T(y), T(z)};
    double u[3] = {0.0, 0.0, 0.0};
    double rho;
    if (velocity) cell_moments<S>(f, flags, table, last, nu, x, y, z, rho, u[0], u[1], u[2]);
    force_in_cell<S::dim>(value, a, flow, extrapolate, at, u, T(1),
                          [&](const CView& v) -> decltype(auto) { return v(x, y, z); });
  }
};

}  // namespace lattiflow::detail

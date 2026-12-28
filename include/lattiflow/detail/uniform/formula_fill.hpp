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

// The force per cell. Force: that of the last step, for the velocity in f (cell_moments).
template <class S, class T, class FView, class CView, class FlagView, class TableView, class Force>
struct ForceFill {
  using Real = typename CView::non_const_value_type;
  ForceValue<T> value;
  bool flow;          // reads the velocity or a scalar
  bool velocity;      // reads the velocity
  bool extrapolate;   // prev holds the values of the step before
  FView f;
  FlagView flags;
  TableView table;
  Force last;
  double nu;          // viscosity of the last step, for porous cells
  CView base[3];      // set_body_force_field, or empty
  CView c[kMaxScalars];
  CView b[kMaxScalars][3];  // set_buoyancy_field, or empty
  CView force[3], prev[3];
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    int x, y, z;
    cell_coords<typename CView::array_layout>(idx, nx, ny, nz, x, y, z);
    if (is_boundary(flags(x, y, z))) return;
    const T at[3] = {T(x), T(y), T(z)};
    double u[3] = {0.0, 0.0, 0.0};
    double rho;
    if (velocity) cell_moments<S>(f, flags, table, last, nu, x, y, z, rho, u[0], u[1], u[2]);
    // First all reads, then all writes: on a GPU a loop that reads and overwrites prev one component
    // after the other took three times as long.
    T before[3] = {0, 0, 0}, now[3], g[3];
    if (extrapolate)
      for (int k = 0; k < S::dim; ++k) before[k] = T(prev[k](x, y, z));
    for (int k = 0; k < S::dim; ++k) {
      g[k] = value.at(k, at, u, [&](int s) { return c[s](x, y, z); }, [&](int s) { return b[s][k](x, y, z); });
      now[k] = extrapolate ? T(2) * g[k] - before[k] : g[k];
      if (base[k].data() != nullptr) now[k] += T(base[k](x, y, z));
    }
    for (int k = 0; k < S::dim; ++k) {
      force[k](x, y, z) = Real(now[k]);
      if (flow) prev[k](x, y, z) = Real(g[k]);
    }
  }
};

}  // namespace lattiflow::detail

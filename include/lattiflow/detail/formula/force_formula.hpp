// A body force and a scalar source that a formula gives (Solver::set_body_force_formula,
// set_scalar_source_formula), and buoyancy whose direction changes with the position
// (set_buoyancy_field). They fill the arrays per cell that the kernels of the time step read anyway
// (Forcing::ff, ScalarSources), before every step: no kernel of its own for the flow.
//
// Time levels, step n -> n + 1. The collision of this step belongs to the time n + 1, and with
//   u = (sum_i c_i f_i + F / 2) / rho,   C = sum_i h_i + Q / 2
// a run is second order in time when F and Q are those of n + 1:
//   position and time alone:  F, Q = formula at n + 1;
//   velocity or scalars:      F = 2 G_n - G_(n-1), G_n the formula with the values of the step before
//                             (the first step from a new state: G_n).
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/uniform/fields.hpp"
#include "lattiflow/detail/formula/formula.hpp"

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
    q(x, y, z) = typename CView::non_const_value_type(formula.eval(0, formula.size, [&](int o, int) {
      return o == Formula::Time ? T(time) : T(o == Formula::X ? x : o == Formula::Y ? y : z);
    }));
  }
};

// The force per cell. Force: that of the last step, for the velocity in f (cell_moments).
template <class S, class T, class FView, class CView, class FlagView, class TableView, class Force>
struct ForceFill {
  using Real = typename CView::non_const_value_type;
  Program<T> formula[3];
  double time;
  bool flow;          // reads the velocity or a scalar
  bool velocity;      // reads the velocity
  bool extrapolate;   // prev holds the values of the step before
  FView f;
  FlagView flags;
  TableView table;
  Force last;
  double nu;          // viscosity of the last step, for porous cells
  CView base[3];      // set_body_force_field, or empty
  int n;              // scalars
  CView c[kMaxScalars];
  CView b[kMaxScalars][3];  // set_buoyancy_field, or empty
  double reference[kMaxScalars];
  CView force[3], prev[3];
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    int x, y, z;
    cell_coords<typename CView::array_layout>(idx, nx, ny, nz, x, y, z);
    if (is_boundary(flags(x, y, z))) return;
    double u[3] = {0.0, 0.0, 0.0};
    double rho;
    if (velocity) cell_moments<S>(f, flags, table, last, nu, x, y, z, rho, u[0], u[1], u[2]);
    // First all reads, then all writes: on a GPU a loop that reads and overwrites prev one component
    // after the other took three times as long.
    T before[3] = {0, 0, 0}, now[3], g[3];
    if (extrapolate)
      for (int k = 0; k < S::dim; ++k) before[k] = T(prev[k](x, y, z));
    for (int k = 0; k < S::dim; ++k) {
      g[k] = 0;
      if (formula[k].size > 0)
        g[k] = formula[k].eval(0, formula[k].size, [&](int o, int s) {
          switch (o) {
            case Formula::X: return T(x);
            case Formula::Y: return T(y);
            case Formula::Z: return T(z);
            case Formula::Time: return T(time);
            case Formula::Scalar: return T(c[s](x, y, z));
            default: return T(u[o - Formula::VelocityX]);
          }
        });
      for (int s = 0; s < n; ++s)
        if (b[s][k].data() != nullptr) g[k] += T(b[s][k](x, y, z)) * (T(c[s](x, y, z)) - T(reference[s]));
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

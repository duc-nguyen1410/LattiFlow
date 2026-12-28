// A body force and a scalar source that a formula gives (Solver::set_body_force_formula,
// set_scalar_source_formula), and buoyancy whose direction changes with the position
// (set_buoyancy_field). They fill the arrays per cell that the kernels of the time step read anyway
// (Forcing::ff, ScalarSources), before every step: no kernel of its own for the flow. Here is the value
// in one cell; the kernels over the cells are in uniform/formula_fill.hpp and refined/refined_formula.hpp.
//
// Time levels, step n -> n + 1. The collision of this step belongs to the time n + 1, and with
//   u = (sum_i c_i f_i + F / 2) / rho,   C = sum_i h_i + Q / 2
// a run is second order in time when F and Q are those of n + 1:
//   position and time alone:  F, Q = formula at n + 1;
//   velocity or scalars:      F = G_n + G_(n-1) - G_(n-2), G_n the formula with the values of the step
//                             before (the first step from a new state: G_n; why: formula_fill.hpp).
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/formula/formula.hpp"

namespace lattiflow::detail {

// The source at the position x. T: type of the evaluation.
template <class T>
KOKKOS_FORCEINLINE_FUNCTION T source_value(const Program<T>& formula, const T* x, double time) {
  return formula.eval(0, formula.size,
                      [&](int o, int) { return o == Formula::Time ? T(time) : x[o - Formula::X]; });
}

// The force G: the formula, and the buoyancy b_s(x) (C_s - reference_s).
template <class T>
struct ForceValue {
  Program<T> formula[3];
  double time = 0.0;
  int n = 0;  // scalars
  bool buoyant[kMaxScalars] = {};
  double reference[kMaxScalars] = {};

  // Component k at the position x with the velocity u; c(s): value of scalar s, b(s): its b_k there.
  template <class C, class B>
  KOKKOS_FORCEINLINE_FUNCTION T at(int k, const T* x, const double* u, const C& c, const B& b) const {
    T g = 0;
    if (formula[k].size > 0)
      g = formula[k].eval(0, formula[k].size, [&](int o, int s) {
        if (o == Formula::Scalar) return T(c(s));
        if (o == Formula::Time) return T(time);
        return o >= Formula::VelocityX ? T(u[o - Formula::VelocityX]) : x[o - Formula::X];
      });
    for (int s = 0; s < n; ++s)
      if (buoyant[s]) g += T(b(s)) * (T(c(s)) - T(reference[s]));
    return g;
  }
};

}  // namespace lattiflow::detail

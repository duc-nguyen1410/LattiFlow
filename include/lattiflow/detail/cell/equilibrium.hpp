// Equilibrium populations (docs/methods.md §1).
//
//   f_i^eq = w_i rho [ 1 + 3 c_i.u + 4.5 (c_i.u)^2 - 1.5 u.u ]
//
// (c_s^2 = 1/3, so 3 = 1/c_s^2 and 4.5 = 1/(2 c_s^4).) In a porous zone the
// nonlinear terms are divided by the porosity eps (Guo & Zhao 2002); eps = 1
// gives the standard form.
//
// Corrected equilibrium of D3Q19 (lattice D3Q19C, Config::equilibrium =
// Corrected; docs/methods.md §1.1). For two axes a, b and the third axis g the
// form above gives on D3Q19
//   sum_i c_ia^2 c_ib^2 f_i^eq = rho [1/9 + (u_a^2 + u_b^2)/3 - u_g^2/6],
// and the Maxwell distribution, rho (1/3 + u_a^2)(1/3 + u_b^2), has no term in
// u_g^2 (D3Q27 has none either). feq_correction() below, times rho, removes it:
//   rest population                      + u.u / 6
//   along axis k (6)                     - (u.u - u_k^2) / 12
//   diagonal in the plane normal to g    + u_g^2 / 24
// In all three, the bracket is the sum of u_g^2 over the axes g with c_ig = 0.
// The correction has no mass, momentum, momentum flux or third moment.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/stencils.hpp"

namespace lattiflow::detail {

// The correction of population i per unit density (D3Q19 velocities).
template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real feq_correction(int i, Real ux, Real uy, Real uz) {
  const int ax = S::cx(i) * S::cx(i), ay = S::cy(i) * S::cy(i), az = S::cz(i) * S::cz(i);
  constexpr double k[3] = {1.0 / 6.0, -1.0 / 12.0, 1.0 / 24.0};  // rest, axis, diagonal
  return Real(k[ax + ay + az]) *
         (Real(1 - ax) * ux * ux + Real(1 - ay) * uy * uy + Real(1 - az) * uz * uz);
}

// Every constant is cast to Real so single precision never touches FP64 units.
template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real feq(int i, Real rho, Real ux, Real uy, Real uz,
                                     Real inv_eps = Real(1)) {
  const Real cu = c_dot<S>(i, ux, uy, uz);
  const Real usq = ux * ux + uy * uy + uz * uz;
  if constexpr (kCorrectedEquilibrium<S>)
    return Real(S::w(i)) * rho *
               (Real(1) + Real(3) * cu + inv_eps * (Real(4.5) * cu * cu - Real(1.5) * usq)) +
           rho * inv_eps * feq_correction<S, Real>(i, ux, uy, uz);
  else
    return Real(S::w(i)) * rho *
           (Real(1) + Real(3) * cu + inv_eps * (Real(4.5) * cu * cu - Real(1.5) * usq));
}

}  // namespace lattiflow::detail

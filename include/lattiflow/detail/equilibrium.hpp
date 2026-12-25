// Equilibrium populations (docs/methods.md §1).
//
//   f_i^eq = w_i rho [ 1 + 3 c_i.u + 4.5 (c_i.u)^2 - 1.5 u.u ]
//
// (c_s^2 = 1/3, so 3 = 1/c_s^2 and 4.5 = 1/(2 c_s^4).) In a porous zone the
// nonlinear terms are divided by the porosity eps (Guo & Zhao 2002); eps = 1
// gives the standard form.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/stencils.hpp"

namespace lattiflow::detail {

// Every constant is cast to Real so single precision never touches FP64 units.
template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real feq(int i, Real rho, Real ux, Real uy, Real uz,
                                     Real inv_eps = Real(1)) {
  const Real cu = c_dot<S>(i, ux, uy, uz);
  const Real usq = ux * ux + uy * uy + uz * uz;
  return Real(S::w(i)) * rho *
         (Real(1) + Real(3) * cu + inv_eps * (Real(4.5) * cu * cu - Real(1.5) * usq));
}

}  // namespace lattiflow::detail

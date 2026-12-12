// BGK collision with Guo forcing (docs/methods.md §4, §5):
//
//   f*_i = f_i - omega (f_i - f_i^eq) + (1 - omega/2) F_i
//
// omega = 1 / tau, f^eq from equilibrium.hpp, F_i from forcing.hpp.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/equilibrium.hpp"
#include "lattiflow/detail/forcing.hpp"
#include "lattiflow/detail/stencils.hpp"

namespace lattiflow::detail {

// Post-collision population i. With Force = false the forcing term is skipped
// (no force anywhere: the fastest path).
template <class S, class Real, bool Force>
KOKKOS_FORCEINLINE_FUNCTION Real collide(int i, Real fi, Real omega, Real rho, Real ux, Real uy,
                                         Real uz, Real fx, Real fy, Real fz,
                                         Real inv_eps = Real(1)) {
  Real out = fi - omega * (fi - feq<S>(i, rho, ux, uy, uz, inv_eps));
  if constexpr (Force)
    out += (Real(1) - Real(0.5) * omega) * guo_force<S>(i, ux, uy, uz, fx, fy, fz, inv_eps);
  return out;
}

}  // namespace lattiflow::detail

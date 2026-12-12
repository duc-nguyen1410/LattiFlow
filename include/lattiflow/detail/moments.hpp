// Macroscopic moments of one cell (docs/methods.md §1, §5):
//
//   rho = sum_i f_i,   j = sum_i c_i f_i,   u = (j + F/2) / rho
//
// The half force F/2 is part of Guo's forcing scheme (second-order accurate
// velocity). Porous cells use porous_flow() (forcing.hpp) instead.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/stencils.hpp"

namespace lattiflow::detail {

template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION void density_momentum(const Real* f, Real& rho, Real& jx, Real& jy,
                                                  Real& jz) {
  rho = jx = jy = jz = 0;
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    rho += f[i];
    jx += f[i] * Real(S::cx(i));
    jy += f[i] * Real(S::cy(i));
    if constexpr (S::dim == 3) jz += f[i] * Real(S::cz(i));
  }
}

template <class Real>
KOKKOS_FORCEINLINE_FUNCTION void velocity(Real rho, Real jx, Real jy, Real jz, Real fx, Real fy,
                                          Real fz, Real& ux, Real& uy, Real& uz) {
  const Real inv_rho = Real(1) / rho;
  ux = (jx + Real(0.5) * fx) * inv_rho;
  uy = (jy + Real(0.5) * fy) * inv_rho;
  uz = (jz + Real(0.5) * fz) * inv_rho;
}

}  // namespace lattiflow::detail

// Streaming, pull form (docs/methods.md §4):
//
//   f_i(x, t + 1) = f*_i(x - c_i, t)
//
// f* is the post-collision value of the previous step. Populations whose
// upstream cell x - c_i is a boundary are left for apply_boundaries()
// (boundary.hpp).
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/cell/stencils.hpp"

namespace lattiflow::detail {

// nbr_id(i): cell id of x - c_i (General only), nbr_f(i): f*_i at x - c_i.
// General = false: no boundary cells exist, every population is pulled.
template <class S, class Real, bool General, class NbrId, class NbrF>
KOKKOS_FORCEINLINE_FUNCTION void stream(const NbrId& nbr_id, const NbrF& nbr_f, Real* f) {
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    if constexpr (General) {
      if (is_boundary(nbr_id(i))) continue;  // filled by apply_boundaries()
    }
    f[i] = nbr_f(i);
  }
}

}  // namespace lattiflow::detail

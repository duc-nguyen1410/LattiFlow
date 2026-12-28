// One flow step with the mass flux of its links (link_flux.hpp) in the same kernel, for the
// finite-volume scalars on a GPU. Both read the populations of time t; a kernel of its own for the
// flux reads them all from the memory of the card a second time (docs/gpu-guide.md).
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/link_flux.hpp"
#include "lattiflow/detail/uniform/time_step.hpp"

namespace lattiflow::detail {

// flow: StreamCollide. js(x, y, z, a): the flux through the lower face along axis a, summed over
// the steps of a window; first: this step starts the sum. inner: a boundary id in the cells that
// are left out, those beside a boundary cell (link_flux() has the rules for them), or an empty view.
template <class S, class Real, class Flow, class JView, class FlagView>
struct FlowAndFlux {
  Flow flow;
  JView js;
  FlagView inner;
  bool first;

  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    int x, y, z;
    cell_coords<typename Flow::Layout>(idx, flow.nx, flow.ny, flow.nz, x, y, z);
    const bool here = inner.data() == nullptr || !is_boundary(inner(x, y, z));
    Real J[3] = {0, 0, 0};
    if (here) {  // before the flow step writes: what both read is then loaded once
      const auto f = [&](const int(&o)[3], int i) {
        return flow.f_in(wrap(x + o[0], flow.nx), wrap(y + o[1], flow.ny), wrap(z + o[2], flow.nz), i);
      };
      J[0] = fluid_link_flux<S, Real, 0>(f);
      J[1] = fluid_link_flux<S, Real, 1>(f);
      if constexpr (S::dim == 3) J[2] = fluid_link_flux<S, Real, 2>(f);
    }
    flow(idx);
    if (here) {
      LATTIFLOW_UNROLL
      for (int a = 0; a < S::dim; ++a) js(x, y, z, a) = first ? J[a] : js(x, y, z, a) + J[a];
    }
  }
};

}  // namespace lattiflow::detail

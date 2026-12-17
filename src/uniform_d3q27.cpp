// Uniform-grid solver kernels for D3Q27 (all precisions and devices).
#include "uniform_impl.hpp"

namespace lattiflow::detail {

std::unique_ptr<Solver> make_uniform_d3q27(const Config& cfg, Device device) {
  return make_uniform<D3Q27>(cfg, device);
}

}  // namespace lattiflow::detail

// Uniform-grid solver kernels for D3Q19 (all precisions and devices).
#include "uniform_impl.hpp"

namespace lattiflow::detail {

std::unique_ptr<Solver> make_uniform_d3q19(const Config& cfg, Device device) {
  return make_uniform<D3Q19>(cfg, device);
}

}  // namespace lattiflow::detail

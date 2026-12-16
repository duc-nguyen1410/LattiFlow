// Uniform-grid solver kernels for D2Q9 (all precisions and devices).
#include "uniform_impl.hpp"

namespace lattiflow::detail {

std::unique_ptr<Solver> make_uniform_d2q9(const Config& cfg, Device device) {
  return make_uniform<D2Q9>(cfg, device);
}

}  // namespace lattiflow::detail

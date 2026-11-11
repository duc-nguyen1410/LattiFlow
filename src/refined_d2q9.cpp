// Refined solver kernels for D2Q9 (all precisions, devices and block sizes).
#include "lattiflow/detail/refined_impl.hpp"
#include "refined_factory.hpp"

namespace lattiflow::detail {

std::unique_ptr<RefinedSolver> make_refined_d2q9(const Config& cfg, Device device, int block_size) {
  return make_refined<D2Q9>(cfg, device, block_size);
}

}  // namespace lattiflow::detail

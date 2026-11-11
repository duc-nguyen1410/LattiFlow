// Factory for the block-refined solver: dispatches on the lattice. The Kokkos
// kernels are instantiated in src/refined_<lattice>.cpp.
#include "lattiflow/refined.hpp"

#include <stdexcept>

#include "refined_factory.hpp"

namespace lattiflow {

std::unique_ptr<RefinedSolver> make_refined_solver(const Config& cfg, int block_size) {
  if (!is_initialized())
    throw std::runtime_error("lattiflow: call lattiflow::initialize() (or use lattiflow::ScopeGuard) first");
  const Device device =
      cfg.device == Device::Auto ? (gpu_available() ? Device::GPU : Device::CPU) : cfg.device;
  switch (cfg.lattice) {
    case Lattice::D2Q9: return detail::make_refined_d2q9(cfg, device, block_size);
    case Lattice::D3Q19: return detail::make_refined_d3q19(cfg, device, block_size);
    case Lattice::D3Q27: return detail::make_refined_d3q27(cfg, device, block_size);
  }
  throw std::invalid_argument("lattiflow: unknown lattice");
}

}  // namespace lattiflow

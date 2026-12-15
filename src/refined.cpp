// Factory for the block-refined solver: dispatches on the lattice. The Kokkos
// kernels are instantiated in src/refined_<lattice>.cpp.
#include "lattiflow/refined.hpp"

#include <stdexcept>
#include <string>

#ifdef LATTIFLOW_ENABLE_MPI
#include <mpi.h>
#endif

#include "refined_factory.hpp"

namespace lattiflow {

std::unique_ptr<RefinedSolver> make_refined_solver(const Config& cfg, int block_size) {
  if (cfg.lattice == Lattice::Auto) {  // follow the grid dimension
    Config c = cfg;
    c.lattice = cfg.nz > 1 ? Lattice::D3Q19 : Lattice::D2Q9;
    return make_refined_solver(c, block_size);
  }
  if (!is_initialized())
    throw std::runtime_error("lattiflow: call lattiflow::initialize() (or use lattiflow::ScopeGuard) first");
  if (cfg.mpi_comm != nullptr) {  // not decomposed yet: refuse rather than run the whole grid per rank
#ifdef LATTIFLOW_ENABLE_MPI
    int initialized = 0, size = 1;
    MPI_Initialized(&initialized);
    if (initialized) MPI_Comm_size(*static_cast<const MPI_Comm*>(cfg.mpi_comm), &size);
    if (size > 1)
      throw std::invalid_argument("lattiflow::make_refined_solver: the refined solver does not "
                                  "support MPI yet, but Config::mpi_comm has " +
                                  std::to_string(size) + " ranks; leave mpi_comm unset (one "
                                  "device) or pass a one-rank communicator");
#else
    throw std::invalid_argument("lattiflow: Config::mpi_comm is set but Lattiflow was built "
                                "without MPI; rebuild with -DLATTIFLOW_ENABLE_MPI=ON");
#endif
  }
  const Device device =
      cfg.device == Device::Auto ? (gpu_available() ? Device::GPU : Device::CPU) : cfg.device;
  switch (cfg.lattice) {
    case Lattice::D2Q9: return detail::make_refined_d2q9(cfg, device, block_size);
    case Lattice::D3Q19: return detail::make_refined_d3q19(cfg, device, block_size);
    case Lattice::D3Q27: return detail::make_refined_d3q27(cfg, device, block_size);
    case Lattice::Auto: break;  // resolved above
  }
  throw std::invalid_argument("lattiflow: unknown lattice");
}

}  // namespace lattiflow

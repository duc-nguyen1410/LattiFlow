// Internal: factory of the uniform-grid solver for one lattice: picks the
// precision and the device. Instantiated once per lattice in
// src/uniform_<lattice>.cpp.
#pragma once

#include <stdexcept>

#include "lattiflow/detail/solver_impl.hpp"
#include "uniform_factory.hpp"

namespace lattiflow::detail {

template <class Stencil, class Real>
std::unique_ptr<Solver> make_uniform(const Config& cfg, Device device) {
  if (device == Device::GPU) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    return std::make_unique<KokkosSolver<Stencil, Kokkos::DefaultExecutionSpace, Real>>(cfg,
                                                                                         Device::GPU);
#else
    throw std::runtime_error(
        "lattiflow: device=GPU was requested, but this build of Lattiflow has no GPU support "
        "(its Kokkos has no CUDA, HIP or SYCL backend). Use device=CPU or Auto, or build Lattiflow "
        "with a GPU backend: see \"Installation\" in the readme.");
#endif
  }
  return std::make_unique<KokkosSolver<Stencil, Kokkos::DefaultHostExecutionSpace, Real>>(
      cfg, Device::CPU);
}

template <class Stencil>
std::unique_ptr<Solver> make_uniform(const Config& cfg, Device device) {
  if (cfg.precision == Precision::Single) return make_uniform<Stencil, float>(cfg, device);
  return make_uniform<Stencil, double>(cfg, device);
}

}  // namespace lattiflow::detail

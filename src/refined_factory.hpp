// Internal: one factory per lattice, each compiled in its own translation unit
// (src/refined_<lattice>.cpp) so the heavy kernel instantiations build in
// parallel.
#pragma once

#include <memory>

#include "lattiflow/refined.hpp"

namespace lattiflow::detail {

std::unique_ptr<RefinedSolver> make_refined_d2q9(const Config& cfg, Device device, int block_size);
std::unique_ptr<RefinedSolver> make_refined_d3q19(const Config& cfg, Device device, int block_size);
std::unique_ptr<RefinedSolver> make_refined_d3q27(const Config& cfg, Device device, int block_size);

}  // namespace lattiflow::detail

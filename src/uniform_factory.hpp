// Internal: one factory per lattice, each compiled in its own translation unit
// (src/uniform_<lattice>.cpp) so the heavy kernel instantiations build in
// parallel.
#pragma once

#include <memory>

#include "lattiflow/lattiflow.hpp"

namespace lattiflow::detail {

std::unique_ptr<Solver> make_uniform_d2q9(const Config& cfg, Device device);
std::unique_ptr<Solver> make_uniform_d3q19(const Config& cfg, Device device);
std::unique_ptr<Solver> make_uniform_d3q27(const Config& cfg, Device device);

}  // namespace lattiflow::detail

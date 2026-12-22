// The precisions of this build: double, and single if it was configured with
// -DLATTIFLOW_SINGLE_PRECISION=ON.
#pragma once

#include <vector>

#include "lattiflow/lattiflow.hpp"

inline std::vector<lattiflow::Precision> precisions() {
  if (lattiflow::single_precision_available())
    return {lattiflow::Precision::Double, lattiflow::Precision::Single};
  return {lattiflow::Precision::Double};
}

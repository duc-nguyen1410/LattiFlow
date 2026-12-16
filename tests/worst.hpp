// The larger error of two, or NaN if either is: std::max(e, NaN) is e, so a run full of NaN
// would pass a check on the largest error.
#pragma once

#include <cmath>

inline double worst(double e, double x) { return std::isnan(e) || x <= e ? e : x; }

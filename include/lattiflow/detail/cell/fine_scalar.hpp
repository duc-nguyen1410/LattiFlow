// Views of a finite-volume scalar on cells r = 2 or 4 times finer than those of the flow (solver_fine_scalar.hpp).
#pragma once

#include <Kokkos_Core.hpp>

namespace lattiflow::detail {

// A field of the coarse cells, read with the indices of the fine ones.
template <class View>
struct CoarseOf {
  View v;
  int lg = 0;  // log2(r)
  KOKKOS_FORCEINLINE_FUNCTION auto data() const { return v.data(); }
  KOKKOS_FORCEINLINE_FUNCTION typename View::const_value_type& operator()(int x, int y, int z) const {
    return v(x >> lg, y >> lg, z >> lg);
  }
};

// The fine cells of a coarse cell (x, y, z); without data: no such scalar.
template <int D, class View>
struct FineCells {
  using Value = typename View::non_const_value_type;
  View v;
  int r = 1;
  KOKKOS_FORCEINLINE_FUNCTION bool on() const { return v.data() != nullptr; }
  // f(place in the coarse cell, value) for the fine cells with lo <= place < hi on every axis
  template <class F>
  KOKKOS_FORCEINLINE_FUNCTION void each_at(int x, int y, int z, const int (&lo)[3], const int (&hi)[3], const F& f) const {
    int k[3];
    for (k[0] = lo[0]; k[0] < hi[0]; ++k[0])
      for (k[1] = lo[1]; k[1] < hi[1]; ++k[1])
        for (k[2] = lo[2]; k[2] < hi[2]; ++k[2]) f(k, v(r * x + k[0], r * y + k[1], D == 3 ? r * z + k[2] : z));
  }
  template <class F>
  KOKKOS_FORCEINLINE_FUNCTION void each_at(int x, int y, int z, const F& f) const {
    const int lo[3] = {0, 0, 0}, hi[3] = {r, r, D == 3 ? r : 1};
    each_at(x, y, z, lo, hi, f);
  }
  template <class F>  // f(value)
  KOKKOS_FORCEINLINE_FUNCTION void each(int x, int y, int z, const F& f) const {
    each_at(x, y, z, [&](const int(&)[3], Value& c) { f(c); });
  }
  // those at the side of the neighbour at the offset o, along one axis
  template <class F>
  KOKKOS_FORCEINLINE_FUNCTION void side(int x, int y, int z, const int (&o)[3], const F& f) const {
    int lo[3] = {0, 0, 0}, hi[3] = {r, r, D == 3 ? r : 1};
    for (int a = 0; a < D; ++a) {
      if (o[a] > 0) lo[a] = r - 1;
      if (o[a] < 0) hi[a] = 1;
    }
    each_at(x, y, z, lo, hi, [&](const int(&)[3], Value& c) { f(c); });
  }
  KOKKOS_FORCEINLINE_FUNCTION double mean(int x, int y, int z) const {
    double sum = 0;
    int n = 0;
    each(x, y, z, [&](const Value& c) { sum += double(c), ++n; });
    return sum / n;
  }
  KOKKOS_FORCEINLINE_FUNCTION double side_mean(int x, int y, int z, const int (&o)[3]) const {
    double sum = 0;
    int n = 0;
    side(x, y, z, o, [&](const Value& c) { sum += double(c), ++n; });
    return sum / n;
  }
};

}  // namespace lattiflow::detail

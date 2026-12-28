// Post-processing reductions over the fluid cells (docs/algorithms/reductions.md):
// integrals, means, norms, extrema, plane averages, and the running sums of
// time averages. Accumulated in double on the device (Kokkos parallel_reduce
// / atomics), on the same plain views as derivatives.hpp:
//   Field (c, x, y, z) double, C order; flags: cell ids (fluid = !is_boundary).
#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/cell/flow_cell.hpp"
#include "lattiflow/detail/cell/step_cells.hpp"

namespace lattiflow::detail {

// Which cells count: fluid, inside the box [lo, hi), and mask(0, x, y, z) != 0
// if a mask is given (mask.data() != nullptr).
template <class Flags, class Field>
struct Region {
  Flags flags;
  Field mask;
  int lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};

  KOKKOS_FORCEINLINE_FUNCTION bool operator()(int x, int y, int z) const {
    if (x < lo[0] || x >= hi[0] || y < lo[1] || y >= hi[1] || z < lo[2] || z >= hi[2]) return false;
    if (is_boundary(flags(x, y, z))) return false;
    return mask.data() == nullptr || mask(0, x, y, z) != 0.0;
  }
};

// Norm kinds of a cell value: the component itself (c >= 0) or the magnitude
// |f| = sqrt(sum_c f_c^2) of all components (c = -1).
template <class Field>
KOKKOS_FORCEINLINE_FUNCTION double cell_value(const Field& f, int c, int x, int y, int z) {
  if (c >= 0) return f(c, x, y, z);
  double s = 0.0;
  for (int k = 0; k < int(f.extent(0)); ++k) s += f(k, x, y, z) * f(k, x, y, z);
  return Kokkos::sqrt(s);
}

enum class Accum { Sum, SumAbs, SumSq, Count };

// sum over the region of v, |v| or v^2 (v = cell_value(f, c)), or the cell count.
template <class Exec, class Field, class R>
double region_sum(const Field& f, int c, const R& region, Accum kind) {
  const int nx = f.extent(1), ny = f.extent(2), nz = f.extent(3);
  double s = 0.0;
  Kokkos::parallel_reduce(
      "lattiflow::region_sum", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {nx, ny, nz}),
      KOKKOS_LAMBDA(int x, int y, int z, double& acc) {
        if (!region(x, y, z)) return;
        if (kind == Accum::Count) {
          acc += 1.0;
          return;
        }
        const double v = cell_value(f, c, x, y, z);
        acc += kind == Accum::Sum ? v : (kind == Accum::SumAbs ? Kokkos::fabs(v) : v * v);
      },
      s);
  return s;
}

// Maximum (sign = 1) or minimum (sign = -1) of cell_value(f, c) over the
// region, and its cell (C-order flat index; -1 if the region is empty).
template <class Exec, class Field, class R>
void region_extremum(const Field& f, int c, const R& region, int sign, double& value, long long& at) {
  const int nx = f.extent(1), ny = f.extent(2), nz = f.extent(3);
  using Red = Kokkos::MaxLoc<double, long long>;
  typename Red::value_type best;
  Kokkos::parallel_reduce(
      "lattiflow::region_extremum",
      Kokkos::RangePolicy<Exec, Kokkos::IndexType<long long>>(0, 1LL * nx * ny * nz),
      KOKKOS_LAMBDA(long long idx, typename Red::value_type & b) {
        const int z = int(idx % nz), y = int((idx / nz) % ny), x = int(idx / (1LL * ny * nz));
        if (!region(x, y, z)) return;
        const double v = sign * cell_value(f, c, x, y, z);
        if (v > b.val) {
          b.val = v;
          b.loc = idx;
        }
      },
      Red(best));
  const bool found = best.loc >= 0 && best.loc < 1LL * nx * ny * nz;  // identity: loc < 0
  value = found ? sign * best.val : std::nan("");
  at = found ? best.loc : -1;
}

// Sums per plane along `axis` of every component (sums(c, p)) and the cell
// counts (counts(p)), by atomics in double.
template <class Exec, class Field, class R, class Sums, class Counts>
void plane_sums(const Field& f, const R& region, int axis, const Sums& sums, const Counts& counts) {
  const int nc = f.extent(0), nx = f.extent(1), ny = f.extent(2), nz = f.extent(3);
  Kokkos::deep_copy(sums, 0.0);
  Kokkos::deep_copy(counts, 0.0);
  Kokkos::parallel_for(
      "lattiflow::plane_sums", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {nx, ny, nz}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        if (!region(x, y, z)) return;
        const int p = axis == 0 ? x : (axis == 1 ? y : z);
        Kokkos::atomic_add(&counts(p), 1.0);
        for (int c = 0; c < nc; ++c) Kokkos::atomic_add(&sums(c, p), f(c, x, y, z));
      });
}

// ---- time averages ---------------------------------------------------------------
// Running sums of the sampled components d_k = v_k - shift_k (k < nk) and,
// with products, of d_i d_j (i <= j, packed: pair_index). All in double. The
// shift (the first sample) keeps <v'^2> = <d^2> - <d>^2 accurate when the
// fluctuations are small next to the mean (density, temperature).
KOKKOS_FORCEINLINE_FUNCTION int pair_index(int i, int j, int n) {
  if (i > j) {
    const int t = i;
    i = j;
    j = t;
  }
  return i * n - i * (i - 1) / 2 + (j - i);
}

template <class Exec, class Field>
void accumulate_samples(const Field& v, const Field& shift, const Field& sum1, const Field& sum2,
                        bool products) {
  const int nk = v.extent(0), nx = v.extent(1), ny = v.extent(2), nz = v.extent(3);
  if constexpr (kOnCpu<Exec>) {  // W cells at a time, whose values of a component lie side by side
    constexpr index_t W = 128;
    const index_t cells = index_t(nx) * ny * nz;
    const auto at = [=](const Field& f, int k, index_t cell) { return &f(k, 0, 0, 0) + cell; };
    Kokkos::parallel_for(
        "lattiflow::accumulate_samples",
        Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, (cells + W - 1) / W),
        [=](const index_t group) {
          const index_t first = group * W, n = std::min(W, cells - first);
          double a[W];
          for (int i = 0; i < nk; ++i) {
            const double *vi = at(v, i, first), *si = at(shift, i, first);
            double* s1 = at(sum1, i, first);
            for (index_t c = 0; c < n; ++c) {
              a[c] = vi[c] - si[c];
              s1[c] += a[c];
            }
            for (int j = i; products && j < nk; ++j) {
              const double *vj = at(v, j, first), *sj = at(shift, j, first);
              double* s2 = at(sum2, pair_index(i, j, nk), first);
              for (index_t c = 0; c < n; ++c) s2[c] += a[c] * (vj[c] - sj[c]);
            }
          }
        });
    return;
  }
  Kokkos::parallel_for(
      "lattiflow::accumulate_samples",
      Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {nx, ny, nz}),
      KOKKOS_LAMBDA(int x, int y, int z) {
        for (int i = 0; i < nk; ++i) {
          const double a = v(i, x, y, z) - shift(i, x, y, z);
          sum1(i, x, y, z) += a;
          if (products)
            for (int j = i; j < nk; ++j)
              sum2(pair_index(i, j, nk), x, y, z) += a * (v(j, x, y, z) - shift(j, x, y, z));
        }
      });
}

}  // namespace lattiflow::detail

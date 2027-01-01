// Block layout of the refined solver (docs/algorithms/refined_blocks.md):
//
//   BlockShape ... a block of B^dim interior cells padded with a one-cell halo,
//                  index arithmetic (B = 16, 32 or 64, a template parameter)
//   HaloEntry .... a halo cell that faces another level (filled by HaloFill,
//                  level_coupling.hpp)
//   read_up ...... f*_i of the upstream neighbour of a block cell: inside the
//                  block, in the same-level neighbour block (read in place),
//                  or in this block's halo (read_at: f*_j of the neighbour x - c_k)
//   pull_scalar .. streaming + boundary links of a scalar in a block
//
// Storage: every level keeps its blocks in arrays f(cell, i, block)
// (LayoutLeft: the cells of one block contiguous, x fastest), where `cell`
// is the padded index: the (B + 2)^dim cells, in rows of `row` places. A row
// has a few unused places, so that its cells 0 .. B - 1 fill whole 32-byte
// pieces of GPU memory (without that the time step on a GPU is 1.6 times slower).
#pragma once

#include <Kokkos_Core.hpp>

#include <type_traits>

#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/cell/scalar.hpp"
#include "lattiflow/detail/cell/stencils.hpp"

namespace lattiflow::detail {

constexpr int kMaxLevels = 8;

// A block of B^Dim interior cells padded with a one-cell halo. B is a
// template parameter (16, 32 or 64) so all index arithmetic folds to
// constants and shifts.
template <int Dim, int B, class Real>
struct BlockShape {
  static_assert(B % 2 == 0, "block edge must be even (a coarse cell maps into one fine block)");
  static constexpr int b = B;      // interior cells per edge
  static constexpr int p = B + 2;  // padded edge
  // Cell x = 0 of a row; x = -1 is before it and x = B in the unused start of the next row. On a GPU it
  // is at a 32-byte place of the memory; on a CPU the longer rows cost more than they give.
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
  static constexpr int first = 32 / sizeof(Real);
#else
  static constexpr int first = 2;
#endif
  static constexpr int row = B + first;
  static constexpr int rows = Dim == 2 ? p : p * p;
  static constexpr int cells = row * rows + first;  // places of the padded block
  static constexpr int interior = Dim == 2 ? B * B : B * B * B;
  // Padded index of block-local cell (x, y, z), each in -1 .. B.
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int index(int x, int y, int z) {
    return first + x + row * (Dim == 2 ? y + 1 : (y + 1) + p * (z + 1));
  }
  // Padded-index offset of the upstream neighbour x - c.
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int up(int cx, int cy, int cz) {
    return -(cx + row * cy + (Dim == 3 ? row * p * cz : 0));
  }
  // The cell of a padded index; for an unused place a halo cell beside it.
  KOKKOS_FORCEINLINE_FUNCTION static void place(int cell, int& x, int& y, int& z) {
    const int r = Kokkos::clamp(cell - (first - 1), 0, row * rows - 1), n = r / row;
    x = Kokkos::min(r % row, p - 1) - 1;
    y = n % p - 1;
    z = Dim == 3 ? n / p - 1 : 0;
  }
  KOKKOS_FORCEINLINE_FUNCTION static void coords(int r, int& x, int& y, int& z) {
    x = r % B;
    y = (r / B) % B;
    z = Dim == 3 ? r / (B * B) : 0;
  }
};

enum : int { kHaloCopy = 0, kHaloFromCoarse = 1, kHaloFromFine = 2 };
struct HaloEntry {
  int dst_cell, dst_block, kind;
  int src_cell, src_block;  // source cell while building (host only)
  int sub;                  // kHaloFromCoarse: bit d set = halo cell on the + side in direction d
  int m[8];                 // moment records: the coarse cell (m[0]) or the 2^dim fine cells
};
// Per coarse record, for each face neighbour (-x, +x, -y, +y, -z, +z): kind
// (0 = none, 1 = coarse record, 2 = average of 2^dim fine records) + 8 records.
constexpr int kStencil = 6 * 9;

// Post-collision population i of the upstream neighbour of interior cell
// (x, y, z) of block b. Inside the block it is read directly; across a block
// face it comes from the neighbouring block on the same level (read in place,
// nbr(direction, b) >= 0) or, where the neighbour is on another level, from
// this block's halo cell, which HaloFill has filled.
template <class S, int B, class Real, class G, class NbrView>
KOKKOS_FORCEINLINE_FUNCTION auto read_at(const G& g, const NbrView& nbr, int x, int y, int z,
                                         int b, int k, int j) {
  static_assert(std::is_same_v<std::decay_t<decltype(g(0, j, b))>, Real>, "the rows of a block depend on Real");
  using Shape = BlockShape<S::dim, B, Real>;
  const int xs = x - S::cx(k), ys = y - S::cy(k), zs = z - S::cz(k);
  const int dx = xs < 0 ? -1 : (xs >= B ? 1 : 0);
  const int dy = ys < 0 ? -1 : (ys >= B ? 1 : 0);
  const int dz = S::dim == 3 ? (zs < 0 ? -1 : (zs >= B ? 1 : 0)) : 0;
  if (dx != 0 || dy != 0 || dz != 0) {
    const int nb = nbr((dx + 1) + 3 * (dy + 1) + 9 * (dz + 1), b);
    if (nb >= 0) return g(Shape::index(xs - dx * B, ys - dy * B, zs - dz * B), j, nb);
  }
  return g(Shape::index(xs, ys, zs), j, b);
}
// f*_i of the upstream neighbour x - c_i.
template <class S, int B, class Real, class G, class NbrView>
KOKKOS_FORCEINLINE_FUNCTION auto read_up(const G& g, const NbrView& nbr, int x, int y, int z,
                                         int b, int i) {
  return read_at<S, B, Real>(g, nbr, x, y, z, b, i, i);
}

// Value of a field at cell (xs, ys, zs), up to B cells outside block b, as read_at(). Where the neighbour is
// on another level: that of the halo cell of b nearest to it.
template <class S, int B, class Real, class V, class NbrView>
KOKKOS_FORCEINLINE_FUNCTION auto read_beside(const V& v, const NbrView& nbr, int xs, int ys, int zs, int b) {
  using Shape = BlockShape<S::dim, B, Real>;
  const int dx = xs < 0 ? -1 : (xs >= B ? 1 : 0);
  const int dy = ys < 0 ? -1 : (ys >= B ? 1 : 0);
  const int dz = S::dim == 3 ? (zs < 0 ? -1 : (zs >= B ? 1 : 0)) : 0;
  if (dx != 0 || dy != 0 || dz != 0) {
    const int nb = nbr((dx + 1) + 3 * (dy + 1) + 9 * (dz + 1), b);
    if (nb >= 0) return v(Shape::index(xs - dx * B, ys - dy * B, zs - dz * B), nb);
  }
  return v(Shape::index(Kokkos::clamp(xs, -1, B), Kokkos::clamp(ys, -1, B), S::dim == 3 ? Kokkos::clamp(zs, -1, B) : 0), b);
}

// Write v as f*_i of the upstream neighbour x - c_i, the cell read_up() reads
// (outflow ghost values, boundary.hpp).
template <class S, int B, class Real, class G, class NbrView>
KOKKOS_FORCEINLINE_FUNCTION void write_up(const G& g, const NbrView& nbr, int x, int y, int z,
                                          int b, int i, Real v) {
  using Shape = BlockShape<S::dim, B, Real>;
  const int xs = x - S::cx(i), ys = y - S::cy(i), zs = z - S::cz(i);
  const int dx = xs < 0 ? -1 : (xs >= B ? 1 : 0);
  const int dy = ys < 0 ? -1 : (ys >= B ? 1 : 0);
  const int dz = S::dim == 3 ? (zs < 0 ? -1 : (zs >= B ? 1 : 0)) : 0;
  if (dx != 0 || dy != 0 || dz != 0) {
    const int nb = nbr((dx + 1) + 3 * (dy + 1) + 9 * (dz + 1), b);
    if (nb >= 0) {
      g(Shape::index(xs - dx * B, ys - dy * B, zs - dz * B), i, nb) = v;
      return;
    }
  }
  g(Shape::index(xs, ys, zs), i, b) = v;
}

// Scalar transport lattice paired with a flow lattice.
template <class S>
using ScalarLattice = std::conditional_t<S::dim == 2, D2Q5, D3Q7>;

// Pull the pre-collision populations h_i of scalar s at interior cell
// (x, y, z) of block b; returns C = sum_i h_i. Boundary links as in
// the regular solver (ScalarSet): zero flux = bounce-back, value =
// anti-bounce-back, outflow = own value.
template <class SS, int B, class Real, class H, class FlagView, class TableView, class NbrView>
KOKKOS_FORCEINLINE_FUNCTION Real pull_scalar(const H& h, const FlagView& flags,
                                             const TableView& table, const NbrView& nbr, int s,
                                             int x, int y, int z, int b, Real* k) {
  using Shape = BlockShape<SS::dim, B, Real>;
  const int p = Shape::index(x, y, z);
  Real c = 0;
  LATTIFLOW_UNROLL
  for (int i = 0; i < SS::Q; ++i) {
    const CellId id = flags(p + Shape::up(SS::cx(i), SS::cy(i), SS::cz(i)), b);
    k[i] = !is_boundary(id)  // fluid or porous
               ? Real(read_up<SS, B, Real>(h, nbr, x, y, z, b, i))
               : scalar_boundary<SS, Real>(i, s, table(id), [&](int j) { return Real(h(p, j, b)); });
    c += k[i];
  }
  return c;
}

// Cell c of block b in the block of the same level that holds it. Where there is none it stays a halo cell of b.
template <int Dim, int B, class NbrView>
struct CellHome {
  NbrView nbr;
  KOKKOS_FORCEINLINE_FUNCTION void operator()(int (&c)[3], int& b) const {
    int d[3] = {0, 0, 0};
    for (int a = 0; a < Dim; ++a) d[a] = c[a] < 0 ? -1 : c[a] >= B ? 1 : 0;
    if (d[0] == 0 && d[1] == 0 && d[2] == 0) return;
    const int nb = nbr((d[0] + 1) + 3 * (d[1] + 1) + 9 * (d[2] + 1), b);
    if (nb < 0) return;
    for (int a = 0; a < Dim; ++a) c[a] -= d[a] * B;
    b = nb;
  }
};

}  // namespace lattiflow::detail

// Formulas on a refined grid (formula/): the kernels that evaluate them in the cells of the blocks. The
// force and the sources fill the arrays per cell of a level, as on a uniform grid, before each of its own
// steps: a step of level L from t to t + 2^-L has the values of t + 2^-L. Positions are cell centres in
// level-0 cells, as in all functions of RefinedSolver, and the values stored are those per step of the
// level, 2^-L times the formula.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/formula/force_formula.hpp"
#include "lattiflow/detail/refined/refined_blocks.hpp"
#include "lattiflow/detail/refined/refined_output.hpp"

namespace lattiflow::detail {

// The centre of padded cell p of block b, halo cells wrapped into the domain.
template <int D, int B, class Real, class WhereView>
struct BlockPlaces {
  WhereView where;           // (block, axis): place of the block on its level, in blocks
  int n[3] = {1, 1, 1};      // cells of the level per axis
  double h = 1.0;            // 2^-L
  template <class T>
  KOKKOS_FORCEINLINE_FUNCTION void at(int p, int b, T* x) const {
    int c[3];
    BlockShape<D, B, Real>::place(p, c[0], c[1], c[2]);
    for (int a = 0; a < 3; ++a)
      x[a] = a < D ? T(((where(b, a) * B + c[a] + n[a]) % n[a] + 0.5) * h) : T(0);
  }
};

// The reactions of the scalars (set_reaction) in the cells of one level, as in ScalarSet: C = m + Q/2 with
// Q = a - sig C + R(C) and m = sum_i h_i, solved with two evaluations of R.
template <class Real, class CView, class Places>
struct BlockReactions {
  static constexpr bool kOn = true;
  Reactions<Real> law;
  Places places;
  CView omega = {};  // set_viscosity: the relaxation rate of the flow per cell, else empty
  // R_s per step of the level at padded cell p of block b; value(k): the value of scalar k.
  template <class Value>
  KOKKOS_FORCEINLINE_FUNCTION Real rate(int s, int p, int b, const Value& value) const {
    if (!law.on(s)) return Real(0);
    Real x[3];
    places.at(p, b, x);
    return law.rate(s, x[0], x[1], x[2], value) * Real(places.h);
  }
  // C and Q of scalar s with its rate r.
  template <class Sources>
  KOKKOS_FORCEINLINE_FUNCTION static void solve(const Sources& src, int s, int p, int b, Real jx, Real jy,
                                                Real jz, Real m, Real r, Real& c, Real& Q) {
    Real a, sg;
    src.terms(s, p, b, 0, jx, jy, jz, a, sg);
    c = (m + Real(0.5) * (a + r)) / (Real(1) + Real(0.5) * sg);
    Q = a + r - sg * c;
  }
  // The rates r[s] of all n scalars from their sums m[s].
  template <class Sources>
  KOKKOS_FORCEINLINE_FUNCTION void rates(int n, const Sources& src, int p, int b, Real jx, Real jy, Real jz,
                                         const Real* m, Real* r) const {
    Real a[kMaxScalars], d[kMaxScalars], c[kMaxScalars];
    for (int s = 0; s < n; ++s) {
      r[s] = a[s] = d[s] = 0;
      if (src.on[s]) src.terms(s, p, b, 0, jx, jy, jz, a[s], d[s]);
      a[s] = m[s] + Real(0.5) * a[s];
      d[s] = Real(1) + Real(0.5) * d[s];
    }
    for (int k = 0; k < 2; ++k) {
      for (int s = 0; s < n; ++s) c[s] = (a[s] + Real(0.5) * r[s]) / d[s];
      for (int s = 0; s < n; ++s) r[s] = rate(s, p, b, [&](int q) { return c[q]; });
    }
  }
};

// The cells of a level that a kernel visits: all padded cells, the interior ones, or the halo cells that
// face another level (halo cells of the same level are read in the next block).
struct EveryCell {};
struct InteriorCells {};
struct LevelHalos {};
template <int D, int B, class Real, class HaloView, class Kernel>
struct BlockVisit {
  using Shape = BlockShape<D, B, Real>;
  Kernel kernel;
  HaloView halo;
  KOKKOS_FUNCTION void operator()(EveryCell, const index_t idx) const {
    const int b = idx / Shape::cells;
    kernel(int(idx - index_t(b) * Shape::cells), b);
  }
  KOKKOS_FUNCTION void operator()(InteriorCells, const index_t idx) const {
    const int b = idx / Shape::interior;
    int x, y, z;
    Shape::coords(idx - index_t(b) * Shape::interior, x, y, z);
    kernel(Shape::index(x, y, z), b);
  }
  KOKKOS_FUNCTION void operator()(LevelHalos, const index_t k) const {
    kernel(halo(k).dst_cell, halo(k).dst_block);
  }
};

// The source of a scalar per cell.
template <class T, class CView, class FlagView, class Places>
struct BlockSourceFill {
  Program<T> formula;
  double time;
  Places places;
  FlagView flags;
  CView q;
  KOKKOS_FORCEINLINE_FUNCTION void operator()(int p, int b) const {
    if (is_boundary(flags(p, b))) return;
    T x[3];
    places.at(p, b, x);
    q(p, b) = typename CView::non_const_value_type(source_value(formula, x, time) * T(places.h));
  }
};

// The force per cell: ForceFill of the uniform grid. sc, src, ib: force of the stored populations g.
template <class S, class T, class FView, class CView, class FlagView, class TableView, class Places,
          class ScalarsT, class SrcT, class Ib>
struct BlockForceFill {
  using Real = typename CView::non_const_value_type;
  using SS = ScalarLattice<S>;
  ForceValue<T> value;
  Places places;
  bool flow, velocity, extrapolate;  // as ForceFill
  FView g;
  FlagView flags;
  TableView table;
  ScalarsT sc;
  SrcT src;
  Ib ib;
  double nu;  // of the last step on this level, for porous cells
  CView base[3], c[kMaxScalars], b[kMaxScalars][3], force[3], prev[3], prev2[3];

  KOKKOS_FORCEINLINE_FUNCTION void operator()(int p, int k) const {  // k: the block
    if (is_boundary(flags(p, k))) return;
    T x[3];
    places.at(p, k, x);
    double u[3] = {0.0, 0.0, 0.0};
    if (velocity)
      block_cell_values<S, SS>(g, FView(), flags, table, sc, sc.buoy.f0[0], sc.buoy.f0[1], sc.buoy.f0[2],
                               nu, places.h, 1, p, k, u, ib, src);
    const T h = T(places.h);
    T before[3], before2[3], now[3], v[3];
    if (extrapolate)
      for (int a = 0; a < S::dim; ++a) before[a] = T(prev[a](p, k)), before2[a] = T(prev2[a](p, k));
    for (int a = 0; a < S::dim; ++a) {
      v[a] = h * value.at(a, x, u, [&](int s) { return c[s](p, k); }, [&](int s) { return b[s][a](p, k); });
      if (!extrapolate) before[a] = before2[a] = v[a];
      now[a] = v[a] + (before[a] - before2[a]);
      if (base[a].data() != nullptr) now[a] += T(base[a](p, k));
    }
    for (int a = 0; a < S::dim; ++a) {
      force[a](p, k) = Real(now[a]);
      if (flow) prev[a](p, k) = Real(v[a]), prev2[a](p, k) = Real(before[a]);
    }
  }
};

// ---- viscosity per cell (formula/viscosity.hpp) ----------------------------------------------------
// The relaxation rate of the flow in the interior cells of a level from the formula; as a sum, the number
// of cells outside the limits instead. scale = 2^L: the viscosity of level L in its own units is 2^L times
// that of level 0, and the shear rate per step of level 0 is 2^L times the stored one.
template <class Shape, class Real, class CView, class FlagView, class Places>
struct BlockViscosityFill {
  Program<Real> formula;
  Real lowest, highest, wall, scale;  // wall: the rate of boundary cells, which nothing reads
  Places places;
  FlagView flags;
  CView shear, rate;
  Kokkos::Array<CView, kMaxScalars> c;

  KOKKOS_FORCEINLINE_FUNCTION Real nu(int p, int b) const {
    Real x[3];
    places.at(p, b, x);
    return formula.eval(0, formula.size, [&](int o, int s) {
      return o == Formula::Scalar      ? Real(c[s](p, b))
             : o == Formula::ShearRate ? Real(shear(p, b)) * scale
                                       : x[o == Formula::X ? 0 : o == Formula::Y ? 1 : 2];
    });
  }
  KOKKOS_FORCEINLINE_FUNCTION static int cell(index_t idx, int& b) {
    int x, y, z;
    b = idx / Shape::interior;
    Shape::coords(idx - index_t(b) * Shape::interior, x, y, z);
    return Shape::index(x, y, z);
  }
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    int b;
    const int p = cell(idx, b);
    if (is_boundary(flags(p, b))) {
      rate(p, b) = wall;
      return;
    }
    const Real v = nu(p, b);
    rate(p, b) = Real(1) / (Real(3) * scale * (v > lowest ? Kokkos::min(v, highest) : lowest) + Real(0.5));
  }
  KOKKOS_FUNCTION void operator()(const index_t idx, long long& outside) const {
    int b;
    const int p = cell(idx, b);
    if (is_boundary(flags(p, b))) return;
    const Real v = nu(p, b);
    if (!(v >= lowest && v <= highest)) ++outside;  // NaN too
  }
};
// The viscosity of listed cells, in units of level 0, from their rates into column `at` of the records; into
// the next one, if there is one, the shear rate (of level 0 too).
template <class Real, class CView, class CellList, class MView>
struct ViscosityColumns {
  CellList cells;
  CView rate, shear;
  MView out;
  int at;
  Real scale;  // 2^L
  KOKKOS_FUNCTION void operator()(const index_t k) const {
    const int p = cells(k, 0), b = cells(k, 1);
    out(k, at) = (Real(1) / rate(p, b) - Real(0.5)) / (Real(3) * scale);
    if (at + 1 < int(out.extent(1))) out(k, at + 1) = shear.data() != nullptr ? shear(p, b) * scale : Real(0);
  }
};

// ---- a grid that changes (refined_rebuild.hpp) ------------------------------------------------------
// The force of a formula in the interior cells of new blocks, from the density, momentum and scalars that
// moved there (rows of mom); prev and prev2: as if it had been the same before.
template <class S, int B, class T, class CView, class MView, class List, class Places>
struct NewBlockForce {
  using Real = typename CView::non_const_value_type;
  using Shape = BlockShape<S::dim, B, Real>;
  ForceValue<T> value;
  Places places;
  List blocks;  // per block: the old one or -1, the slot in mom
  MView mom;
  bool flow;
  int at[kMaxScalars] = {};  // the column of each scalar in mom
  CView base[3], b[kMaxScalars][3], force[3], prev[3], prev2[3];
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int k = idx / Shape::interior, r = idx - index_t(k) * Shape::interior;
    if (blocks(k, 0) >= 0) return;
    const index_t row = index_t(blocks(k, 1)) * Shape::interior + r;
    int i, j, l;
    Shape::coords(r, i, j, l);
    const int p = Shape::index(i, j, l);
    const double rho = mom(row, 0);
    T x[3];
    places.at(p, k, x);
    double u[3] = {0.0, 0.0, 0.0};
    for (int a = 0; a < S::dim && rho != 0.0; ++a) u[a] = double(mom(row, 1 + a)) / rho;
    for (int a = 0; a < S::dim; ++a) {
      T v = 0;
      if (rho != 0.0)  // else a boundary cell
        v = T(places.h) * value.at(a, x, u, [&](int s) { return mom(row, at[s]); },
                                   [&](int s) { return b[s][a](p, k); });
      if (flow) prev[a](p, k) = prev2[a](p, k) = Real(v);
      force[a](p, k) = Real(base[a].data() != nullptr ? v + T(base[a](p, k)) : v);
    }
  }
};
// A value per step of the level in the halo cells that face another level, from the cells they are filled
// from: until the next step computes it. A block that stays keeps the values of the halo cells that faced
// another level before too.
template <int D, int B, class CView, class HaloView, class CellList, class List, class NbrView>
struct HaloValue {
  List blocks;  // per block: the old one or -1
  NbrView was;  // the neighbours of the old blocks
  HaloView halo;
  CellList coarser, finer;  // cells of the records of those levels
  CView from_coarser, from_finer, to;
  KOKKOS_FUNCTION void operator()(const index_t k) const {
    const auto& e = halo(k);
    if (const int old = blocks(e.dst_block, 0); old >= 0) {
      const auto side = [](int c) { return c < 0 ? 0 : c == B ? 2 : 1; };
      int x, y, z;
      BlockShape<D, B, typename CView::non_const_value_type>::place(e.dst_cell, x, y, z);
      const int dir = side(x) + 3 * side(y) + 9 * side(z);
      if (was(dir, old) < 0) return;
    }
    double v = 0.0;
    if (e.kind == kHaloFromCoarse) {
      v = 0.5 * double(from_coarser(coarser(e.m[0], 0), coarser(e.m[0], 1)));
    } else {
      for (int i = 0; i < (1 << D); ++i) v += double(from_finer(finer(e.m[i], 0), finer(e.m[i], 1)));
      v *= 2.0 / (1 << D);
    }
    to(e.dst_cell, e.dst_block) = typename CView::non_const_value_type(v);
  }
};

}  // namespace lattiflow::detail

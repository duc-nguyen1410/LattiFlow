// One time step of one level of the refined solver on a CPU, a row of cells at a time
// (docs/algorithms/refined_step.md, "Rows on a CPU"):
//
//   pull_row ........ f*_i of the upstream neighbours of all cells of a row (read_up() for B cells)
//   FixedCollision .. CollisionModel with the kind of the collision known to the compiler
//   RowRecords ...... the records of StoreMoments (refined_moments.hpp) sorted by rows
//   StepRow ......... the kernel: BlockStreamCollide (refined_step.hpp) on the cells of a row, and
//                     the records of these cells
//   step_rows ....... step_cells() (time_step.hpp) with this kernel
//
// A CPU core does the arithmetic of 2 to 8 cells with one vector instruction, if the compiler
// finds a loop whose passes do the same with numbers that lie side by side. In a block each
// population lies side by side along x, so the row is streamed into f[i][x] first, whatever block
// it comes from, and a loop over x then runs flow_cell(), the same code as everywhere else.
#pragma once

#include <Kokkos_Core.hpp>

#include <type_traits>

#include "lattiflow/detail/refined_step.hpp"

// LATTIFLOW_INLINE_ALL: a function into which the compiler copies all that it calls. A single call
// left in a loop keeps it from using vector instructions.
#if defined(__GNUC__) || defined(__clang__)
#define LATTIFLOW_INLINE_ALL __attribute__((flatten))
#else
#define LATTIFLOW_INLINE_ALL
#endif
// LATTIFLOW_SIMD: the passes of the next loop do not depend on each other.
#if defined(_OPENMP) && !defined(_MSC_VER)
#define LATTIFLOW_SIMD _Pragma("omp simd")
#else
#define LATTIFLOW_SIMD
#endif

namespace lattiflow::detail {

// f[i][x] = f*_i of the upstream neighbour of cell (x, y, z) of block b, x = 0 .. B - 1.
template <class S, int B, class Real, class G, class NbrView>
inline void pull_row(const G& g, const NbrView& nbr, int y, int z, int b, Real (&f)[S::Q][B]) {
  using Shape = BlockShape<S::dim, B>;
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    const int cx = S::cx(i), ys = y - S::cy(i), zs = z - S::cz(i);
    const int dy = ys < 0 ? -1 : (ys >= B ? 1 : 0);
    const int dz = S::dim == 3 ? (zs < 0 ? -1 : (zs >= B ? 1 : 0)) : 0;
    const int side = 3 * (dy + 1) + 9 * (dz + 1);  // of the 27 directions: this one in x is 1 + side
    // the row of cells x - c_i: in this block, in the one beside it, or in this block's halo
    int from = (dy != 0 || dz != 0) ? nbr(1 + side, b) : b;
    const bool halo = from < 0;
    if (halo) from = b;
    const Real* row = &g(Shape::index(0, halo ? ys : ys - dy * B, halo ? zs : zs - dz * B), i, from) - cx;
    for (int x = 0; x < B; ++x) f[i][x] = row[x];
    if (cx != 0) {  // one end of it lies beyond the block's face in x
      const int x = cx > 0 ? 0 : B - 1, nb = nbr((1 - cx) + side, b);
      f[i][x] = nb >= 0 ? g(Shape::index(x - cx + cx * B, ys - dy * B, zs - dz * B), i, nb)
                        : g(Shape::index(x - cx, ys, zs), i, b);
    }
  }
}

// CollisionModel with its kind, and whether it is an LES, as constants: a branch in the loop over
// the cells of a row would keep the compiler from using vector instructions.
template <class Real, Collision Kind, bool Les>
struct FixedCollision {
  Real lambda, cs2;
  template <class S, bool Force, class Store>
  KOKKOS_FORCEINLINE_FUNCTION void collide(const Real* f, Real omega, Real rho, Real ux, Real uy,
                                           Real uz, Real fx, Real fy, Real fz, Real inv_eps,
                                           const Store& store) const {
    Real eq[S::Q], F[S::Q];
    LATTIFLOW_UNROLL
    for (int i = 0; i < S::Q; ++i) {
      eq[i] = feq<S>(i, rho, ux, uy, uz, inv_eps);
      F[i] = Force ? guo_force<S>(i, ux, uy, uz, fx, fy, fz, inv_eps) : Real(0);
    }
    if constexpr (Les) omega = smagorinsky_omega<S>(f, eq, F, omega, rho, cs2);
    CollisionModel<Real>{Kind, lambda}.template relax<S>(f, eq, F, omega, store);
  }
};

// The records of a level by rows: those of row r are cells(n, 1), of the cell at x = cells(n, 0),
// n = first(r) .. first(r + 1) - 1. A record holds sums over the populations that the collision
// starts from, so a kernel that has pulled them writes it at little cost. `store`: StoreMoments,
// for the cells that this kernel does not step.
template <class Store, class IndexList, class CellList>
struct RowRecords {
  Store store;
  IndexList first;
  CellList cells;
};

// The cells of a row of a block, x = 0 .. B - 1, stepped as the kernel `cell` does: a
// BlockStreamCollide without boundary rules (its ids of the neighbours are FluidIds), which leaves
// out the cells with a boundary id, among them those marked in Level::inner_ids. The records of
// all cells of the row are written.
template <class Cell, class Records>
struct StepRow;
template <class S, class Real, class FView, class TableView, class NbrView, class ScalarsT, int B,
          bool Force, bool Scalars, class Model, class Src, class OwnIds, class Records>
struct StepRow<BlockStreamCollide<S, Real, FView, FluidIds, TableView, NbrView, ScalarsT, B, Force,
                                  Scalars, Model, Src, OwnIds>,
               Records> {
  using Cell = BlockStreamCollide<S, Real, FView, FluidIds, TableView, NbrView, ScalarsT, B, Force,
                                  Scalars, Model, Src, OwnIds>;
  using Shape = BlockShape<S::dim, B>;
  using SS = ScalarLattice<S>;
  static constexpr int kRows = Shape::interior / B;  // of a block
  static constexpr bool kSources = !std::is_same_v<Src, NoBlockSources>;
  static constexpr int K = kMoments<S::dim>, KS = kScalarMoments<S::dim>;
  Cell cell;
  Records rec;

  void operator()(const index_t r) const {
    const int b = r / kRows, y = (r - b * kRows) % B, z = (r - b * kRows) / B;
    const int p = Shape::index(0, y, z);
    bool step[B];  // the cells of this row to step
    int count = 0;
    bool plain = true;  // no cell lies in a porous zone or in a sponge or has a scalar source
    for (int x = 0; x < B; ++x) {
      const CellId own = cell.own_ids(p + x, b);
      step[x] = !is_boundary(own);
      count += step[x];
      plain = plain && own < kFirstPorousId;
    }
    if constexpr (kSources) {
      for (int s = 0; s < cell.sc.n; ++s) plain = plain && !cell.src.scalar.on[s];
      for (int x = 0; x < B; ++x)
        plain = plain && !(cell.src.sponge.template sigma<Real>(p + x, b, 0) > Real(0));
    }
    if (count == 0 || !plain) {
      for (index_t n = rec.first(r); n < rec.first(r + 1); ++n) store(rec.cells(n, 1));
      for (int x = 0; x < (count > 0 ? B : 0); ++x) cell(r * B + x);
      return;
    }
    alignas(64) Real f[S::Q][B], F[3][B], j[3][B], out[S::Q][B];
    pull_row<S, B>(cell.g_in, cell.nbr, y, z, b, f);
    if (rec.first(r) < rec.first(r + 1)) records(r, step, f);
    if constexpr (Force) force(p, b, F);
    const bool all = count == B;  // then f* goes to its place at once
    Real* const to = all ? &cell.g_out(p, 0, b) : out[0];
    collide(f, F, to, all ? Shape::cells : B, j);
    if (!all)
      for (int i = 0; i < S::Q; ++i) copy(step, out[i], &cell.g_out(p, i, b));
    if constexpr (Scalars)
      for (int s = 0; s < cell.sc.n; ++s)
        if (cell.sc.h_in[s].data() != nullptr) scalar(s, r, p, y, z, b, step, j);  // else finite volumes
  }

 private:
  // Record k as StoreMoments writes it.
  void store(int k) const {
    if constexpr (kSources)  // with the force per cell, if there is one
      StoreMomentsForce<Real, decltype(rec.store)>{rec.store}(k);
    else
      rec.store(k);
  }

  // The records of row r from its populations f; the part of the scalars is written in scalar().
  void records(index_t r, const bool* step, const Real (&f)[S::Q][B]) const {
    alignas(64) Real m[K][B];
    moments(f, m);
    for (index_t n = rec.first(r); n < rec.first(r + 1); ++n) {
      const int x = rec.cells(n, 0), k = rec.cells(n, 1);
      if (!step[x]) {
        store(k);
        continue;
      }
      for (int c = 0; c < K; ++c) rec.store.out(k, c) = m[c][x];
      for (int s = 0; s < (kSources ? cell.sc.n : 0); ++s)
        for (int c = 0; c < KS && cell.sc.h_in[s].data() == nullptr; ++c)  // finite volumes
          rec.store.out(k, K + s * KS + c) = 0;
    }
  }
  LATTIFLOW_INLINE_ALL static void moments(const Real (&f)[S::Q][B], Real (&m)[K][B]) {
    LATTIFLOW_SIMD
    for (int x = 0; x < B; ++x) {
      Real g[S::Q], sum[K];
      LATTIFLOW_UNROLL
      for (int i = 0; i < S::Q; ++i) g[i] = f[i][x];
      raw_moments<S, Real>(g, sum);
      LATTIFLOW_UNROLL
      for (int c = 0; c < K; ++c) m[c][x] = sum[c];
    }
  }

  static void copy(const bool* step, const Real* from, Real* to) {
    for (int x = 0; x < B; ++x)
      if (step[x]) to[x] = from[x];
  }

  // The force on each cell, as in BlockStreamCollide.
  void force(int p, int b, Real (&F)[3][B]) const {
    for (int x = 0; x < B; ++x) {
      Real fx = cell.fx, fy = cell.fy, fz = cell.fz;
      if constexpr (Scalars) {
        if (cell.sc.n_buoyant > 0) {
          fx = cell.sc.buoy.f0[0];
          fy = cell.sc.buoy.f0[1];
          fz = cell.sc.buoy.f0[2];
          for (int s = 0; s < cell.sc.n_buoyant; ++s) {
            const Real c = cell.sc.c[s](p + x, b);
            fx += cell.sc.buoy.b[s][0] * c;
            fy += cell.sc.buoy.b[s][1] * c;
            fz += cell.sc.buoy.b[s][2] * c;
          }
        }
      }
      cell.ib.add(p + x, b, fx, fy, fz);
      if constexpr (kSources) cell.src.sponge.add_field(p + x, b, 0, fx, fy, fz);
      F[0][x] = fx;
      F[1][x] = fy;
      F[2][x] = fz;
    }
  }

  // Moments and collision of all cells: the new f*_i of cell x to out[x + i * stride], rho u to j.
  void collide(const Real (&f)[S::Q][B], const Real (&F)[3][B], Real* out, int stride,
               Real (&j)[3][B]) const {
    if constexpr (std::is_same_v<Model, CollisionModel<Real>>) {
      if (cell.model.kind == Collision::TRT)
        collide<Collision::TRT>(f, F, out, stride, j);
      else if (cell.model.kind == Collision::MRT)
        collide<Collision::MRT>(f, F, out, stride, j);
      else
        collide<Collision::BGK>(f, F, out, stride, j);
    } else {
      collide_cells(cell.table, f, F, cell.omega, cell.model, out, stride, j);
    }
  }
  template <Collision Kind>
  void collide(const Real (&f)[S::Q][B], const Real (&F)[3][B], Real* out, int stride,
               Real (&j)[3][B]) const {
    const Real lambda = cell.model.lambda, cs2 = cell.model.cs2;
    if (cs2 > Real(0))
      collide_cells(cell.table, f, F, cell.omega, FixedCollision<Real, Kind, true>{lambda, cs2},
                    out, stride, j);
    else
      collide_cells(cell.table, f, F, cell.omega, FixedCollision<Real, Kind, false>{lambda, cs2},
                    out, stride, j);
  }
  template <class M>
  LATTIFLOW_INLINE_ALL static void collide_cells(const TableView& table, const Real (&f)[S::Q][B],
                                                 const Real (&F)[3][B], const Real omega,
                                                 const M model, Real* out, const int stride,
                                                 Real (&j)[3][B]) {
    const auto fluid = [](int) { return kFluid; };
    LATTIFLOW_SIMD
    for (int x = 0; x < B; ++x) {
      const auto pulled = [&](int i) { return f[i][x]; };
      Real rho, ux, uy, uz;
      flow_cell<S, Real, false, Force>(
          table, fluid, pulled, pulled, [&](int i, Real v) { out[x + i * stride] = v; }, omega,
          Force ? F[0][x] : Real(0), Force ? F[1][x] : Real(0), Force ? F[2][x] : Real(0), kFluid,
          Real(1), rho, ux, uy, uz, NoLinks{}, model);
      if constexpr (Scalars) {
        j[0][x] = rho * ux;
        j[1][x] = rho * uy;
        j[2][x] = rho * uz;
      }
    }
  }

  // Scalar s of all cells: streaming, C = sum_i h_i and the collision with the flux rho u.
  void scalar(int s, index_t r, int p, int y, int z, int b, const bool* step,
              const Real (&j)[3][B]) const {
    alignas(64) Real h[SS::Q][B], c[B];
    pull_row<SS, B>(cell.sc.h_in[s], cell.nbr, y, z, b, h);
    for (index_t n = rec.first(r); n < rec.first(r + 1); ++n) {  // C and J = sum_i c_i h_i
      const int x = rec.cells(n, 0), k = rec.cells(n, 1);
      if (!step[x]) continue;
      Real sum = 0, J[3] = {0, 0, 0};
      for (int i = 0; i < SS::Q; ++i) {
        sum += h[i][x];
        add_c(J[0], SS::cx(i), h[i][x]);
        add_c(J[1], SS::cy(i), h[i][x]);
        add_c(J[2], SS::cz(i), h[i][x]);
      }
      rec.store.out(k, K + s * KS) = sum;
      for (int a = 0; a < S::dim; ++a) rec.store.out(k, K + s * KS + 1 + a) = J[a];
    }
    collide_scalar(cell.sc.omega[s], j, h, c);
    copy(step, c, &cell.sc.c[s](p, b));
    for (int i = 0; i < SS::Q; ++i) copy(step, h[i], &cell.sc.h_out[s](p, i, b));
  }
  LATTIFLOW_INLINE_ALL static void collide_scalar(const Real om, const Real (&j)[3][B],
                                                  Real (&h)[SS::Q][B], Real (&c)[B]) {
    LATTIFLOW_SIMD
    for (int x = 0; x < B; ++x) {
      Real sum = 0;
      LATTIFLOW_UNROLL
      for (int i = 0; i < SS::Q; ++i) sum += h[i][x];
      c[x] = sum;
      LATTIFLOW_UNROLL
      for (int i = 0; i < SS::Q; ++i)
        h[i][x] = h[i][x] + om * (scalar_feq<SS>(i, sum, j[0][x], j[1][x], j[2][x]) - h[i][x]);
    }
  }
};

// step_cells() on a CPU with StepRow: the cells away from boundaries by rows of the level's
// blocks, then those of the list `near` one by one; the records of the level on the way.
template <class Exec, bool General, bool MayBePlain, class Make, class Ids, class List, class Records>
void step_rows(const std::string& name, int blocks, const Make& make, const Ids& ids,
               const Ids& inner, const List& near, bool boundaries, bool force,
               const Records& records) {
  using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>;
  constexpr std::true_type yes;
  constexpr std::false_type no;
  const auto rows = [&](const auto& cell) {
    using Row = StepRow<std::decay_t<decltype(cell)>, Records>;
    Kokkos::parallel_for(name, Range(0, index_t(Row::kRows) * blocks), Row{cell, records});
  };
  if constexpr (!General) {
    rows(make(no, no, FluidIds{}, FluidIds{}));
  } else if (!boundaries) {
    rows(make(yes, yes, FluidIds{}, ids));
  } else {
    bool plain = false;
    if constexpr (MayBePlain) {
      plain = !force;
      if (plain) rows(make(no, no, FluidIds{}, inner));
    }
    if (!plain) rows(make(yes, yes, FluidIds{}, inner));
    const auto cell = make(yes, yes, ids, ids);
    using Near = OnCells<std::decay_t<decltype(cell)>, List>;
    Kokkos::parallel_for(name + "_near", Range(0, index_t(near.extent(0))), Near{cell, near});
  }
}

}  // namespace lattiflow::detail

// One time step of one level of the refined solver on a CPU, a row of cells at a time
// (docs/algorithms/refined_step.md, "Rows on a CPU"):
//
//   pull_row ........ f*_i of the upstream neighbours of all cells of a row (read_up() for B cells)
//   FixedCollision .. CollisionModel with the kind of the collision known to the compiler
//   RowRecords ...... the records of StoreMoments (refined_moments.hpp) sorted by rows
//   StepRow ......... the kernel: BlockStreamCollide (refined_step.hpp) on the cells of a row, and
//                     the records of these cells
//   step_rows ....... runs it on all rows of a level
//   FillCells ....... HaloFill (level_coupling.hpp) for a number of halo cells at once
//   LinkFluxRow ..... the mass flux of the links (link_flux.hpp) for the finite-volume scalars
//
// A CPU core does the arithmetic of 2 to 8 cells with one vector instruction, if the compiler
// finds a loop whose passes do the same with numbers that lie side by side. In a block each
// population lies side by side along x, so the row is streamed into f[i][x] first, whatever block
// it comes from, and a loop over x then runs flow_cell(), the same code as everywhere else.
#pragma once

#include <Kokkos_Core.hpp>

#include <type_traits>

#include "lattiflow/detail/refined/level_coupling.hpp"
#include "lattiflow/detail/cell/link_flux.hpp"
#include "lattiflow/detail/refined/refined_step.hpp"

// LATTIFLOW_INLINE_ALL: a function into which the compiler copies all that it calls. A single call
// left in a loop keeps it from using vector instructions. LATTIFLOW_APART: one that stays a function.
#if defined(__GNUC__) || defined(__clang__)
#define LATTIFLOW_INLINE_ALL __attribute__((flatten))
#define LATTIFLOW_APART __attribute__((noinline))
#else
#define LATTIFLOW_INLINE_ALL
#define LATTIFLOW_APART
#endif
// LATTIFLOW_SIMD: the passes of the next loop do not depend on each other. Arrays of a pass belong
// into a function that the loop calls: those of the loop itself stay in memory (GCC), and then it
// uses no vector instructions.
#if defined(_OPENMP) && !defined(_MSC_VER)
#define LATTIFLOW_SIMD _Pragma("omp simd")
#else
#define LATTIFLOW_SIMD
#endif
// No GPU runs these kernels. But the functions that hand a lambda to code shared with the GPU have
// KOKKOS_FUNCTION too, or nvcc warns of every call of it.

namespace lattiflow::detail {

// f[i][x] = f*_i of the upstream neighbour of cell (x, y, z) of block b, x = 0 .. B - 1.
template <class S, int B, class Real, class G, class NbrView>
inline void pull_row(const G& g, const NbrView& nbr, int y, int z, int b, Real (&f)[S::Q][B]) {
  using Shape = BlockShape<S::dim, B, Real>;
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
// the cells of a row would keep the compiler from using vector instructions. collide() is that of
// CollisionModel, term by term.
template <class Real, Collision Kind, bool Les>
struct FixedCollision : CollisionModel<Real> {
  static constexpr Collision kind = Kind;
  static constexpr bool kLes = Les;
  template <class S, bool Force, class Store>
  KOKKOS_FORCEINLINE_FUNCTION void collide(const Real* f, Real omega, Real rho, Real ux, Real uy,
                                           Real uz, Real fx, Real fy, Real fz, Real inv_eps,
                                           const Store& store) const {
    if constexpr (Kind != Collision::MRT) {
      CollisionModel<Real> m = *this;
      m.kind = Kind;
      if constexpr (Force)
        m.template collide_pairs<S, false, Les>(f, omega, rho, ux, uy, uz, fx, fy, fz, inv_eps,
                                                this->second * inv_eps, store);
      else
        m.template collide_pairs<S, false, Les>(f, omega, rho, ux, uy, uz, Real(0), Real(0), Real(0),
                                                inv_eps, Real(0), store);
      return;
    }
    // collide_sums() again: there it is a function call, and a loop with a call has no vector instructions
    Real eq[S::Q], F[S::Q];
    const Real part = this->second * inv_eps;
    LATTIFLOW_UNROLL
    for (int i = 0; i < S::Q; ++i) {
      eq[i] = feq<S>(i, rho, ux, uy, uz, inv_eps);
      F[i] = Force ? guo_force<S>(i, ux, uy, uz, fx, fy, fz, part) : Real(0);
    }
    if constexpr (Les) omega = smagorinsky_omega<S>(f, eq, F, omega, rho, this->cs2);
    CollisionModel<Real>{Kind, this->lambda}.template relax<S>(f, eq, F, omega, store);
  }
};
// body(FixedCollision of this model), and body(model) for the models without a choice at run time.
template <class S, class Model, class Body>
inline void with_fixed(const Model& model, const Body& body) {
  body(model);
}
template <class S, class Real, class Body>
inline void with_fixed(const CollisionModel<Real>& m, const Body& body) {
  const auto of_kind = [&](auto kind) {
    if (m.cs2 > Real(0))
      body(FixedCollision<Real, decltype(kind)::value, true>{m});
    else
      body(FixedCollision<Real, decltype(kind)::value, false>{m});
  };
  if (m.kind == Collision::TRT)
    of_kind(std::integral_constant<Collision, Collision::TRT>{});
  else if (m.kind == Collision::BGK)
    of_kind(std::integral_constant<Collision, Collision::BGK>{});
  else if constexpr (MrtBasis<S>::defined)
    of_kind(std::integral_constant<Collision, Collision::MRT>{});
}

// The records of a level by rows: those of row r are cells(n, 1), of the cell at x = cells(n, 0),
// n = first(r) .. first(r + 1) - 1. A record holds sums over the populations that the collision
// starts from, so a kernel that has pulled them writes it at little cost. store: StoreMoments, for
// the other cells.
template <class Store, class IndexList, class CellList>
struct RowRecords {
  Store store;
  IndexList first;
  CellList cells;
};

// The rare parts of a row: functions of their own, compiled once for all kinds of rows.
// The cells first .. first + B - 1, one after the other.
template <int B, class Cell>
LATTIFLOW_APART void one_by_one(const Cell& cell, index_t first) {
  for (int x = 0; x < B; ++x) cell(first + x);
}
// Record k as StoreMoments writes it, with the force per cell, if there is one.
template <class Real, class Store>
LATTIFLOW_APART void store_record(const Store& store, int k) {
  if constexpr (Store::kSources)
    StoreMomentsForce<Real, Store>{store}(k);
  else
    store(k);
}

// The cells of a row of a block, x = 0 .. B - 1, stepped as BlockStreamCollide (refined_step.hpp)
// steps them, and the records of the row. `cell`, this kernel, does it itself, one cell after the
// other, if a cell of the row lies in a porous zone or in a sponge or has a scalar source.
// Force: whether there is any force. marks: the ids of the cells, with a boundary id in those beside
// a boundary cell too (Level::inner_ids), or FluidIds: no boundaries.
template <bool Force, class Cell, class Marks, class Records>
struct StepRow;
template <bool Force, class S, class Real, class FView, class Ids, class TableView, class NbrView,
          class ScalarsT, int B, bool General, bool Scalars, class Model, class Src, class OwnIds,
          class Marks, class Records>
struct StepRow<Force,
               BlockStreamCollide<S, Real, FView, Ids, TableView, NbrView, ScalarsT, B, General,
                                  Scalars, Model, Src, OwnIds>,
               Marks, Records> {
  using Cell = BlockStreamCollide<S, Real, FView, Ids, TableView, NbrView, ScalarsT, B, General,
                                  Scalars, Model, Src, OwnIds>;
  using Shape = BlockShape<S::dim, B, Real>;
  using SS = ScalarLattice<S>;
  static constexpr int kRows = Shape::interior / B;  // of a block
  static constexpr bool kBoundaries = !std::is_same_v<Marks, FluidIds>;
  static constexpr bool kSources = !std::is_same_v<Src, NoBlockSources>;
  static constexpr int K = kMoments<S::dim>, KS = kScalarMoments<S::dim>;
  Cell cell;
  Marks marks;
  Records rec;

  void operator()(const index_t r) const {
    const int b = r / kRows, y = (r - b * kRows) % B, z = (r - b * kRows) / B;
    const int p = Shape::index(0, y, z);
    const index_t rec0 = rec.first(r), rec1 = rec.first(r + 1);
    bool step[B], beside[B];  // the cells of this row to step, and those beside a boundary cell
    int fluid = 0, near = 0;
    bool plain = true;
    for (int x = 0; x < B; ++x) {
      const CellId own = cell.own_ids(p + x, b);
      step[x] = !is_boundary(own);
      beside[x] = step[x] && is_boundary(marks(p + x, b));
      fluid += step[x];
      near += beside[x];
      plain = plain && own < kFirstPorousId;
    }
    if constexpr (kSources) {
      for (int s = 0; s < cell.sc.n; ++s) plain = plain && !cell.src.scalar.on[s];
      for (int x = 0; x < B; ++x)
        plain = plain && !(cell.src.cell_all(p + x, b).sig > Real(0));
    }
    if constexpr (kBoundaries || kSources) {
      if (fluid == 0 || !plain) {
        for (index_t n = rec0; n < rec1; ++n) store_record<Real>(rec.store, rec.cells(n, 1));
        if (fluid > 0) one_by_one<B>(cell, r * B);
        return;
      }
    }
    alignas(64) Real f[S::Q][B], F[3][B], j[3][B], out[S::Q][B];
    pull_row<S, B>(cell.g_in, cell.nbr, y, z, b, f);
    if constexpr (kBoundaries)
      for (int x = 0; x < (near > 0 ? B : 0); ++x)
        if (beside[x]) boundaries(x, y, z, b, f);
    if (rec0 < rec1) records(r, step, f);
    if constexpr (Force) force(p, b, F);
    const bool all = fluid == B;  // then f* goes to its place at once
    Real* const to = all ? &cell.g_out(p, 0, b) : out[0];
    with_fixed<S>(cell.model, [&](const auto& model) {
      collide(cell.table, f, F, cell.omega, model, to, all ? Shape::cells : B, j);
    });
    if (!all)
      for (int i = 0; i < S::Q; ++i) copy(step, out[i], &cell.g_out(p, i, b));
    if constexpr (Scalars)
      for (int s = 0; s < cell.sc.n; ++s)
        if (cell.sc.h_in[s].data() != nullptr)  // else finite volumes
          scalar(s, r, y, z, b, step, beside, near, j);
  }

 private:
  // The populations of a cell beside a boundary: those from boundary cells by their rules.
  KOKKOS_FUNCTION LATTIFLOW_APART LATTIFLOW_INLINE_ALL void boundaries(int x, int y, int z, int b,
                                                                       Real (&f)[S::Q][B]) const {
    Real g[S::Q];
    rec.store.pull(
        Shape::index(x, y, z), b, x, y, z, [&](int i) { return f[i][x]; }, g,
        [&](int i, Real v) { write_up<S, B, Real>(cell.g_out, cell.nbr, x, y, z, b, i, v); });
    for (int i = 0; i < S::Q; ++i) f[i][x] = g[i];
  }

  static void copy(const bool* step, const Real* from, Real* to) {
    for (int x = 0; x < B; ++x)
      if (step[x]) to[x] = from[x];
  }

  // The records of row r from its populations f; the part of the scalars is written in scalar().
  void records(index_t r, const bool* step, const Real (&f)[S::Q][B]) const {
    alignas(64) Real m[K][B];
    moments(f, m);
    for (index_t n = rec.first(r); n < rec.first(r + 1); ++n) {
      const int x = rec.cells(n, 0), k = rec.cells(n, 1);
      if constexpr (kBoundaries) {
        if (!step[x]) {
          store_record<Real>(rec.store, k);
          continue;
        }
      }
      for (int c = 0; c < K; ++c) rec.store.out(k, c) = m[c][x];
      for (int s = 0; s < (kSources ? cell.sc.n : 0); ++s)
        for (int c = 0; c < KS && cell.sc.h_in[s].data() == nullptr; ++c)  // finite volumes
          rec.store.out(k, K + s * KS + c) = 0;
    }
  }
  LATTIFLOW_INLINE_ALL static void moments(const Real (&f)[S::Q][B], Real (&m)[K][B]) {
    const auto cell = [&](int x) {
      Real g[S::Q], sum[K];
      LATTIFLOW_UNROLL
      for (int i = 0; i < S::Q; ++i) g[i] = f[i][x];
      raw_moments<S, Real>(g, sum);
      LATTIFLOW_UNROLL
      for (int c = 0; c < K; ++c) m[c][x] = sum[c];
    };
    LATTIFLOW_SIMD
    for (int x = 0; x < B; ++x) cell(x);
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
  template <class M>
  KOKKOS_FUNCTION LATTIFLOW_INLINE_ALL static void collide(const TableView& table,
                                                           const Real (&f)[S::Q][B],
                                                           const Real (&F)[3][B], const Real omega,
                                                           const M model, Real* out,
                                                           const int stride, Real (&j)[3][B]) {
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
  void scalar(int s, index_t r, int y, int z, int b, const bool* step, const bool* beside,
              int near, const Real (&j)[3][B]) const {
    const int p = Shape::index(0, y, z);
    alignas(64) Real h[SS::Q][B], c[B];
    pull_row<SS, B>(cell.sc.h_in[s], cell.nbr, y, z, b, h);
    for (int x = 0; x < (near > 0 ? B : 0); ++x) {
      if (!beside[x]) continue;
      Real k[SS::Q];
      pull_scalar<SS, B, Real>(cell.sc.h_in[s], cell.flags, cell.table, cell.nbr, s, x, y, z, b, k);
      for (int i = 0; i < SS::Q; ++i) h[i][x] = k[i];
    }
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
    collide_scalar(cell.sc.omega[s], cell.sc.ref[s], j, h, c);
    copy(step, c, &cell.sc.c[s](p, b));
    for (int i = 0; i < SS::Q; ++i) copy(step, h[i], &cell.sc.h_out[s](p, i, b));
  }
  LATTIFLOW_INLINE_ALL static void collide_scalar(const Real om, const Real ref, const Real (&j)[3][B],
                                                  Real (&h)[SS::Q][B], Real (&c)[B]) {
    LATTIFLOW_SIMD
    for (int x = 0; x < B; ++x) {
      Real sum = 0;
      LATTIFLOW_UNROLL
      for (int i = 0; i < SS::Q; ++i) sum += h[i][x];
      c[x] = sum;
      LATTIFLOW_UNROLL
      for (int i = 0; i < SS::Q; ++i)
        h[i][x] = relax_scalar<SS>(i, h[i][x], om, sum, j[0][x], j[1][x], j[2][x], ref);
    }
  }
};

// The rows of all blocks of a level, on a CPU. make(general, near, ids of the neighbours, own ids):
// BlockStreamCollide, as in step_cells() (step_cells.hpp). MayBePlain: without a force the cells do
// not need the terms of one.
template <class Exec, bool General, bool MayBePlain, class Make, class Ids, class Records>
void step_rows(const std::string& name, int blocks, const Make& make, const Ids& ids,
               const Ids& marks, bool boundaries, bool force, const Records& records) {
  constexpr std::true_type yes;
  constexpr std::false_type no;
  const auto run = [&](auto with_force, const auto& cell, const auto& marked) {
    using Row = StepRow<decltype(with_force)::value, std::decay_t<decltype(cell)>,
                        std::decay_t<decltype(marked)>, Records>;
    Kokkos::parallel_for(name,
                         Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(
                             0, index_t(Row::kRows) * blocks),
                         Row{cell, marked, records});
  };
  if constexpr (!General) {
    run(no, make(no, no, FluidIds{}, FluidIds{}), FluidIds{});
  } else if (!boundaries) {
    run(yes, make(yes, yes, FluidIds{}, ids), FluidIds{});
  } else {
    if constexpr (MayBePlain) {
      if (!force) {
        run(no, make(yes, yes, ids, ids), marks);
        return;
      }
    }
    run(yes, make(yes, yes, ids, ids), marks);
  }
}

// HaloFill for part `part` of `parts` of the list of halo cells: first the moments of W of them, one
// by one, then their populations with vector instructions. The 2 or 4 halo cells that lie in one
// coarse cell follow each other closely in the list and share its interpolation.
template <class S, class Real, class Fill>
struct FillCells {
  static constexpr int W = 16, kKept = 32;
  static constexpr int K = Fill::K, KR = Fill::KR;
  Fill fill;
  int parts;
  bool force_per_cell;  // a force that varies (HaloFillForce)

  // A coarse record: its moments and their differences per cell.
  struct Coarse {
    int record = -1;
    bool frozen = false;
    Real m[KR], slope[S::dim][KR];
  };

  void operator()(const int part) const {
    const index_t all = fill.entries.extent(0), groups = (all + W - 1) / W;
    const int end = int(Kokkos::min(all, W * (groups * (part + 1) / parts)));
    Coarse kept[kKept];
    Fill here = fill;  // with the force at the halo cell
    for (int k = int(W * (groups * part / parts)); k < end; k += W)
      cells(k, Kokkos::min(W, end - k), here, kept);
  }

 private:
  void cells(int first, int n, Fill& here, Coarse* kept) const {
    alignas(64) Real m[K][W], fs[3][W], ft[3][W], out[S::Q][W];
    bool coarse[W];
    for (int v = 0; v < n; ++v) {
      const HaloEntry& e = fill.entries(first + v);
      if constexpr (Fill::kSources) {
        if (force_per_cell) {
          Real f[3] = {0, 0, 0};
          fill.src.sponge.add_field(e.dst_cell, e.dst_block, 0, f[0], f[1], f[2]);
          for (int a = 0; a < 3; ++a) here.buoy.f0[a] = fill.buoy.f0[a] + f[a] / fill.lev;
          for (int r = 0; r < kKept; ++r) kept[r].record = -1;  // they hold the force of another cell
        }
      }
      Real mv[KR], a[3], b[3];
      coarse[v] = e.kind == kHaloFromCoarse;
      if (coarse[v]) {
        const Coarse& r = interpolation(here, e.m[0], fill.in_ice(e), kept[e.m[0] % kKept]);
        for (int j = 0; j < fill.nm(); ++j) mv[j] = r.m[j];
        for (int d = 0; d < S::dim; ++d) {
          const Real off = ((e.sub >> d) & 1) ? Real(0.25) : Real(-0.25);
          for (int j = 0; j < fill.nm(); ++j) mv[j] += off * r.slope[d][j];
        }
      } else {
        fill.mean_of_fine(e, mv);
      }
      here.buoy.template from_record<S::dim>(mv, coarse[v] ? fill.lev_c : fill.lev_f, a);
      here.buoy.template from_record<S::dim>(mv, fill.lev, b);
      if constexpr (Fill::kSources) fill.add_sponge(mv, a, e.dst_cell, e.dst_block, b);
      fill.rebuild_scalars(mv, a, coarse[v] ? fill.scale_sc : fill.scale_sf, e.dst_cell, e.dst_block,
                           Real(0), Real(1));  // no eddy diffusivity (EddyModel) in this kernel
      for (int j = 0; j < K; ++j) m[j][v] = mv[j];
      for (int d = 0; d < 3; ++d) fs[d][v] = a[d], ft[d][v] = b[d];
    }
    for (int v = n; v < W; ++v) {  // the rest repeats the first cell
      coarse[v] = coarse[0];
      for (int j = 0; j < K; ++j) m[j][v] = m[j][0];
      for (int d = 0; d < 3; ++d) fs[d][v] = fs[d][0], ft[d][v] = ft[d][0];
    }
    with_fixed<S>(fill.model, [&](const auto& model) { populations(fill, model, m, fs, ft, coarse, out); });
    for (int i = 0; i < S::Q; ++i)
      for (int v = 0; v < n; ++v) {
        const HaloEntry& e = fill.entries(first + v);
        fill.dst(e.dst_cell, i, e.dst_block) = out[i][v];
      }
  }

  static const Coarse& interpolation(const Fill& fill, int record, bool frozen, Coarse& r) {
    if (r.record == record && r.frozen == frozen) return r;
    r.record = record;
    r.frozen = frozen;
    fill.coarse_at(record, r.m);
    for (int d = 0; d < S::dim; ++d) {
      Real mm[KR], mp[KR];
      const bool hm = fill.neighbour(record, 2 * d, mm, frozen), hp = fill.neighbour(record, 2 * d + 1, mp, frozen);
      for (int j = 0; j < fill.nm(); ++j) r.slope[d][j] = Fill::slope(hm, hp, mm[j], r.m[j], mp[j]);
    }
    return r;
  }

  // The post-collision populations of W cells from their moments, as in HaloFill.
  template <class M>
  LATTIFLOW_INLINE_ALL static void populations(const Fill& fill, const M model, const Real (&m)[K][W],
                                               const Real (&fs)[3][W], const Real (&ft)[3][W],
                                               const bool* coarse, Real (&out)[S::Q][W]) {
    const Real omega = fill.omega, tau = fill.tau_l;
    Real scale[W], tau_s[W], ratio[W], lambda_s[W];
    for (int v = 0; v < W; ++v) {
      scale[v] = coarse[v] ? fill.scale_c : fill.scale_f;
      tau_s[v] = coarse[v] ? fill.tau_lc : fill.tau_lf;
      ratio[v] = coarse[v] ? Real(0.5) : Real(2);
      lambda_s[v] = coarse[v] ? fill.lam_c : fill.lam_f;
    }
    const auto cell = [&](int v) {
      Real mv[K], a[3], b[3], f[S::Q];
      LATTIFLOW_UNROLL
      for (int j = 0; j < K; ++j) mv[j] = m[j][v];
      LATTIFLOW_UNROLL
      for (int d = 0; d < 3; ++d) a[d] = fs[d][v], b[d] = ft[d][v];
      if constexpr (Fill::kGeneral) {
        Real sp, sm;
        neq_scales<S, Real>(model, mv, a, tau_s[v], tau, ratio[v], lambda_s[v], model.lambda, sp, sm);
        rebuild_model<S, Real>(model, mv, a, omega, sp, sm, b, f);
      } else if constexpr (kIsHrr<M>) {
        rebuild_hrr<S, Real>(mv, a, omega, scale[v], b, f);
      } else {
        rebuild<S, Real>(mv, a, omega, scale[v], b, f);
      }
      LATTIFLOW_UNROLL
      for (int i = 0; i < S::Q; ++i) out[i][v] = f[i];
    };
    LATTIFLOW_SIMD
    for (int v = 0; v < W; ++v) cell(v);
  }
};

// f[x] = f*_i of the n cells from (x0, y, z) on along x, as the flow reads them: from the block of this
// level in which they lie, else from the halo of block b. x0, y, z >= -1; at most one end of the
// cells lies beyond the block's faces in x.
template <class S, int B, class Real, class G, class NbrView>
KOKKOS_INLINE_FUNCTION void read_row(const G& g, const NbrView& nbr, int i, int x0, int y, int z, int b,
                                     int n, Real* f) {
  using Shape = BlockShape<S::dim, B, Real>;
  const int dy = y < 0 ? -1 : (y >= B ? 1 : 0), dz = S::dim < 3 || (z >= 0 && z < B) ? 0 : (z < 0 ? -1 : 1);
  const auto at = [&](int x, int dx) {
    const int nb = dx == 0 && dy == 0 && dz == 0 ? b : nbr((dx + 1) + 3 * (dy + 1) + 9 * (dz + 1), b);
    return nb < 0 ? &g(Shape::index(x, y, z), i, b)
                  : &g(Shape::index(x - dx * B, y - dy * B, z - dz * B), i, nb);
  };
  const Real* row = at(0, 0) + x0;
  for (int x = 0; x < n; ++x) f[x] = row[x];
  if (x0 < 0) f[0] = *at(-1, -1);
  if (x0 + n > B) f[n - 1] = *at(B, 1);
}

// Kernel over the rows (y, z) = 0 .. B of all blocks: js = or += the mass flux through the lower faces
// of their cells x = 0 .. B, which are also the upper faces of the block (fv_links() in
// refined_advance.hpp). All faces of a row as between fluid cells, then those beside a boundary again.
template <class S, class Real, int B, class FView, class FlagView, class TableView, class NbrView,
          class RhoView, class BoolView>
struct LinkFluxRow {
  using Shape = BlockShape<S::dim, B, Real>;
  static constexpr int D = S::dim, side = B + 1, kRows = D == 2 ? side : side * side;
  FView g, js;
  FlagView flags, marks;  // marks: Level::inner_ids
  TableView table;
  NbrView nbr;
  RhoView r0;      // the density of the cells, set with the first flow step of a window
  BoolView walls;  // of a block: it has boundary cells
  bool first;
  Real nu3, lev;

  void operator()(const index_t r) const {
    const int b = r / kRows, k = r - index_t(b) * kRows, y = k % side, z = k / side;
    if (y < B && (D == 2 || z < B)) axis<0>(y, z, b);
    if (D == 2 || z < B) axis<1>(y, z, b);
    if (D == 3 && y < B) axis<D - 1>(y, z, b);
    if (!first || y == B || (D == 3 && z == B)) return;
    const int p = Shape::index(0, y, z);
    double sum[B] = {};
    for (int i = 0; i < S::Q; ++i) {
      const Real* f = &g(p, i, b);
      for (int x = 0; x < B; ++x) sum[x] += double(f[x]);
    }
    for (int x = 0; x < B; ++x) r0(p + x, b) = sum[x];
  }

 private:
  template <int A>
  void axis(int y, int z, int b) const {
    constexpr int n = A == 0 ? B + 1 : B;
    alignas(64) Real J[B + 1];
    fluid<A, n>(y, z, b, J);
    for (int x = 0; x < (walls(b) ? n : 0); ++x) {  // marks: of the cell of this block beside the face
      const int p = Shape::index(x - (x == B), y - (y == B), z - (D == 3 && z == B));
      if (is_boundary(marks(p, b))) J[x] = near<A>(x, y, z, b);
    }
    Real* to = &js(Shape::index(0, y, z), A, b);
    for (int x = 0; x < n; ++x) to[x] = first ? J[x] : to[x] + J[x];
  }
  // Between fluid cells: first all populations that the links use, then the sums.
  template <int A, int n>
  KOKKOS_FUNCTION LATTIFLOW_INLINE_ALL void fluid(int y, int z, int b, Real (&J)[B + 1]) const {
    alignas(64) Real f[4 * S::Q][(B + 8) / 8 * 8];
    const auto row = [&](const int(&o)[3], int i) -> Real* {  // of f_i at the cells R + o
      return f[4 * i + 2 * (o[(A + 1) % D] != 0) + (D == 3 && o[(A + 2) % 3] != 0)];
    };
    fluid_link_flux<S, Real, A>([&](const int(&o)[3], int i) {
      read_row<S, B>(g, nbr, i, o[0], y + o[1], z + o[2], b, n, row(o, i));
      return Real(0);
    });
    LATTIFLOW_SIMD
    for (int x = 0; x < n; ++x)
      J[x] = fluid_link_flux<S, Real, A>([&](const int(&o)[3], int i) { return row(o, i)[x]; });
  }
  template <int A>
  KOKKOS_FUNCTION LATTIFLOW_APART Real near(int x, int y, int z, int b) const {
    return wall_link_flux<S, Real, A>(
        [&](const int(&o)[3]) { return flags(Shape::index(x + o[0], y + o[1], z + o[2]), b); },
        [&](const int(&o)[3], int i) {
          Real f;
          read_row<S, B>(g, nbr, i, x + o[0], y + o[1], z + o[2], b, 1, &f);
          return f;
        },
        table, nu3, lev);
  }
};

}  // namespace lattiflow::detail

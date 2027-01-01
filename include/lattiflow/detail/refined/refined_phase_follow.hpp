// Two fluids on blocks that follow the interface, 2D (docs/algorithms/refined_phase.md).
//
// With set_adaptive_refinement() the finest level lies around the interface. After every `every`
// level-0 steps FindInterface gives for each block of the finest level the box around its cells of
// the interface, larger by kPhaseMargin cells on every side and longer by the way that the flow takes
// them until the next time. The new blocks and their tables are made as for one fluid (find_boxes(),
// follow_flow(), change_blocks()); phase_transfer() and phase_fill() move the state to them, by the
// steps of refined_rebuild.hpp: a block that is made or removed holds one fluid, so only g is
// interpolated.
// This is done at the start of the next step, so the outputs read the blocks of the last one, and
// the state is that of the last step: with its force and its walls (TwoFluids::last).
#pragma once

#include "lattiflow/detail/refined/refined_phase.hpp"
#include "lattiflow/detail/refined/refined_rebuild.hpp"

namespace lattiflow::detail {

// Cells of the finest level beyond those with 0.01 < phi < 0.99. At W = 4 phi is then 1e-7 from its
// value in one fluid. The rising bubble gives the same result with 6 and with 32 (refined_phase.md).
constexpr double kPhaseMargin = 12.0;

// The box around the interface in every block of the finest level, as FindVortices gives it.
template <class S, class Real, int B, class T, class Boxes>
struct FindInterface {
  using Shape = BlockShape<S::dim, B, Real>;
  PhaseCells<S, Real, B, T> in;  // g before the last collision
  typename T::CView phi;
  Boxes box;
  int first;    // index of the level's first block in `box`
  Real way;     // cells that the flow goes until the next time, over u
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Shape::interior;
    int x, y, z;
    Shape::coords(idx - index_t(b) * Shape::interior, x, y, z);
    const int p = Shape::index(x, y, z);
    if (is_boundary(in.flags(p, b)) || phase_interface(double(phi(p, b))) == 0.0) return;
    Real g[S::Q], none[S::Q], m[kMoments<S::dim>];
    in.template pull<false>(x, y, z, b, g, none);
    raw_moments<S, Real>(g, m);
    const int wanted = int(box.extent(1)) - 1;  // the finest level
    for (int a = 0; a < S::dim; ++a) {
      const Real at = Real(a == 0 ? x : (a == 1 ? y : z)), margin = Real(kPhaseMargin), go = way * m[1 + a];
      Kokkos::atomic_min(&box(a, wanted, first + b), float(at - margin + Kokkos::min(Real(0), go)));
      Kokkos::atomic_min(&box(S::dim + a, wanted, first + b),
                         float(-(at + Real(1) + margin + Kokkos::max(Real(0), go))));
    }
  }
};

// The fluid of old blocks: 0 light, 1 heavy, -1 walls only.
template <class S, int B, class T>
struct PhaseFluidOf {
  using Shape = BlockShape<S::dim, B, typename T::CView::non_const_value_type>;
  typename T::BlockInts blocks;
  typename T::FlagView flags;
  typename T::CView phi;  // finest level; empty: one fluid per block
  typename T::BlockInts fluid, out;
  KOKKOS_FUNCTION void operator()(const index_t k) const {
    const int b = blocks(k);
    int f = -1;
    for (int r = 0; r < Shape::interior && f < 0; ++r) {
      int x, y, z;
      Shape::coords(r, x, y, z);
      const int p = Shape::index(x, y, z);
      if (!is_boundary(flags(p, b))) f = phi.data() != nullptr ? int(phi(p, b) > 0.5) : fluid(b);
    }
    out(k) = f;
  }
};

// MeanOfFine and FromCoarse know a boundary cell by m[0] = 0, but p* may be 0 in the fluid: in
// their arrays m[0] is 1 + p*. After them the moments go from level `from` to level `to`.
template <int D, class Real, int B, class T, class List>
struct PhaseConvert {
  static constexpr int N = BlockShape<D, B, Real>::interior, K = kMoments<D>;
  List list;  // slot first
  typename T::MView mom;
  typename T::BlockInts fluid;  // per slot
  PhaseBulk<Real> from[2], to[2];
  Real r;
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int slot = list(idx / N, 0);
    const index_t row = index_t(slot) * N + idx % N;
    if (mom(row, 0) == Real(0)) return;
    Real m[K];
    for (int j = 0; j < K; ++j) m[j] = mom(row, j);
    m[0] -= Real(1);
    phase_change_level<D>(from[fluid(slot)], to[fluid(slot)], r, m);
    m[0] += Real(1);
    for (int j = 0; j < K; ++j) mom(row, j) = m[j];
  }
};

// The populations of the new blocks: copied from the old block, or from the moments.
template <class S, class Real, int B, class T, class List>
struct PhaseFill {
  using Shape = BlockShape<S::dim, B, Real>;
  static constexpr int K = kMoments<S::dim>;
  List blocks;  // TransferPlan::Level::blocks
  typename T::FView g_from, h_from, g, h;  // h: finest level only
  typename T::CView phi_from, phi;
  typename T::MView mom;
  typename T::BlockInts fluid;  // of the new blocks
  PhaseBulk<Real> bulk[2];
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Shape::interior, r = idx - index_t(b) * Shape::interior, old = blocks(b, 0);
    int x, y, z;
    Shape::coords(r, x, y, z);
    const int p = Shape::index(x, y, z);
    if (old >= 0) {
      for (int i = 0; i < S::Q; ++i) g(p, i, b) = g_from(p, i, old);
      if (h.data() != nullptr) {
        for (int i = 0; i < h.extent_int(1); ++i) h(p, i, b) = h_from(p, i, old);
        phi(p, b) = phi_from(p, old);
      }
      return;
    }
    const index_t row = index_t(blocks(b, 1)) * Shape::interior + r;
    Real m[K];
    for (int j = 0; j < K; ++j) m[j] = mom(row, j);
    if (m[0] != Real(0)) m[0] -= Real(1);  // else a boundary cell: never read
    const PhaseBulk<Real>& q = bulk[fluid(b)];
    q.template collide_record<S>(m, [&](int i, Real v) { g(p, i, b) = v; });
    if (h.data() == nullptr) return;
    const Real f = Real(fluid(b));
    Real u[3];
    q.template velocity<S::dim>(m, u);
    phase_of_one_fluid<S>(h, p, b, f, u);
    phi(p, b) = f;
  }
};

// The records in the blocks that were not there before.
template <int D, class Real, int B, class T, class List>
struct PhaseFillRecords {
  using Shape = BlockShape<D, B, Real>;
  List blocks;
  typename T::CellList cells;
  typename T::MView mom, out;
  KOKKOS_FUNCTION void operator()(const index_t k) const {
    const int slot = blocks(cells(k, 1), 1);
    if (slot < 0) return;
    int x, y, z;
    Shape::place(cells(k, 0), x, y, z);
    const index_t row = index_t(slot) * Shape::interior + x + B * (y + B * z);
    for (int j = 0; j < kMoments<D>; ++j) out(k, j) = mom(row, j);
    if (mom(row, 0) != Real(0)) out(k, 0) -= Real(1);
  }
};

// ---- the solver ---------------------------------------------------------------------------------
// The interface in the blocks of level L, for find_boxes(): it lies in the finest level.
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::find_interface(int L, int first) {
  const Level& l = levels_[L];
  if (L + 1 < num_levels()) return;
  if (L != follow_.rule.max_level)
    throw std::logic_error("lattiflow::RefinedSolver::set_adaptive_refinement: with two fluids call "
                           "set_phase() after it");
  Kokkos::parallel_for("lattiflow::find_interface", Policy(0, Shape::interior * index_t(l.nblocks)),
                       FindInterface<S, Real, B, RefinedKokkosSolver, BoxView>{
                           {l.old, {}, l.flags, two_.table, l.nbr}, l.phase.phi, follow_.box, first,
                           Real(std::ldexp(follow_.rule.every, L))});
}

// The boxes for the start: the finest level around the interface of the function phi. phi is looked
// at in all cells that this level would have on the whole grid, one row of blocks after the other, so
// no drop is too small to be seen.
template <class S, class Exec, class Real, int B>
std::vector<RefineBox> RefinedKokkosSolver<S, Exec, Real, B>::surface_boxes(const ScalarFn& phi, double margin) const {
  constexpr int R = B + 1;  // the cells of a row of blocks along x, with those below it and behind it
  const int M = follow_.rule.max_level;
  const int n[3] = {cfg_.nx, cfg_.ny, D == 3 ? cfg_.nz : 1};  // cells of level 0
  const std::ptrdiff_t line = n[0] << M, sheet = line * R;
  const double h = std::ldexp(1.0, -M);
  const auto row = [&](int j, int k) {  // phi in the row that begins at the cell (0, j, k)
    const auto place = [&](int d, int c) {
      return ((c >= 0 ? c : follow_.wraps[d] ? (n[d] << M) - 1 : 0) + 0.5) * h;
    };
    std::vector<double> x(sheet * (D == 3 ? R : 1)), y(x.size()), z(x.size(), 0.5), v(x.size());
    for (std::ptrdiff_t c = 0; c < std::ptrdiff_t(x.size()); ++c) {
      x[c] = place(0, int(c % line));
      y[c] = place(1, j - 1 + int(c / line % R));
      if (D == 3) z[c] = place(2, k - 1 + int(c / sheet));
    }
    phi(v.size(), x.data(), y.data(), z.data(), v.data());
    return v;
  };
  // a cell of the interface, or the cell behind a jump from one fluid to the other
  const auto found = [](double here, double left, double below, double behind) {
    return phase_interface(here) > 0.0 ||
           std::max({std::abs(here - left), std::abs(here - below), std::abs(here - behind)}) > 1.0 - 2.0 * kPhaseEdge;
  };
  std::vector<RefineBox> out;
  int at[3];  // the first cell of a block
  for (at[2] = 0; at[2] < (D == 3 ? n[2] << M : 1); at[2] += B)
    for (at[1] = 0; at[1] < n[1] << M; at[1] += B) {
      const std::vector<double> v = row(at[1], at[2]);
      for (at[0] = 0; at[0] < line; at[0] += B) {
        int lo[3] = {B, B, B}, hi[3] = {-1, -1, -1};
        for (int r = 0; r < Shape::interior; ++r) {
          int c[3];
          Shape::coords(r, c[0], c[1], c[2]);
          const int x = at[0] + c[0];
          const double* const own = v.data() + line * (c[1] + 1) + (D == 3 ? sheet * (c[2] + 1) : 0);
          if (!found(own[x], own[x > 0 ? x - 1 : follow_.wraps[0] ? line - 1 : 0], own[x - line],
                     own[D == 3 ? x - sheet : x]))
            continue;
          for (int a = 0; a < D; ++a) {
            lo[a] = std::min(lo[a], c[a]);
            hi[a] = std::max(hi[a], c[a]);
          }
        }
        if (hi[0] < 0) continue;
        for (int s = 0; s < (D == 3 ? 27 : 9); ++s) {  // also the part beyond one end, which lies at the other end
          const int go[3] = {s % 3 - 1, s / 3 % 3 - 1, s / 9 - 1};
          RefineBox box;
          box.level = M;
          bool inside = true;
          for (int a = 0; a < D; ++a) {
            box.lo[a] = go[a] * n[a] + (at[a] + lo[a] - margin) * h;
            box.hi[a] = go[a] * n[a] + (at[a] + hi[a] + 1 + margin) * h;
            inside = inside && (go[a] == 0 || follow_.wraps[a]) && box.lo[a] < n[a] && box.hi[a] > 0;
          }
          if (inside) out.push_back(box);
        }
      }
    }
  return out;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::phase_blocks(const ScalarFn& phi) {
  BlockTree<D> tree(nb_);
  tree.whole = follow_.whole;
  for (const BlockKey& k : follow_.base) tree.make(k);
  const std::vector<RefineBox> boxes = surface_boxes(phi, kPhaseMargin);
  if (boxes.empty())
    throw std::invalid_argument("lattiflow::RefinedSolver::set_phase: no interface for "
                                "set_adaptive_refinement(), phi is 0 or 1 everywhere");
  for (const RefineBox& box : boxes) tree.refine(box, B);
  tree.balance();
  set_at_ = -1;  // what change_blocks() moves is not used
  change_blocks(tree, false);
}

// The moments for the new blocks `next`, from the old ones in levels_, and the fluid of each block.
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::phase_transfer(const TransferPlan<D>& plan,
                                                           const std::vector<PhaseMoves>& moves,
                                                           PhaseRoom& room, std::vector<Level>& next) {
  using T = RefinedKokkosSolver;
  constexpr index_t N = Shape::interior;
  const int old_levels = num_levels(), nlev = int(next.size()), all = int(moves.size());
  const auto start = [](const char* name, index_t n, const auto& kernel) {
    if (n > 0) Kokkos::parallel_for(name, Policy(0, n), kernel);
  };
  const auto send = [](const std::vector<int>& v) {
    const BlockInts d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::phase_fluid"), v.size());
    const auto h = Kokkos::create_mirror_view(d);
    std::copy(v.begin(), v.end(), h.data());
    Kokkos::deep_copy(d, h);
    return d;
  };
  // The moments of the old blocks before the last collision, and the fluid of every slot.
  std::vector<std::vector<int>> of(all);
  for (int L = 0; L < all; ++L) {
    of[L].assign(plan.levels[L].slots, -1);
    if (L >= old_levels) continue;
    const Level& l = levels_[L];
    const PhaseCells<S, Real, B, T> in{l.old, {}, l.flags, two_.table, l.nbr};
    const auto moments = [&](const CellList& cells, const MView& out, Real shift) {
      // without old blocks there is nothing to read: the records all come from phase_fill()
      start("lattiflow::phase_move_records", l.nblocks > 0 ? index_t(cells.extent(0)) : 0,
            PhaseRecords<S, Real, B, T>{in, cells, out, l.phase.phi, phase_params(L, 0), shift});
    };
    const PhaseMoves& m = moves[L];
    start("lattiflow::phase_move_cells", m.cells.extent(0),
          AllCells<D, B, Real, CellList, BlockInts>{m.from, m.cells});
    moments(m.cells, m.mom, Real(1));
    if (L < nlev) moments(m.before, next[L].mom_new, Real(0));
    const BlockInts fluid(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::phase_fluid"),
                          m.from.extent(0));
    start("lattiflow::phase_fluid_of", fluid.extent(0),
          PhaseFluidOf<S, B, T>{m.from, l.flags, l.phase.phi, l.phase.fluid, fluid});
    const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fluid);
    std::copy(h.data(), h.data() + h.extent(0), of[L].begin());
  }
  // The blocks made from them, by the interpolation of one fluid without a change of the level
  // (scale 1), and then this change.
  const LevelChange<S, Real> none{false, {}, 1, 1, 1, 0, 0, Real(1)};
  const auto convert = [&](int L, int s, const auto& list) {
    if (list.extent(0) == 0) return;
    for (int& f : of[L]) f = std::max(f, 0);
    start("lattiflow::phase_move_level", list.extent(0) * N,
          PhaseConvert<D, Real, B, T, std::decay_t<decltype(list)>>{
              list, moves[L].mom, send(of[L]), {phase_bulk(s, 0, 0), phase_bulk(s, 1, 0)},
              {phase_bulk(L, 0, 0), phase_bulk(L, 1, 0)}, s > L ? Real(2) : Real(0.5)});
  };
  for (int L = all - 2; L >= 0; --L) {
    for (const auto& m : plan.levels[L].mean)
      for (int c = 1; c <= (1 << D); ++c) of[L][m[0]] = std::max(of[L][m[0]], of[L + 1][m[c]]);
    start("lattiflow::phase_move_mean", moves[L].mean.extent(0) * N,
          MeanOfFine<S, Real, B, MView, decltype(PhaseMoves::mean)>{moves[L].mean, moves[L + 1].mom,
                                                                    moves[L].mom, none});
    convert(L, L + 1, moves[L].mean);
  }
  for (int L = 1; L < all; ++L) {
    for (const auto& r : plan.levels[L].refine) of[L][r[0]] = of[L - 1][r[1]];
    start("lattiflow::phase_move_refine", moves[L].refine.extent(0) * N,
          FromCoarse<S, Real, B, MView, decltype(PhaseMoves::refine)>{moves[L].refine, moves[L - 1].mom,
                                                                      moves[L].mom, none});
    convert(L, L - 1, moves[L].refine);
  }
  for (int L = 0; L < nlev; ++L) {
    Level& l = next[L];
    for (const auto& b : plan.levels[L].blocks)
      l.phase.of.push_back(std::max(0, b[0] >= 0 ? levels_[L].phase.of[b[0]] : of[L][b[1]]));
    l.phase.fluid = send(l.phase.of);
    l.nblocks = int(l.phase.of.size());
  }
  // h, h_old and phi of the finest level. The present ones stay in kept_ until all is copied.
  const int n = next.back().nblocks, Q = phase_values_kept();
  if (n > int(room.h[0].extent(2)))
    for (int k = 0; k < 2; ++k) {
      room.h[k] = FView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::refined_phase_h"),
                        Shape::cells, Q, n + n / 4 + 1);
      room.phi[k] = CView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::refined_phase"),
                          Shape::cells, n + n / 4 + 1);
    }
  const typename Level::Phase& was = levels_.back().phase;
  if (room.h[0].data() == was.h.data()) std::swap(room.h[0], room.h[1]);
  if (room.phi[0].data() == was.phi.data()) std::swap(room.phi[0], room.phi[1]);
  typename Level::Phase& now = next.back().phase;
  now.h = FView(room.h[0].data(), Shape::cells, Q, n);
  now.h_old = FView(room.h[1].data(), Shape::cells, Q, n);
  now.phi = CView(room.phi[0].data(), Shape::cells, n);
  if (phase_volumes()) now.phi_next = CView(room.phi[1].data(), Shape::cells, n);
  two_.coarse = 0.0;
}

// The state on the new blocks of level L, from the old ones and these moments.
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::phase_fill(int L, const PhaseMoves& moves, const Level& old,
                                                       Level& next) {
  using T = RefinedKokkosSolver;
  using Blocks = decltype(PhaseMoves::blocks);
  Kokkos::parallel_for("lattiflow::phase_move_blocks", Policy(0, Shape::interior * index_t(next.nblocks)),
                       PhaseFill<S, Real, B, T, Blocks>{
                           moves.blocks, old.cur, old.phase.h, next.cur, next.phase.h, old.phase.phi,
                           next.phase.phi, moves.mom, next.phase.fluid,
                           {phase_bulk(L, 0, 0), phase_bulk(L, 1, 0)}});
  Kokkos::parallel_for("lattiflow::phase_move_new_records", Policy(0, next.mom_cells.extent(0)),
                       PhaseFillRecords<D, Real, B, T, Blocks>{moves.blocks, next.mom_cells, moves.mom, next.mom_new});
  if (next.phase.h.data() == nullptr)  // a coarser level
    two_.coarse += std::ldexp(phase_sums(next)[0], D * (follow_.rule.max_level - L));
}

}  // namespace lattiflow::detail

// Two fluids on blocks that follow the interface, 2D (docs/algorithms/refined_phase.md).
//
// With follow() the finest level lies around the interface. After every `every` level-0 steps
// FindInterface gives for each block of the finest level the box around its cells of the interface,
// larger by `margin` cells on every side and longer by the way that the flow takes them until the
// next time. The new blocks and their tables are made as for one fluid (find_boxes(), follow_flow(),
// change_blocks()); phase_transfer() moves the state to them, by the steps of refined_rebuild.hpp:
// a block that is made or removed holds one fluid, so only g is interpolated.
// This is done at the start of the next step, so the outputs read the blocks of the last one.
#pragma once

#include "lattiflow/detail/refined_phase.hpp"
#include "lattiflow/detail/refined_rebuild.hpp"

namespace lattiflow::detail {

// The box around the interface in every block of one level, as FindVortices gives it.
template <class S, class Real, int B, class T, class Boxes>
struct FindInterface {
  using Shape = BlockShape<S::dim, B>;
  PhaseCells<S, Real, B, T> in;  // g before the last collision; empty at the start (at rest)
  typename T::CView phi;
  Boxes box;
  int first;    // index of the level's first block in `box`
  Real way;     // cells that the flow goes until the next time, over u
  Real margin;  // cells
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Shape::interior;
    int x, y, z;
    Shape::coords(idx - index_t(b) * Shape::interior, x, y, z);
    const int p = Shape::index(x, y, z);
    if (is_boundary(in.flags(p, b))) return;
    // on a coarse grid at the start the interface may lie between two cells
    const Real here = phi(p, b);
    bool found = phase_interface(double(here)) > 0.0;
    for (int i = 1; i < S::Q && !found; ++i)
      found = Kokkos::abs(in.phi_beside(phi, x, y, b, i) - here) > Real(1.0 - 2.0 * kPhaseEdge);
    if (!found) return;
    Real m[kMoments<2>] = {};
    if (in.g.data() != nullptr) {
      Real g[S::Q], none[S::Q];
      in.template pull<false>(x, y, b, g, none);
      raw_moments<S, Real>(g, m);
    }
    const int wanted = int(box.extent(1)) - 1;  // the finest level that may be there
    for (int a = 0; a < 2; ++a) {
      const Real at = Real(a == 0 ? x : y), go = way * m[1 + a];
      Kokkos::atomic_min(&box(a, wanted, first + b), float(at - margin + Kokkos::min(Real(0), go)));
      Kokkos::atomic_min(&box(2 + a, wanted, first + b),
                         float(-(at + Real(1) + margin + Kokkos::max(Real(0), go))));
    }
  }
};

// The fluid of old blocks: 0 light, 1 heavy, -1 walls only.
template <class S, int B, class T>
struct PhaseFluidOf {
  using Shape = BlockShape<S::dim, B>;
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
template <class Real, int B, class T, class List>
struct PhaseConvert {
  static constexpr int N = B * B, K = kMoments<2>;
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
    phase_change_level(from[fluid(slot)], to[fluid(slot)], r, m);
    m[0] += Real(1);
    for (int j = 0; j < K; ++j) mom(row, j) = m[j];
  }
};

// The populations of the new blocks: copied from the old block, or from the moments.
template <class S, class Real, int B, class T, class List>
struct PhaseFill {
  using Shape = BlockShape<S::dim, B>;
  static constexpr int K = kMoments<2>;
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
      for (int i = 0; i < S::Q; ++i) {
        g(p, i, b) = g_from(p, i, old);
        if (h.data() != nullptr) h(p, i, b) = h_from(p, i, old);
      }
      if (h.data() != nullptr) phi(p, b) = phi_from(p, old);
      return;
    }
    const index_t row = index_t(blocks(b, 1)) * Shape::interior + r;
    Real m[K];
    for (int j = 0; j < K; ++j) m[j] = mom(row, j);
    if (m[0] != Real(0)) m[0] -= Real(1);  // else a boundary cell: never read
    const PhaseBulk<Real>& q = bulk[fluid(b)];
    q.template collide_record<S>(m, [&](int i, Real v) { g(p, i, b) = v; });
    if (h.data() == nullptr) return;
    const Real f = Real(fluid(b)), ux = m[1] + Real(0.5) * q.a[0], uy = m[2] + Real(0.5) * q.a[1];
    for (int i = 0; i < S::Q; ++i) h(p, i, b) = f * feq<S>(i, Real(1), ux, uy, Real(0));
    phi(p, b) = f;
  }
};

// The records in the blocks that were not there before.
template <class Real, int B, class T, class List>
struct PhaseFillRecords {
  static constexpr int kP = B + 2;
  List blocks;
  typename T::CellList cells;
  typename T::MView mom, out;
  KOKKOS_FUNCTION void operator()(const index_t k) const {
    const int p = cells(k, 0), x = p % kP - 1, y = p / kP - 1, slot = blocks(cells(k, 1), 1);
    if (slot < 0) return;
    const index_t row = index_t(slot) * (B * B) + x + y * B;
    for (int j = 0; j < kMoments<2>; ++j) out(k, j) = mom(row, j);
    if (mom(row, 0) != Real(0)) out(k, 0) -= Real(1);
  }
};

// ---- the solver ---------------------------------------------------------------------------------
// The interface in the blocks of level L, for find_boxes(): in the finest level, or at the start in
// every level that is there by then.
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::find_interface(int L, int first) {
  if constexpr (D == 2) {
    const Level& l = levels_[L];
    const bool start = !two_.start.empty();
    if (!start && L + 1 < num_levels()) return;
    if (!start && L != follow_.rule.max_level)
      throw std::logic_error("lattiflow::RefinedSolver::follow: with two fluids call set_phase() after it");
    const double up = std::ldexp(1.0, L);
    Kokkos::parallel_for(
        "lattiflow::find_interface", Policy(0, Shape::interior * index_t(l.nblocks)),
        FindInterface<S, Real, B, RefinedKokkosSolver, BoxView>{
            {start ? FView{} : l.old, {}, l.flags, table_, l.nbr}, start ? two_.start[L] : l.phase.phi,
            follow_.box, first, Real(up * follow_.rule.every),
            Real(std::ldexp(follow_.rule.margin, L - follow_.rule.max_level))});
  }
}

// The blocks for the start: the finest level around the interface of the function phi. The first
// look is at the coarse cells; the last one, on the finest ones, finds nothing to change.
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::phase_blocks(const ScalarFn& phi) {
  if constexpr (D == 2) {
    for (int pass = 0; pass < 2 * kMaxLevels; ++pass) {
      const auto f = eval_cells(phi);
      two_.start.clear();
      for (int L = 0; L < num_levels(); ++L)
        two_.start.push_back(to_cells(L, f[L], 1.0, "lattiflow::refined_phase"));
      set_at_ = -1;  // what change_blocks() moves is not used
      if (!follow_flow()) break;
    }
    two_.start.clear();
    if (num_levels() - 1 != follow_.rule.max_level)
      throw std::invalid_argument("lattiflow::RefinedSolver::set_phase: no interface for follow(), phi is "
                                  "0 or 1 everywhere");
  }
}

// The state on the new blocks `next`, from the old ones in levels_.
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::phase_transfer(const TransferPlan& plan,
                                                           const std::vector<PhaseMoves>& moves,
                                                           std::vector<Level>& next) {
  if constexpr (D == 2) {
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
      const PhaseCells<S, Real, B, T> in{l.old, {}, l.flags, table_, l.nbr};
      const auto moments = [&](const CellList& cells, const MView& out, Real shift) {
        start("lattiflow::phase_move_records", cells.extent(0),
              PhaseRecords<S, Real, B, T>{in, cells, out, l.phase.phi, phase_params(L), shift});
      };
      const PhaseMoves& m = moves[L];
      start("lattiflow::phase_move_cells", m.cells.extent(0), AllCells<B, CellList, BlockInts>{m.from, m.cells});
      moments(m.cells, m.mom, Real(1));
      if (L < nlev) moments(m.before, next[L].mom_new, Real(0));
      const BlockInts fluid(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::phase_fluid"),
                            m.from.extent(0));
      start("lattiflow::phase_fluid_of", fluid.extent(0),
            PhaseFluidOf<S, B, T>{m.from, l.flags, l.phase.phi, l.phase.fluid, fluid});
      const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fluid);
      std::copy(h.data(), h.data() + h.extent(0), of[L].begin());
    }
    // The blocks made from them, by the interpolation of one fluid (scale 1: the level stays) and
    // then the change of the level.
    const auto convert = [&](int L, int s, const auto& list) {
      if (list.extent(0) == 0) return;
      for (int& f : of[L]) f = std::max(f, 0);
      start("lattiflow::phase_move_level", list.extent(0) * N,
            PhaseConvert<Real, B, T, std::decay_t<decltype(list)>>{
                list, moves[L].mom, send(of[L]), {phase_bulk(s, 0), phase_bulk(s, 1)},
                {phase_bulk(L, 0), phase_bulk(L, 1)}, s > L ? Real(2) : Real(0.5)});
    };
    for (int L = all - 2; L >= 0; --L) {
      for (const auto& m : plan.levels[L].mean)
        for (int c = 1; c <= 4; ++c) of[L][m[0]] = std::max(of[L][m[0]], of[L + 1][m[c]]);
      start("lattiflow::phase_move_mean", moves[L].mean.extent(0) * N,
            MeanOfFine<Real, B, MView, Rows<DeviceT, 5>>{moves[L].mean, moves[L + 1].mom, moves[L].mom, Real(1)});
      convert(L, L + 1, moves[L].mean);
    }
    for (int L = 1; L < all; ++L) {
      for (const auto& r : plan.levels[L].refine) of[L][r[0]] = of[L - 1][r[1]];
      start("lattiflow::phase_move_refine", moves[L].refine.extent(0) * N,
            FromCoarse<Real, B, MView, Rows<DeviceT, 7>>{moves[L].refine, moves[L - 1].mom, moves[L].mom, Real(1)});
      convert(L, L - 1, moves[L].refine);
    }
    // h, h_old and phi of the finest level: in arrays with room for more blocks, as Kept::room.
    const auto present = two_.room;  // stays until all is copied
    {
      const int n = int(next.back().cur.extent(2));
      auto& r = two_.room;
      if (n > int(r.h[0].extent(2))) {
        const int room = n + n / 4 + 1;
        for (int k = 0; k < 2; ++k) {
          r.h[k] = FView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::refined_phase_h"),
                         Shape::cells, S::Q, room);
          r.phi[k] = CView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::refined_phase"),
                           Shape::cells, room);
        }
      } else {
        const typename Level::Phase& was = levels_.back().phase;
        if (r.h[0].data() == was.h.data()) std::swap(r.h[0], r.h[1]);
        if (r.phi[0].data() == was.phi.data()) std::swap(r.phi[0], r.phi[1]);
      }
      typename Level::Phase& now = next.back().phase;
      now.h = FView(r.h[0].data(), Shape::cells, S::Q, n);
      now.h_old = FView(r.h[1].data(), Shape::cells, S::Q, n);
      now.phi = CView(r.phi[0].data(), Shape::cells, n);
    }
    two_.coarse = 0.0;
    for (int L = 0; L < nlev; ++L) {
      Level& l = next[L];
      const Level none, &old = L < old_levels ? levels_[L] : none;
      for (const auto& b : plan.levels[L].blocks)
        l.phase.of.push_back(std::max(0, b[0] >= 0 ? old.phase.of[b[0]] : of[L][b[1]]));
      l.phase.fluid = send(l.phase.of);
      l.nblocks = int(l.phase.of.size());
      start("lattiflow::phase_move_blocks", l.nblocks * N,
            PhaseFill<S, Real, B, T, Rows<DeviceT, 2>>{
                moves[L].blocks, old.cur, old.phase.h, l.cur, l.phase.h, old.phase.phi, l.phase.phi, moves[L].mom,
                l.phase.fluid, {phase_bulk(L, 0), phase_bulk(L, 1)}});
      start("lattiflow::phase_move_new_records", l.mom_cells.extent(0),
            PhaseFillRecords<Real, B, T, Rows<DeviceT, 2>>{moves[L].blocks, l.mom_cells, moves[L].mom, l.mom_new});
      if (L + 1 < nlev) two_.coarse += std::ldexp(phase_sums(l)[0], D * (nlev - 1 - L));
    }
    Kokkos::fence();
  }
}

}  // namespace lattiflow::detail

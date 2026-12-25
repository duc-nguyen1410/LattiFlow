// New blocks during a run: RefinedKokkosSolver::rebuild(): the flow without scalars, with every
// collision model and a uniform body force; walls, inlets, outlets and bodies at rest
// (docs/algorithms/refined_follow.md).
//
// Between two level-0 steps all levels are at the same time t. The next step reads
//   cur ...... the populations after the collision at time t, interior cells (the halo cells
//              that face another level are filled at the start of the step)
//   mom_new .. the records of the cells next to another level: their moments before that
//              collision (refined_moments.hpp); in the step it becomes mom_old
// Both follow from the moments before the collision, so these are what moves:
//   1. on the host: the new blocks, what they are made from (TransferPlan) and their tables, all
//      copied to the device at once (refined_store.hpp)
//   2. StoreMoments in the old blocks that new ones are made from, and in the cells of blocks
//      that stay which now need a record
//   3. MeanOfFine: a new coarser block, by the rule of the fine -> coarse halo cells
//   4. FromCoarse: a new finer block, by the rule of the coarse -> fine halo cells
//   5. FillBlocks, FillRecords: cur (copied for a block that stays) and mom_new
// The 2^D fine cells lie at +-1/4 around the centre of their coarse cell, so 3 and 4 keep the
// density and the momentum of each such group to round-off. For that the boundaries must be the
// same on both levels (same_ids): a wall on the faces of the coarse cells. Other walls, and all
// interpolated ones (links_stay), need blocks that do not change. A boundary cell has no moments;
// in steps 2 to 5 its density is 0.
//
// With a force F on the fluid (per volume and level-0 step; F_L = 2^-L F per step of level L) the
// first moment of the populations is not the momentum rho u, and it depends on the level:
//   before the collision  sum_i c_i f_i  = rho u - F_L / 2
//   after it              sum_i c_i f*_i = rho u + F_L / 2
// So the moments of step 2 are first brought into the form that a cell without force has
// (MomentumShown): the momentum is the rho u that velocity() shows, and with d = rho u - j
//   j' = j + d,   S'_ab = S_ab + u_a d_b + u_b d_a,   S'_abb = S_abb + c_s^2 d_a.
// The second moments have that part with ForceTerm::Guo only; the third ones keep
// a_abb = S_abb - c_s^2 j_a. Steps 3 and 4 are those of a flow without force and keep the sums of
// density() and of density() * velocity() to round-off. Step 5 makes the populations with the
// force of the new cell (rebuild() with F_L of the new level) and writes the records in the form
// of that level again, j = rho u - F_L / 2 (LevelForce). A fluid at rest under a force that its
// pressure balances (c_s^2 grad rho = F, rho linear) has j' = 0 and S' = c_s^2 rho, which the
// mean and the slopes keep, and gets f*_i = w_i (rho + 3/2 c_i . F_L): the state at rest of the
// new level, so it stays at rest. Without a force nothing of this runs.
#pragma once

#include "lattiflow/detail/refined_impl.hpp"

namespace lattiflow::detail {

// What the new blocks are made from (host). A block that was there before is copied. For the
// others every block whose moments are needed has a slot in the moment array of its level: first
// the old blocks (`from`), then those made from them.
template <int D>
struct TransferPlan {
  static constexpr int kMean = 1 + (1 << D), kRefine = 3 + 2 * D;  // numbers per entry
  struct Level {
    std::vector<int> from;  // slot -> old block
    int slots = 0;
    std::vector<std::array<int, kMean>> mean;  // slot, slots of the 2^D finer blocks
    // slot, slot of the coarser block, part of it (bit d: upper half in direction d), slots
    // of the neighbours -x, +x, -y, +y (-z, +z) of the coarser block (-1: on a coarser level)
    std::vector<std::array<int, kRefine>> refine;
    std::vector<std::array<int, 2>> blocks;  // per new block: old block or -1, slot or -1
  };
  std::vector<Level> levels;

  // before: the old blocks, on old_levels levels
  TransferPlan(const BlockTree<D>& before, int old_levels, const std::vector<LevelTables>& after)
      : levels(std::max(old_levels, int(after.size()))),
        before_(before),
        slot_(before.nodes.size(), kNone) {
    for (int L = 0; L < int(after.size()); ++L)
      for (const auto& c : after[L].coords) {
        const BlockKey k = {L, c[0], c[1], c[2]};
        const auto& n = before.nodes[before.find(k)];
        const int old = n.key == k ? n.block : kNone;  // a split one has no index
        levels[L].blocks.push_back({old, old >= 0 ? kNone : need(k)});
      }
    // Until here made block number m has the slot -2 - m.
    const auto settle = [this](int L, int& s) {
      if (s < kNone) s = int(levels[L].from.size()) - 2 - s;
    };
    for (int L = 0; L < int(levels.size()); ++L) {
      Level& l = levels[L];
      l.slots += int(l.from.size());
      for (auto& m : l.mean)
        for (int j = 0; j < kMean; ++j) settle(j == 0 ? L : L + 1, m[j]);
      for (auto& r : l.refine)
        for (int j = 0; j < kRefine; ++j)
          if (j != 2) settle(j == 0 ? L : L - 1, r[j]);
      for (auto& b : l.blocks) settle(L, b[1]);
    }
  }

 private:
  static constexpr int kNone = -1;
  const BlockTree<D>& before_;
  std::vector<int> slot_;         // node of an old block -> slot or kNone
  std::map<BlockKey, int> made_;  // the slots of the others

  // The slot of block k. A block that was not there is made from the finer old blocks inside it,
  // or else from the coarser block around it.
  int need(const BlockKey& k) {
    const int n = before_.find(k);
    const auto& node = before_.nodes[n];
    Level& l = levels[k[0]];
    if (node.key == k && node.child < 0) {
      if (slot_[n] == kNone) {
        slot_[n] = int(l.from.size());
        l.from.push_back(node.block);
      }
      return slot_[n];
    }
    if (const auto it = made_.find(k); it != made_.end()) return it->second;
    if (node.key == k) {
      std::array<int, kMean> m{};
      for (int c = 0; c < (1 << D); ++c)
        m[1 + c] = need({k[0] + 1, 2 * k[1] + (c & 1), 2 * k[2] + ((c >> 1) & 1), 2 * k[3] + (c >> 2)});
      m[0] = -2 - l.slots++;
      l.mean.push_back(m);
      return made_[k] = m[0];
    }
    const BlockKey up = {k[0] - 1, k[1] >> 1, k[2] >> 1, k[3] >> 1};
    std::array<int, kRefine> r;
    r.fill(kNone);
    r[1] = need(up);
    r[2] = (k[1] & 1) + 2 * (k[2] & 1) + 4 * (k[3] & 1);
    for (int j = 0; j < 2 * D; ++j) {
      const int step = j % 2 ? 1 : -1, axis = j / 2;
      const BlockKey b = before_.beside(up, axis == 0 ? step : 0, axis == 1 ? step : 0, axis == 2 ? step : 0);
      // A neighbour on a coarser level gives no slope, as in make_tables(). Over a jump of two
      // levels the block `up` is itself an interpolated one: then its neighbours are made too.
      if (r[1] < kNone || before_.nodes[before_.find(b)].key == b) r[3 + j] = need(b);
    }
    r[0] = -2 - l.slots++;
    l.refine.push_back(r);
    return made_[k] = r[0];
  }
};

// Rows of integers as the host has them.
template <class DeviceT, int K>
using Rows = Kokkos::View<int* [K], Kokkos::LayoutRight, DeviceT>;

// Every interior cell of some blocks, as the cell list of StoreMoments: row k * B^D + r.
template <int D, int B, class CellList, class Blocks>
struct AllCells {
  using Shape = BlockShape<D, B>;
  Blocks blocks;
  CellList cells;
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int k = idx / Shape::interior;
    int x, y, z;
    Shape::coords(idx - index_t(k) * Shape::interior, x, y, z);
    cells(idx, 0) = Shape::index(x, y, z);
    cells(idx, 1) = blocks(k);
  }
};

// The cells of the records: with the new blocks (mom_cells), and with the old ones to read from
// (block 0 for a block that was not there; FillRecords sets its records).
template <class CellList, class Cells, class Blocks>
struct RecordCells {
  Cells list;     // cell, block
  Blocks blocks;  // TransferPlan::Level::blocks
  CellList cells, before;
  KOKKOS_FUNCTION void operator()(const index_t k) const {
    const int old = blocks(list(k, 1), 0);
    cells(k, 0) = before(k, 0) = list(k, 0);
    cells(k, 1) = list(k, 1);
    before(k, 1) = old >= 0 ? old : 0;
  }
};

// The stencils of the records that have one.
template <class CellList, class List>
struct RecordStencils {
  List list;  // record, stencil
  CellList stencil;
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int k = idx / kStencil, j = idx - index_t(k) * kStencil;
    stencil(list(k, 0), j) = list(k, 1 + j);
  }
};

// The moments of a cell (raw_moments()) in units of another level: the parts beyond the
// equilibrium times a factor, sp in the second moments and sm in the third ones.
template <int D, class Real>
KOKKOS_FORCEINLINE_FUNCTION void change_level(Real sp, Real sm, Real* m) {
  constexpr Real cs2 = Real(1.0 / 3.0);
  const Real k = sp - Real(1), k3 = sm - Real(1), ux = m[1] / m[0], uy = m[2] / m[0];
  if constexpr (D == 2) {
    m[3] += k * (m[3] - m[0] * cs2 - m[1] * ux);
    m[4] += k * (m[4] - m[0] * cs2 - m[2] * uy);
    m[5] += k * (m[5] - m[1] * uy);
    m[6] += k3 * (m[6] - cs2 * m[1]);
    m[7] += k3 * (m[7] - cs2 * m[2]);
  } else {
    const Real uz = m[3] / m[0];
    m[4] += k * (m[4] - m[0] * cs2 - m[1] * ux);
    m[5] += k * (m[5] - m[0] * cs2 - m[2] * uy);
    m[6] += k * (m[6] - m[0] * cs2 - m[3] * uz);
    m[7] += k * (m[7] - m[1] * uy);
    m[8] += k * (m[8] - m[1] * uz);
    m[9] += k * (m[9] - m[2] * uz);
    for (int j = 0; j < 6; ++j) m[10 + j] += k3 * (m[10 + j] - cs2 * m[1 + j / 2]);  // S_abb: with j_a
    m[16] += k3 * m[16];
  }
}

// From level s to level t: the factors of the halo cells between them (level_coupling.hpp).
template <class S, class Real>
struct LevelChange {
  bool general;  // TRT, MRT, LES: neq_scales(); else tau_t dx_t / (tau_s dx_s) for all parts
  CollisionModel<Real> model;
  Real tau_s, tau_t, r, lam_s, lam_t, scale;
  KOKKOS_FUNCTION void operator()(Real* m) const {
    const Real none[3] = {0, 0, 0};  // no force
    Real sp = scale, sm = scale;
    if (general) neq_scales<S>(model, m, none, tau_s, tau_t, r, lam_s, lam_t, sp, sm);
    change_level<S::dim>(sp, sm, m);
  }
};

// The moments m with the first moment moved by d at the same momentum ru = rho u, as half a force
// moves it (see the head of this file).
template <int D, class Real>
KOKKOS_FORCEINLINE_FUNCTION void move_first_moment(const Real* ru, const Real* d, Real second, Real* m) {
  constexpr Real cs2 = Real(1.0 / 3.0);
  for (int a = 0, c = 1 + 2 * D; a < D; ++a) {
    m[1 + D + a] += second * (Real(2) * ru[a] * d[a] / m[0]);                                   // S_aa
    for (int e = a + 1; e < D; ++e) m[c++] += second * ((ru[a] * d[e] + ru[e] * d[a]) / m[0]);  // S_ae
  }
  for (int a = 0; a < D; ++a) {
    m[1 + a] += d[a];
    if constexpr (D == 2) {
      m[6 + a] += cs2 * d[a];  // Sxyy with jx, Sxxy with jy
    } else {
      m[10 + 2 * a] += cs2 * d[a];  // Sxyy, Sxzz with jx; Syxx, Syzz with jy; Szxx, Szyy with jz
      m[11 + 2 * a] += cs2 * d[a];
    }
  }
}

// The moments of the cells that new blocks are made from, in the form of a cell without force:
// with the momentum that velocity() shows, from the populations after the collision.
template <class S, class Real, class FView, class FlagView, class TableView, class CellList, class MView,
          class ScalarsT, class Src>
struct MomentumShown {
  static constexpr int D = S::dim;
  FView g;  // after the last collision
  FlagView flags;
  TableView table;
  CellList cells;  // of the rows of mom
  MView mom;
  ScalarsT sc;  // the force of that collision, as the outputs take it
  Src src;
  double nu, lev;  // viscosity and 2^-L of the level
  Real second;     // 0 with ForceTerm::FirstOrder
  KOKKOS_FUNCTION void operator()(const index_t k) const {
    const int p = cells(k, 0), b = cells(k, 1);
    if (is_boundary(flags(p, b))) return;
    double rho = 0, u[3] = {0, 0, 0};
    for (int i = 0; i < S::Q; ++i) rho += double(g(p, i, b));
    block_cell_values<S, ScalarLattice<S>>(g, g, flags, table, sc, sc.buoy.f0[0], sc.buoy.f0[1],
                                           sc.buoy.f0[2], nu, lev, 1, p, b, u, NoIbmField{}, src);
    Real m[kMoments<D>], ru[3] = {0, 0, 0}, d[3] = {0, 0, 0};
    for (int j = 0; j < kMoments<D>; ++j) m[j] = mom(k, j);
    for (int a = 0; a < D; ++a) {
      ru[a] = Real(rho * u[a]);
      d[a] = ru[a] - m[1 + a];
    }
    move_first_moment<D>(ru, d, second, m);
    for (int a = 0; a < D; ++a) m[1 + a] = ru[a];
    for (int j = 1; j < kMoments<D>; ++j) mom(k, j) = m[j];
  }
};

// The force of the last step on the cells of one level, in its units: what FillBlocks and
// FillRecords give the cells of new blocks. NoLevelForce: none, the kernels of a flow without it.
struct NoLevelForce {
  static constexpr bool kOn = false;
};
template <class Real>
struct LevelForce {
  static constexpr bool kOn = true;
  Real f0[3] = {0, 0, 0};  // the same in every cell
  Real second = 1;         // 0 with ForceTerm::FirstOrder
  KOKKOS_FORCEINLINE_FUNCTION void operator()(Real* f) const {
    for (int a = 0; a < 3; ++a) f[a] = f0[a];
  }
};

// No moments in the boundary cells.
template <int D, class FlagView, class CellList, class MView>
struct ClearBoundaries {
  FlagView flags;
  CellList cells;
  MView mom;
  KOKKOS_FUNCTION void operator()(const index_t k) const {
    if (!is_boundary(flags(cells(k, 0), cells(k, 1)))) return;
    for (int j = 0; j < kMoments<D>; ++j) mom(k, j) = 0;
  }
};

// The moments of coarser blocks: the mean of 2^D fine cells each.
template <class S, class Real, int B, class MView, class List>
struct MeanOfFine {
  static constexpr int D = S::dim;
  using Shape = BlockShape<D, B>;
  static constexpr int N = Shape::interior, H = B / 2;
  List list;  // TransferPlan::Level::mean
  MView fine, out;
  LevelChange<S, Real> change;
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int k = idx / N, r = idx - index_t(k) * N;
    int x, y, z;
    Shape::coords(r, x, y, z);
    const index_t f = index_t(list(k, 1 + x / H + 2 * (y / H) + 4 * (z / H))) * N +  // the first of them
                      2 * (x % H + B * (y % H + B * (z % H)));
    const index_t to = index_t(list(k, 0)) * N + r;
    Real m[kMoments<D>];
    for (int j = 0; j < kMoments<D>; ++j) {
      Real sum = 0;
      for (int c = 0; c < (1 << D); ++c) sum += fine(f + (c & 1) + B * (((c >> 1) & 1) + B * (c >> 2)), j);
      m[j] = Real(1.0 / (1 << D)) * sum;
    }
    if (m[0] != Real(0)) change(m);
    for (int j = 0; j < kMoments<D>; ++j) out(to, j) = m[j];
  }
};

// The moments of finer blocks: those of the coarse cell plus slope times offset (+-1/4), the
// slope from its neighbours on both sides, or from one side where the other has none.
template <class S, class Real, int B, class MView, class List>
struct FromCoarse {
  static constexpr int D = S::dim;
  using Shape = BlockShape<D, B>;
  static constexpr int N = Shape::interior;
  List list;  // TransferPlan::Level::refine
  MView coarse, out;
  LevelChange<S, Real> change;
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int k = idx / N, r = idx - index_t(k) * N, part = list(k, 2), step[3] = {1, B, B * B};
    int x[3], c[3];  // the cell in its block, the coarse cell in the coarser block
    Shape::coords(r, x[0], x[1], x[2]);
    for (int d = 0; d < 3; ++d) c[d] = (((part >> d) & 1) * B + x[d]) / 2;
    const index_t in = c[0] + B * (c[1] + B * c[2]), own = index_t(list(k, 1)) * N + in;
    const index_t to = index_t(list(k, 0)) * N + r;
    index_t side[2 * D];  // rows of the neighbours -x, +x, -y, +y (-z, +z), or -1
    for (int d = 0; d < D; ++d) {
      const int lo = list(k, 3 + 2 * d), hi = list(k, 4 + 2 * d);
      const int across = (B - 1) * step[d];  // from one end of the block to the other
      side[2 * d] = c[d] > 0 ? own - step[d] : lo >= 0 ? index_t(lo) * N + in + across : -1;
      side[2 * d + 1] = c[d] < B - 1 ? own + step[d] : hi >= 0 ? index_t(hi) * N + in - across : -1;
    }
    for (index_t& s : side)
      if (s >= 0 && coarse(s, 0) == Real(0)) s = -1;  // a boundary cell gives no slope
    Real m[kMoments<D>];
    for (int j = 0; j < kMoments<D>; ++j) {
      const Real v = coarse(own, j);
      m[j] = v;
      for (int d = 0; d < D; ++d) {
        const index_t lo = side[2 * d], hi = side[2 * d + 1];
        const Real slope = lo >= 0 && hi >= 0 ? Real(0.5) * (coarse(hi, j) - coarse(lo, j))
                           : hi >= 0          ? coarse(hi, j) - v
                           : lo >= 0          ? v - coarse(lo, j)
                                              : Real(0);
        m[j] += (x[d] % 2 ? Real(0.25) : Real(-0.25)) * slope;
      }
    }
    const bool boundary = coarse(own, 0) == Real(0);
    if (boundary)
      for (Real& v : m) v = 0;
    else
      change(m);
    for (int j = 0; j < kMoments<D>; ++j) out(to, j) = m[j];
  }
};

// The populations of the new blocks: copied from the old block, or from the moments.
template <class S, class Real, int B, class FView, class MView, class List, class Force = NoLevelForce>
struct FillBlocks {
  using Shape = BlockShape<S::dim, B>;
  List blocks;  // TransferPlan::Level::blocks
  FView from, to;
  MView mom;
  Real omega;
  bool general;  // TRT, MRT, LES
  CollisionModel<Real> model;
  Force force = {};
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Shape::interior, r = idx - index_t(b) * Shape::interior, old = blocks(b, 0);
    int x, y, z;
    Shape::coords(r, x, y, z);
    const int p = Shape::index(x, y, z);
    if (old >= 0) {
      for (int i = 0; i < S::Q; ++i) to(p, i, b) = from(p, i, old);
      return;
    }
    const index_t row = index_t(blocks(b, 1)) * Shape::interior + r;
    const Real none[3] = {0, 0, 0};  // no force
    Real m[kMoments<S::dim>], f[S::Q];
    for (int j = 0; j < kMoments<S::dim>; ++j) m[j] = mom(row, j);
    if constexpr (Force::kOn) {  // the moments are those of a cell without force, the cell has one
      Real ft[3];
      force(ft);
      if (m[0] == Real(0))
        for (int i = 0; i < S::Q; ++i) f[i] = Real(S::w(i));
      else if (general)
        rebuild_model<S>(model, m, none, omega, Real(1), Real(1), ft, f);
      else if (model.kind == Collision::HRR)
        rebuild_hrr<S, Real>(m, none, omega, Real(1), ft, f);
      else
        rebuild<S, Real>(m, none, omega, Real(1), ft, f);
    } else {
      if (m[0] == Real(0))  // a boundary cell: at rest, as in a new grid
        for (int i = 0; i < S::Q; ++i) f[i] = Real(S::w(i));
      else if (general)
        rebuild_model<S>(model, m, none, omega, Real(1), Real(1), none, f);
      else if (model.kind == Collision::HRR)
        rebuild_hrr<S, Real>(m, none, omega, Real(1), none, f);
      else
        rebuild<S, Real>(m, none, omega, Real(1), none, f);
    }
    for (int i = 0; i < S::Q; ++i) to(p, i, b) = f[i];
  }
};

// The records in the blocks that were not there before. With a force: in the form of the level,
// j = rho u - F_L / 2.
template <int D, int B, class CellList, class MView, class List, class Force = NoLevelForce>
struct FillRecords {
  static constexpr int kP = B + 2;
  List blocks;
  CellList cells;
  MView mom, out;
  Force force = {};
  KOKKOS_FUNCTION void operator()(const index_t k) const {
    const int p = cells(k, 0), slot = blocks(cells(k, 1), 1);
    if (slot < 0) return;
    const int x = p % kP - 1, y = p / kP % kP - 1, z = D == 3 ? p / (kP * kP) - 1 : 0;
    const index_t row = index_t(slot) * BlockShape<D, B>::interior + x + B * (y + B * z);
    if constexpr (Force::kOn) {
      using Real = typename MView::non_const_value_type;
      Real m[kMoments<D>], f[3];
      for (int j = 0; j < kMoments<D>; ++j) m[j] = mom(row, j);
      if (m[0] != Real(0)) {
        force(f);
        const Real ru[3] = {m[1], m[2], D == 3 ? m[3] : Real(0)};
        const Real d[3] = {Real(-0.5) * f[0], Real(-0.5) * f[1], Real(-0.5) * f[2]};
        move_first_moment<D>(ru, d, force.second, m);
      }
      for (int j = 0; j < kMoments<D>; ++j) out(k, j) = m[j];
    } else {
      for (int j = 0; j < kMoments<D>; ++j) out(k, j) = mom(row, j);  // never read in boundary cells
    }
  }
};

// The populations that an outflow face keeps in its own cells (boundary.hpp), each for the fluid
// cell that reads it: a cell of a block that stays has them already, in this block or in the
// next; in a new block they start from the cell's own ones.
template <class S, class Real, int B, class FView, class FlagView, class TableView, class NbrView,
          class List>
struct FillOutflow {
  using Shape = BlockShape<S::dim, B>;
  List blocks;  // TransferPlan::Level::blocks
  FView from, to;
  FlagView flags;
  TableView table;
  NbrView nbr_from, nbr;
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Shape::interior, old = blocks(b, 0);
    int x, y, z;
    Shape::coords(idx - index_t(b) * Shape::interior, x, y, z);
    const int p = Shape::index(x, y, z);
    if (is_boundary(flags(p, b))) return;
    for (int i = 1; i < S::Q; ++i) {
      const CellId id = flags(p + Shape::up(S::cx(i), S::cy(i), S::cz(i)), b);
      if (!is_boundary(id) || table(id).type != kBcOutflow) continue;
      write_up<S, B>(to, nbr, x, y, z, b, i,
                     old >= 0 ? Real(read_up<S, B>(from, nbr_from, x, y, z, old, i)) : Real(to(p, i, b)));
    }
  }
};

// No step writes the boundary cells, so both population arrays hold the same there.
template <class S, int B, class FView, class FlagView>
struct CopyBoundaries {
  using Shape = BlockShape<S::dim, B>;
  FlagView flags;
  FView from, to;
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Shape::interior;
    int x, y, z;
    Shape::coords(idx - index_t(b) * Shape::interior, x, y, z);
    const int p = Shape::index(x, y, z);
    if (!is_boundary(flags(p, b))) return;
    for (int i = 0; i < S::Q; ++i) to(p, i, b) = from(p, i, b);
  }
};

// The rows of the wall fractions stay with their blocks.
template <class RowView, class List>
struct KeepRows {
  List blocks;
  RowView from, to;
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int cells = int(to.extent(0)), b = idx / cells, p = idx - index_t(b) * cells;
    to(p, b) = blocks(b, 0) >= 0 ? from(p, blocks(b, 0)) : -1;
  }
};
// The velocities of inlet profiles: of the blocks that stay, then of the cells of new ones.
template <class FView, class List>
struct KeepProfiles {
  List blocks;
  FView from, to;
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int cells = int(to.extent(0)), b = idx / cells, p = idx - index_t(b) * cells;
    for (int a = 0; a < 3; ++a) to(p, a, b) = blocks(b, 0) >= 0 ? from(p, a, blocks(b, 0)) : 0;
  }
};
template <class FView, class List, class Velocity>
struct SetProfiles {
  List at;  // padded cell, block
  Velocity u;
  FView to;
  KOKKOS_FUNCTION void operator()(const index_t k) const {
    for (int a = 0; a < 3; ++a) to(at(k, 0), a, at(k, 1)) = u(k, a);
  }
};

// A cell of level L as a point in level-0 cells, for messages.
template <int D>
std::string level0_point(const std::array<int, 3>& cell, int L) {
  std::string s = "(";
  for (int a = 0; a < D; ++a) s += (a ? ", " : "") + std::to_string(cell[a] >> L);
  return s + ")";
}

// The boundaries must be the same on the levels of the old blocks and of the new ones there: a cell
// does not turn from a wall into fluid. ids(key): the ids of the interior cells of a block, or
// nothing if all are fluid.
template <int D, int B, class Ids>
void same_ids(const BlockTree<D>& before, const TransferPlan<D>& plan, const std::vector<LevelTables>& after,
              const Ids& ids) {
  const auto compare = [&](const auto& self, const BlockKey& k, int n) -> void {
    const BlockKey& o = before.nodes[n].key;
    if (before.nodes[n].child >= 0) {
      for (int c = 0; c < (1 << D); ++c) self(self, k, before.nodes[n].child + c);
      return;
    }
    const std::vector<CellId>&now = ids(k), &was = ids(o);
    if (now.empty() && was.empty()) return;
    const BlockKey& f = k[0] > o[0] ? k : o;  // the cells of the finer one of both
    const auto id = [&](const std::vector<CellId>& in, const BlockKey& b, int x, int y, int z) {
      const int s = f[0] - b[0];
      return in.empty() ? kFluid
                        : in[((x >> s) - b[1] * B) + (((y >> s) - b[2] * B) + ((z >> s) - b[3] * B) * B) * B];
    };
    for (int z = f[3] * B; z < (D == 3 ? (f[3] + 1) * B : 1); ++z)
      for (int y = f[2] * B; y < (f[2] + 1) * B; ++y)
        for (int x = f[1] * B; x < (f[1] + 1) * B; ++x)
          if (id(now, k, x, y, z) != id(was, o, x, y, z))
            throw std::runtime_error(
                "lattiflow: the blocks near level-0 point " + level0_point<D>({x, y, z}, f[0]) +
                " cannot change from level " + std::to_string(o[0]) + " to " + std::to_string(k[0]) +
                ": the boundary there has other cells on that level. Keep the "
                "blocks at a body or a wall that does not lie on the faces of level-0 cells on one level "
                "(Refinement::near, refine_near={id: level} in Python)");
  };
  for (int L = 0; L < int(after.size()); ++L)
    for (int b = 0; b < after[L].nblocks; ++b)
      if (plan.levels[L].blocks[b][0] < 0) {
        const auto& c = after[L].coords[b];
        const BlockKey k = {L, c[0], c[1], c[2]};
        compare(compare, k, before.find(k));
      }
}

// The links of a body with an interpolated wall belong to the blocks that hold them: a fluid cell
// beside such a body, and the cells around it, stay on their level (refined_links.hpp).
template <class S, int B>
void links_stay(const TransferPlan<S::dim>& plan, const std::vector<LevelTables>& after,
                const std::vector<WallBody>& bodies) {
  constexpr int D = S::dim;
  using Shape = BlockShape<D, B>;
  for (int L = 0; L < int(after.size()) && !bodies.empty(); ++L)
    for (int b = 0; b < after[L].nblocks; ++b) {
      if (!after[L].ids[b]) continue;
      const CellId* ids = &after[L].flags[std::size_t(b) * Shape::cells];
      const bool stays = plan.levels[L].blocks[b][0] >= 0;
      for (int r = 0; r < Shape::interior; ++r) {
        int x, y, z;
        Shape::coords(r, x, y, z);
        const int p = Shape::index(x, y, z);
        if (is_boundary(ids[p])) continue;
        bool same = stays;  // the blocks that hold the cell and those around it are on level L
        for (int dz = D == 3 ? -1 : 0; dz <= (D == 3 ? 1 : 0); ++dz)
          for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
              const int sx = x + dx < 0 ? -1 : x + dx >= B, sy = y + dy < 0 ? -1 : y + dy >= B;
              const int sz = z + dz < 0 ? -1 : z + dz >= B;
              same = same && after[L].nbrs[std::size_t(b) * 27 + 13 + sx + 3 * sy + 9 * sz] >= 0;
            }
        if (same) continue;
        for (int i = 1; i < S::Q; ++i)
          for (const WallBody& w : bodies)
            if (ids[p + Shape::up(S::cx(i), S::cy(i), S::cz(i))] == w.id) {
              const auto& c = after[L].coords[b];
              throw std::runtime_error(
                  "lattiflow: the blocks at body " + std::to_string(int(w.id)) + " (an interpolated wall) "
                  "cannot change their level near level-0 point " +
                  level0_point<D>({c[0] * B + x, c[1] * B + y, c[2] * B + z}, L) + ". Keep them on one level "
                  "(Refinement::near, refine_near={id: level} in Python)");
            }
      }
    }
}

// Refuses new blocks during a run beside what they are not possible with yet.
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::can_change(const char* call) const {
  if (two_.on) return;  // check_two_fluids()
  const char* no = ibm_.num_bodies() > 0              ? "immersed bodies (IBM)"
                   : next_porous_ > kFirstPorousId    ? "porous zones (add_porous)"
                   : !scalars_.empty()                ? "scalars (add_scalar)"
                   : brinkman_                        ? "a Brinkman field (set_brinkman)"
                   : sponge_on() ? "a sponge layer, a drag or a rotation (set_sponge, set_drag, set_rotation)"
                   : force_field_on()                 ? "a force per cell (set_body_force_field)"
                   : !avg_.levels.empty()             ? "time averages (start_averaging)"
                                                      : nullptr;
  if (no != nullptr)
    throw std::logic_error(std::string("lattiflow::RefinedSolver::") + call +
                           ": new blocks during a run are not possible with " + no + " yet");
}

template <class S, class Exec, class Real, int B>
RefinedSolver::RebuildReport RefinedKokkosSolver<S, Exec, Real, B>::rebuild(
    const Refinement& refinement, bool always) {
  require_built("rebuild");
  no_two_fluids("RefinedSolver::rebuild (use set_adaptive_refinement)");
  can_change("rebuild");
  if (!refinement.near.empty())
    throw std::logic_error("lattiflow::RefinedSolver::rebuild: give boxes, not Refinement::near");
  for (const auto& r : refinement.boxes)
    if (r.level < 0 || r.level >= kMaxLevels)
      throw std::invalid_argument("lattiflow: refinement level must be 0.." +
                                  std::to_string(kMaxLevels - 1));
  const SteadyTimer clock;
  BlockTree<D> tree(nb_);
  for (const auto& box : refinement.boxes) tree.refine(box, B);
  tree.balance();
  const double leaves = clock.seconds();
  RebuildReport rep = change_blocks(tree, always);
  rep.leaves += leaves;
  return rep;
}

// The blocks of `tree` from now on. always: also if they are the present ones.
template <class S, class Exec, class Real, int B>
RefinedSolver::RebuildReport RefinedKokkosSolver<S, Exec, Real, B>::change_blocks(BlockTree<D>& tree,
                                                                                bool always) {
  RebuildReport rep;
  Kokkos::fence();
  const SteadyTimer clock;
  double last = 0.0;
  const auto lap = [&] {  // seconds since the last call
    const double now = clock.seconds(), dt = now - last;
    last = now;
    return dt;
  };
  std::vector<LevelTables> t = tree.lists();
  const int nlev = int(t.size()), old_levels = num_levels();
  rep.changed = nlev != old_levels;
  for (int L = 0; L < nlev && !rep.changed; ++L) rep.changed = t[L].coords != levels_[L].coords;
  rep.leaves = lap();
  if (rep.changed || always) {
    if (time_step_ <= set_at_)  // Level::old does not hold the step before
      throw std::logic_error("lattiflow::RefinedSolver::rebuild: run at least one step after the "
                             "state was set (start, checkpoint, another rebuild)");

    const BlockTree<D> before(nb_, levels_);
    using Plan = TransferPlan<D>;
    const Plan plan(before, old_levels, t);
    constexpr index_t N = Shape::interior;
    // The ids of these blocks go to block_ids_, evaluated once.
    const auto learn_ids = [&](int L, const std::vector<std::array<int, 3>>& coords) {
      std::vector<std::array<int, 3>> corners;
      for (const auto& c : coords)
        if (block_ids_.count({L, c[0], c[1], c[2]}) == 0) corners.push_back({c[0] * B, c[1] * B, c[2] * B});
      const std::vector<CellId> ids = eval_geometry(L, corners, B);
      for (std::size_t b = 0; b < corners.size(); ++b) {
        const auto own = ids.begin() + std::ptrdiff_t(b * N);
        const bool fluid = std::count(own, own + N, kFluid) == N;
        block_ids_[{L, corners[b][0] / B, corners[b][1] / B, corners[b][2] / B}] =
            fluid ? std::vector<CellId>() : std::vector<CellId>(own, own + N);
      }
    };
    const auto known_ids = [&](const BlockKey& k) -> const std::vector<CellId>& { return block_ids_.at(k); };
    const bool geometry = geometry_ || !wall_bodies_.empty();
    if (geometry && block_ids_.empty())
      for (int L = 0; L < old_levels; ++L) learn_ids(L, levels_[L].coords);
    make_tables<D, B>(tree, t, [&](int L, const std::vector<std::array<int, 3>>&, int) {
      std::vector<CellId> out;  // nothing: all are fluid
      if (!geometry) return out;
      learn_ids(L, t[L].coords);
      for (int b = 0; b < t[L].nblocks; ++b)
        if (const auto& c = t[L].coords[b]; !known_ids({L, c[0], c[1], c[2]}).empty()) {
          const auto& ids = known_ids({L, c[0], c[1], c[2]});
          out.resize(t[L].nblocks * N, kFluid);
          std::copy(ids.begin(), ids.end(), out.begin() + std::ptrdiff_t(b * N));
        }
      return out;
    });
    if (geometry) {
      same_ids<D, B>(before, plan, t, known_ids);
      links_stay<S, B>(plan, t, wall_bodies_);
    }
    bool ids = false;  // some cell has one
    for (const LevelTables& l : t) ids = ids || std::count(l.ids.begin(), l.ids.end(), 1) > 0;
    std::vector<std::vector<std::array<int, 2>>> inlet(nlev);  // cell, block: cells of new blocks
    std::vector<std::vector<std::array<Real, 3>>> speed(nlev);  // with an inlet profile, its velocity
    for (int L = 0; L < nlev && !profiles_.empty(); ++L)
      eval_profiles(
          L, t[L].coords, [&](int b) { return t[L].ids[b] && plan.levels[L].blocks[b][0] < 0; },
          [&](int p, int b) { return t[L].flags[std::size_t(b) * Shape::cells + p]; },
          [&](int p, int b, const double* u) {
            inlet[L].push_back({p, b});
            speed[L].push_back({Real(u[0]), Real(u[1]), Real(u[2])});
          });
    rep.tables = lap();

    // The arrays. First whether the memory is there: without enough of it an error comes before
    // anything has changed, and the run can go on with the old blocks. A level that outgrows its
    // two arrays gets new ones (`room` blocks), each at the end where the present one is not read
    // any more, so there are never more than two.
    Kept kept = kept_;
    kept.turn = 1 - kept_.turn;
    kept.room.resize(std::max(kept.room.size(), t.size()));
    std::vector<int> room(nlev, 0);
    std::size_t moments = 0;
    std::int64_t used = 0, most = 0;  // bytes, against the memory in use now
    for (const typename Plan::Level& p : plan.levels)
      moments += MView::required_allocation_size(p.slots * N, kMoments<D>);
    for (int L = 0; L < nlev; ++L) {
      const int n = t[L].nblocks, there = kept.room[L][0].extent(2);
      if (n <= there) continue;
      room[L] = n + n / 4 + 1;
      const int held = std::max(there, L < old_levels ? levels_[L].nblocks : 0);
      for (int array = 0; array < 2; ++array)
        most = std::max(most, used += std::int64_t(FView::required_allocation_size(Shape::cells, S::Q, room[L])) -
                                      std::int64_t(FView::required_allocation_size(Shape::cells, S::Q, held)));
    }
    if (moments > kept.work.size()) most += moments + moments / 4;
    const int last = t.back().nblocks, more = last + last / 4 + 1;
    if (two_.on && last > int(kept.phase.h[0].extent(2)))  // new ones in phase_transfer()
      most += 2 * (FView::required_allocation_size(Shape::cells, S::Q, more) +
                   CView::required_allocation_size(Shape::cells, more));
    if (most > 0) require_free(std::size_t(most));

    using Velocities = Kokkos::View<Real* [3], Kokkos::LayoutRight, DeviceT>;
    using RowView = decltype(Level{}.links.row);
    struct Lists {
      Rows<DeviceT, 2> records, blocks, inlet;
      Velocities speed;
      Rows<DeviceT, 1 + kStencil> stencils;
      Kokkos::View<int*, DeviceT> from;
      Rows<DeviceT, Plan::kMean> mean;
      Rows<DeviceT, Plan::kRefine> refine;
      CellList cells, before;
      MView mom;  // (slot * N + cell, moment)
    };
    std::vector<Lists> lists(plan.levels.size());
    std::vector<Level> next(nlev);
    Store<Exec>& tables = kept.tables[kept.turn];
    rep.grown = tables.cut([&](Store<Exec>& s) {
      for (int L = 0; L < int(lists.size()); ++L) {
        const typename Plan::Level& p = plan.levels[L];
        lists[L].from = s.template send<Kokkos::View<int*, DeviceT>>(p.from, p.from.size());
        lists[L].mean = s.template send<Rows<DeviceT, Plan::kMean>>(p.mean, p.mean.size());
        lists[L].refine = s.template send<Rows<DeviceT, Plan::kRefine>>(p.refine, p.refine.size());
      }
      for (int L = 0; L < nlev; ++L) {
        next[L].nbr = s.template send<NbrView>(t[L].nbrs, 27, t[L].nblocks);
        next[L].halo = s.template send<HaloView>(t[L].halo, t[L].halo.size());
        lists[L].blocks = s.template send<Rows<DeviceT, 2>>(plan.levels[L].blocks, t[L].nblocks);
        lists[L].records = s.template send<Rows<DeviceT, 2>>(t[L].mom_cells, t[L].mom_cells.size() / 2);
        lists[L].stencils =
            s.template send<Rows<DeviceT, 1 + kStencil>>(t[L].stencils, t[L].stencils.size());
        lists[L].inlet = s.template send<Rows<DeviceT, 2>>(inlet[L], inlet[L].size());
        lists[L].speed = s.template send<Velocities>(speed[L], speed[L].size());
        if (ids) next[L].flags = s.template send<FlagView>(t[L].flags, Shape::cells, t[L].nblocks);
      }
      for (int L = 0; L < nlev; ++L) {
        const int n = t[L].nblocks;
        if (!ids) next[L].flags = s.template next<FlagView>(Shape::cells, n);
        next[L].mom_cells = s.template next<CellList>(t[L].mom_cells.size() / 2, 2);
        next[L].stencil = s.template next<CellList>(t[L].mom_cells.size() / 2, kStencil);
        if (L < old_levels && levels_[L].links.row.data() != nullptr) {
          next[L].links.row = s.template next<RowView>(Shape::cells, n);
          next[L].links.q = levels_[L].links.q;
        }
        if (!profiles_.empty()) next[L].bc_u = s.template next<FView>(Shape::cells, 3, n);
      }
    });
    rep.grown |= kept.records.cut([&](Store<Exec>& s) {
      for (int L = 0; L < nlev; ++L)
        for (MView* m : {&next[L].mom_old, &next[L].mom_new})
          *m = s.template next<MView>(t[L].mom_cells.size() / 2, kRecord<D>);
    });
    rep.grown |= kept.work.cut([&](Store<Exec>& s) {
      for (int L = 0; L < int(lists.size()); ++L) {
        lists[L].mom = s.template next<MView>(plan.levels[L].slots * N, kMoments<D>);
        lists[L].cells = s.template next<CellList>(plan.levels[L].from.size() * N, 2);
        lists[L].before = s.template next<CellList>(L < nlev ? t[L].mom_cells.size() / 2 : 0, 2);
      }
    });
    for (int L = 0; L < nlev; ++L) {
      rep.grown |= room[L] > 0;
      if (room[L] > 0) continue;
      auto& [free, other] = kept.room[L];
      if (L < old_levels && free.data() == levels_[L].cur.data()) std::swap(free, other);
      next[L].cur = FView(free.data(), Shape::cells, S::Q, t[L].nblocks);
      next[L].old = FView(other.data(), Shape::cells, S::Q, t[L].nblocks);
    }
    // A new array for a level, after the memory of all others but `keep` was given back.
    const auto renew = [&](int L, int array, FView& present, const FView& keep) {
      Kokkos::fence();
      present = FView();
      for (auto* rooms : {&kept.room, &kept_.room})
        for (int k = 0; k < 2 && L < int(rooms->size()); ++k)
          if ((*rooms)[L][k].data() != keep.data()) (*rooms)[L][k] = FView();
      FView& a = kept.room[L][array];
      a = FView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::refined_g"), Shape::cells, S::Q,
                room[L]);
      return FView(a.data(), Shape::cells, S::Q, t[L].nblocks);
    };
    tables.copy();
    rep.arrays = lap();

    const bool two = two_.on && set_at_ >= 0;
    // The state belongs to the last step: its tau, not one set since then for the next steps.
    const auto tau_at = [&](int L) { return std::ldexp(state_tau_ - 0.5, L) + 0.5; };
    // And its force: half of it is in the populations (see the head of this file).
    bool forced = false;
    for (int a = 0; a < 3 && !two_.on; ++a) forced = forced || state_force_.f0[a] != Real(0);
    const Real second = Real(forced && first_order() ? 0 : 1);
    const auto force = [&](int L) {  // as scalars_for(L, true, true), also for a level that is new
      LevelForce<Real> f;
      for (int a = 0; a < 3; ++a) f.f0[a] = state_force_.f0[a] * Real(std::ldexp(1.0, -L));
      f.second = second;
      return f;
    };
    const bool general = cfg_.collision != Collision::HRR &&
                         (cfg_.collision != Collision::BGK || cfg_.smagorinsky != 0.0 || second == Real(0));
    const auto model = [&](int L) {
      return CollisionModel<Real>{cfg_.collision, Real(bounded_lambda(cfg_.trt_lambda, tau_at(L))),
                                  Real(cfg_.smagorinsky * cfg_.smagorinsky), second};
    };
    const auto change = [&](int s, int t) {
      const double r = std::ldexp(1.0, s - t);
      return LevelChange<S, Real>{general,       model(t),        Real(tau_at(s)), Real(tau_at(t)), Real(r),
                                  model(s).lambda, model(t).lambda, Real(r * tau_at(t) / tau_at(s))};
    };
    const auto start = [](const char* name, index_t n, const auto& kernel) {
      if (n > 0) Kokkos::parallel_for(name, Policy(0, n), kernel);
    };
    for (int L = 0; L < nlev; ++L) {
      const Lists& l = lists[L];
      if (!ids) Kokkos::deep_copy(Exec(), next[L].flags, kFluid);
      Kokkos::deep_copy(Exec(), next[L].stencil, 0);  // no neighbour data
      start("lattiflow::rebuild_records", l.records.extent(0),
            RecordCells<CellList, Rows<DeviceT, 2>, Rows<DeviceT, 2>>{l.records, l.blocks,
                                                                     next[L].mom_cells, l.before});
      start("lattiflow::rebuild_stencils", l.stencils.extent(0) * kStencil,
            RecordStencils<CellList, Rows<DeviceT, 1 + kStencil>>{l.stencils, next[L].stencil});
    }
    std::vector<PhaseMoves> moves;
    for (const Lists& l : lists) moves.push_back({l.from, l.mean, l.refine, l.blocks, l.cells, l.before, l.mom});
    if (two) phase_transfer(plan, moves, kept.phase, next);
    for (int L = 0; L < old_levels && !two; ++L) {
      const auto moments = [&](const CellList& cells, const MView& out) {  // before the collision
        if (levels_[L].nblocks == 0 || cells.extent(0) == 0) return;
        const CellList own = std::exchange(levels_[L].mom_cells, cells);
        store_moments(L, levels_[L].old, scalars_for(L, false), out, -1, NoBlockSources{});
        levels_[L].mom_cells = own;
      };
      start("lattiflow::rebuild_cells", lists[L].cells.extent(0),
            AllCells<D, B, CellList, Kokkos::View<int*, DeviceT>>{lists[L].from, lists[L].cells});
      moments(lists[L].cells, lists[L].mom);
      if (forced)
        start("lattiflow::rebuild_momentum", lists[L].cells.extent(0),
              MomentumShown<S, Real, FView, FlagView, TableView, CellList, MView, ScalarsT, SrcT>{
                  levels_[L].cur, levels_[L].flags, table_, lists[L].cells, lists[L].mom,
                  scalars_for(L, true, true), sources(L, true), state_viscosity(L), std::ldexp(1.0, -L),
                  second});
      if (has_boundaries_)
        start("lattiflow::rebuild_boundaries", lists[L].cells.extent(0),
              ClearBoundaries<D, FlagView, CellList, MView>{levels_[L].flags, lists[L].cells, lists[L].mom});
      if (L < nlev) moments(lists[L].before, next[L].mom_new);
    }
    for (int L = int(lists.size()) - 2; L >= 0 && !two; --L)
      start("lattiflow::rebuild_mean", lists[L].mean.extent(0) * N,
            MeanOfFine<S, Real, B, MView, Rows<DeviceT, Plan::kMean>>{
                lists[L].mean, lists[L + 1].mom, lists[L].mom, change(L + 1, L)});
    for (int L = 1; L < int(lists.size()) && !two; ++L)
      start("lattiflow::rebuild_refine", lists[L].refine.extent(0) * N,
            FromCoarse<S, Real, B, MView, Rows<DeviceT, Plan::kRefine>>{
                lists[L].refine, lists[L - 1].mom, lists[L].mom, change(L - 1, L)});
    bool outflow = false;
    for (int id = 1; id < next_id_; ++id) outflow = outflow || table_host_(id).type == kBcOutflow;
    std::vector<std::vector<std::array<int, 3>>> coords;
    for (int L = 0; L < nlev; ++L) {
      Level none, &l = next[L], &old = L < old_levels ? levels_[L] : none;
      if (room[L] > 0) l.cur = renew(L, 0, old.old, old.cur);
      if (two) phase_fill(L, moves[L], old, l);
      const auto fill = [&](const auto& f) {  // f: the force on the cells of new blocks
        using Force = std::decay_t<decltype(f)>;
        start("lattiflow::rebuild_blocks", two ? 0 : t[L].nblocks * N,
              FillBlocks<S, Real, B, FView, MView, Rows<DeviceT, 2>, Force>{
                  lists[L].blocks, old.cur, l.cur, lists[L].mom, Real(1.0 / tau_at(L)), general, model(L), f});
        start("lattiflow::rebuild_new_records", two ? 0 : l.mom_cells.extent(0),
              FillRecords<D, B, CellList, MView, Rows<DeviceT, 2>, Force>{lists[L].blocks, l.mom_cells,
                                                                               lists[L].mom, l.mom_new, f});
      };
      if (forced)
        fill(force(L));
      else
        fill(NoLevelForce{});
      if (outflow)
        start("lattiflow::rebuild_outflow", t[L].nblocks * N,
              FillOutflow<S, Real, B, FView, FlagView, TableView, NbrView, Rows<DeviceT, 2>>{
                  lists[L].blocks, old.cur, l.cur, l.flags, table_, old.nbr, l.nbr});
      if (room[L] > 0) l.old = renew(L, 1, old.cur, l.cur);
      if (ids)  // l.old may be the memory of old.cur, which is not read any more
        start("lattiflow::rebuild_same_boundaries", t[L].nblocks * N,
              CopyBoundaries<S, B, FView, FlagView>{l.flags, l.cur, l.old});
      if (l.links.row.data() != nullptr)
        start("lattiflow::rebuild_links", index_t(t[L].nblocks) * Shape::cells,
              KeepRows<RowView, Rows<DeviceT, 2>>{lists[L].blocks, old.links.row, l.links.row});
      if (l.bc_u.data() != nullptr) {
        start("lattiflow::rebuild_profiles", index_t(t[L].nblocks) * Shape::cells,
              KeepProfiles<FView, Rows<DeviceT, 2>>{lists[L].blocks, old.bc_u, l.bc_u});
        start("lattiflow::rebuild_new_profiles", inlet[L].size(),
              SetProfiles<FView, Rows<DeviceT, 2>, Velocities>{lists[L].inlet, lists[L].speed, l.bc_u});
      }
      for (const auto& b : plan.levels[L].blocks) ++(b[0] >= 0 ? rep.kept : rep.made);
      l.nblocks = t[L].nblocks;
      l.coords = t[L].coords;
      l.fluid = t[L].fluid;
      l.omega = Real(1.0 / tau(L));
      coords.push_back(l.coords);
    }
    Kokkos::fence();
    rep.transfer = lap();
    levels_.swap(next);
    next.clear();
    kept_ = std::move(kept);
    has_boundaries_ = ids;
    for (Level& l : levels_) {
      if (has_boundaries_ && kOnCpu<Exec>) find_near(l);
      if constexpr (kOnCpu<Exec>) sort_records(l);
    }
    ibm_.built(coords, nb_);
    out_.clear();  // the buffers of device_density() etc.
    set_at_ = time_step_;
    rep.arrays += lap();
  }
  return rep;
}

}  // namespace lattiflow::detail

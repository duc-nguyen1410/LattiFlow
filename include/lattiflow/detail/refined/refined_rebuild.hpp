// New blocks during a run: RefinedKokkosSolver::rebuild(): the flow with every collision model, a
// uniform body force or one per cell, a sponge layer (drag, rotation) or a Brinkman field, and
// scalars of the lattice and of the finite-volume schemes (buoyancy, source terms); walls, inlets,
// outlets and bodies at rest (docs/algorithms/refined_follow.md).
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
//
// A scalar of a lattice scheme moves in the same way. Beside the moments of the flow each cell
// has, per scalar, C as scalar() shows it and N = J - m rho u: the part beyond the equilibrium of
// the flux J = sum_i c_i h_i before the last collision (m = sum_i h_i there, rho u the momentum of
// that collision). Steps 3 and 4 take the mean and the slopes of both, so the sum of C stays, and
// multiply N by tau_t dx_t / (tau_s dx_s) of the scalar: N = -tau c_s^2 dC/dx per cell of a level.
// Step 5 (FillScalars) makes the populations after the collision,
//   h*_i = w_i [ Ce (1 + c_i . rho u / c_s^2) + (1 - omega) c_i . N / c_s^2 ],
// Ce = C, or C + Q/2 with the source Q of the new cell (scalar.hpp), and the record (C, N + C rho u).
// With buoyancy the force of a cell follows from its scalars (LevelForce): the force that
// velocity() takes out of the populations. Its C is that of the present time, while the last
// collision used the C of the step before: hence the momentum of the outputs, not the first
// moment plus half a force.
//
// A scalar of a finite-volume scheme (refined_weno.hpp) keeps the sum of rho C, with the density
// of the populations. Its two columns are rho C and C. Step 3 takes the mean of rho C, step 4 its
// slopes, and C is that over the density of the new cell, so the sum stays and a uniform C stays
// uniform. The slopes are limited, whatever the scheme: the 2^D fine cells of a coarse cell move
// towards its value by one factor, until all lie between the smallest and the largest value of
// the coarse cell and its neighbours. So new blocks give no cell a value beyond those around it,
// and bounds that the scheme keeps are kept. Where the coarse cell has no neighbour on one side (a
// wall), a scheme that keeps bounds (limited face values, or set_bounds()) takes the values that
// are there; the others take the value that continues the line from the other side, so that a
// linear profile stays linear up to the wall (layers at rest stay at rest). The tables of the
// finite volumes are built anew and the values of the step before are gone, as after
// set_scalar(): the first step after new blocks takes the fine cells beside a coarser level at
// the old time. Their buoyancy is a force per cell (Level::force): the blocks that stay keep the
// one of their last step, new blocks get b (C - C_ref) of their new values.
//
// What the user gave per cell (the force of set_body_force_field(), the rate and the targets of a
// sponge layer, a Brinkman field, the source of a scalar) is no part of the state: the blocks that
// stay keep their values, and the function that was given is evaluated at the cells of the new
// blocks, as build() does (KeepField). A force per cell is part of F above. A sponge layer adds a
// force that depends on the velocity, -sig W rho (u - u_t) (forcing.hpp): velocity() takes it out
// of the populations, so step 5 puts it in with the momentum, the rate and the target of the new
// cell; the records do not hold it (refined_moments.hpp).
#pragma once

#include "lattiflow/detail/refined/refined_ice_follow.hpp"
#include "lattiflow/detail/refined/refined_impl.hpp"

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
template <int D, int B, class Real, class CellList, class Blocks>
struct AllCells {
  using Shape = BlockShape<D, B, Real>;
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
  int nu_at = -1;           // with a viscosity per cell: its column in m, in units of level 0,
  Real up_s = 1, up_t = 1;  // and 2^s, 2^t; lam_s, lam_t then before bounded_lambda()
  // Returns the eddy viscosity of level s (0 without LES).
  KOKKOS_FUNCTION Real operator()(Real* m) const {
    const Real none[3] = {0, 0, 0};  // no force
    Real sp = scale, sm = scale, nu = 0;
    if (nu_at >= 0) {
      const Real ts = Real(3) * m[nu_at] * up_s + Real(0.5), tt = Real(3) * m[nu_at] * up_t + Real(0.5);
      neq_scales<S>(model, m, none, ts, tt, r, bounded_lambda(lam_s, ts), bounded_lambda(lam_t, tt), sp, sm);
    } else if (general) {
      nu = neq_scales<S>(model, m, none, tau_s, tau_t, r, lam_s, lam_t, sp, sm);
    }
    change_level<S::dim>(sp, sm, m);
    return nu;
  }
};

// The scalars beside the moments of the flow: per scalar C and N (see the head of this file), in
// the columns of the records (kScalarMoments). NoScalarColumns: none, the kernels of a flow alone.
struct NoScalarColumns {
  static constexpr bool kOn = false;
  template <int D>
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int count() {
    return kMoments<D>;
  }
};
template <class Real>
struct ScalarColumns {
  static constexpr bool kOn = true;
  int n = 0;                                              // scalars
  Real tau_s[kMaxScalars] = {}, tau_t[kMaxScalars] = {};  // of each on the level it comes from and goes to
  Real per_nu[kMaxScalars] = {};                          // eddy diffusivity per eddy viscosity (eddy_diffusivity.hpp)
  Real r = 1;                                             // dx_t / dx_s
  bool fv[kMaxScalars] = {};                              // finite volumes: the columns rho C and C
  bool strict[kMaxScalars] = {};                          // and no value beyond those that are there
  int extra = 0;  // columns behind them: with a viscosity per cell, that and the shear rate (level 0)
  template <int D>
  KOKKOS_FORCEINLINE_FUNCTION int count() const {
    return kMoments<D> + n * kScalarMoments<D> + extra;
  }
  // N in units of the other level, for the same gradient of C. nu: eddy viscosity of level s; it is
  // r nu on level t (neq_scales()).
  template <int D>
  KOKKOS_FORCEINLINE_FUNCTION void change(Real nu, Real* m) const {
    for (int s = 0; s < n; ++s) {
      if (fv[s]) continue;
      const Real e = per_nu[s] * nu, k = r * (tau_t[s] + r * e) / (tau_s[s] + e);
      for (int a = 0; a < D; ++a) m[kMoments<D> + s * kScalarMoments<D> + 1 + a] *= k;
    }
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

// The moments of the cells that new blocks are made from, in the form that moves. With a force
// (`forced`): those of a cell without force, with the momentum that velocity() shows, from the
// populations after the collision. The scalars: C as scalar() shows it, and N; of the finite
// volumes rho C and C.
template <class S, class Real, class FView, class FlagView, class TableView, class CellList, class MView,
          class ScalarsT, class Src>
struct MomentumShown {
  static constexpr int D = S::dim;
  using SS = ScalarLattice<S>;
  FView g;  // after the last collision
  FlagView flags;
  TableView table;
  CellList cells;  // of the rows of mom
  MView mom;
  ScalarsT sc;  // the force of that collision, as the outputs take it; h_in: the scalars after it
  Src src;
  double nu, lev;  // viscosity and 2^-L of the level
  Real second;     // 0 with ForceTerm::FirstOrder
  bool forced = true;
  KOKKOS_FUNCTION void operator()(const index_t k) const {
    const int p = cells(k, 0), b = cells(k, 1);
    if (is_boundary(flags(p, b))) return;
    Real rc[3] = {0, 0, 0};  // rho u of the last collision
    for (int a = 0; a < D; ++a) rc[a] = mom(k, 1 + a);
    if (forced) {
      double rho = 0, after[3] = {0, 0, 0}, u[3] = {0, 0, 0};
      for (int i = 0; i < S::Q; ++i) {
        const double gi = double(g(p, i, b));
        rho += gi;
        after[0] += gi * S::cx(i);
        after[1] += gi * S::cy(i);
        after[2] += gi * S::cz(i);
      }
      block_cell_values<S, ScalarLattice<S>>(g, g, flags, table, sc, sc.buoy.f0[0], sc.buoy.f0[1],
                                             sc.buoy.f0[2], nu, lev, 1, p, b, u, NoIbmField{}, src);
      Real m[kMoments<D>], ru[3] = {0, 0, 0}, d[3] = {0, 0, 0};
      for (int j = 0; j < kMoments<D>; ++j) m[j] = mom(k, j);
      for (int a = 0; a < D; ++a) {
        ru[a] = Real(rho * u[a]);
        d[a] = ru[a] - m[1 + a];
        rc[a] = Real(0.5) * (m[1 + a] + Real(after[a]));  // the force of the collision moved j by all of it
      }
      move_first_moment<D>(ru, d, second, m);
      for (int a = 0; a < D; ++a) m[1 + a] = ru[a];
      for (int j = 1; j < kMoments<D>; ++j) mom(k, j) = m[j];
    }
    for (int s = 0; s < sc.n; ++s) {
      const int at = kMoments<D> + s * kScalarMoments<D>;
      if (sc.h_in[s].data() == nullptr) {  // finite volumes (refined_weno.hpp): rho C and C
        const Real value = sc.c[s](p, b);
        mom(k, at) = mom(k, 0) * value;
        mom(k, at + 1) = value;
        for (int a = 1; a < D; ++a) mom(k, at + 1 + a) = 0;
        continue;
      }
      const Real sum = mom(k, at);  // m = sum_i h_i before the collision
      double c = 0;                 // as block_cell_values()
      if (src.scalar.on[s])
        c = double(sc.c[s](p, b));
      else
        for (int i = 0; i < SS::Q; ++i) c += double(sc.h_in[s](p, i, b));
      mom(k, at) = Real(c);
      for (int a = 0; a < D; ++a) mom(k, at + 1 + a) -= (sum - sc.ref[s]) * rc[a];
    }
  }
};

// The force of the last step on the cells of one level, in its units: what FillBlocks and
// FillRecords give the cells of new blocks. NoLevelForce: none, the kernels of a flow without it.
struct NoLevelForce {
  static constexpr bool kOn = false;
};
template <class Real, class Src>
struct LevelForce {
  static constexpr bool kOn = true;
  Buoyancy<Real> model;  // of level 0: the uniform force, and the buoyancy of the lattice scalars
  Real lev = 1;          // 2^-L
  Real second = 1;       // 0 with ForceTerm::FirstOrder
  // The buoyancy of the finite-volume scalars, b (C - C_ref): of the first `finite` scalars (b = 0
  // for the others).
  int finite = 0;
  Real fb[kMaxScalars][3] = {}, fref[kMaxScalars] = {};
  // The force per cell that was given and the sponge layer, on the new blocks of the level.
  Src src = {};
  // The force on the cell (p, b) of row `row` of the moments, from its scalars (ScalarColumns),
  // without the sponge.
  template <int D, class MView>
  KOKKOS_FORCEINLINE_FUNCTION void at(const MView& mom, index_t row, int p, int b, Real* f) const {
    for (int a = 0; a < 3; ++a) f[a] = model.f0[a];
    for (int s = 0; s < model.n; ++s) {
      const Real c = mom(row, kMoments<D> + s * kScalarMoments<D>);
      for (int a = 0; a < 3; ++a) f[a] += model.b[s][a] * c;
    }
    for (int s = 0; s < finite; ++s) {
      const Real c = mom(row, kMoments<D> + s * kScalarMoments<D> + 1) - fref[s];
      for (int a = 0; a < 3; ++a) f[a] += fb[s][a] * c;
    }
    for (int a = 0; a < 3; ++a) f[a] *= lev;
    src.sponge.add_field(p, b, 0, f[0], f[1], f[2]);
  }
  // The same with the sponge, for the momentum rho u of the row.
  template <int D, class MView>
  KOKKOS_FORCEINLINE_FUNCTION void all(const MView& mom, index_t row, int p, int b, Real* f) const {
    at<D>(mom, row, p, b, f);
    const SpongeCell<Real> sp = src.cell_all(p, b);  // with the rotation per plane, if there is one
    const Real sig = sp.sig;
    if (!(sig > Real(0))) return;
    Real q[3], wq[3];
    for (int a = 0; a < 3; ++a) q[a] = (a < D ? mom(row, 1 + a) : Real(0)) - mom(row, 0) * sp.ut[a];
    drag_matrix(sp.w, q, wq);
    for (int a = 0; a < 3; ++a) f[a] -= sig * wq[a];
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
template <class S, class Real, int B, class MView, class List, class Sc = NoScalarColumns>
struct MeanOfFine {
  static constexpr int D = S::dim;
  using Shape = BlockShape<D, B, Real>;
  static constexpr int N = Shape::interior, H = B / 2;
  static constexpr int KM = Sc::kOn ? kRecord<D> + 2 : kMoments<D>;
  List list;  // TransferPlan::Level::mean
  MView fine, out;
  LevelChange<S, Real> change;
  Sc sc = {};
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int k = idx / N, r = idx - index_t(k) * N;
    int x, y, z;
    Shape::coords(r, x, y, z);
    const index_t f = index_t(list(k, 1 + x / H + 2 * (y / H) + 4 * (z / H))) * N +  // the first of them
                      2 * (x % H + B * (y % H + B * (z % H)));
    const index_t to = index_t(list(k, 0)) * N + r;
    const int nm = sc.template count<D>();
    Real m[KM];
    for (int j = 0; j < nm; ++j) {
      Real sum = 0;
      for (int c = 0; c < (1 << D); ++c) sum += fine(f + (c & 1) + B * (((c >> 1) & 1) + B * (c >> 2)), j);
      m[j] = Real(1.0 / (1 << D)) * sum;
    }
    if (m[0] != Real(0)) {
      [[maybe_unused]] const Real nu = change(m);
      if constexpr (Sc::kOn) {
        sc.template change<D>(nu, m);
        for (int s = 0; s < sc.n; ++s) {  // finite volumes: C from the mean of rho C, within the fine values
          if (!sc.fv[s]) continue;
          const int at = kMoments<D> + s * kScalarMoments<D>;
          Real lo = fine(f, at + 1), hi = lo;
          for (int c = 1; c < (1 << D); ++c) {
            const Real v = fine(f + (c & 1) + B * (((c >> 1) & 1) + B * (c >> 2)), at + 1);
            lo = v < lo ? v : lo;
            hi = v > hi ? v : hi;
          }
          const Real value = m[at] / m[0];
          m[at + 1] = value < lo ? lo : value > hi ? hi : value;
        }
      }
    }
    for (int j = 0; j < nm; ++j) out(to, j) = m[j];
  }
};

// The moments of finer blocks: those of the coarse cell plus slope times offset (+-1/4), the
// slope from its neighbours on both sides, or from one side where the other has none.
template <class S, class Real, int B, class MView, class List, class Sc = NoScalarColumns>
struct FromCoarse {
  static constexpr int D = S::dim;
  using Shape = BlockShape<D, B, Real>;
  static constexpr int N = Shape::interior;
  static constexpr int KM = Sc::kOn ? kRecord<D> + 2 : kMoments<D>;
  List list;  // TransferPlan::Level::refine
  MView coarse, out;
  LevelChange<S, Real> change;
  Sc sc = {};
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
    const int nm = sc.template count<D>();
    Real m[KM];
    for (int j = 0; j < nm; ++j) {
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
    if (boundary) {
      for (int j = 0; j < nm; ++j) m[j] = 0;
    } else {
      [[maybe_unused]] const Real nu = change(m);
      if constexpr (Sc::kOn) {
        sc.template change<D>(nu, m);
        const auto quarter = [&](int j, int d) {  // a quarter of the slope of moment j along axis d
          const index_t lo = side[2 * d], hi = side[2 * d + 1];
          const Real v = coarse(own, j);
          return Real(0.25) * (lo >= 0 && hi >= 0 ? Real(0.5) * (coarse(hi, j) - coarse(lo, j))
                               : hi >= 0          ? coarse(hi, j) - v
                               : lo >= 0          ? v - coarse(lo, j)
                                                  : Real(0));
        };
        for (int s = 0; s < sc.n; ++s) {  // finite volumes: C from rho C (see the head of this file)
          if (!sc.fv[s]) continue;
          const int at = kMoments<D> + s * kScalarMoments<D>;
          const Real r0 = coarse(own, 0), q0 = coarse(own, at), cc = coarse(own, at + 1);
          Real value = m[at] / m[0];
          Real lo = cc, hi = cc, qr[3] = {0, 0, 0}, qq[3] = {0, 0, 0}, share = 1;
          for (int d = 0; d < D; ++d) {
            qr[d] = quarter(0, d);
            qq[d] = quarter(at, d);
            for (int e = 0; e < 2; ++e) {
              const index_t here = side[2 * d + e], across = side[2 * d + 1 - e];
              if (here < 0 && (sc.strict[s] || across < 0)) continue;
              const Real v = here >= 0 ? coarse(here, at + 1) : Real(2) * cc - coarse(across, at + 1);
              lo = v < lo ? v : lo;
              hi = v > hi ? v : hi;
            }
          }
          for (int child = 0; child < (1 << D); ++child) {  // the 2^D cells of the coarse cell
            Real rho = r0, q = q0;
            for (int d = 0; d < D; ++d) {
              rho += (child >> d) & 1 ? qr[d] : -qr[d];
              q += (child >> d) & 1 ? qq[d] : -qq[d];
            }
            const Real v = q / rho;
            const Real most = v > hi ? (hi - cc) / (v - cc) : v < lo ? (lo - cc) / (v - cc) : Real(1);
            share = most < share ? most : share;
          }
          if (share < Real(1)) {
            value = cc + share * (value - cc);
            value = value < lo ? lo : value > hi ? hi : value;  // round-off
          }
          m[at] = m[0] * value;
          m[at + 1] = value;
        }
      }
    }
    for (int j = 0; j < nm; ++j) out(to, j) = m[j];
  }
};

// The populations of the new blocks: copied from the old block, or from the moments.
template <class S, class Real, int B, class FView, class MView, class List, class Force = NoLevelForce>
struct FillBlocks {
  using Shape = BlockShape<S::dim, B, Real>;
  List blocks;  // TransferPlan::Level::blocks
  FView from, to;
  MView mom;
  Real omega;
  bool general;  // TRT, MRT, LES
  CollisionModel<Real> model;
  Force force = {};
  int nu_at = -1;  // as in LevelChange
  Real up = 1;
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
    Real omega = this->omega;
    CollisionModel<Real> model = this->model;
    if (nu_at >= 0) {
      const Real tau = Real(3) * mom(row, nu_at) * up + Real(0.5);
      omega = Real(1) / tau;
      model.lambda = bounded_lambda(model.lambda, tau);
    }
    if constexpr (Force::kOn) {  // the moments are those of a cell without force, the cell has one
      Real ft[3];
      force.template all<S::dim>(mom, row, p, b, ft);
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
// j = rho u - F_L / 2. Of a lattice scalar: C and the flux J = N + (C - C_ref) rho u.
struct RecordScalars {
  int n = 0;
  bool lattice[kMaxScalars] = {};
  double ref[kMaxScalars] = {};
};
template <int D, int B, class CellList, class MView, class List, class Force = NoLevelForce>
struct FillRecords {
  using Real = typename MView::non_const_value_type;
  using Shape = BlockShape<D, B, Real>;
  List blocks;
  CellList cells;
  MView mom, out;
  Force force = {};
  RecordScalars sc = {};
  KOKKOS_FUNCTION void operator()(const index_t k) const {
    const int p = cells(k, 0), slot = blocks(cells(k, 1), 1);
    if (slot < 0) return;
    int x, y, z;
    Shape::place(p, x, y, z);
    const index_t row = index_t(slot) * Shape::interior + x + B * (y + B * z);
    if constexpr (Force::kOn) {
      Real m[kMoments<D>], f[3];
      for (int j = 0; j < kMoments<D>; ++j) m[j] = mom(row, j);
      if (m[0] != Real(0)) {
        force.template at<D>(mom, row, p, cells(k, 1), f);
        const Real ru[3] = {m[1], m[2], D == 3 ? m[3] : Real(0)};
        const Real d[3] = {Real(-0.5) * f[0], Real(-0.5) * f[1], Real(-0.5) * f[2]};
        move_first_moment<D>(ru, d, force.second, m);
      }
      for (int j = 0; j < kMoments<D>; ++j) out(k, j) = m[j];
    } else {
      for (int j = 0; j < kMoments<D>; ++j) out(k, j) = mom(row, j);  // never read in boundary cells
    }
    for (int s = 0; s < sc.n; ++s) {
      if (!sc.lattice[s]) continue;
      const int at = kMoments<D> + s * kScalarMoments<D>;
      out(k, at) = mom(row, at);
      const auto c = mom(row, at) - typename MView::non_const_value_type(sc.ref[s]);
      for (int a = 0; a < D; ++a) out(k, at + 1 + a) = mom(row, at + 1 + a) + c * mom(row, 1 + a);
    }
  }
};

// A lattice scalar in the new blocks: its populations after the collision and its value per cell,
// copied from the old block or made from the moments (see the head of this file; the rule of
// HaloFill::rebuild_scalars()).
template <class S, class Real, int B, class FView, class CView, class MView, class List, class Src,
          class React>
struct FillScalars {
  using Shape = BlockShape<S::dim, B, Real>;
  using SS = ScalarLattice<S>;
  List blocks;  // TransferPlan::Level::blocks
  MView mom;
  int s;  // the scalar
  FView from, to;
  CView c_from, c_to;
  Real omega;  // of the scalar on the new level
  Src src;     // its source there
  // With an eddy diffusivity (per_nu > 0): the model, tau and Lambda of the flow on the new level.
  Real per_nu;
  CollisionModel<Real> model;
  Real tau;
  React react;  // the reactions on the new level
  Real ref;     // reference value (scalar_feq())
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    constexpr int K = kMoments<S::dim>;
    constexpr Real inv_cs2 = Real(1.0 / SS::cs2);
    const int b = idx / Shape::interior, r = idx - index_t(b) * Shape::interior, old = blocks(b, 0);
    int x, y, z;
    Shape::coords(r, x, y, z);
    const int p = Shape::index(x, y, z);
    if (old >= 0) {
      for (int i = 0; i < SS::Q; ++i) to(p, i, b) = from(p, i, old);
      c_to(p, b) = c_from(p, old);
      return;
    }
    const index_t row = index_t(blocks(b, 1)) * Shape::interior + r;
    if (mom(row, 0) == Real(0)) {  // a boundary cell: never read
      for (int i = 0; i < SS::Q; ++i) to(p, i, b) = 0;
      c_to(p, b) = 0;
      return;
    }
    const int at = K + s * kScalarMoments<S::dim>;
    const Real c = mom(row, at);
    Real ru[3] = {0, 0, 0}, n[3] = {0, 0, 0}, om = omega;
    for (int a = 0; a < S::dim; ++a) {
      ru[a] = mom(row, 1 + a);
      n[a] = mom(row, at + 1 + a);
    }
    if (per_nu > Real(0)) {  // the local rate, as scalar_rate() in the step
      const Real none[3] = {0, 0, 0};
      Real m[K], sp, sm;
      for (int j = 0; j < K; ++j) m[j] = mom(row, j);
      const Real nu = neq_scales<S>(model, m, none, tau, tau, Real(1), model.lambda, model.lambda, sp, sm);
      om = om / (Real(1) + om * per_nu * nu);
    }
    Real ce = c;  // with a source the populations hold C + Q/2
    if (src.scalar.on[s]) ce += Real(0.5) * src.scalar.source(s, p, b, 0, ru[0], ru[1], ru[2], c);
    ce += Real(0.5) * react.rate(s, p, b, [&](int o) { return mom(row, K + o * kScalarMoments<S::dim>); });
    const Real kn = Real(1) - om;
    for (int i = 0; i < SS::Q; ++i) {
      const Real cx = Real(SS::cx(i)), cy = Real(SS::cy(i)), cz = Real(SS::cz(i));
      const Real cru = cx * ru[0] + cy * ru[1] + cz * ru[2];
      const Real cn = cx * n[0] + cy * n[1] + cz * n[2];
      to(p, i, b) = Real(SS::w(i)) * (ce + (ce - ref) * inv_cs2 * cru + kn * inv_cs2 * cn);
    }
    c_to(p, b) = c;
  }
};

// A finite-volume scalar in the new blocks: its value per cell, copied from the old block or from
// its column of the moments.
template <int D, int B, class CView, class MView, class List>
struct FillValues {
  using Shape = BlockShape<D, B, typename CView::non_const_value_type>;
  List blocks;  // TransferPlan::Level::blocks
  MView mom;
  int column;
  CView from, to;
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Shape::interior, r = idx - index_t(b) * Shape::interior, old = blocks(b, 0);
    int x, y, z;
    Shape::coords(r, x, y, z);
    const int p = Shape::index(x, y, z);
    to(p, b) = old >= 0 ? from(p, old) : mom(index_t(blocks(b, 1)) * Shape::interior + r, column);
  }
};

// The relaxation rate and the shear rate of a viscosity per cell in the new blocks: copied from the old
// block, or from the columns `at` and `at` + 1 of the moments.
template <int D, int B, class CView, class MView, class List>
struct FillViscosity {
  using Real = typename CView::non_const_value_type;
  using Shape = BlockShape<D, B, Real>;
  List blocks;  // TransferPlan::Level::blocks
  CView rate_from, shear_from, rate, shear;
  MView mom;
  int at;
  Real up;  // 2^L
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Shape::interior, r = idx - index_t(b) * Shape::interior, old = blocks(b, 0);
    int x, y, z;
    Shape::coords(r, x, y, z);
    const int p = Shape::index(x, y, z);
    const index_t row = old >= 0 ? 0 : index_t(blocks(b, 1)) * Shape::interior + r;
    rate(p, b) = old >= 0 ? rate_from(p, old) : Real(1) / (Real(3) * mom(row, at) * up + Real(0.5));
    if (shear.data() != nullptr) shear(p, b) = old >= 0 ? shear_from(p, old) : mom(row, at + 1) / up;
  }
};

// A value per cell of the blocks that stay (the force of their last step); the others keep what
// `to` holds.
template <class CView, class List>
struct KeepBlocks {
  List blocks;
  CView from, to;
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int cells = int(to.extent(0)), b = idx / cells, p = idx - index_t(b) * cells;
    if (blocks(b, 0) >= 0) to(p, b) = from(p, blocks(b, 0));
  }
};

// The largest value of an array (cell, block).
template <class CView>
struct LargestValue {
  CView values;
  KOKKOS_FUNCTION void operator()(const index_t idx, double& most) const {
    const int cells = int(values.extent(0));
    const double v = double(values(idx % cells, idx / cells));
    if (v > most) most = v;
  }
};

// A value per cell that the user gave as a function (the source of a scalar, a force, the rate and
// the targets of a sponge layer): of the blocks that stay, then the function at the cells of the
// new ones (evaluated on the host).
template <class CView, class List, class Places>
struct KeepField {
  List blocks;
  Places place;  // per block: its number among those that were not there
  CView from, values, to;
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int cells = int(to.extent(0)), b = idx / cells, p = idx - index_t(b) * cells;
    to(p, b) = blocks(b, 0) >= 0 ? from(p, blocks(b, 0)) : values(p, place(b));
  }
};

// The populations that an outflow face keeps in its own cells (boundary.hpp), each for the fluid
// cell that reads it: a cell of a block that stays has them already, in this block or in the
// next; in a new block they start from the cell's own ones.
template <class S, class Real, int B, class FView, class FlagView, class TableView, class NbrView,
          class List>
struct FillOutflow {
  using Shape = BlockShape<S::dim, B, Real>;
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
      write_up<S, B, Real>(to, nbr, x, y, z, b, i,
                     old >= 0 ? Real(read_up<S, B, Real>(from, nbr_from, x, y, z, old, i)) : Real(to(p, i, b)));
    }
  }
};

// No step writes the boundary cells, so both population arrays hold the same there.
template <class S, int B, class FView, class FlagView>
struct CopyBoundaries {
  using Shape = BlockShape<S::dim, B, typename FView::non_const_value_type>;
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
template <class S, int B, class Real>
void links_stay(const TransferPlan<S::dim>& plan, const std::vector<LevelTables>& after,
                const std::vector<WallBody>& bodies) {
  constexpr int D = S::dim;
  using Shape = BlockShape<D, B, Real>;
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
  for (const Level& l : levels_)
    if (l.solid.block >= 0)
      throw std::logic_error(std::string("lattiflow::RefinedSolver::") + call +
                             ": build() left out the blocks around the vessel (fluid inside a shape). For new "
                             "blocks during a run give build() Refinement::adaptive");
  const char* no = ibm_.num_bodies() > 0 && call == std::string("rebuild") ? "immersed bodies (IBM)"
                   : !avg_.levels.empty()             ? "time averages (start_averaging)"
                   : ice_.on && call == std::string("rebuild") ? "ice (add_ice; use set_adaptive_refinement)"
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

template <class S, class Exec, class Real, int B>
template <class T>
void RefinedKokkosSolver<S, Exec, Real, B>::new_force(int L, const Level& old, Level& l, const BlockList& blocks,
                                                     const MView& mom) {
  NewBlockForce<S, B, T, CView, MView, BlockList, Places> k;
  k.value = force_value<T>(double(time_step_), int(l.sc.size()));
  k.places = places(l, L);
  k.blocks = blocks;
  k.mom = mom;
  k.flow = force_reads_flow();
  for (int s = 0; s < int(l.sc.size()); ++s)  // finite volumes: C beside rho C
    k.at[s] = kMoments<D> + s * kScalarMoments<D> + (scalars_[s].fv ? 1 : 0);
  for (int a = 0; a < D; ++a) {
    const CView was = (any_fv() ? old.given : old.force).f[a], before = old.prev.f[a], before2 = old.prev2.f[a];
    const CView now("lattiflow::refined_force_formula", Shape::cells, l.nblocks);
    given_force(l).f[a] = k.force[a] = now;
    if (k.flow) {
      l.prev.f[a] = k.prev[a] = CView("lattiflow::refined_force_prev", Shape::cells, l.nblocks);
      l.prev2.f[a] = k.prev2[a] = CView("lattiflow::refined_force_prev", Shape::cells, l.nblocks);
    }
    k.base[a] = l.base.f[a];
    for (int s = 0; s < int(l.sc.size()); ++s) k.b[s][a] = l.sc[s].b[a];
    const Policy cells(0, index_t(Shape::cells) * l.nblocks);
    using Keep = KeepBlocks<CView, BlockList>;
    if (was.data() != nullptr) Kokkos::parallel_for("lattiflow::rebuild_force", cells, Keep{blocks, was, now});
    if (k.flow && before.data() != nullptr) {
      Kokkos::parallel_for("lattiflow::rebuild_force", cells, Keep{blocks, before, k.prev[a]});
      Kokkos::parallel_for("lattiflow::rebuild_force", cells, Keep{blocks, before2, k.prev2[a]});
    }
  }
  Kokkos::parallel_for("lattiflow::rebuild_new_force", Policy(0, index_t(Shape::interior) * l.nblocks), k);
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::halo_force(int L, const BlockList& blocks, const NbrView& was) {
  Level& l = levels_[L];
  if (l.halo.extent(0) == 0) return;
  const bool coarser = L > 0, finer = L + 1 < num_levels();
  for (int a = 0; a < D; ++a)
    for (int back = 0; back < (force_reads_flow() ? 3 : 1); ++back) {
      const auto of = [&](Level& m) { return back == 0 ? given_force(m).f[a] : back == 1 ? m.prev.f[a] : m.prev2.f[a]; };
      Kokkos::parallel_for(
          "lattiflow::rebuild_halo_force", Policy(0, l.halo.extent(0)),
          HaloValue<D, B, CView, HaloView, CellList, BlockList, NbrView>{
              blocks, was, l.halo, coarser ? levels_[L - 1].mom_cells : CellList(), finer ? levels_[L + 1].mom_cells : CellList(),
              coarser ? of(levels_[L - 1]) : CView(), finer ? of(levels_[L + 1]) : CView(), of(l)});
    }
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
  require_countable(t, Shape::cells);
  const int nlev = int(t.size()), old_levels = num_levels();
  rep.changed = nlev != old_levels;
  for (int L = 0; L < nlev && !rep.changed; ++L) rep.changed = t[L].coords != levels_[L].coords;
  rep.leaves = lap();
  if (rep.changed || always) {
    tracer_blocks_known_ = false;
    if (time_step_ <= set_at_)  // Level::old does not hold the step before
      throw std::logic_error("lattiflow::RefinedSolver::rebuild: run at least one step after the "
                             "state was set (start, checkpoint, another rebuild)");

    // A force per cell or a sponge layer that was set after the last step: the populations still
    // hold the ones before, and only one set of them moves with the blocks. Inside run() the start
    // takes the new ones over, but with immersed bodies there is a look at the blocks before the
    // first step (advance_following()). A new force per cell is therefore put aside: the blocks
    // move with the one of the state, and it is given again on the new blocks at the end. A layer
    // is not combined with immersed bodies, so only rebuild() by hand can meet a new one.
    bool layer = on_any_level([](const Level& l) {
      bool differ = l.sponge.sig.data() != l.sponge_state.sig.data() ||
                    l.sponge.rot[0].data() != l.sponge_state.rot[0].data();
      for (int a = 0; a < 3; ++a) differ = differ || l.sponge.utf[a].data() != l.sponge_state.utf[a].data();
      return differ;
    });
    for (int a = 0; a < 6; ++a) layer = layer || sponge_w_[a] != sponge_w_state_[a];
    for (int a = 0; a < 3; ++a) layer = layer || sponge_u_[a] != sponge_u_state_[a];
    if (layer && set_at_ >= 0 && !two_.on)
      throw std::logic_error("lattiflow::RefinedSolver::rebuild: a sponge layer, a drag, a rotation or a "
                             "Brinkman field was set after the last step; run at least one step with "
                             "it before the blocks change");
    bool later = set_at_ >= 0 && !two_.on && on_any_level([](const Level& l) {
      bool differ = false;
      for (int a = 0; a < 3; ++a)
        differ = differ || l.force.f[a].data() != l.force_state.f[a].data() ||
                 l.given.f[a].data() != l.force_given.f[a].data();
      return differ;
    });
    if (later && (has_force_formula() || formula_state_)) {  // a formula: taken over as at the start of run()
      if (has_force_formula() && !force_known_) start_force(double(time_step_));
      start_changed_force();
      mark_state();
      sync_sponge_state();
      later = false;
    }
    const VectorFn force_later = force_fn_;
    if (later) {
      force_fn_ = force_fn_state_;
      for (Level& l : levels_) (any_fv() ? l.given : l.force) = any_fv() ? l.force_given : l.force_state;
    }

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
    make_tables<D, B, Real>(tree, t, [&](int L, const std::vector<std::array<int, 3>>&, int) {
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
      links_stay<S, B, Real>(plan, t, wall_bodies_);
    }
    bool ids = false;  // some cell has one
    for (const LevelTables& l : t) ids = ids || std::count(l.ids.begin(), l.ids.end(), 1) > 0;
    // A porous zone stays on the level it has, like a body: its cells are not made anew from
    // those of another level (their equilibrium has the porosity in it, and a zone must not touch
    // a face between two levels, refined_layout.hpp). The blocks at a porous shape are held by
    // the rule of the bodies (refined.py); other zones need Refinement::near or a box.
    for (int L = 0; L < nlev && next_porous_ > kFirstPorousId && set_at_ >= 0; ++L)
      for (int b = 0; b < t[L].nblocks; ++b) {
        if (!t[L].ids[b] || plan.levels[L].blocks[b][0] >= 0) continue;
        const CellId* f = &t[L].flags[std::size_t(b) * Shape::cells];
        for (int p = 0; p < Shape::cells; ++p)
          if (f[p] >= kFirstPorousId)
            throw std::runtime_error(
                "lattiflow::RefinedSolver: the blocks of porous zone " + std::to_string(int(f[p])) +
                " would change their level during the run. A porous zone stays on the level that it "
                "has at the start: hold its blocks there with refine_near={zone: level} (Refinement::near) "
                "or with a refinement box around the zone");
      }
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
    // The scalars. What the user gave per cell as a function (the source of a scalar) is evaluated
    // at the cells of the blocks that were not there, halo cells too (as cell_centres()).
    const int nsc = int(scalars_.size());
    const bool unused = set_at_ < 0;  // the state is set anew after this (adaptive_start(), load_blocks())
    const bool finite = any_fv();  // scalars of the finite-volume schemes
    std::vector<std::vector<int>> place(nlev);  // per block: its number among those that were not there
    std::vector<int> fresh(nlev, 0);
    for (int L = 0; L < nlev; ++L)
      for (const auto& b : plan.levels[L].blocks) place[L].push_back(b[0] >= 0 ? -1 : fresh[L]++);
    const auto new_cells = [&](int L, std::vector<double>& x, std::vector<double>& y, std::vector<double>& z) {
      const auto n = grid(L);
      const double h = std::ldexp(1.0, -L);
      const std::size_t total = std::size_t(Shape::cells) * fresh[L];
      x.resize(total);
      y.resize(total);
      z.assign(total, 0.0);
      for (int b = 0; b < t[L].nblocks; ++b)
        for (int p = 0; p < Shape::cells && place[L][b] >= 0; ++p) {
          int c[3];
          Shape::place(p, c[0], c[1], c[2]);
          const std::size_t k = std::size_t(place[L][b]) * Shape::cells + p;
          double* to[3] = {&x[k], &y[k], &z[k]};
          for (int d = 0; d < D; ++d) *to[d] = ((t[L].coords[b][d] * kB + c[d] + n[d]) % n[d] + 0.5) * h;
        }
      return total;
    };
    const auto at_new_blocks = [&](int L, const ScalarFn& fn, double scale) {
      std::vector<Real> out;
      if (!fn || fresh[L] == 0) return out;
      std::vector<double> x, y, z;
      const std::size_t total = new_cells(L, x, y, z);
      std::vector<double> v(total);
      fn(total, x.data(), y.data(), z.data(), v.data());
      out.resize(total);
      for (std::size_t k = 0; k < total; ++k) out[k] = Real(v[k] * scale);  // as to_cells()
      return out;
    };
    const auto vector_at_new_blocks = [&](int L, const VectorFn& fn, double scale) {  // 3 values per cell
      std::array<std::vector<Real>, 3> out;
      if (!fn || fresh[L] == 0) return out;
      std::vector<double> x, y, z;
      const std::size_t total = new_cells(L, x, y, z);
      std::vector<double> v(3 * total, 0.0);
      fn(total, x.data(), y.data(), z.data(), v.data());
      for (int a = 0; a < 3; ++a) {
        out[a].resize(total);
        for (std::size_t k = 0; k < total; ++k) out[a][k] = Real(v[3 * k + a] * scale);
      }
      return out;
    };
    std::vector<std::array<std::vector<Real>, kMaxScalars>> source(nlev);
    for (int L = 0; L < nlev; ++L)
      for (int s = 0; s < nsc; ++s) source[L][s] = at_new_blocks(L, scalars_[s].field, std::ldexp(1.0, -L));
    // The force per cell, and the sponge layer (or the Brinkman field): its rate and its targets.
    struct Given {
      std::array<std::vector<Real>, 3> force, velocity;
      std::vector<Real> rate;
      std::array<std::vector<Real>, kMaxScalars> target;
      std::array<std::vector<Real>, 4> rot;  // the rotation per plane: rate and direction
    };
    std::vector<Given> given(nlev);
    const bool formula = has_force_formula();
    bool force_flow = force_reads_flow();
    for (int s = 0; s < nsc; ++s) force_flow = force_flow || force_reads(s);
    const bool with_force = bool(force_fn_), with_rate = bool(sponge_fn_.rate);
    const bool with_velocity = with_rate && bool(sponge_fn_.velocity_field);
    const bool with_rotation = bool(rotation_fn_);
    const auto with_target = [&](int s) {
      return with_rate && s < int(sponge_fn_.scalar_fields.size()) && bool(sponge_fn_.scalar_fields[s]);
    };
    for (int L = 0; L < nlev; ++L) {
      const double lev = std::ldexp(1.0, -L);
      if (with_force) given[L].force = vector_at_new_blocks(L, force_fn_, lev);
      if (with_rate) given[L].rate = at_new_blocks(L, sponge_fn_.rate, lev);
      if (with_rotation && fresh[L] > 0) {  // as set_rotation_profile()
        std::vector<double> x, y, z;
        const std::size_t total = new_cells(L, x, y, z);
        std::vector<double> v(3 * total, 0.0);
        rotation_fn_(total, x.data(), y.data(), z.data(), v.data());
        for (auto& r : given[L].rot) r.resize(total);
        for (std::size_t k = 0; k < total; ++k) {
          double q[4];
          rotation_parts(v.data() + 3 * k, q);
          given[L].rot[0][k] = Real(q[0] * lev);
          for (int a = 1; a < 4; ++a) given[L].rot[a][k] = Real(q[a]);
        }
      }
      if (with_velocity) given[L].velocity = vector_at_new_blocks(L, sponge_fn_.velocity_field, 1.0);
      for (int s = 0; s < nsc; ++s)
        if (with_target(s)) given[L].target[s] = at_new_blocks(L, sponge_fn_.scalar_fields[s], 1.0);
    }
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
    const bool viscous = has_viscosity();
    const int nu_at = kMoments<D> + nsc * kScalarMoments<D>;
    const int columns = nu_at + (viscous ? 2 : 0);  // of the moments that move (ScalarColumns)
    for (const typename Plan::Level& p : plan.levels)
      moments += MView::required_allocation_size(p.slots * N, columns);
    for (int L = 0; L < nlev; ++L) {
      const int n = t[L].nblocks, there = kept.room[L][0].extent(2);
      if (n <= there) continue;
      room[L] = n + n / 4 + 1;
      const int held = std::max(there, L < old_levels ? levels_[L].nblocks : 0);
      for (int array = 0; array < 2; ++array)
        most = std::max(most, used += std::int64_t(FView::required_allocation_size(Shape::cells, S::Q, room[L])) -
                                      std::int64_t(FView::required_allocation_size(Shape::cells, S::Q, held)));
    }
    // The populations of the lattice scalars have their own two arrays per level, with the same turns.
    kept.scalars.resize(std::max(kept.scalars.size(), t.size() * kMaxScalars));
    std::vector<int> scalar_room(std::size_t(nlev) * kMaxScalars, 0);
    for (int L = 0; L < nlev; ++L)
      for (int s = 0; s < nsc; ++s) {
        const int n = t[L].nblocks, there = kept.scalars[L * kMaxScalars + s][0].extent(2);
        if (scalars_[s].fv || n <= there) continue;
        scalar_room[L * kMaxScalars + s] = n + n / 4 + 1;
        const int held = std::max(there, L < old_levels ? levels_[L].nblocks : 0);
        for (int array = 0; array < 2; ++array)
          most = std::max(most, used += std::int64_t(FView::required_allocation_size(Shape::cells, SS::Q,
                                                                                      n + n / 4 + 1)) -
                                        std::int64_t(FView::required_allocation_size(Shape::cells, SS::Q, held)));
      }
    if (moments > kept.work.size()) most += moments + moments / 4;
    if (finite && rep.changed) {  // their arrays are made anew for the new blocks
      int count = 0, bounded = 0;
      bool eddy = false;
      for (const ScalarInfo& s : scalars_) {
        count += s.fv;
        bounded += s.fv && s.bounded();
        eddy = eddy || (s.fv && s.prandtl > 0.0);
      }
      const int finer = int(std::count_if(scalars_.begin(), scalars_.end(), [](const ScalarInfo& s) { return s.finer > 1; }));
      std::int64_t more = 0;
      for (int L = 0; L < nlev; ++L)
        more += std::int64_t(Weno::bytes_per_block(count, bounded, eddy) + finer_bytes(finer)) *
                (t[L].nblocks - (L < old_levels ? levels_[L].nblocks : 0));
      most += std::max<std::int64_t>(more, 0);
    }
    const int last = t.back().nblocks, more = last + last / 4 + 1;
    if (two_.on && last > int(kept.phase.h[0].extent(2)))  // new ones in phase_transfer()
      most += 2 * (FView::required_allocation_size(Shape::cells, phase_values_kept(), more) +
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
      Kokkos::View<int*, DeviceT> place;
      CView source[kMaxScalars];  // (cell, new block): the source of a scalar per cell
      CView force[3], rate, velocity[3], target[kMaxScalars], rot[4];  // the same of struct Given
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
        const auto values = [&](const std::vector<Real>& v) {
          return s.template send<CView>(v, Shape::cells, v.size() / Shape::cells);
        };
        if (nsc > 0 || with_force || with_rate || with_rotation)
          lists[L].place = s.template send<Kokkos::View<int*, DeviceT>>(place[L], place[L].size());
        for (int k = 0; k < nsc; ++k) lists[L].source[k] = values(source[L][k]);
        for (int a = 0; a < 3 && with_force; ++a) lists[L].force[a] = values(given[L].force[a]);
        for (int a = 0; a < 3 && with_velocity; ++a) lists[L].velocity[a] = values(given[L].velocity[a]);
        if (with_rate) lists[L].rate = values(given[L].rate);
        for (int a = 0; a < 4 && with_rotation; ++a) lists[L].rot[a] = values(given[L].rot[a]);
        for (int k = 0; k < nsc; ++k)
          if (with_target(k)) lists[L].target[k] = values(given[L].target[k]);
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
        next[L].sc.resize(nsc);
        for (int k = 0; k < nsc; ++k) {
          next[L].sc[k].c = s.template next<CView>(Shape::cells, n);
          if (scalars_[k].field) next[L].sc[k].q = s.template next<CView>(Shape::cells, n);
          if (with_target(k)) next[L].sc[k].tf = s.template next<CView>(Shape::cells, n);
        }
        // With finite-volume scalars Level::force has their buoyancy too (it is made below).
        for (int a = 0; a < D && with_force; ++a)
          (formula ? next[L].base : finite ? next[L].given : next[L].force).f[a] = s.template next<CView>(Shape::cells, n);
        if (with_rate) next[L].sponge.sig = s.template next<CView>(Shape::cells, n);
        for (int a = 0; a < 3 && with_velocity; ++a) next[L].sponge.utf[a] = s.template next<CView>(Shape::cells, n);
      }
    });
    rep.grown |= kept.records.cut([&](Store<Exec>& s) {
      for (int L = 0; L < nlev; ++L)
        for (MView* m : {&next[L].mom_old, &next[L].mom_new})
          *m = s.template next<MView>(t[L].mom_cells.size() / 2, record_width());
    });
    rep.grown |= kept.work.cut([&](Store<Exec>& s) {
      for (int L = 0; L < int(lists.size()); ++L) {
        lists[L].mom = s.template next<MView>(plan.levels[L].slots * N, columns);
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
    for (int L = 0; L < nlev; ++L)
      for (int s = 0; s < nsc; ++s) {
        rep.grown |= scalar_room[L * kMaxScalars + s] > 0;
        if (scalars_[s].fv || scalar_room[L * kMaxScalars + s] > 0) continue;
        auto& [free, other] = kept.scalars[L * kMaxScalars + s];
        if (L < old_levels && free.data() == levels_[L].sc[s].h.data()) std::swap(free, other);
        next[L].sc[s].h = FView(free.data(), Shape::cells, SS::Q, t[L].nblocks);
        next[L].sc[s].h_old = FView(other.data(), Shape::cells, SS::Q, t[L].nblocks);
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
    const auto renew_scalar = [&](int L, int s, int array, FView& present, const FView& keep) {
      Kokkos::fence();
      present = FView();
      const std::size_t at = std::size_t(L) * kMaxScalars + s;
      for (auto* rooms : {&kept.scalars, &kept_.scalars})
        for (int k = 0; k < 2 && at < rooms->size(); ++k)
          if ((*rooms)[at][k].data() != keep.data()) (*rooms)[at][k] = FView();
      FView& a = kept.scalars[at][array];
      a = FView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::refined_h"), Shape::cells, SS::Q,
                scalar_room[at]);
      return FView(a.data(), Shape::cells, SS::Q, t[L].nblocks);
    };
    tables.copy();
    rep.arrays = lap();

    const bool two = two_.on && set_at_ >= 0;
    // The state belongs to the last step: its tau, not one set since then for the next steps.
    const auto tau_at = [&](int L) { return std::ldexp(state_tau_ - 0.5, L) + 0.5; };
    // And its force: half of it is in the populations (see the head of this file).
    bool forced = (state_force_.n > 0 || fv_state_b_.any) && !two_.on;  // buoyancy
    for (int a = 0; a < 3 && !two_.on; ++a) forced = forced || state_force_.f0[a] != Real(0);
    forced = forced || ((force_field_on() || sponge_on() || rotation_on()) && !two_.on);
    const Real second = Real(forced && first_order() ? 0 : 1);
    const auto force = [&](int L) {  // as scalars_for(L, true, true), also for a level that is new
      LevelForce<Real, SrcT> f{state_force_, Real(std::ldexp(1.0, -L)), second};
      f.finite = fv_state_b_.any ? nsc : 0;
      for (int s = 0; s < f.finite; ++s) {
        f.fref[s] = Real(fv_state_b_.ref[s]);
        for (int a = 0; a < 3; ++a) f.fb[s][a] = Real(fv_state_b_.b[s][a]);
      }
      const Level& l = next[L];  // as sources(L), of the new blocks
      f.src.sponge.sponge = l.sponge.sig.data() != nullptr;
      f.src.sponge.sig = {l.sponge.sig};
      for (int a = 0; a < 6; ++a) f.src.sponge.w[a] = Real(sponge_w_[a]);
      for (int a = 0; a < 3; ++a) {
        f.src.sponge.ut[a] = Real(sponge_u_[a]);
        f.src.sponge.utf[a] = {l.sponge.utf[a]};
        f.src.sponge.ff[a] = {(finite ? l.given : l.force).f[a]};
      }
      if (l.sponge.rot[0].data() != nullptr) {  // as sources(L)
        for (int k = 0; k < 4; ++k) f.src.rot[k] = l.sponge.rot[k];
        for (int a = 0; a < 3; ++a) {
          f.src.sponge.ut[a] = Real(0);
          f.src.sponge.utf[a] = {l.sponge.rut[a]};
        }
      }
      return f;
    };
    // The scalars: their relaxation times on two levels, and what a new block needs of each.
    const auto scalars = [&](int s, int t) {
      ScalarColumns<Real> c;
      c.n = nsc;
      c.extra = viscous ? 2 : 0;
      c.r = Real(std::ldexp(1.0, s - t));
      for (int k = 0; k < nsc; ++k) {
        c.tau_s[k] = Real(tau_s(k, s));
        c.tau_t[k] = Real(tau_s(k, t));
        if (scalars_[k].prandtl > 0.0) c.per_nu[k] = Real(1.0 / (SS::cs2 * scalars_[k].prandtl));
        c.fv[k] = scalars_[k].fv;
        c.strict[k] = scalars_[k].fv && (fv_limited(scalars_[k].scheme) || scalars_[k].bounded());
      }
      return c;
    };
    RecordScalars record_scalars;
    record_scalars.n = nsc;
    for (int s = 0; s < nsc; ++s) {
      record_scalars.lattice[s] = !scalars_[s].fv;
      record_scalars.ref[s] = scalars_[s].reference;
    }
    const bool general = cfg_.collision != Collision::HRR &&
                         (viscous || cfg_.collision != Collision::BGK || cfg_.smagorinsky != 0.0 || second == Real(0));
    const auto model = [&](int L) {
      return CollisionModel<Real>{cfg_.collision, Real(viscous ? cfg_.trt_lambda : double(bounded_lambda(cfg_.trt_lambda, tau_at(L)))),
                                  Real(cfg_.smagorinsky * cfg_.smagorinsky), second};
    };
    const auto change = [&](int s, int t) {
      const double r = std::ldexp(1.0, s - t);
      return LevelChange<S, Real>{general,       model(t),        Real(tau_at(s)), Real(tau_at(t)), Real(r),
                                  model(s).lambda, model(t).lambda, Real(r * tau_at(t) / tau_at(s)),
                                  viscous ? nu_at : -1, Real(std::ldexp(1.0, s)), Real(std::ldexp(1.0, t))};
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
      if (levels_[L].nblocks > 0) porous_jump(L, levels_[L].old, scalars_for(L, false, true), true);
      // before the collision; record: in the form of the records of the step, else as they are
      const auto moments = [&](const CellList& cells, const MView& out, bool record) {
        if (levels_[L].nblocks == 0 || cells.extent(0) == 0) return;
        const CellList own = std::exchange(levels_[L].mom_cells, cells);
        if (viscous) {
          SrcReactT src;
          src.react.omega = levels_[L].rate;
          store_moments(L, levels_[L].old, scalars_for(L, false, true), out, -1,
                        record ? reaction_sources(L, true) : src);
        } else if (record && reactions_on())
          store_moments(L, levels_[L].old, scalars_for(L, false, true), out, -1, reaction_sources(L, true));
        else if (record && planes_on())  // a stress on a free-slip face, a rotation per plane
          store_moments(L, levels_[L].old, scalars_for(L, false, true), out, -1, plane_sources(L, true));
        else if (record && sources_on())
          store_moments(L, levels_[L].old, scalars_for(L, false, true), out, -1, sources(L, true));
        else if (planes_on())  // the stress and the porous zones enter with the streaming: no sources, the same moments
          store_moments(L, levels_[L].old, scalars_for(L, false, true), out, -1, SrcPlanesT{});
        else
          store_moments(L, levels_[L].old, scalars_for(L, false, true), out, -1, NoBlockSources{});
        levels_[L].mom_cells = own;
      };
      start("lattiflow::rebuild_cells", lists[L].cells.extent(0),
            AllCells<D, B, Real, CellList, Kokkos::View<int*, DeviceT>>{lists[L].from, lists[L].cells});
      moments(lists[L].cells, lists[L].mom, false);
      if (forced || nsc > 0)
        start("lattiflow::rebuild_momentum", lists[L].cells.extent(0),
              MomentumShown<S, Real, FView, FlagView, TableView, CellList, MView, ScalarsT, SrcT>{
                  levels_[L].cur, levels_[L].flags, table_, lists[L].cells, lists[L].mom,
                  scalars_for(L, true, true), sources(L, true), state_viscosity(L), std::ldexp(1.0, -L),
                  second, forced});
      if (viscous)
        start("lattiflow::rebuild_viscosity", lists[L].cells.extent(0),
              ViscosityColumns<Real, CView, CellList, MView>{lists[L].cells, levels_[L].rate, levels_[L].shear,
                                                             lists[L].mom, nu_at, Real(std::ldexp(1.0, L))});
      if (has_boundaries_)
        start("lattiflow::rebuild_boundaries", lists[L].cells.extent(0),
              ClearBoundaries<D, FlagView, CellList, MView>{levels_[L].flags, lists[L].cells, lists[L].mom});
      if (L < nlev) moments(lists[L].before, next[L].mom_new, true);
    }
    for (int L = int(lists.size()) - 2; L >= 0 && !two; --L) {
      const index_t n = lists[L].mean.extent(0) * N;
      if (nsc > 0 || viscous)
        start("lattiflow::rebuild_mean", n,
              MeanOfFine<S, Real, B, MView, Rows<DeviceT, Plan::kMean>, ScalarColumns<Real>>{
                  lists[L].mean, lists[L + 1].mom, lists[L].mom, change(L + 1, L), scalars(L + 1, L)});
      else
        start("lattiflow::rebuild_mean", n,
              MeanOfFine<S, Real, B, MView, Rows<DeviceT, Plan::kMean>>{
                  lists[L].mean, lists[L + 1].mom, lists[L].mom, change(L + 1, L)});
    }
    for (int L = 1; L < int(lists.size()) && !two; ++L) {
      const index_t n = lists[L].refine.extent(0) * N;
      if (nsc > 0 || viscous)
        start("lattiflow::rebuild_refine", n,
              FromCoarse<S, Real, B, MView, Rows<DeviceT, Plan::kRefine>, ScalarColumns<Real>>{
                  lists[L].refine, lists[L - 1].mom, lists[L].mom, change(L - 1, L), scalars(L - 1, L)});
      else
        start("lattiflow::rebuild_refine", n,
              FromCoarse<S, Real, B, MView, Rows<DeviceT, Plan::kRefine>>{
                  lists[L].refine, lists[L - 1].mom, lists[L].mom, change(L - 1, L)});
    }
    std::vector<IceRows> ice;
    if (ice_.on) ice = ice_transfer(moves, next);
    bool outflow = false;
    for (int id = 1; id < next_id_; ++id) outflow = outflow || table_host_(id).type == kBcOutflow;
    std::vector<std::vector<std::array<int, 3>>> coords;
    for (int L = 0; L < nlev; ++L) {
      Level none, &l = next[L], &old = L < old_levels ? levels_[L] : none;
      if (room[L] > 0) l.cur = renew(L, 0, old.old, old.cur);
      if (two) phase_fill(L, moves[L], old, l);
      const auto keep = [&](const CView& was, const CView& values, const CView& now) {
        if (now.data() != nullptr)
          start("lattiflow::rebuild_given", index_t(t[L].nblocks) * Shape::cells,
                KeepField<CView, Rows<DeviceT, 2>, Kokkos::View<int*, DeviceT>>{
                    lists[L].blocks, lists[L].place, was, values, now});
      };
      for (int a = 0; a < 3; ++a) {
        keep((formula ? old.base : finite ? old.given : old.force).f[a], lists[L].force[a],
             (formula ? l.base : finite ? l.given : l.force).f[a]);
        keep(old.sponge.utf[a], lists[L].velocity[a], l.sponge.utf[a]);
      }
      l.nblocks = t[L].nblocks;
      l.coords = t[L].coords;
      for (int k = 0; k < nsc && !two; ++k) {
        if (!scalars_[k].buoyancy) continue;
        const auto values = vector_at_new_blocks(L, scalars_[k].buoyancy, 1.0);
        for (int a = 0; a < D; ++a) {
          using Host = Kokkos::View<const Real**, Kokkos::LayoutLeft, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
          CView here("lattiflow::refined_buoyancy_new", Shape::cells, values[a].size() / Shape::cells);
          if (!values[a].empty()) Kokkos::deep_copy(here, Host(values[a].data(), here.extent(0), here.extent(1)));
          l.sc[k].b[a] = CView("lattiflow::refined_buoyancy", Shape::cells, l.nblocks);
          keep(k < int(old.sc.size()) ? old.sc[k].b[a] : CView(), here, l.sc[k].b[a]);
        }
      }
      if (formula && !two) {
        if (formula_has(force_formula_, Formula::Time, Formula::Time))
          new_force<double>(L, old, l, lists[L].blocks, lists[L].mom);
        else
          new_force<Real>(L, old, l, lists[L].blocks, lists[L].mom);
      }
      keep(old.sponge.sig, lists[L].rate, l.sponge.sig);
      for (int a = 0; a < 4 && with_rotation; ++a) {  // not from the store: made new at each change
        l.sponge.rot[a] = CView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::refined_rotation"),
                                Shape::cells, t[L].nblocks);
        keep(old.sponge.rot[a], lists[L].rot[a], l.sponge.rot[a]);
      }
      rotation_target(l);
      l.sponge_state = l.sponge;
      l.force_state = l.force;
      l.force_given = l.given_state = l.given;
      const auto fill = [&](const auto& f) {  // f: the force on the cells of new blocks
        using Force = std::decay_t<decltype(f)>;
        start("lattiflow::rebuild_blocks", two ? 0 : t[L].nblocks * N,
              FillBlocks<S, Real, B, FView, MView, Rows<DeviceT, 2>, Force>{
                  lists[L].blocks, old.cur, l.cur, lists[L].mom, Real(1.0 / tau_at(L)), general, model(L), f,
                  viscous ? nu_at : -1, Real(std::ldexp(1.0, L))});
        start("lattiflow::rebuild_new_records", two ? 0 : l.mom_cells.extent(0),
              FillRecords<D, B, CellList, MView, Rows<DeviceT, 2>, Force>{
                  lists[L].blocks, l.mom_cells, lists[L].mom, l.mom_new, f, record_scalars});
      };
      if (viscous) {
        l.rate = CView("lattiflow::viscosity_rate", Shape::cells, l.nblocks);
        if (levels_[0].shear.data() != nullptr) l.shear = CView("lattiflow::shear_rate", Shape::cells, l.nblocks);
        start("lattiflow::rebuild_viscosity", t[L].nblocks * N,
              FillViscosity<D, B, CView, MView, Rows<DeviceT, 2>>{lists[L].blocks, old.rate, old.shear, l.rate, l.shear,
                                                                  lists[L].mom, nu_at, Real(std::ldexp(1.0, L))});
      }
      if (forced)
        fill(force(L));
      else
        fill(NoLevelForce{});
      for (int s = 0; s < nsc && !two; ++s) {
        typename Level::Scalar none_before, &was = s < int(old.sc.size()) ? old.sc[s] : none_before, &now = l.sc[s];
        const std::size_t at = std::size_t(L) * kMaxScalars + s;
        const double lev = std::ldexp(1.0, -L);
        SrcT src;  // of this scalar on the new blocks, as sources(L)
        src.scalar.on[s] = this->kept(s);
        src.scalar.rate[s] = Real(scalars_[s].rate * lev);
        for (int a = 0; a < 3; ++a) src.scalar.g[s][a] = Real(scalars_[s].g[a] * lev);
        keep(was.q, lists[L].source[s], now.q);
        if (!scalars_[s].q_formula.op.empty()) {
          now.q = CView("lattiflow::refined_source", Shape::cells, l.nblocks);
          fill_sources(l, L, double(time_step_));
        }
        keep(was.tf, lists[L].target[s], now.tf);
        src.scalar.q[s] = {now.q};
        src.scalar.relax[s] = l.sponge.sig.data() != nullptr && scalars_[s].relax;
        src.scalar.target[s] = Real(scalars_[s].target);
        src.scalar.tf[s] = {now.tf};
        src.scalar.sig = {l.sponge.sig};
        if (scalars_[s].fv) {
          start("lattiflow::rebuild_values", t[L].nblocks * N,
                FillValues<D, B, CView, MView, Rows<DeviceT, 2>>{
                    lists[L].blocks, lists[L].mom, kMoments<D> + s * kScalarMoments<D> + 1, was.c, now.c});
          continue;
        }
        if (scalar_room[at] > 0) now.h = renew_scalar(L, s, 0, was.h_old, was.h);
        if (is_ice(s) && !unused) ice_fill(L, moves[L], ice[L], was.h, was.c, now.h, now.c);
        start("lattiflow::rebuild_scalar", is_ice(s) ? 0 : t[L].nblocks * N,
              FillScalars<S, Real, B, FView, CView, MView, Rows<DeviceT, 2>, SrcT, ReactionsT>{
                  lists[L].blocks, lists[L].mom, s, was.h, now.h, was.c, now.c, Real(1.0 / tau_s(s, L)), src,
                  scalars(L, L).per_nu[s], model(L), Real(tau_at(L)),
                  {pack_reactions<Real>(scalars_), places(l, L), CView()}, Real(scalars_[s].reference)});
        if (scalar_room[at] > 0) now.h_old = renew_scalar(L, s, 1, was.h, now.h);
      }
      if (outflow)
        start("lattiflow::rebuild_outflow", t[L].nblocks * N,
              FillOutflow<S, Real, B, FView, FlagView, TableView, NbrView, Rows<DeviceT, 2>>{
                  lists[L].blocks, old.cur, l.cur, l.flags, table_, old.nbr, l.nbr});
      if (room[L] > 0) l.old = renew(L, 1, old.cur, l.cur);
      if (ids || ice_.on)  // l.old may be the memory of old.cur, which is not read any more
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
      l.fluid = t[L].fluid;
      l.omega = Real(1.0 / tau(L));
      coords.push_back(l.coords);
    }
    Kokkos::fence();
    rep.transfer = lap();
    levels_.swap(next);  // next: the blocks before
    if (finite && !rep.changed) {  // the same blocks: the finite volumes stay as they are
      for (int L = 0; L < nlev; ++L) {
        Level &l = levels_[L], &old = next[L];
        // with their buoyancy the force has its own arrays; else it is the one that was given
        l.force = old.force.f[0].data() != old.given.f[0].data() ? old.force : l.given;
        l.force_state = l.force;
        fv_.levels[L].nbr = l.nbr;
      }
    } else if (finite) {  // their tables, and their values with the halo cells (see the head of this file)
      const Weno was = finer_.fv;  // refined_fine_scalar.hpp
      if (ice_.on) {
        fv_tables();  // from the ids on the device, which hold the ice
      } else {
        fv_ = Weno{};
        std::vector<NbrView> nbr;
        for (const Level& l : levels_) nbr.push_back(l.nbr);
        fv_.build(nb_, coords, nbr, [&](int L, int b, int x, int y, int z) {
          return ids ? t[L].flags[std::size_t(b) * Shape::cells + Shape::index(x, y, z)] : kFluid;
        });
        finer_tables();
      }
      finer_walls();
      for (int s = 0; s < nsc; ++s) {
        if (!scalars_[s].fv) continue;
        if (!ice_.on) fv_add(s);
        for (int L = 0; L < nlev; ++L) {
          if (unused) Kokkos::deep_copy(Exec(), levels_[L].sc[s].c, Real(0));  // as after add_scalar()
          fv_copy(L, s, true);
        }
        if (scalars_[s].finer > 1 && unused) {
          finer_fill(s);
          finer_refresh(s);
        } else if (scalars_[s].finer > 1) {
          finer_transfer(s, was, next);
        }
        fv_.refresh(s, scalars_[s].diffusivity, table_);
      }
      // Their buoyancy, a force per cell: that of the last step in the blocks that stay, half of
      // which is in their populations, and that of the new values in the others (LevelForce).
      for (int L = 0; L < nlev; ++L) {
        Level& l = levels_[L];
        l.force = l.force_state = l.given;
        if (!fv_state_b_.any) continue;
        for (int a = 0; a < D; ++a) l.force.f[a] = CView("lattiflow::refined_fv_force", Shape::cells, l.nblocks);
        fv_force(L, l.force, l.given, fv_state_b_, 0.0);
        for (int a = 0; a < D && L < old_levels && !unused; ++a)
          start("lattiflow::rebuild_force", index_t(l.nblocks) * Shape::cells,
                KeepBlocks<CView, Rows<DeviceT, 2>>{lists[L].blocks, next[L].force_state.f[a], l.force.f[a]});
        l.force_state = l.force;
      }
      fv_force_b_ = fv_state_b_;
      Kokkos::fence();
    }
    if (with_rate && !brinkman_ && rep.changed) {  // the largest rate per level, for the finite volumes
      sponge_max_.assign(nlev, 0.0);
      for (int L = 0; L < nlev; ++L) {
        const CView sig = levels_[L].sponge.sig;
        double most = 0.0;
        Kokkos::parallel_reduce("lattiflow::rebuild_largest_rate", Policy(0, index_t(sig.extent(0)) * sig.extent(1)),
                                LargestValue<CView>{sig}, Kokkos::Max<double>(most));
        sponge_max_[L] = std::max(most, 0.0);  // no cells: the smallest number
      }
    }
    std::vector<NbrView> before_nbr(nlev);
    for (int L = 0; L < std::min(nlev, old_levels); ++L) before_nbr[L] = next[L].nbr;
    next.clear();
    kept_ = std::move(kept);
    has_boundaries_ = ids || ice_.on;
    for (Level& l : levels_) {
      if (has_boundaries_ && kOnCpu<Exec>) find_near(l);
      l.jump_known = l.wall_phi_known = false;
      if constexpr (kOnCpu<Exec>) sort_records(l);
    }
    if (ice_.on) count_ice();
    ibm_.built(coords, nb_);
    out_.clear();  // the buffers of device_density() etc.
    set_at_ = time_step_;
    // Until they are set: as after add_scalar(). With buoyancy the velocity of a cell is read with
    // the scalar and the populations of the scalar are made with the velocity, and what was moved
    // is not a state: the scalars are made zero first, then the fluid is put at rest.
    bool lattice = false;
    for (int s = 0; s < nsc && unused && !two_.on; ++s) {
      if (scalars_[s].fv) continue;
      lattice = true;
      for (Level& l : levels_) {
        Kokkos::deep_copy(Exec(), l.sc[s].h, Real(0));
        Kokkos::deep_copy(Exec(), l.sc[s].h_old, Real(0));
        Kokkos::deep_copy(Exec(), l.sc[s].c, Real(0));
      }
    }
    if (lattice) fill_flow({}, 1.0, 0.0, 0.0, 0.0);
    for (int s = 0; s < nsc && unused; ++s)
      if (!scalars_[s].fv) set_scalar_uniform(0.0, s);
    if (later) set_body_force_field(force_later);  // for the steps to come, now on the new blocks
    for (int L = 0; L < nlev && viscous; ++L) {
      store_viscosity(L, levels_[L].mom_new);
      store_viscosity(L, levels_[L].mom_old);  // init_moments() swaps the two
      if (nu_fixed_) update_viscosity(L, levels_[L].rate);  // of the new cells, not a mean of the old ones
    }
    if (formula && !two_.on) {  // in the new halo cells
      for (int L = 0; L < nlev; ++L)
        if (force_flow) halo_force(L, lists[L].blocks, before_nbr[L]);
        else update_force(L, double(time_step_), true);
      Kokkos::fence();
    }
    rep.arrays += lap();
  }
  return rep;
}

}  // namespace lattiflow::detail

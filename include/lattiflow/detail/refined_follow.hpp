// Refinement that follows the flow: RefinedKokkosSolver::follow(), 2D, with the limits of
// refined_rebuild.hpp (docs/algorithms/refined_follow.md).
//
// After every `every` level-0 steps the solver looks where the flow needs small cells and changes
// its blocks (change_blocks()). Level m is wanted where the velocity changes too much across one
// cell of level m - 1, whose size is h = 2^(1 - m) level-0 cells:
//
//   |du_y/dx - du_x/dy| h > vorticity * velocity
//
// Where level m is there already it stays until the left side falls below half of that limit:
// else blocks would come and go from one time to the next. FindVortices gives for each block and
// level the box around the cells that want it, longer by the way that the flow takes them until
// the next time and by one level-0 cell on every side. The blocks that were there when follow()
// was called stay as they are or become finer. The rule is only in find_boxes(): another one
// needs nothing but other boxes.
#pragma once

#include "lattiflow/detail/refined_rebuild.hpp"

namespace lattiflow::detail {

constexpr double kKeepLevel = 0.5;  // the part of the limit down to which a level stays

// The boxes of one level's blocks. box(side, m - 1, block), in cells of this level from the
// corner of the block: x and y of the lower end, then minus those of the upper end (all are
// minima, kNoBox: level m is not wanted).
template <class S, class Real, int B, class FView, class FlagView, class NbrView, class Boxes>
struct FindVortices {
  using Shape = BlockShape<2, B>;
  static constexpr float kNoBox = 1e30f;
  FView g;  // f* of the step before with its halo cells
  FlagView flags;
  NbrView nbr;
  Boxes box;
  int first;                       // index of the level's first block in `box`
  int levels;                      // the finest level wanted anywhere
  Kokkos::Array<Real, kMaxLevels> limit;  // per m - 1: of the change of velocity per cell of this level
  Real way;                        // cells of this level that the flow goes until the next time, over u
  Real margin;                     // one level-0 cell, in cells of this level

  // Velocity of the cell x - c_k.
  KOKKOS_FUNCTION void velocity(int x, int y, int b, int k, Real* u) const {
    Real rho = 0, jx = 0, jy = 0;
    for (int j = 0; j < S::Q; ++j) {
      const Real f = Real(read_at<S, B>(g, nbr, x, y, 0, b, k, j));
      rho += f;
      jx += f * Real(S::cx(j));
      jy += f * Real(S::cy(j));
    }
    u[0] = jx / rho;
    u[1] = jy / rho;
  }

  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Shape::interior;
    int x, y, z;
    Shape::coords(idx - index_t(b) * Shape::interior, x, y, z);
    const int p = Shape::index(x, y, z);
    if (is_boundary(flags(p, b))) return;
    Real u[2], curl = 0;
    velocity(x, y, b, 0, u);
    for (int a = 0; a < 2; ++a) {  // du_y/dx, then -du_x/dy, from the neighbours in the fluid
      Real v[2] = {u[1 - a], u[1 - a]};
      int n = 0;
      for (int s = 0; s < 2; ++s) {
        const int c = 1 - 2 * s, k = direction<S>(a == 0 ? c : 0, a == 1 ? c : 0, 0);
        if (is_boundary(flags(p + Shape::up(S::cx(k), S::cy(k), 0), b))) continue;
        Real w[2];
        velocity(x, y, b, k, w);
        v[s] = w[1 - a];
        ++n;
      }
      if (n > 0) curl += (a == 0 ? Real(1) : Real(-1)) * (v[1] - v[0]) / Real(n);
    }
    for (int m = 0; m < levels; ++m) {
      if (!(Kokkos::abs(curl) > limit[m])) continue;
      for (int a = 0; a < 2; ++a) {
        const Real at = Real(a == 0 ? x : y), go = way * u[a];
        const Real lo = at - margin + Kokkos::min(Real(0), go);
        const Real hi = at + Real(1) + margin + Kokkos::max(Real(0), go);
        Kokkos::atomic_min(&box(a, m, first + b), float(lo));
        Kokkos::atomic_min(&box(2 + a, m, first + b), float(-hi));
      }
    }
  }
};

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::follow(const FollowRule& r) {
  require_built("follow");
  can_change("follow");
  if (two_.on && (r.vorticity != 0.0 || r.velocity != 0.0))
    throw std::invalid_argument("lattiflow::RefinedSolver::follow: with two fluids (add_phase_field) the "
                                "blocks follow the interface; vorticity and velocity have no effect, "
                                "leave them out");
  if (!two_.on && (!(r.vorticity > 0.0) || !(r.velocity > 0.0)))
    throw std::invalid_argument("lattiflow::RefinedSolver::follow: vorticity and velocity must be > 0 "
                                "(only two fluids, add_phase_field, go without them)");
  if (r.every < 1) throw std::invalid_argument("lattiflow::RefinedSolver::follow: every must be > 0");
  if (r.max_level < 1 || r.max_level >= kMaxLevels)
    throw std::invalid_argument("lattiflow::RefinedSolver::follow: max_level must be 1.." +
                                std::to_string(kMaxLevels - 1));
  if (follow_.rule.every == 0)  // the first call: these blocks stay
    for (int L = 1; L < num_levels(); ++L)
      for (const auto& c : levels_[L].coords) follow_.base.push_back({L, c[0], c[1], c[2]});
  follow_.rule = r;
  if constexpr (D == 2) {
    // Whether the flow goes on from one end of an axis to the other: some cells at both are fluid.
    std::vector<std::array<int, 3>> corners;
    for (int by = 0; by < nb_[1]; ++by)
      for (int bx = 0; bx < nb_[0]; ++bx) corners.push_back({bx * B, by * B, 0});
    const std::vector<CellId> ids = eval_geometry(0, corners, B);
    const auto fluid = [&](int x, int y) {
      const int b = x / B + nb_[0] * (y / B);
      return !is_boundary(ids[std::size_t(b) * Shape::interior + x % B + B * (y % B)]);
    };
    follow_.wraps = {false, false};
    for (int y = 0; y < cfg_.ny; ++y)
      follow_.wraps[0] = follow_.wraps[0] || (fluid(0, y) && fluid(cfg_.nx - 1, y));
    for (int x = 0; x < cfg_.nx; ++x)
      follow_.wraps[1] = follow_.wraps[1] || (fluid(x, 0) && fluid(x, cfg_.ny - 1));
  }
}

// Where the flow of the last step wants finer levels, in level-0 cells.
template <class S, class Exec, class Real, int B>
std::vector<RefineBox> RefinedKokkosSolver<S, Exec, Real, B>::find_boxes() {
  std::vector<RefineBox> out;
  if constexpr (D == 2) {
    const FollowRule& r = follow_.rule;
    int blocks = 0;
    for (const Level& l : levels_) blocks += l.nblocks;
    if (blocks > int(follow_.box.extent(2)) || r.max_level != int(follow_.box.extent(1))) {
      follow_.box = BoxView("lattiflow::wanted_boxes", 4, r.max_level, blocks + blocks / 4);
      follow_.host = Kokkos::create_mirror_view(follow_.box);
    }
    using Find = FindVortices<S, Real, B, FView, FlagView, NbrView, BoxView>;
    Kokkos::deep_copy(Exec(), follow_.box, Find::kNoBox);
    for (int L = 0, first = 0; L < num_levels(); first += levels_[L++].nblocks) {
      const Level& l = levels_[L];
      if (l.nblocks == 0) continue;
      if (two_.on) {  // refined_phase_follow.hpp
        find_interface(L, first);
        continue;
      }
      const double h = std::ldexp(1.0, -L);
      Find find{l.old, l.flags, l.nbr, follow_.box, first, r.max_level, {}, Real(r.every / h), Real(1.0 / h)};
      for (int m = 1; m <= r.max_level; ++m)  // change per cell of level m - 1, as change per cell of level L
        find.limit[m - 1] = Real((m <= L ? kKeepLevel : 1.0) * r.vorticity * r.velocity * std::ldexp(h, m - 1));
      Kokkos::parallel_for("lattiflow::find_vortices", Policy(0, Shape::interior * index_t(l.nblocks)), find);
    }
    Kokkos::deep_copy(follow_.host, follow_.box);
    for (int L = 0, first = 0; L < num_levels(); first += levels_[L++].nblocks)
      for (int b = 0; b < levels_[L].nblocks; ++b)
        for (int m = 1; m <= r.max_level; ++m) {
          const auto side = [&](int k) { return double(follow_.host(k, m - 1, first + b)); };
          if (side(0) >= double(Find::kNoBox)) continue;
          RefineBox box;
          box.level = m;
          for (int a = 0; a < 2; ++a) {
            box.lo[a] = std::ldexp(levels_[L].coords[b][a] * B + side(a), -L);
            box.hi[a] = std::ldexp(levels_[L].coords[b][a] * B - side(2 + a), -L);
          }
          std::size_t own = out.size();
          out.push_back(box);
          const double n[2] = {double(cfg_.nx), double(cfg_.ny)};
          for (int a = 0; a < 2; ++a)  // the part beyond one end lies at the other end
            for (std::size_t k = own, end = out.size(); k < end && follow_.wraps[a]; ++k)
              for (const double s : {out[k].lo[a] < 0 ? n[a] : 0.0, out[k].hi[a] > n[a] ? -n[a] : 0.0})
                if (s != 0.0) {
                  out.push_back(out[k]);
                  out.back().lo[a] += s;
                  out.back().hi[a] += s;
                }
        }
  }
  return out;
}

// Look at the flow and change the blocks; true if they are others now.
template <class S, class Exec, class Real, int B>
bool RefinedKokkosSolver<S, Exec, Real, B>::follow_flow() {
  Kokkos::fence();  // the steps before it do not count in the report
  const SteadyTimer clock;
  BlockTree<D> tree(nb_);
  for (const BlockKey& k : follow_.base) tree.make(k);
  const std::vector<RefineBox> boxes = find_boxes();
  const double find = clock.seconds();
  if (two_.on && boxes.empty()) return false;  // one fluid is gone: the blocks stay
  for (const RefineBox& box : boxes) tree.refine(box, B);
  tree.balance();
  const double leaves = clock.seconds() - find;
  const RebuildReport r = change_blocks(tree, false);
  FollowReport& sum = follow_.report;
  ++sum.checks;
  sum.changes += r.changed;
  sum.find += find;
  sum.leaves += leaves + r.leaves;
  sum.tables += r.tables;
  sum.arrays += r.arrays;
  sum.transfer += r.transfer;
  return r.changed;
}

// The first blocks, from the values set at the start. If it returns true the flow is at rest and
// these values must be set again, now on the new blocks.
template <class S, class Exec, class Real, int B>
bool RefinedKokkosSolver<S, Exec, Real, B>::follow_start() {
  if (follow_.rule.every == 0 || time_step_ != 0)
    throw std::logic_error("lattiflow::RefinedSolver::follow_start: only after follow(), before the first step");
  set_at_ = -1;  // what change_blocks() moves is not used
  const bool changed = follow_flow();
  set_at_ = 0;
  if (changed) fill_flow({}, 1.0, 0.0, 0.0, 0.0);
  return changed;
}

// advance() with new blocks after the steps `every`, 2 `every`, ... of the run; with two fluids at
// the start of the next step (not twice at one time: set_at_).
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::advance_following(int steps) {
  can_change("follow");
  const int every = follow_.rule.every;
  while (steps > 0) {
    if (two_.on && time_step_ % every == 0 && time_step_ > set_at_) follow_flow();
    const int k = std::min(steps, every - int(time_step_ % every));
    advance(k);
    steps -= k;
    if (!two_.on && time_step_ % every == 0) follow_flow();
  }
}

// The blocks in a checkpoint: a solver that follows the flow takes them from the file.
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::save_blocks(CheckpointWriter& w) const {
  w.header("levels", "follow the flow");
  w.value(std::int64_t(levels_.size()));
  for (const Level& l : levels_) {
    w.value(std::int64_t(l.nblocks));
    w.array(l.coords.data(), l.coords.size());
  }
}
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::load_blocks(CheckpointReader& r) {
  r.expect("levels", "follow the flow");
  std::vector<Level> file(std::size_t(r.value<std::int64_t>()));
  for (Level& l : file) {
    l.nblocks = int(r.value<std::int64_t>());
    l.coords.resize(std::size_t(l.nblocks));
    r.array(l.coords.data(), l.coords.size(), "blocks");
  }
  BlockTree<D> tree(nb_, file);
  set_at_ = -1;  // the state comes from the file too
  change_blocks(tree, false);
}

}  // namespace lattiflow::detail

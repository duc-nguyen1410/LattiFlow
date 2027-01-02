// Adaptive refinement, the levels follow the flow: RefinedKokkosSolver::set_adaptive_refinement(),
// with the limits of refined_rebuild.hpp (docs/algorithms/refined_follow.md).
//
// After every `every` level-0 steps the solver looks where the flow needs small cells and changes
// its blocks (change_blocks()). Level m is wanted where the velocity changes too much across one
// cell of level m - 1, whose size is h = 2^(1 - m) level-0 cells:
//
//   |curl u| h > vorticity * velocity
//
// and where a scalar of AdaptiveRefinement::scalars does so: the largest difference to a neighbour along an
// axis, per cell of level m - 1, is above the limit of this scalar.
//
// Where level m is there already it stays until the left side falls below half of that limit:
// else blocks would come and go from one time to the next. FindVortices gives for each block and
// level the box around the cells that want it, longer by the way that the flow takes them until
// the next time and by one level-0 cell on every side. The blocks that were there when
// set_adaptive_refinement() was called stay as they are or become finer. The rule is only in
// find_boxes(): another one needs nothing but other boxes.
//
// A shape has a level of its own (AdaptiveRefinement::near; without an entry max_level, or the
// finer level of the blocks that build() made at it), and every cell that its method needs on
// one level is on exactly that level, at the start and after every look:
//   at rest    (cells with the id of a wall or of a porous zone) its blocks are those of build();
//              set_adaptive_refinement() checks their level and keeps them whole (BlockTree::keep)
//   moving     (an immersed body) shape_boxes() gives its box at each look: follow_flow() refines
//              it first, keeps its blocks whole, so that the rule above cannot split them, and
//              checks the new blocks before anything is changed. The blocks go with the body and
//              become coarse again behind it: they are not among the blocks that stay.
// A body that would leave its blocks before the next look (it became faster) gets an earlier look
// (advance_following()); what is decided from the state alone, so that a run in pieces and a
// restart from a file give the same run.
#pragma once

#include "lattiflow/detail/refined/refined_rebuild.hpp"

namespace lattiflow::detail {

constexpr double kKeepLevel = 0.5;  // the part of the limit down to which a level stays

// The boxes of one level's blocks. box(side, m - 1, block), in cells of this level from the
// corner of the block: x, y (and z) of the lower end, then minus those of the upper end (all are
// minima, kNoBox: level m is not wanted).
template <class S, class Real, int B, class FView, class CView, class FlagView, class NbrView, class Boxes>
struct FindVortices {
  static constexpr int D = S::dim;
  using Shape = BlockShape<D, B, Real>;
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
  // the scalars that count, 1 over their limits, and per m - 1 the limit of a change in these units
  int scalars = 0;
  Kokkos::Array<CView, kMaxScalars> c = {};
  Kokkos::Array<Real, kMaxScalars> weight = {};
  Kokkos::Array<Real, kMaxLevels> most = {};

  // Velocity of the cell x - c_k.
  KOKKOS_FUNCTION void velocity(const int* x, int b, int k, Real* u) const {
    Real rho = 0, m[3] = {0, 0, 0};
    for (int j = 0; j < S::Q; ++j) {
      const Real f = Real(read_at<S, B, Real>(g, nbr, x[0], x[1], x[2], b, k, j));
      rho += f;
      m[0] += f * Real(S::cx(j));
      m[1] += f * Real(S::cy(j));
      if constexpr (D == 3) m[2] += f * Real(S::cz(j));
    }
    for (int a = 0; a < D; ++a) u[a] = m[a] / rho;
  }

  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Shape::interior;
    int x[3];
    Shape::coords(idx - index_t(b) * Shape::interior, x[0], x[1], x[2]);
    const int p = Shape::index(x[0], x[1], x[2]);
    if (is_boundary(flags(p, b))) return;
    Real u[D], du[D][D];  // du[a][c] = du_c/dx_a, from the neighbours in the fluid
    velocity(x, b, 0, u);
    for (int a = 0; a < D; ++a) {
      Real v[2][D];
      int n = 0;
      for (int s = 0; s < 2; ++s) {
        for (int c = 0; c < D; ++c) v[s][c] = u[c];
        const int e = 1 - 2 * s, k = direction<S>(a == 0 ? e : 0, a == 1 ? e : 0, a == 2 ? e : 0);
        if (is_boundary(flags(p + Shape::up(S::cx(k), S::cy(k), S::cz(k)), b))) continue;
        velocity(x, b, k, v[s]);
        ++n;
      }
      for (int c = 0; c < D; ++c) du[a][c] = n > 0 ? (v[1][c] - v[0][c]) / Real(n) : Real(0);
    }
    Real curl = Kokkos::abs(du[0][1] - du[1][0]);  // its size
    if constexpr (D == 3) {
      const Real wx = du[1][2] - du[2][1], wy = du[2][0] - du[0][2];
      curl = Kokkos::sqrt(wx * wx + wy * wy + curl * curl);
    }
    Real change = 0;
    const CellHome<D, B, NbrView> home{nbr};
    for (int a = 0; a < (scalars > 0 ? 2 * D : 0); ++a) {
      int y[3] = {x[0], x[1], x[2]}, yb = b;
      y[a / 2] += a % 2 ? 1 : -1;
      if (is_boundary(flags(Shape::index(y[0], y[1], y[2]), b))) continue;
      home(y, yb);
      if (y[a / 2] < 0 || y[a / 2] >= B) continue;  // another level
      const int q = Shape::index(y[0], y[1], y[2]);
      for (int s = 0; s < scalars; ++s)
        change = Kokkos::max(change, Real(weight[s] * Kokkos::abs(c[s](q, yb) - c[s](p, b))));
    }
    for (int m = 0; m < levels; ++m) {
      if (!(curl > limit[m]) && !(change > most[m])) continue;
      for (int a = 0; a < D; ++a) {
        const Real at = Real(x[a]), go = way * u[a];
        const Real lo = at - margin + Kokkos::min(Real(0), go);
        const Real hi = at + Real(1) + margin + Kokkos::max(Real(0), go);
        Kokkos::atomic_min(&box(a, m, first + b), float(lo));
        Kokkos::atomic_min(&box(D + a, m, first + b), float(-hi));
      }
    }
  }
};

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_adaptive_refinement(const AdaptiveRefinement& r) {
  require_built("set_adaptive_refinement");
  can_change("set_adaptive_refinement");
  if (two_.on && (r.vorticity != 0.0 || r.velocity != 0.0 || !r.scalars.empty()))
    throw std::invalid_argument("lattiflow::RefinedSolver::set_adaptive_refinement: with two fluids "
                                "(add_phase_field) the blocks follow the interface; vorticity and "
                                "velocity have no effect, leave them out (scalars too)");
  if (!two_.on && (!(r.vorticity > 0.0) || !(r.velocity > 0.0)))
    throw std::invalid_argument("lattiflow::RefinedSolver::set_adaptive_refinement: vorticity and "
                                "velocity must be > 0 (only two fluids, add_phase_field, go without "
                                "them)");
  if (r.every < 1)
    throw std::invalid_argument("lattiflow::RefinedSolver::set_adaptive_refinement: every must be > 0");
  if (r.max_level < 1 || r.max_level >= kMaxLevels)
    throw std::invalid_argument("lattiflow::RefinedSolver::set_adaptive_refinement: max_level must be "
                                "1.." + std::to_string(kMaxLevels - 1));
  const std::string me = "lattiflow::RefinedSolver::set_adaptive_refinement: ";
  for (const auto& [s, limit] : r.scalars) {
    info(s, "set_adaptive_refinement");
    if (!(limit > 0.0)) throw std::invalid_argument(me + "the limit of scalar " + std::to_string(s) + " must be > 0");
  }
  if (r.scalars.size() > std::size_t(kMaxScalars)) throw std::invalid_argument(me + "a scalar is given twice");
  for (const RefineNear& n : r.near) {
    if (!((n.id != kFluid && n.id < next_id_) || (n.id >= kFirstPorousId && n.id < next_porous_)))
      throw std::invalid_argument(me + "near uses the id " + std::to_string(int(n.id)) +
                                  ", which is neither a boundary, a body nor a porous zone");
    if (n.level < -1 || n.level >= kMaxLevels)
      throw std::invalid_argument(me + "the level of a shape (max_level of add_geometry) must be 0.." +
                                  std::to_string(kMaxLevels - 1) + ", got " + std::to_string(n.level) +
                                  " for the shape with id " + std::to_string(int(n.id)));
  }
  // Immersed bodies: the level given, else max_level or the finer level that build() put it on.
  std::vector<int> levels;
  for (int k = 0; k < int(ibm_.num_bodies()); ++k) {
    int given = -1;
    for (const RefineNear& n : r.near)
      if (n.id == ibm_.id_of(k)) given = n.level;
    const int found = ibm_.level_of(k);
    if (given >= 0 && found > given)
      throw std::invalid_argument(
          me + "the immersed body " + std::to_string(int(ibm_.id_of(k))) + " has the level " +
          std::to_string(given) + " (max_level of add_geometry), but the blocks at its place are on level " +
          std::to_string(found) + " (a box of refine, or refine_near): give the body max_level = " +
          std::to_string(found) + " or make these blocks coarser");
    levels.push_back(given >= 0 ? given : std::max(r.max_level, found));
  }
  const bool first = follow_.rule.every == 0;
  {  // the first call: these blocks stay; every call: those in `keep` stay as they are now
    std::vector<BlockKey> keep;
    shapes_at_rest(r, keep);
    for (int L = 0; L < num_levels(); ++L)
      for (const auto& c : levels_[L].coords) {
        const BlockKey k = {L, c[0], c[1], c[2]};
        if (first && L > 0) follow_.base.push_back(k);
        const double size = std::ldexp(double(B), -L);
        for (const RefineBox& box : r.keep) {
          bool over = true;
          for (int a = 0; a < D; ++a) over = over && box.lo[a] < (c[a] + 1) * size && box.hi[a] > c[a] * size;
          if (over) keep.push_back(k);
        }
      }
    int top = r.max_level;  // the finest level that may come: a shape may have a higher one
    for (const int level : levels) top = std::max(top, level);
    for (const RefineNear& n : r.near) top = std::max(top, n.level);
    BlockTree<D> tree(nb_);
    tree.keep(keep, top);
    follow_.whole = tree.whole;
  }
  follow_.rule = r;
  for (int k = 0; k < int(levels.size()); ++k) ibm_.set_level(ibm_.id_of(k), levels[k]);
  // Whether the flow goes on from one end of an axis to the other: some cells at both are fluid.
  std::vector<std::array<int, 3>> corners;
  for (int bz = 0; bz < nb_[2]; ++bz)
    for (int by = 0; by < nb_[1]; ++by)
      for (int bx = 0; bx < nb_[0]; ++bx) corners.push_back({bx * B, by * B, bz * B});
  const std::vector<CellId> ids = eval_geometry(0, corners, B);
  const auto fluid = [&](const std::array<int, 3>& c) {
    const int b = c[0] / B + nb_[0] * (c[1] / B + nb_[1] * (c[2] / B));
    return !is_boundary(ids[std::size_t(b) * Shape::interior + c[0] % B + B * (c[1] % B + B * (c[2] % B))]);
  };
  const std::array<int, 3> n = {cfg_.nx, cfg_.ny, D == 3 ? cfg_.nz : 1};
  for (int a = 0; a < D; ++a) {
    follow_.wraps[a] = false;
    std::array<int, 3> c, size = n;
    size[a] = 1;
    for (c[2] = 0; c[2] < size[2]; ++c[2])
      for (c[1] = 0; c[1] < size[1]; ++c[1])
        for (c[0] = 0; c[0] < size[0]; ++c[0]) {
          std::array<int, 3> end = c;
          end[a] = n[a] - 1;
          follow_.wraps[a] = follow_.wraps[a] || (fluid(c) && fluid(end));
        }
  }
}

// The shapes at rest of r.near: cells with the id of a wall or of a porous zone. The blocks at a
// shape, those with its cells in them or within kNearMargin cells as make_leaves() looks, must be
// on one level, that of the shape (level -1: the finest level found at it, at least max_level).
// They are added to `keep`, so that they stay whole. Blocks of solid cells around a vessel may be
// coarser. Else an error that names the shape, its
// level, the level found and the place.
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::shapes_at_rest(const AdaptiveRefinement& r,
                                                           std::vector<BlockKey>& keep) const {
  std::vector<RefineNear> shapes;
  for (const RefineNear& n : r.near)
    if (!ibm_.has(n.id)) shapes.push_back(n);
  if (shapes.empty()) return;
  struct At {
    BlockKey block;
    bool inside;  // cells of the shape in the block itself
  };
  std::vector<std::vector<At>> at(shapes.size());
  const auto is_vessel = [this](CellId id) {
    return std::any_of(wall_bodies_.begin(), wall_bodies_.end(),
                       [&](const WallBody& w) { return w.id == id && w.fluid_inside; });
  };
  constexpr int m = kNearMargin, e = B + 2 * m, ez = D == 3 ? e : 1;
  for (int L = 0; L < num_levels(); ++L) {
    std::vector<std::array<int, 3>> corners;
    for (const auto& c : levels_[L].coords)
      corners.push_back({c[0] * B - m, c[1] * B - m, D == 3 ? c[2] * B - m : 0});
    const std::vector<CellId> ids = eval_geometry(L, corners, e);
    std::size_t k = 0;
    for (const auto& c : levels_[L].coords) {
      std::vector<char> near(shapes.size(), 0);
      std::vector<int> inside(shapes.size(), 0);  // cells
      for (int z = 0; z < ez; ++z)
        for (int y = 0; y < e; ++y)
          for (int x = 0; x < e; ++x, ++k) {
            if (ids[k] == kFluid) continue;
            const bool own = x >= m && x < m + B && y >= m && y < m + B && (D == 2 || (z >= m && z < m + B));
            for (std::size_t i = 0; i < shapes.size(); ++i)
              if (ids[k] == shapes[i].id) {
                near[i] = 1;
                inside[i] += own;
              }
          }
      for (std::size_t i = 0; i < shapes.size(); ++i)
        if (near[i])
          at[i].push_back({{L, c[0], c[1], c[2]},
                           inside[i] > 0 && !(inside[i] == Shape::interior && is_vessel(shapes[i].id))});
    }
  }
  for (std::size_t i = 0; i < shapes.size(); ++i) {
    int level = shapes[i].level;
    const bool given = level >= 0;
    for (const At& a : at[i]) level = given ? level : std::max(level, a.block[0]);
    for (const At& a : at[i]) {
      const int found = a.block[0];
      if (found == level) keep.push_back(a.block);
      if (found == level || (found < level && !a.inside)) continue;
      const double size = std::ldexp(double(B), -found);
      std::string place = "(";
      for (int d = 0; d < D; ++d) place += (d ? ", " : "") + std::to_string((a.block[1 + d] + 0.5) * size);
      throw std::invalid_argument(
          "lattiflow::RefinedSolver::set_adaptive_refinement: the shape with id " +
          std::to_string(int(shapes[i].id)) + " has the level " + std::to_string(level) +
          (given ? " (max_level of add_geometry)" : " (that of its finest blocks)") +
          ", but the block around the level-0 point " + place + ") at it is on level " +
          std::to_string(found) +
          (found > level ? ": a box of refine or refine_near is finer there. Give the shape that "
                           "level (max_level of add_geometry) or make the box coarser"
                         : ": the shape must lie on one level. Give build() Refinement::near with "
                           "the id and the level of the shape (lf.Solver does), and let no box of "
                           "refine end inside the shape"));
    }
    if (!given && !at[i].empty() && level < r.max_level)
      throw std::invalid_argument(
          "lattiflow::RefinedSolver::set_adaptive_refinement: the blocks at the shape with id " +
          std::to_string(int(shapes[i].id)) + " are on level " + std::to_string(level) +
          ", not on max_level = " + std::to_string(r.max_level) +
          ": give build() Refinement::near with this id and max_level (lf.Solver does)");
  }
}

// The box of every shape that moves, at this time, with the id of the shape: what follow_flow()
// asks the level of the shape for (RefineBox::level) until the next look. The one place for it:
// today the immersed bodies (RefinedIbm::box()); another kind of moving shape adds its boxes
// here, with the cells that its method needs on one level around it.
template <class S, class Exec, class Real, int B>
std::vector<std::pair<CellId, RefineBox>> RefinedKokkosSolver<S, Exec, Real, B>::shape_boxes() const {
  std::vector<std::pair<CellId, RefineBox>> out;
  for (int k = 0; k < int(ibm_.num_bodies()); ++k)
    if (ibm_.wanted(k) >= 0) out.push_back({ibm_.id_of(k), ibm_.box(k, follow_.rule.every)});
  return out;
}

// Where the flow of the last step wants finer levels, in level-0 cells.
template <class S, class Exec, class Real, int B>
std::vector<RefineBox> RefinedKokkosSolver<S, Exec, Real, B>::find_boxes() {
  std::vector<RefineBox> out;
  const AdaptiveRefinement& r = follow_.rule;
  if (ice_.on && time_step_ == 0) out = surface_boxes(ice_.share, kIceMargin);  // ice that level 0 does not show
  int blocks = 0;
  for (const Level& l : levels_) blocks += l.nblocks;
  if (blocks > int(follow_.box.extent(2)) || r.max_level != int(follow_.box.extent(1))) {
    follow_.box = BoxView("lattiflow::wanted_boxes", 2 * D, r.max_level, blocks + blocks / 4);
    follow_.host = Kokkos::create_mirror_view(follow_.box);
  }
  using Find = FindVortices<S, Real, B, FView, CView, FlagView, NbrView, BoxView>;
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
    for (const auto& [s, limit] : r.scalars) {
      find.c[find.scalars] = l.sc[s].c;
      find.weight[find.scalars++] = Real(1.0 / limit);
    }
    for (int m = 1; m <= r.max_level; ++m) find.most[m - 1] = Real((m <= L ? kKeepLevel : 1.0) * std::ldexp(h, m - 1));
    Kokkos::parallel_for("lattiflow::find_vortices", Policy(0, Shape::interior * index_t(l.nblocks)), find);
    if (ice_.on) find_ice(L, first);  // refined_ice_follow.hpp
  }
  Kokkos::deep_copy(follow_.host, follow_.box);
  const double n[3] = {double(cfg_.nx), double(cfg_.ny), double(cfg_.nz)};
  for (int L = 0, first = 0; L < num_levels(); first += levels_[L++].nblocks)
    for (int b = 0; b < levels_[L].nblocks; ++b)
      for (int m = 1; m <= r.max_level; ++m) {
        const auto side = [&](int k) { return double(follow_.host(k, m - 1, first + b)); };
        if (side(0) >= double(Find::kNoBox)) continue;
        RefineBox box;
        box.level = m;
        for (int a = 0; a < D; ++a) {
          box.lo[a] = std::ldexp(levels_[L].coords[b][a] * B + side(a), -L);
          box.hi[a] = std::ldexp(levels_[L].coords[b][a] * B - side(D + a), -L);
        }
        std::size_t own = out.size();
        out.push_back(box);
        for (int a = 0; a < D; ++a)  // the part beyond one end lies at the other end
          for (std::size_t k = own, end = out.size(); k < end && follow_.wraps[a]; ++k)
            for (const double s : {out[k].lo[a] < 0 ? n[a] : 0.0, out[k].hi[a] > n[a] ? -n[a] : 0.0})
              if (s != 0.0) {
                out.push_back(out[k]);
                out.back().lo[a] += s;
                out.back().hi[a] += s;
              }
      }
  return out;
}

// For the errors: body k is not where the rule wants it.
template <class S, class Exec, class Real, int B>
std::string RefinedKokkosSolver<S, Exec, Real, B>::not_on_its_level(int k) const {
  return "the immersed body " + std::to_string(int(ibm_.id_of(k))) + " (on level " +
         std::to_string(ibm_.level_of(k)) + ") is not on the level that adaptive refinement gives it" +
         (ibm_.wanted(k) < 0 ? "" : ", " + std::to_string(ibm_.wanted(k))) +
         ": add the bodies, then call set_adaptive_refinement() and adaptive_start() before the "
         "first step (lf.Solver does)";
}

// Look at the flow and change the blocks; true if they are others now.
template <class S, class Exec, class Real, int B>
bool RefinedKokkosSolver<S, Exec, Real, B>::follow_flow() {
  Kokkos::fence();  // the steps before it do not count in the report
  const SteadyTimer clock;
  using Change = typename RefinedIbm<S, Exec, Real, B>::Change;
  const std::string me = "lattiflow::RefinedSolver::set_adaptive_refinement: ";
  BlockTree<D> tree(nb_);
  tree.whole = follow_.whole;
  for (const BlockKey& k : follow_.base) tree.make(k);
  // The shapes that move: their boxes on their levels first, and no finer blocks there. A box
  // reaches around the ends of the axes as the cells of RefinedIbm::check_region() do; the centre
  // of a body is not taken back at an end, so whole lengths of the domain go first.
  const std::vector<std::pair<CellId, RefineBox>> shapes = shape_boxes();
  std::vector<std::pair<int, BlockKey>> at;  // shape, a region of its level under its box
  for (int i = 0; i < int(shapes.size()); ++i) {
    std::vector<RefineBox> parts{shapes[i].second};
    const double n[3] = {double(cfg_.nx), double(cfg_.ny), double(cfg_.nz)};
    for (int a = 0; a < D; ++a) {
      const double gone = std::floor(0.5 * (parts[0].lo[a] + parts[0].hi[a]) / n[a]) * n[a];
      parts[0].lo[a] -= gone;
      parts[0].hi[a] -= gone;
    }
    for (int a = 0; a < D; ++a)
      for (std::size_t k = 0, end = parts.size(); k < end; ++k)
        for (const double s : {parts[k].lo[a] < 0 ? n[a] : 0.0, parts[k].hi[a] > n[a] ? -n[a] : 0.0})
          if (s != 0.0) {
            parts.push_back(parts[k]);
            parts.back().lo[a] += s;
            parts.back().hi[a] += s;
          }
    for (const RefineBox& box : parts) {
      tree.refine(box, B);
      const double size = std::ldexp(double(B), -box.level);
      int lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
      for (int d = 0; d < D; ++d) {
        const double end = double(nb_[d] << box.level);
        lo[d] = int(std::min(end, std::max(0.0, std::floor(box.lo[d] / size))));
        hi[d] = int(std::min(end, std::max(0.0, std::ceil(box.hi[d] / size)))) - 1;
      }
      for (int z = lo[2]; z <= hi[2]; ++z)
        for (int y = lo[1]; y <= hi[1]; ++y)
          for (int x = lo[0]; x <= hi[0]; ++x) at.push_back({i, {box.level, x, y, z}});
    }
  }
  if (!at.empty()) {
    std::vector<BlockKey> keep;
    int top = follow_.rule.max_level;  // the finest level that may come
    for (const auto& a : at) {
      keep.push_back(a.second);
      top = std::max(top, a.second[0]);
    }
    tree.keep(keep, top);
  }
  const std::vector<RefineBox> boxes = find_boxes();
  const double find = clock.seconds();
  if (two_.on && boxes.empty()) return false;  // one fluid is gone: the blocks stay
  for (const RefineBox& box : boxes) tree.refine(box, B);
  tree.balance();
  // Before anything is changed: every block under the box of a shape is on exactly the level of
  // the shape, and no block that stays whole was split for one.
  const auto fail = [&](const std::string& what, const BlockKey& k, const std::string& why) {
    const double size = std::ldexp(double(B), -k[0]);
    std::string place = "(";
    for (int d = 0; d < D; ++d) place += (d ? ", " : "") + std::to_string((k[1 + d] + 0.5) * size);
    const std::string msg = me + what + " near the level-0 point " + place + "): " + why;
    if (time_step_ > 0) throw std::runtime_error(msg);  // it moved there
    throw std::invalid_argument(msg);
  };
  for (const auto& [i, k] : at) {
    const auto& node = tree.nodes[tree.find(k)];
    if (node.key == k && node.child < 0) continue;
    const std::string id = std::to_string(int(shapes[i].first)), level = std::to_string(k[0]);
    fail("the blocks around the immersed body " + id + " cannot all be on its level " + level, k,
         node.key == k ? "there the blocks are finer (a box of refine, or a shape with a higher "
                         "max_level). Keep the body away from there, or give it that level "
                         "(max_level of add_geometry)"
                       : "there the blocks stay on level " + std::to_string(node.key[0]) +
                             " (beside an outlet, or at a shape with a lower max_level). Keep the "
                             "body away from there, or give both shapes the same max_level");
  }
  for (const BlockKey& k : tree.whole) {
    if (at.empty()) break;
    const auto& node = tree.nodes[tree.find(k)];
    if (node.key == k && node.child >= 0)
      fail("the blocks around an immersed body would split a block that stays on level " +
               std::to_string(k[0]),
           k, "it lies beside an outlet, or at a shape with a lower max_level. Keep the body away "
              "from there, or give both shapes the same max_level");
  }
  for (int k = 0; k < int(ibm_.num_bodies()) && time_step_ > 0; ++k)
    if (ibm_.level_of(k) != ibm_.wanted(k)) throw std::logic_error(me + not_on_its_level(k));
  const double leaves = clock.seconds() - find;
  ibm_.at_next_change(time_step_ > 0 ? Change::Keep : Change::Place);
  const RebuildReport r = change_blocks(tree, false);
  if (r.changed) {  // the arrays of the last step are not those of the new blocks
    fluxes_.ran = -1;
    for (Level& l : levels_) l.flat_ice.clear();
  }
  ibm_.at_next_change(Change::Place);  // if the blocks were the same
  AdaptiveReport& sum = follow_.report;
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
bool RefinedKokkosSolver<S, Exec, Real, B>::adaptive_start() {
  if (follow_.rule.every == 0 || time_step_ != 0)
    throw std::logic_error("lattiflow::RefinedSolver::adaptive_start: only after "
                           "set_adaptive_refinement(), before the first step");
  set_at_ = -1;  // what change_blocks() moves is not used
  const bool changed = follow_flow();
  set_at_ = 0;
  if (changed && ice_.on) {  // until add_ice() comes again
    ice_.on = false;
    set_scalar_uniform(0.0, ice_.law.temperature);
  }
  if (changed) flat_ice_.clear();  // the same
  if (changed) fill_flow({}, 1.0, 0.0, 0.0, 0.0);
  return changed;
}

// advance() with new blocks after the steps `every`, 2 `every`, ... of the run; with two fluids at
// the start of the next step (not twice at one time: set_at_). With immersed bodies also after a
// step from which a body would not stay inside the blocks of its level for one more: the earlier
// look. Both are decided from the state after the step, so the run does not depend on its pieces.
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::advance_following(int steps) {
  can_change("set_adaptive_refinement");
  const int every = follow_.rule.every;
  const bool bodies = ibm_.active();
  // A layer together with immersed bodies: advance() says that this is not possible yet, before
  // the look at the blocks below meets a layer that no step has used.
  if (ibm_.num_bodies() > 0 && (sponge_on() || rotation_on())) advance(0);
  for (int k = 0; k < int(ibm_.num_bodies()); ++k)
    if (ibm_.level_of(k) != ibm_.wanted(k))
      throw std::logic_error("lattiflow::RefinedSolver::run: " + not_on_its_level(k));
  while (steps > 0) {
    if (two_.on && time_step_ % every == 0 && time_step_ > set_at_) follow_flow();
    int k = std::min(steps, every - int(time_step_ % every));
    if (bodies) {
      int stay = ibm_.steps_inside(k);
      if (stay == 0 && time_step_ > set_at_) {  // its motion was changed since the last look
        follow_flow();
        stay = ibm_.steps_inside(k);
      }
      if (stay == 0) {
        ibm_.check_regions("run");
        throw std::runtime_error("lattiflow::RefinedSolver::run: an immersed body would leave the "
                                 "blocks of its level within one step, and they were made for it "
                                 "at this step: it is much too fast (more than about one level-0 "
                                 "cell per step)");
      }
      k = stay;
    }
    advance(k);
    steps -= k;
    if (!two_.on && (time_step_ % every == 0 || (bodies && ibm_.steps_inside(1) == 0))) follow_flow();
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
  using Change = typename RefinedIbm<S, Exec, Real, B>::Change;
  ibm_.at_next_change(Change::File);
  change_blocks(tree, false);
  ibm_.at_next_change(Change::File);  // also if the blocks were the same: the bodies on their levels
  std::vector<std::vector<std::array<int, 3>>> coords;
  for (const Level& l : levels_) coords.push_back(l.coords);
  ibm_.built(coords, nb_);
}

}  // namespace lattiflow::detail

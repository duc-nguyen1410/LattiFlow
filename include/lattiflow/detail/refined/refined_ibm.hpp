// Immersed boundary (IBM) bodies on the refined solver (internal;
// docs/algorithms/refined_ibm.md, docs/methods.md §14.7).
//
// A body lives on one level: the finest level that covers it (the level of
// the leaf block containing its centre). Its markers are made at that level's
// resolution (spacing kIbmSpacing and retraction kIbmRetraction in that
// level's cells) and the same multi-direct forcing as the regular solver runs
// at every step of that level (2^L times per level-0 step), with the same
// kernels of ibm.hpp: IbmInterpolate, IbmSpread and IbmMove. Only the access
// to the Eulerian fields differs: a level is a list of blocks, so a level
// cell (x, y, z) is found through a block lookup (BlockLocator) instead of a
// dense array. Every cell within 3 cells of the body's box (delta support 2 +
// 1) must belong to that level, so no interface cell is ever forced.
//
// With adaptive refinement (refined_follow.hpp) the level of a body is given
// (Body::want) and the blocks of that level go with the body: box() is what a
// look asks for, steps_inside() says how long the body stays where it may be,
// and built() keeps the bodies when the blocks change during a run (Change).
//
// Per step of level L, in step_level() (refined_impl.hpp):
//   forcing(L)  BlockIbmMoments (rho, u0 in a box around each body; also
//               clears the force field there), then kIbmIterations x
//               (IbmInterpolate, IbmSpread), spring_step() for spring-mounted
//               bodies (spring_coupling.hpp), then IbmAccumulate (force and
//               torque of the step, in level-0 units, for boundary_force())
//   stream + collide with the field added to the cell force (RefinedIbmField)
//   move(L)     IbmMove and the body centres
//
// Units: the user sees level-0 lattice units everywhere (positions in
// level-0 cells, force per level-0 step, angular velocity per level-0 step);
// velocities are the same number on every level (acoustic scaling). Inside,
// a body on level L works in level-L cells and steps. With h = 2^-L (cell and
// step of level L in level-0 units) a spring mount has, in level-L units,
//   m_L = m / h^d,   c_L = c / h^(d-1),   k_L = k / h^(d-2)
// (density 1 and velocities are the same numbers on every level).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/output/checkpoint.hpp"
#include "lattiflow/detail/bodies/ibm.hpp"
#include "lattiflow/detail/refined/refined_blocks.hpp"
#include "lattiflow/detail/refined/refined_porous_motion.hpp"
#include "lattiflow/detail/bodies/spring.hpp"
#include "lattiflow/detail/bodies/spring_coupling.hpp"
#include "lattiflow/refined.hpp"

namespace lattiflow::detail {

// The IBM force field of one level as BlockStreamCollide adds it to the force
// of a cell (already in that level's lattice units). Off: no field.
template <class Real, class DeviceT>
struct RefinedIbmField {
  bool on = false;
  Kokkos::View<Real**, Kokkos::LayoutLeft, DeviceT> f[3];  // (cell, block)

  KOKKOS_FORCEINLINE_FUNCTION void add(int p, int b, Real& Fx, Real& Fy, Real& Fz) const {
    if (!on) return;
    Fx += f[0](p, b);
    Fy += f[1](p, b);
    Fz += f[2](p, b);
  }
};

// Cell (x, y, z) of a level (wrapped into the level's grid) -> block and
// padded cell. blk covers the bounding box of the level's blocks (block
// units); places without a block of this level give the extra "void" block
// nvoid, whose cells hold zeros (density 0 = skipped by IbmInterpolate).
template <int Dim, int B, class Real, class LocView>
struct BlockLocator {
  using Shape = BlockShape<Dim, B, Real>;
  LocView blk;
  int lo[3] = {0, 0, 0}, n[3] = {1, 1, 1};
  int nvoid = 0;

  KOKKOS_FORCEINLINE_FUNCTION void find(int x, int y, int z, int& b, int& p) const {
    const int bx = x / B - lo[0], by = y / B - lo[1], bz = Dim == 3 ? z / B - lo[2] : 0;
    const bool in = bx >= 0 && bx < n[0] && by >= 0 && by < n[1] && bz >= 0 && bz < n[2];
    b = in ? blk(bx + n[0] * (by + n[1] * bz)) : nvoid;
    p = Shape::index(x % B, y % B, Dim == 3 ? z % B : 0);
  }
};

// A (cell, block) view seen as a field over the level's cells, f(x, y, z):
// the fx, fy, fz of IbmInterpolate / IbmSpread.
template <class Loc, class V>
struct BlockCellField {
  Loc loc;
  V v;
  KOKKOS_FORCEINLINE_FUNCTION decltype(auto) operator()(int x, int y, int z) const {
    int b, p;
    loc.find(x, y, z, b, p);
    return v(p, b);
  }
};

// A (cell, component, block) view seen as mom(x, y, z, c) (IbmInterpolate).
template <class Loc, class V>
struct BlockCellMoments {
  Loc loc;
  V v;
  KOKKOS_FORCEINLINE_FUNCTION decltype(auto) operator()(int x, int y, int z, int c) const {
    int b, p;
    loc.find(x, y, z, b, p);
    return v(p, c, b);
  }
};

// 1. rho and u0 = (j + F_other / 2) / rho of the cells of a box around a body
// on level L, from the post-streaming populations (the refined twin of
// IbmMoments: plain bounce-back at boundary cells, which get rho = 0). Also
// clears the IBM force field there for this step. F_other: the level's
// uniform force, buoyancy and force per cell (src), as in BlockStreamCollide.
template <class S, int B, class FView, class FlagView, class NbrView, class ScalarsT, class Loc,
          class MomV, class CV, class Real, class Src>
struct BlockIbmMoments {
  using Shape = BlockShape<S::dim, B, Real>;
  FView g;  // post-collision populations at t (level's cur, halos filled)
  FlagView flags;
  NbrView nbr;
  ScalarsT sc;
  Real fx, fy, fz;
  Loc loc;
  MomV mom;  // (cell, 4, block): rho, u0; with `change` (cell, 7, block)
  CV f0, f1, f2;
  int x0, y0, z0, bx, by;  // box origin (may be negative) and size in x, y
  int nx, ny, nz;          // level grid
  Src src;                 // the force per cell that was given (refined_moments.hpp)
  bool change;             // components 4..6 as IbmMoments

  KOKKOS_FUNCTION void operator()(const int idx) const {
    const int gx = wrap_far(x0 + idx % bx, nx), gy = wrap_far(y0 + (idx / bx) % by, ny);
    const int gz = S::dim == 3 ? wrap_far(z0 + idx / (bx * by), nz) : 0;
    int b, p;
    loc.find(gx, gy, gz, b, p);
    if (b == loc.nvoid) return;
    f0(p, b) = 0;
    f1(p, b) = 0;
    f2(p, b) = 0;
    if (is_boundary(flags(p, b))) {
      mom(p, 0, b) = 0;
      return;
    }
    const int x = gx % B, y = gy % B, z = S::dim == 3 ? gz % B : 0;
    double fs[S::Q];  // streamed (pre-collision) populations of this cell
    for (int i = 0; i < S::Q; ++i)
      fs[i] = is_boundary(flags(p + Shape::up(S::cx(i), S::cy(i), S::cz(i)), b))
                  ? double(g(p, S::opp(i), b))
                  : double(read_up<S, B, Real>(g, nbr, x, y, z, b, i));
    double rho, jx, jy, jz, ux, uy, uz;
    density_momentum<S>(fs, rho, jx, jy, jz);
    double Fx = fx, Fy = fy, Fz = fz;
    if (sc.n_buoyant > 0) {
      Fx = sc.buoy.f0[0];
      Fy = sc.buoy.f0[1];
      Fz = sc.buoy.f0[2];
      for (int s = 0; s < sc.n_buoyant; ++s) {
        const double c = sc.c[s](p, b);
        Fx += sc.buoy.b[s][0] * c;
        Fy += sc.buoy.b[s][1] * c;
        Fz += sc.buoy.b[s][2] * c;
      }
    }
    src.sponge.add_field(p, b, 0, Fx, Fy, Fz);
    velocity(rho, jx, jy, jz, Fx, Fy, Fz, ux, uy, uz);
    mom(p, 0, b) = Real(rho);
    mom(p, 1, b) = Real(ux);
    mom(p, 2, b) = Real(uy);
    mom(p, 3, b) = Real(uz);
    if (!change) return;
    for (int i = 0; i < S::Q; ++i) fs[i] = double(g(p, i, b));
    double r, px, py, pz;
    density_momentum<S>(fs, r, px, py, pz);
    mom(p, 4, b) = Real(jx + Fx - px);
    mom(p, 5, b) = Real(jy + Fy - py);
    mom(p, 6, b) = Real(jz + Fz - pz);
  }
};

// Force (-F_m w_m) and its moment X_m x (-F_m w_m) of each marker over the
// steps of the current level-0 step, in level-0 units: positions times 2^-L,
// forces times 2^-L(d-1) (a force density times a cell volume, per step).
template <class MView, class WView, class AccView>
struct IbmAccumulate {
  MView pos, force;
  WView weight;
  AccView acc;  // (marker, 6): F, X x F
  double xs, fs;

  KOKKOS_FUNCTION void operator()(const int m) const {
    double F[3], X[3];
    for (int a = 0; a < 3; ++a) {
      F[a] = -force(m, a) * weight(m) * fs;
      X[a] = pos(m, a) * xs;
      acc(m, a) += F[a];
    }
    acc(m, 3) += X[1] * F[2] - X[2] * F[1];
    acc(m, 4) += X[2] * F[0] - X[0] * F[2];
    acc(m, 5) += X[0] * F[1] - X[1] * F[0];
  }
};

// The immersed bodies of a refined solver and their per-level data.
// New blocks during a run: the force field of block k is that of the block from(k) that it was
// before (-1: the block is new and has none).
template <class CView, class IndexView>
struct IbmFieldStays {
  CView now, before;
  IndexView from;
  int cells;
  KOKKOS_FUNCTION void operator()(const int k) const {
    if (from(k) < 0) return;
    for (int p = 0; p < cells; ++p) now(p, k) = before(p, from(k));
  }
};

template <class S, class Exec, class Real, int B>
class RefinedIbm {
 public:
  static constexpr int D = S::dim;
  using Shape = BlockShape<D, B, Real>;
  using DeviceT = Kokkos::Device<Exec, typename Exec::memory_space>;
  using FView = Kokkos::View<Real***, Kokkos::LayoutLeft, DeviceT>;
  using CView = Kokkos::View<Real**, Kokkos::LayoutLeft, DeviceT>;
  using MView = Kokkos::View<double* [3], Kokkos::LayoutRight, DeviceT>;
  using WView = Kokkos::View<double*, DeviceT>;
  using IView = Kokkos::View<int*, DeviceT>;
  using BView = Kokkos::View<BodyState*, DeviceT>;
  using AccView = Kokkos::View<double* [6], Kokkos::LayoutRight, DeviceT>;
  using LocView = Kokkos::View<int*, DeviceT>;
  using Loc = BlockLocator<D, B, Real, LocView>;
  using Field = RefinedIbmField<Real, DeviceT>;
  // Markers of the body with its placement scaled by f (f = 2^L: level-L cells).
  using MarkerFn = std::function<MarkerSet(double f)>;
  // Centres of the level-L cells inside the body; their number is its enclosed volume, as Solver.
  using InsideFn = std::function<std::vector<std::array<double, 3>>(int L)>;

  bool active() const { return !bodies_.empty(); }
  bool on(int L) const { return L < int(lev_.size()) && !lev_[L].bodies.empty(); }
  Field field(int L) const {
    Field out;
    if (!on(L)) return out;
    out.on = true;
    for (int a = 0; a < 3; ++a) out.f[a] = lev_[L].field[a];
    return out;
  }

  // ---- bodies --------------------------------------------------------------
  // A new body with id `id` (registered by the caller); placed at once if the
  // grid exists, else at the end of build().
  void add(CellId id, MarkerFn markers, InsideFn inside, const ShapeMass& shape, const GeometryOptions& o) {
    if (o.method == WallMethod::Interpolated || o.method == WallMethod::Staircase)
      throw std::invalid_argument(
          "lattiflow::RefinedSolver::add_geometry: WallMethod::Staircase is not available here: "
          "put a staircase body in the geometry function of build(), or use the interpolated "
          "wall (WallMethod::Interpolated, a body at rest) or the immersed boundary method "
          "(WallMethod::IBM)");
    check_spring(o, D);
    Body b;
    b.id = id;
    b.markers = std::move(markers);
    b.inside_at = std::move(inside);
    const MarkerSet ms = b.markers(1.0);
    if (ms.pos.empty())
      throw std::invalid_argument("lattiflow::RefinedSolver::add_geometry: the body has no surface");
    b.density = o.density;
    b.shape = shape;
    centre_radius(ms, b, 1.0, b.c_level0, b.radius0);
    b.radius0 += kIbmRetraction;  // the surface, not the markers
    b.V = o.velocity;
    b.W = o.angular_velocity;
    if (D == 2) b.V[2] = b.W[0] = b.W[1] = 0.0;
    b.mount = o.spring;
    b.spring = o.moved_by_flow();
    for (int a = 0; a < 3; ++a) {
      b.dyn.free[a] = o.density > 0 ? a < D : o.spring.mass > 0 && o.spring.dof[a] && a < D;
      b.dyn.free[3 + a] = o.density > 0 ? D == 3 || a == 2 : o.spring.inertia > 0 && a == 2;
      b.dyn.v[a] = b.V[a];
    }
    bodies_.push_back(std::move(b));
    if (built_) {
      try {
        place(int(bodies_.size()) - 1, "add_geometry", true);
      } catch (...) {
        bodies_.pop_back();
        throw;
      }
    }
  }

  // A porous shape that moves (refined_porous_motion.hpp): a body without markers. zone: its
  // porosity, 1 / K and F_eps / sqrt(K) in level-0 units; g: its coverage grid (level-0 cells).
  void add_porous(CellId id, const BcEntry<double>& zone, const PorousCoverageGrid& g,
                  const GeometryOptions& o) {
    check_porous_spring(o, D);
    Body b;
    b.id = id;
    b.porous = true;
    b.zone = zone;
    b.inside_at = [](int) { return std::vector<std::array<double, 3>>{}; };
    cover(b, g);
    b.V = o.velocity;
    b.W = o.angular_velocity;
    if (D == 2) b.V[2] = b.W[0] = b.W[1] = 0.0;
    b.mount = o.spring;
    b.spring = o.moved_by_flow();
    for (int a = 0; a < 3; ++a) {
      b.dyn.free[a] = o.density > 0 ? a < D : o.spring.mass > 0 && o.spring.dof[a] && a < D;
      b.dyn.free[3 + a] = o.density > 0 ? D == 3 || a == 2 : o.spring.inertia > 0 && a == 2;
      b.dyn.v[a] = b.V[a];
    }
    bodies_.push_back(std::move(b));
    if (built_) {
      try {
        place(int(bodies_.size()) - 1, "add_geometry", true);
      } catch (...) {
        bodies_.pop_back();
        throw;
      }
    }
  }
  // The coverage grid of a porous shape again, for the level that it lies on, before its first step.
  void set_coverage(CellId id, const PorousCoverageGrid& g) {
    Body& b = body(id, "set_porous_coverage");
    if (!b.porous)
      throw std::invalid_argument("lattiflow::RefinedSolver::set_porous_coverage: not a porous shape");
    cover(b, g);
    if (b.level < 0) return;
    const double f = std::ldexp(1.0, b.level);
    for (int a = 0; a < D; ++a) b.s.c[a] = b.c_start[a] = b.c_forced[a] = g.centre[a] * f;
    b.radius = b.radius0 * f;
  }
  bool is_porous(CellId id) const {
    for (const Body& b : bodies_)
      if (b.id == id) return b.porous;
    return false;
  }
  bool any_porous() const {
    for (const Body& b : bodies_)
      if (b.porous) return true;
    return false;
  }
  void set_zone(CellId id, const BcEntry<double>& zone) { body(id, "update_porous").zone = zone; }

  // Refinement::near {id, level} with a body id: mark the samples inside the
  // box that must be on that level (the body's box plus 4 cells of the level
  // plus half a level-0 cell for the sampling), so make_leaves() refines
  // there like next to a wall. Only fluid samples are changed.
  void mark_near(const Refinement& r, int level, const std::vector<std::array<int, 3>>& corners,
                 int extent, std::vector<CellId>& ids) const {
    const double h = std::ldexp(1.0, -level);
    const int ez = D == 3 ? extent : 1;
    for (const RefineNear& n : r.near)
      for (const Body& b : bodies_) {
        if (b.id != n.id) continue;
        const double half = b.radius0 + 4.0 * std::ldexp(1.0, -n.level) + 0.5;
        std::size_t k = 0;
        for (const auto& c : corners)
          for (int cz = 0; cz < ez; ++cz)
            for (int cy = 0; cy < extent; ++cy)
              for (int cx = 0; cx < extent; ++cx, ++k) {
                const double x[3] = {(c[0] + cx + 0.5) * h, (c[1] + cy + 0.5) * h,
                                     (c[2] + cz + 0.5) * h};
                bool in = true;
                for (int a = 0; a < D; ++a) in = in && std::abs(x[a] - b.c_level0[a]) <= half;
                if (in && ids[k] == kFluid) ids[k] = b.id;
              }
      }
  }

  // What built() does with the bodies: place them anew (build(), the start of a run), keep
  // them as they are (new blocks during a run), or put each on its level without a look at
  // its surroundings: because its state is read from a file next (File), or because the blocks
  // around it are made next (Later: build() before adaptive_start()). For one call of built().
  enum class Change { Place, Keep, File, Later };
  void at_next_change(Change c) { next_ = c; }

  // After build() and after every change of the blocks: the block lookup of
  // every level (coords: block coordinates per level; nb0: level-0 blocks per
  // direction), then the bodies as at_next_change() said (Change::Place if it
  // was not called).
  // solid: per level, the blocks that are not made (LeftOut), or nothing.
  void built(const std::vector<std::vector<std::array<int, 3>>>& coords, std::array<int, 3> nb0,
             const std::vector<LeftOut>& solid = {}) {
    const Change how = next_;
    next_ = Change::Place;
    nb0_ = nb0;
    if (how == Change::Keep) return keep(coords);
    lev_.assign(coords.size(), LevelData{});
    for (std::size_t L = 0; L < coords.size(); ++L) lookup(lev_[L], coords[L], solid.empty() ? LeftOut{} : solid[L]);
    built_ = true;
    for (int k = 0; k < int(bodies_.size()); ++k)
      place(k, how == Change::File ? "load_checkpoint" : "build", how == Change::Place);
  }

  // Back to the state before built() (a build that failed).
  void unbuild() {
    built_ = false;
    next_ = Change::Place;
    lev_.clear();
    for (Body& b : bodies_) b.level = -1;
  }

  // No force of the bodies yet: a new initial state of the flow.
  void clear_field() {
    for (LevelData& l : lev_)
      for (auto& f : l.field)
        if (f.data() != nullptr) Kokkos::deep_copy(Exec(), f, 0);  // with Exec(): no fence
  }

  void set_motion(CellId id, std::array<double, 3> v, std::array<double, 3> w) {
    Body& b = body(id, "set_body_motion");
    if (D == 2) v[2] = w[0] = w[1] = 0.0;
    b.V = v;
    b.W = w;
    if (b.level >= 0) apply_motion(b);
  }

  // ---- the blocks follow the flow (refined_follow.hpp) -------------------------
  // The level of the blocks around a body (-1: the finest level that holds its centre).
  void set_level(CellId id, int level) { body(id, "set_adaptive_refinement").want = level; }
  // Body k of num_bodies(): its id, the level it is on (-1: not placed) and the level given.
  CellId id_of(int k) const { return bodies_[k].id; }
  int level_of(int k) const { return bodies_[k].level; }
  int wanted(int k) const { return bodies_[k].want; }

  // The box that the blocks of body k's level must cover until the next look, in level-0
  // cells: the cells that check_region() asks for and one more of them, one level-0 cell on
  // every side, and the way of the body in `every` level-0 steps at its present velocity.
  RefineBox box(int k, int every) const {
    const Body& b = bodies_[k];
    const double f = std::ldexp(1.0, b.want), h = 1.0 / f;
    const bool placed = b.level == b.want;  // else from the start position (before adaptive_start())
    RefineBox box;
    box.level = b.want;
    for (int a = 0; a < D; ++a) {
      const double c = placed ? b.s.c[a] : b.c_level0[a] * f, R = placed ? b.radius : b.radius0 * f;
      const double way = (b.dyn.free[a] ? b.dyn.v[a] : b.V[a]) * every;
      box.lo[a] = (std::floor(c - R) - 4) * h - 1.0 + std::min(0.0, way);
      box.hi[a] = (std::ceil(c + R) + 5) * h + 1.0 + std::max(0.0, way);
    }
    return box;
  }

  // The number of the next level-0 steps, at most k, in which every body stays where
  // check_region() wants it. The centres are those that move() will make (the same sums), so
  // this is exact for a prescribed motion. A body on springs moves as the flow lets it: one
  // step at most, with its present velocity and one cell to spare.
  int steps_inside(int k) const {
    for (const Body& b : bodies_) {
      if (b.level < 0) continue;
      const int sub = 1 << b.level, margin = b.spring ? 4 : 3;
      if (b.spring) k = std::min(k, 1);
      double c[3] = {b.s.c[0], b.s.c[1], b.s.c[2]};
      int j = 0, lo[3], hi[3];
      for (; j < k * sub && region_inside(lev_[b.level], b, c, margin, lo, hi); ++j)
        for (int a = 0; a < 3; ++a) c[a] += b.s.V[a];
      if (b.spring && j == sub && !region_inside(lev_[b.level], b, c, margin, lo, hi)) j = 0;
      k = std::min(k, j / sub);
    }
    return k;
  }

  // Throws what check_region() says if a body is not inside the cells of its level now.
  void check_regions(const char* when) const {
    for (const Body& b : bodies_)
      if (b.level >= 0) check_region(b, when);
  }

  // ---- results (level-0 units) ----------------------------------------------
  std::array<double, 3> position(CellId id) const {
    const Body& b = body(id, "body_position");
    if (b.level < 0) return b.c_level0;
    return to_level0(b, b.s.c);
  }
  std::array<double, 3> displacement(CellId id) const {
    const Body& b = body(id, "body_displacement");
    if (b.level < 0) return {0.0, 0.0, 0.0};
    const double f = std::ldexp(1.0, -b.level);
    return {(b.s.c[0] - b.c_start[0]) * f, (b.s.c[1] - b.c_start[1]) * f,
            D == 3 ? (b.s.c[2] - b.c_start[2]) * f : 0.0};
  }
  std::array<double, 3> velocity(CellId id) const {
    const Body& b = body(id, "body_velocity");
    std::array<double, 3> v = b.V;
    for (int a = 0; a < 3; ++a)
      if (b.dyn.free[a]) v[a] = b.dyn.v[a];
    return v;
  }
  std::vector<BodyRecord> history(CellId id, bool clear) {
    Body& b = body(id, "body_history");
    if (!b.spring)
      throw std::invalid_argument("lattiflow::RefinedSolver::body_history: id " +
                                  std::to_string(int(id)) + " is not a spring-mounted body");
    std::vector<BodyRecord> h = b.history;
    if (clear) b.history.clear();
    return h;
  }
  int level(CellId id) const { return body(id, "body_level").level; }
  bool has(CellId id) const {
    for (const Body& b : bodies_)
      if (b.id == id) return true;
    return false;
  }

  // Force and torque about `centre` on the body, averaged over the steps of
  // its level in the last level-0 step: level-0 units per level-0 step.
  std::array<double, 6> force(CellId id, std::array<double, 3> centre) const {
    const Body& b = body(id, "boundary_force");
    std::array<double, 6> out{};
    if (b.level < 0) return out;
    const LevelData& l = lev_[b.level];
    if (l.nsub == 0) return out;
    if (b.porous) {  // the drag, about the centre of the body at its last step (level-0 units)
      const std::array<double, 3> c = to_level0(b, b.c_forced);
      const double d[3] = {c[0] - centre[0], c[1] - centre[1], c[2] - centre[2]};
      double t[3];
      cross3(d, b.drag_sum, t);
      for (int a = 0; a < 3; ++a) {
        out[a] = b.drag_sum[a] / l.nsub;
        out[3 + a] = (b.drag_sum[3 + a] + t[a]) / l.nsub;
      }
      return out;
    }
    auto acc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.acc);
    auto who = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.body);
    double F[3] = {0, 0, 0}, M[3] = {0, 0, 0};
    for (std::size_t m = 0; m < acc.extent(0); ++m) {
      if (who(m) != b.local) continue;
      for (int a = 0; a < 3; ++a) {
        F[a] += acc(m, a);
        M[a] += acc(m, 3 + a);
      }
    }
    // torque of the markers about c: sum (X - c) x F = sum X x F - c x sum F
    const double* c = centre.data();
    out[3] = M[0] - (c[1] * F[2] - c[2] * F[1]);
    out[4] = M[1] - (c[2] * F[0] - c[0] * F[2]);
    out[5] = M[2] - (c[0] * F[1] - c[1] * F[0]);
    for (int a = 0; a < 3; ++a) out[a] = F[a] + b.inertia_sum[a];  // + enclosed fluid
    for (double& v : out) v /= l.nsub;
    return out;
  }

  // ---- checkpoint: what changes in time (bodies, then markers per level) -----
  long long num_bodies() const { return static_cast<long long>(bodies_.size()); }
  // For the header of the file: "2", or "2 (spring-mounted: 1)".
  std::string summary() const {
    int springs = 0;
    for (const Body& b : bodies_) springs += b.spring;
    const std::string n = std::to_string(bodies_.size());
    return springs ? n + " (spring-mounted: " + std::to_string(springs) + ")" : n;
  }

  void save(CheckpointWriter& w) const {
    for (const Body& b : bodies_) {
      w.value(b.V);
      w.value(b.W);
      w.value(b.s);
      w.array(b.v_last, 3);
      w.array(b.inertia_sum, 3);
      if (!b.spring) continue;
      w.array(b.dyn.x, 3);
      w.array(b.dyn.v, 3);
      w.array(b.porous ? b.dyn.a : b.dyn.w, 3);
      w.array(b.dyn.turn, 3);
      w.array(&b.dyn.Q[0][0], 9);
      w.value(std::uint64_t(b.history.size()));
      w.array(b.history.data(), b.history.size());
    }
    for (const LevelData& l : lev_) {
      if (l.bodies.empty()) continue;
      w.value(l.nsub);
      write_view(w, l.pos);
      write_view(w, l.acc);
      for (const CView& f : l.field) write_blocks<Shape>(w, f);
    }
  }

  void load(CheckpointReader& r) {
    for (Body& b : bodies_) {
      b.V = r.value<std::array<double, 3>>();
      b.W = r.value<std::array<double, 3>>();
      b.s = r.value<BodyState>();
      r.array(b.v_last, 3, "body velocity");
      r.array(b.inertia_sum, 3, "body inertia");
      if (!b.spring) continue;
      r.array(b.dyn.x, 3, "spring displacement");
      r.array(b.dyn.v, 3, "spring velocity");
      r.array(b.porous ? b.dyn.a : b.dyn.w, 3, "spring angular velocity");
      r.array(b.dyn.turn, 3, "body rotation");
      r.array(&b.dyn.Q[0][0], 9, "body rotation");
      b.history.resize(std::size_t(r.value<std::uint64_t>()));
      r.array(b.history.data(), b.history.size(), "body history");
    }
    for (Body& b : bodies_)  // not in the file: no new blocks before the next step
      for (int a = 0; a < 3; ++a) b.c_forced[a] = b.s.c[a];
    for (LevelData& l : lev_) {
      if (l.bodies.empty()) continue;
      l.nsub = r.value<int>();
      read_view(r, l.pos, "IBM marker positions");
      read_view(r, l.acc, "IBM marker forces");
      for (const CView& f : l.field) read_blocks<Shape>(r, f, "IBM force field");
    }
  }

  // ---- time stepping --------------------------------------------------------
  // Start of a level-0 step: clear the force sums of boundary_force(). g: gravity (level-0 units).
  void begin_step(const std::array<double, 3>& g) {
    gravity_ = g;
    for (LevelData& l : lev_) {
      if (l.bodies.empty()) continue;
      Kokkos::deep_copy(l.acc, 0.0);
      l.nsub = 0;
    }
    for (Body& b : bodies_) {
      for (double& v : b.inertia_sum) v = 0;
      for (double& v : b.drag_sum) v = 0;
    }
  }

  // IBM force field of level L for the step about to run (before
  // stream-collide): g = the level's populations at t, halos filled.
  // nu: the viscosity in units of the level (for the drag of porous shapes).
  template <class FlagView, class NbrView, class ScalarsT, class Src>
  void forcing(int L, const FView& g, const FlagView& flags, const NbrView& nbr,
               const ScalarsT& sc, const Real (&fl)[3], std::array<int, 3> n, const Src& src,
               double nu) {
    LevelData& l = lev_[L];
    const double fs = std::ldexp(1.0, -L * (D - 1));
    for (int k : l.bodies) {
      Body& b = bodies_[k];
      check_region(b, "run");
      for (int a = 0; a < 3; ++a) {  // inertia of the enclosed fluid (free axes: spring_step())
        b.accel[a] = b.s.V[a] - b.v_last[a];
        b.inertia[a] = b.dyn.free[a] ? 0.0 : b.volume * (b.s.V[a] - b.v_last[a]);
        b.inertia_sum[a] += b.inertia[a] * fs;
        b.v_last[a] = b.s.V[a];
        b.c_forced[a] = b.s.c[a];
      }
      l.state_host(b.local) = b.s;
    }
    Kokkos::deep_copy(l.state, l.state_host);
    Kokkos::deep_copy(Exec(), l.force, 0.0);
    const Loc loc = locator(L);
    using Moments =
        BlockIbmMoments<S, B, FView, FlagView, NbrView, ScalarsT, Loc, FView, CView, Real, Src>;
    for (int k : l.bodies) {
      const Body& b = bodies_[k];
      int lo[3] = {0, 0, 0}, size[3] = {1, 1, 1};
      for (int a = 0; a < D; ++a) {
        lo[a] = int(std::floor(b.s.c[a] - b.radius)) - 4;
        size[a] = std::min(n[a], int(std::ceil(b.s.c[a] + b.radius)) + 5 - lo[a]);
      }
      Kokkos::parallel_for("lattiflow::refined_ibm_moments",
                           Kokkos::RangePolicy<Exec>(0, size[0] * size[1] * size[2]),
                           Moments{g, flags, nbr, sc, fl[0], fl[1], fl[2], loc, l.mom, l.field[0],
                                   l.field[1], l.field[2], lo[0], lo[1], lo[2], size[0], size[1],
                                   n[0], n[1], n[2], src, l.mom.extent(1) == 7});
    }
    using CF = BlockCellField<Loc, CView>;
    using MF = BlockCellMoments<Loc, FView>;
    const CF fx{loc, l.field[0]}, fy{loc, l.field[1]}, fz{loc, l.field[2]};
    const MF mom{loc, l.mom};
    const Kokkos::RangePolicy<Exec> markers(0, int(l.pos.extent(0)));
    using Interp = IbmInterpolate<D, MF, CF, MView, IView, BView>;
    using Spread = IbmSpread<D, Real, MView, WView, CF>;
    for (int it = 0; it < kIbmIterations; ++it) {
      Kokkos::parallel_for("lattiflow::refined_ibm_interpolate", markers,
                           Interp{mom, fx, fy, fz, l.pos, l.body, l.state, l.force, l.dforce, n[0],
                                  n[1], n[2]});
      Kokkos::parallel_for("lattiflow::refined_ibm_spread", markers,
                           Spread{l.pos, l.dforce, l.w, fx, fy, fz, n[0], n[1], n[2]});
    }
    if (l.mom.extent(1) == 7) spring_step(L, {n[0], n[1], n[2]});
    Kokkos::parallel_for("lattiflow::refined_ibm_accumulate", markers,
                         IbmAccumulate<MView, WView, AccView>{l.pos, l.force, l.w, l.acc,
                                                               std::ldexp(1.0, -L), fs});
    for (int k : l.bodies)
      if (bodies_[k].porous) porous_forcing(L, bodies_[k], flags, sc, fl, n, src, nu, loc);
    ++l.nsub;
  }

  // After the collision of level L (g: its populations): the momentum flux of the pores.
  // omega: the rate of the stress on the level.
  void advect(int L, const FView& g, double omega) {
    LevelData& l = lev_[L];
    for (int k : l.bodies) {
      Body& b = bodies_[k];
      if (!b.porous || !(b.zone.porosity < 1.0)) continue;
      Kokkos::parallel_for("lattiflow::refined_porous_flux",
                           Kokkos::RangePolicy<Exec>(0, b.pbox.cells()),
                           BlockPorousFlux<S, Real, Loc, FView, BufView>{g, locator(L), b.buf, b.pdata,
                                                                         b.pbox, omega});
    }
  }

  // After the stream-collide of level L: move the markers and centres.
  void move(int L) {
    LevelData& l = lev_[L];
    Kokkos::parallel_for("lattiflow::refined_ibm_move",
                         Kokkos::RangePolicy<Exec>(0, int(l.pos.extent(0))),
                         IbmMove<MView, IView, BView>{l.pos, l.body, l.state});
    for (int k : l.bodies) {
      Body& b = bodies_[k];
      if (b.porous) {  // its frame turns with it
        double r[3][3];
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j)
            r[i][j] = b.s.R[i][0] * b.rot[0][j] + b.s.R[i][1] * b.rot[1][j] + b.s.R[i][2] * b.rot[2][j];
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j) b.rot[i][j] = r[i][j];
      }
      for (int a = 0; a < 3; ++a) {
        b.s.c[a] += b.s.V[a];
        if (b.dyn.free[a]) b.s.V[a] = b.dyn.v[a];
        if (b.dyn.free[3 + a]) b.s.W[a] = b.dyn.w[a];
      }
    }
  }

  using CovView = Kokkos::View<double*, DeviceT>;
  using BufView = Kokkos::View<double**, Kokkos::LayoutRight, DeviceT>;

 private:
  struct Body {
    CellId id = 0;
    // a porous shape that moves: no markers (refined_porous_motion.hpp)
    bool porous = false;
    PorousCoverageGrid grid;               // level-0 cells
    BcEntry<double> zone;                  // porosity, 1 / K, F_eps / sqrt(K) in level-0 units
    CovView cov;
    BufView buf;
    double rot[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};  // body frame -> lab
    double accel[3] = {0, 0, 0};           // of the centre, this level-L step
    double drag_sum[6] = {0, 0, 0, 0, 0, 0};  // force and torque about the centre, level-0 units
    PorousBodyData pdata{};                // of the last forcing
    PorousBox pbox{};
    MarkerFn markers;
    InsideFn inside_at;                    // cells inside the body on a level
    MView inside;                          // spring-mounted: these points, from the centre
    std::array<double, 3> c_level0{};      // centre from level-0 markers (before placing)
    double radius0 = 0;                    // surface radius bound, level-0 units
    std::array<double, 3> V{}, W{};        // prescribed motion (W per level-0 step)
    int level = -1;                        // -1: not placed yet (before build())
    int want = -1;                         // its level while the blocks follow the flow, or -1
    int local = 0;                         // index among the bodies of its level
    BodyState s{};                         // level-L cells, per level-L step
    double c_start[3] = {0, 0, 0};         // centre when placed (level-L cells)
    double radius = 0;                     // largest marker distance (level-L cells)
    double volume = 0;                     // level-L cell volumes
    double v_last[3] = {0, 0, 0};
    double c_forced[3] = {0, 0, 0};        // centre at the last forcing (level-L cells)
    double inertia[3] = {0, 0, 0};         // level-L units, this level-L step
    double inertia_sum[3] = {0, 0, 0};     // level-0 units, this level-0 step
    bool spring = false;                   // spring-mounted: the free axes follow dyn
    SpringMount mount;                     // as given (level-0 units)
    double density = 0;                    // > 0: a free body of this shape (level-0 cells)
    ShapeMass shape;
    SpringBody dyn;                        // level-L units; free[] is false without a spring
    std::vector<BodyRecord> history;       // one record per level-0 step, level-0 units
  };

  struct LevelData {
    int nblocks = 0, lo[3] = {0, 0, 0}, n[3] = {1, 1, 1};
    std::vector<int> host_blk;  // block lookup (block units, bounding box)
    LocView blk;
    std::vector<int> bodies;    // indices into bodies_
    MView pos, force, dforce;
    WView w;
    IView body;
    BView state;
    typename BView::host_mirror_type state_host;
    AccView acc;
    CView field[3];
    FView mom;  // (cell, 4, block); (cell, 7, block) with a spring-mounted body
    CView unit[3];     // spring-mounted bodies: IBM force field and marker
    Kokkos::Array<MView, 4> unit_force;  // forces for the velocity 1 (spring_coupling.hpp)
    int nsub = 0;
  };

  // Spring-mounted bodies of level L, after the IBM force at their old velocity:
  // their new velocity and the IBM force at it (spring_coupling.hpp), as
  // Solver::spring_step(). Puts the displacement of the step in V for IbmMove
  // (move() then restores the velocity). The record of the level-0 step gets
  // the mean force of the 2^L steps and the motion at the end of the last one.
  void spring_step(int L, const int (&n)[3]) {
    LevelData& l = lev_[L];
    const double h = std::ldexp(1.0, -L), fs = std::ldexp(1.0, -L * (D - 1));
    if (int(l.unit[0].extent(1)) != l.nblocks + 1)
      for (auto& f : l.unit) f = CView("lattiflow::refined_ibm_unit_field", Shape::cells, l.nblocks + 1);
    const auto clear = [&] {
      for (auto& f : l.unit) Kokkos::deep_copy(Exec(), f, Real(0));
    };
    std::vector<SpringInStep<MView>> springs;
    std::vector<int> who;
    for (int k : l.bodies) {
      Body& b = bodies_[k];
      if (!b.spring || b.porous) continue;  // a porous shape: porous_forcing()
      springs.push_back({b.local, &b.dyn, b.s, b.inside});
      who.push_back(k);
    }
    using CF = BlockCellField<Loc, CView>;
    const Loc loc = locator(L);
    const CF f[3] = {{loc, l.field[0]}, {loc, l.field[1]}, {loc, l.field[2]}};
    std::vector<IbmReach> all(l.bodies.size());
    for (int k : l.bodies) {
      const Body& b = bodies_[k];
      all[b.local] = {int(b.id), {b.s.c[0], b.s.c[1], b.s.c[2]}, b.radius};
    }
    const CF unit[3] = {{loc, l.unit[0]}, {loc, l.unit[1]}, {loc, l.unit[2]}};
    spring_coupling<D, Exec, Real>(BlockCellMoments<Loc, FView>{loc, l.mom}, f, unit, clear, l.pos, l.force,
                                   l.dforce, l.unit_force, l.w, l.body, l.state, l.state_host, n,
                                   {gravity_[0] * h, gravity_[1] * h, gravity_[2] * h}, all, springs);
    for (std::size_t i = 0; i < springs.size(); ++i) {
      const auto& s = springs[i];
      Body& b = bodies_[who[i]];
      if (l.nsub == 0) b.history.push_back(BodyRecord{});  // first step of this level-0 step
      BodyRecord& rec = b.history.back();
      b.dyn.angle(D, rec.angle);
      for (int a = 0; a < 3; ++a) {
        if (b.dyn.free[a]) {
          b.s.V[a] = s.dx[a];
          b.inertia[a] = s.inertia[a];
          b.inertia_sum[a] += b.inertia[a] * fs;
        }
        rec.displacement[a] = (b.s.c[a] + b.s.V[a] - b.c_start[a]) * h;
        rec.velocity[a] = b.dyn.free[a] ? b.dyn.v[a] : b.s.V[a];
        rec.force[a] += (s.F[a] + b.inertia[a]) * fs * h;
        if (b.dyn.free[3 + a]) b.s.W[a] = s.dx[3 + a];
        rec.angular_velocity[a] = (b.dyn.free[3 + a] ? b.dyn.w[a] : b.s.W[a]) / h;
        rec.torque[a] += (s.F[3 + a] + s.inertia[3 + a]) * fs * h * h;
      }
      step_rotation(b.s);
    }
    for (int k : l.bodies) l.state_host(bodies_[k].local) = bodies_[k].s;
    Kokkos::deep_copy(l.state, l.state_host);
  }

  static void cover(Body& b, const PorousCoverageGrid& g) {
    if (g.values.size() != std::size_t(g.n[0]) * g.n[1] * g.n[2] || g.values.empty() || !(g.spacing > 0))
      throw std::invalid_argument("lattiflow: the coverage grid of a porous shape has the wrong size");
    b.grid = g;
    b.c_level0 = g.centre;
    b.radius0 = 0;
    for (int a = 0; a < D; ++a) {
      const double far = std::max(std::abs(g.origin[a]), std::abs(g.origin[a] + g.spacing * (g.n[a] - 1)));
      b.radius0 += far * far;
    }
    b.radius0 = std::sqrt(b.radius0);
    b.cov = CovView("lattiflow::porous_coverage", g.values.size());
    Kokkos::deep_copy(b.cov, Kokkos::View<const double*, Kokkos::HostSpace,
                                          Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g.values.data(),
                                                                                   g.values.size()));
  }

  // The drag of the porous shape b of level L for the step about to run, into the force field
  // (after the markers of the level), as PorousMotion::forcing().
  template <class FlagView, class ScalarsT, class Src>
  void porous_forcing(int L, Body& b, const FlagView& flags, const ScalarsT& sc, const Real (&fl)[3],
                      std::array<int, 3> n, const Src& src, double nu, const Loc& loc) {
    LevelData& l = lev_[L];
    const double h = std::ldexp(1.0, -L), fs = std::ldexp(1.0, -L * (D - 1));
    PorousBodyData d{};
    int lo[3] = {0, 0, 0}, size[3] = {1, 1, 1};
    for (int a = 0; a < 3; ++a) {
      d.c[a] = b.s.c[a];
      d.V[a] = b.dyn.free[a] ? b.dyn.v[a] : b.s.V[a];
      d.W[a] = b.s.W[a];
      d.A[a] = b.dyn.free[a] ? b.dyn.a[a] : b.accel[a];
      for (int k = 0; k < 3; ++k) d.Rt[a][k] = b.rot[k][a];
      d.origin[a] = b.grid.origin[a] / h;
      d.n[a] = b.grid.n[a];
    }
    d.inv_h = h / b.grid.spacing;
    d.eps = b.zone.porosity;
    d.nuk = nu * b.zone.inv_k * h * h;  // K in cells of the level
    d.fe = b.zone.fe * h;
    for (int a = 0; a < D; ++a) porous_span(b.s.c[a], b.radius, n[a], lo[a], size[a]);
    const PorousBox box{lo[0], lo[1], lo[2], size[0], size[1], size[2], n[0], n[1], n[2], D};
    if (int(b.buf.extent(0)) < box.cells()) b.buf = BufView("lattiflow::porous_moments", box.cells(), 11);
    const Kokkos::RangePolicy<Exec> cells(0, box.cells());
    double lin[4] = {0, 0, 0, 0};
    Kokkos::parallel_reduce(
        "lattiflow::refined_porous_moments", cells,
        BlockPorousMoments<S, Loc, FView, CView, ScalarsT, Src, BufView, CovView>{
            4, l.mom, l.field[0], l.field[1], l.field[2], sc, double(fl[0]), double(fl[1]),
            double(fl[2]), src, loc, b.buf, b.cov, d, box},
        lin);
    if (!std::isfinite(lin[3]))
      throw std::runtime_error(
          "lattiflow::RefinedSolver::run: the flow in the moving porous shape with id " +
          std::to_string(int(b.id)) +
          " is not finite any more. With a porosity below about 0.3 the porous model (momentum flux "
          "u u / porosity) becomes unstable at ordinary speeds, for a zone at rest as well: lower the "
          "velocity in lattice units (a finer grid or a smaller time step) or raise the porosity");
    if (b.spring) {  // as PorousMotion::forcing(): the drag at the new velocity
      SpringBody& s = b.dyn;
      const double q = 0.5 * s.c + 0.25 * s.k;
      for (int a = 0; a < 3; ++a) {
        if (!s.free[a]) continue;
        const double vn = ((s.m - q) * s.v[a] + lin[a] - s.k * s.x[a]) / (s.m + q + lin[3]);
        b.s.V[a] = 0.5 * (s.v[a] + vn);  // the displacement of the step
        s.x[a] += b.s.V[a];
        s.a[a] = vn - s.v[a];
        d.V[a] = s.v[a] = vn;
      }
    }
    double sum[7] = {0, 0, 0, 0, 0, 0, 0};
    Kokkos::parallel_reduce(
        "lattiflow::refined_porous_drag", cells,
        BlockPorousApply<D, Real, Loc, FlagView, CView, BufView>{7, flags, l.field[0], l.field[1],
                                                                 l.field[2], loc, b.buf, d, box},
        sum);
    if (sum[6] > 0)
      throw std::logic_error(
          "lattiflow::RefinedSolver::run: the moving porous shape with id " + std::to_string(int(b.id)) +
          " reached cells of a porous zone at rest, where two drags would act on the fluid; keep "
          "them apart");
    b.pdata = d;
    b.pbox = box;
    for (int a = 0; a < 3; ++a) {
      b.drag_sum[a] += sum[a] * fs;
      b.drag_sum[3 + a] += sum[3 + a] * fs * h;
    }
    if (b.spring) {
      if (l.nsub == 0) b.history.push_back(BodyRecord{});  // first step of this level-0 step
      BodyRecord& rec = b.history.back();
      for (int a = 0; a < 3; ++a) {
        rec.displacement[a] = (b.s.c[a] + b.s.V[a] - b.c_start[a]) * h;
        rec.velocity[a] = b.dyn.free[a] ? b.dyn.v[a] : b.s.V[a];
        rec.force[a] += sum[a] * fs * h;
        rec.angle[a] = b.dyn.turn[a] += b.s.W[a];
        rec.angular_velocity[a] = b.s.W[a] / h;
        rec.torque[a] += sum[3 + a] * fs * h * h;
      }
    }
  }

  // Centre (free bodies: of the mass, else of the surface) and radius of body b, with 1 / f level-0 cells per cell.
  static void centre_radius(const MarkerSet& ms, const Body& b, double f, std::array<double, 3>& c, double& radius) {
    double wsum = 0;
    c = {0.0, 0.0, 0.0};
    for (std::size_t m = 0; m < ms.pos.size(); ++m) {
      wsum += ms.weight[m];
      for (int a = 0; a < 3; ++a) c[a] += ms.weight[m] * ms.pos[m][a];
    }
    for (int a = 0; a < 3; ++a) c[a] = b.density > 0 && a < D ? b.shape.c[a] * f : c[a] / wsum;
    radius = 0;
    for (const auto& p : ms.pos)
      radius = std::max(radius, std::hypot(p[0] - c[0], p[1] - c[1], D == 3 ? p[2] - c[2] : 0.0));
  }

  std::array<double, 3> to_level0(const Body& b, const double* x) const {
    const double f = std::ldexp(1.0, -b.level);
    return {x[0] * f, x[1] * f, D == 3 ? x[2] * f : x[2]};
  }

  Body& body(CellId id, const char* what) {
    return const_cast<Body&>(std::as_const(*this).body(id, what));
  }
  const Body& body(CellId id, const char* what) const {
    for (const Body& b : bodies_)
      if (b.id == id) return b;
    throw std::invalid_argument(std::string("lattiflow::RefinedSolver::") + what + ": id " +
                                std::to_string(int(id)) +
                                " is not a body added with add_geometry()");
  }

  // Block of level L containing level-L cell (x, y, z) (any integers,
  // wrapped periodically), or nblocks. l: the lookup of that level.
  int host_block(const LevelData& l, int L, const int* x) const {
    int bb[3] = {0, 0, 0};
    for (int a = 0; a < D; ++a) {
      const int nl = (nb0_[a] << L) * B;
      bb[a] = wrap_far(x[a], nl) / B - l.lo[a];
      if (bb[a] < 0 || bb[a] >= l.n[a]) return l.nblocks;
    }
    return l.host_blk[bb[0] + std::size_t(l.n[0]) * (bb[1] + std::size_t(l.n[1]) * bb[2])];
  }
  int host_block(int L, const int* x) const { return host_block(lev_[L], L, x); }

  // Whether every cell within `margin` cells of the box of body b with its centre at c lies in
  // a block of the lookup l of its level. Checked per block; lo, hi: the cells asked for.
  bool region_inside(const LevelData& l, const Body& b, const double* c, int margin, int* lo,
                     int* hi) const {
    for (int a = 0; a < 3; ++a) lo[a] = hi[a] = 0;
    for (int a = 0; a < D; ++a) {
      lo[a] = int(std::floor(c[a] - b.radius)) - margin;
      hi[a] = int(std::ceil(c[a] + b.radius)) + margin;
    }
    int x[3] = {0, 0, 0};
    // the corners of every block the box touches (box edges included)
    for (x[2] = (D == 3 ? lo[2] : 0); x[2] <= (D == 3 ? hi[2] + B : 0); x[2] += B)
      for (x[1] = lo[1]; x[1] <= hi[1] + B; x[1] += B)
        for (x[0] = lo[0]; x[0] <= hi[0] + B; x[0] += B) {
          int y[3] = {std::min(x[0], hi[0]), std::min(x[1], hi[1]), D == 3 ? std::min(x[2], hi[2]) : 0};
          if (host_block(l, b.level, y) == l.nblocks) return false;
        }
    return true;
  }

  // Every level-L cell within 3 cells of the body's box (the delta support of
  // 2 cells plus one) must belong to level L.
  void check_region(const Body& b, const char* when) const {
    const int L = b.level;
    for (int a = 0; a < D; ++a)
      if (!(std::abs(b.s.c[a]) < 1e8))  // also NaN: no cell index can be made of it
        throw std::runtime_error(std::string("lattiflow::RefinedSolver::") + when +
                                 ": the position of the immersed body " +
                                 std::to_string(int(b.id)) +
                                 " is not finite any more: the run or the motion of the body is "
                                 "unstable (light spring-mounted bodies: docs/methods.md 13.1)");
    int lo[3], hi[3];
    if (region_inside(lev_[L], b, b.s.c, 3, lo, hi)) return;
    const double f = std::ldexp(1.0, -L);
    const std::string msg =
        std::string("lattiflow::RefinedSolver::") + when + ": the immersed body " +
        std::to_string(int(b.id)) + " (on level " + std::to_string(L) +
        ") must lie inside level " + std::to_string(L) + " with at least 3 level-" +
        std::to_string(L) + " cells to a level interface, but its region [" +
        std::to_string(lo[0] * f) + ", " + std::to_string(hi[0] * f) + "] x [" +
        std::to_string(lo[1] * f) + ", " + std::to_string(hi[1] * f) +
        "] (level-0 units) leaves it; " +
        (b.want < 0 ? "refine around it with Refinement::near {" + std::to_string(int(b.id)) +
                          ", level} or a RefineBox covering its path"
                    : std::string("the blocks go with the body (set_adaptive_refinement), but it "
                                  "went further in one step than the cell kept free around it: "
                                  "its motion is unstable or much too fast"));
    if (std::string(when) == "run") throw std::runtime_error(msg);  // it moved there
    throw std::invalid_argument(msg);
  }

  void apply_motion(Body& b) {
    const double f = std::ldexp(1.0, -b.level);  // level-0 step = 2^L level-L steps
    for (int a = 0; a < 3; ++a) {
      b.s.V[a] = b.dyn.free[a] ? b.dyn.v[a] : b.V[a];  // free axes keep their own velocity
      b.s.W[a] = b.dyn.free[3 + a] ? b.dyn.w[a] : b.W[a] * f;
    }
    step_rotation(b.s);
  }

  Loc locator(int L) {
    LevelData& l = lev_[L];
    if (l.blk.extent(0) != l.host_blk.size()) {
      l.blk = LocView("lattiflow::refined_ibm_blocks", l.host_blk.size());
      Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h(
          l.host_blk.data(), l.host_blk.size());
      Kokkos::deep_copy(l.blk, h);
    }
    Loc loc;
    loc.blk = l.blk;
    for (int a = 0; a < 3; ++a) {
      loc.lo[a] = l.lo[a];
      loc.n[a] = l.n[a];
    }
    loc.nvoid = l.nblocks;
    return loc;
  }

  // The block lookup of one level from the coordinates of its blocks.
  static void lookup(LevelData& l, const std::vector<std::array<int, 3>>& coords, const LeftOut& solid = {}) {
    l.nblocks = int(coords.size());
    std::vector<std::array<int, 3>> places = coords;
    places.insert(places.end(), solid.places.begin(), solid.places.end());
    int hi[3] = {0, 0, 0};
    for (int a = 0; a < 3; ++a) {
      l.lo[a] = 1 << 30;
      hi[a] = -1;
    }
    for (const auto& c : places)
      for (int a = 0; a < 3; ++a) {
        l.lo[a] = std::min(l.lo[a], c[a]);
        hi[a] = std::max(hi[a], c[a]);
      }
    for (int a = 0; a < 3; ++a) l.n[a] = l.nblocks ? hi[a] - l.lo[a] + 1 : 1;
    if (!l.nblocks) l.lo[0] = l.lo[1] = l.lo[2] = 0;
    l.host_blk.assign(std::size_t(l.n[0]) * l.n[1] * l.n[2], l.nblocks);
    for (int k = 0; k < int(places.size()); ++k) {
      const auto& c = places[k];
      l.host_blk[c[0] - l.lo[0] + std::size_t(l.n[0]) * (c[1] - l.lo[1] + std::size_t(l.n[1]) *
                                                         (c[2] - l.lo[2]))] = k < l.nblocks ? k : solid.block;
    }
    l.blk = LocView();  // locator() makes it again
  }

  // New blocks during a run: the bodies stay as they are, with their markers, sums and state.
  // The force field of the last step goes with the blocks that stay (a block with the same
  // coordinates on the same level); new blocks have none. So every block that held a forced
  // cell in the last step must be one that stays, with its populations as they were: the
  // populations hold half of that force, and blocks that are made anew are made without it.
  // refined_follow.hpp asks for such blocks before the change; here it is checked.
  void keep(const std::vector<std::vector<std::array<int, 3>>>& coords) {
    const std::vector<LevelData> was = lev_;  // the lookups before, the same arrays
    for (const Body& b : bodies_)
      if (b.level >= int(coords.size()))
        throw std::logic_error("lattiflow: internal error, the level of an immersed body is gone");
    lev_.resize(coords.size());
    for (std::size_t L = 0; L < coords.size(); ++L) {
      LevelData& l = lev_[L];
      lookup(l, coords[L]);
      if (l.bodies.empty()) continue;
      Kokkos::View<int*, DeviceT> from("lattiflow::refined_ibm_from", l.nblocks);
      auto host = Kokkos::create_mirror_view(from);
      for (int k = 0; k < l.nblocks; ++k) {
        const auto& c = coords[L][k];
        const int x[3] = {c[0] * B, c[1] * B, c[2] * B};
        const int old = host_block(was[L], int(L), x);
        host(k) = old == was[L].nblocks ? -1 : old;
      }
      Kokkos::deep_copy(from, host);
      for (auto& f : l.field) {
        const CView now("lattiflow::refined_ibm_field", Shape::cells, l.nblocks + 1);
        Kokkos::parallel_for(
            "lattiflow::refined_ibm_blocks_stay", Kokkos::RangePolicy<Exec>(0, l.nblocks),
            IbmFieldStays<CView, Kokkos::View<int*, DeviceT>>{now, f, from, Shape::cells});
        f = now;
      }
      l.mom = FView("lattiflow::refined_ibm_moments", Shape::cells, l.mom.extent(1), l.nblocks + 1);
    }
    for (const Body& b : bodies_) {
      int lo[3], hi[3];
      if (!region_inside(was[b.level], b, b.c_forced, 2, lo, hi) ||
          !region_inside(lev_[b.level], b, b.c_forced, 2, lo, hi))
        throw std::logic_error("lattiflow: internal error, new blocks at the immersed body " +
                               std::to_string(int(b.id)) + ": a block that its markers forced "
                               "in the last step is not one that stays");
      check_region(b, "run");
    }
  }

  // Put body k on the finest level that holds its centre (with adaptive refinement: on its
  // level), make its markers there and add them to that level's marker set. check: it must
  // lie inside the cells of that level (check_region()).
  void place(int k, const char* when, bool check) {
    Body& b = bodies_[k];
    const bool file = std::string(when) == "load_checkpoint";
    int L = int(lev_.size()) - 1;
    if (b.want >= 0 && (file || when == std::string("build"))) {  // the blocks follow the flow
      if (b.want > L)
        throw std::runtime_error(std::string("lattiflow::RefinedSolver::") + when +
                                 ": there are no blocks on level " + std::to_string(b.want) +
                                 ", the level of the immersed body " + std::to_string(int(b.id)) +
                                 (file ? " (the run that wrote the file had other levels for its "
                                         "bodies: give them the same max_level)" : ""));
      L = b.want;
    } else {
      for (; L > 0; --L) {
        int x[3] = {0, 0, 0};
        for (int a = 0; a < D; ++a) x[a] = int(std::floor(std::ldexp(b.c_level0[a], L)));
        if (host_block(L, x) != lev_[L].nblocks) break;
      }
    }
    const double f = std::ldexp(1.0, L);
    MarkerSet ms = b.porous ? MarkerSet{} : b.markers(f);
    std::array<double, 3> c;
    if (b.porous) {
      c = {b.c_level0[0] * f, b.c_level0[1] * f, D == 3 ? b.c_level0[2] * f : b.c_level0[2]};
      b.radius = b.radius0 * f;
    } else {
      centre_radius(ms, b, f, c, b.radius);
    }
    b.level = L;
    for (int a = 0; a < 3; ++a) b.s.c[a] = b.c_start[a] = c[a];
    const std::vector<std::array<double, 3>> inside = b.inside_at(L);
    b.volume = double(inside.size());
    if (b.spring) {
      b.dyn.m = b.mount.mass * std::ldexp(1.0, L * D);
      b.dyn.k = b.mount.stiffness * std::ldexp(1.0, L * (D - 2));
      b.dyn.c = 2 * b.mount.damping * std::sqrt(b.dyn.k * b.dyn.m);
      b.dyn.I[2][2] = b.mount.inertia * std::ldexp(1.0, L * (D + 2));
      b.dyn.kt = b.mount.torsion * std::ldexp(1.0, L * D);
      b.dyn.ct = 2 * b.mount.damping * std::sqrt(b.dyn.kt * b.dyn.I[2][2]);
      if (b.density > 0) b.dyn.set_free(b.density, b.shape, D, f);
      for (int a = 0; a < 3; ++a) b.dyn.w[a] = b.W[a] / f;  // per step of the level
      b.inside = MView("lattiflow::refined_ibm_inside", inside.size());
      auto h = Kokkos::create_mirror_view(b.inside);
      for (std::size_t p = 0; p < inside.size(); ++p)
        for (int a = 0; a < 3; ++a) h(p, a) = a < D ? inside[p][a] - c[a] : 0.0;
      Kokkos::deep_copy(b.inside, h);
      if (!b.porous) add_inner_markers(ms, inside, D);
    }
    apply_motion(b);
    for (int a = 0; a < 3; ++a) b.v_last[a] = b.s.V[a];
    for (int a = 0; a < 3; ++a) b.c_forced[a] = b.s.c[a];
    if (check) check_region(b, when);

    // markers of the level: current positions of its bodies, then the new one
    LevelData& l = lev_[L];
    std::vector<std::array<double, 3>> pos;
    std::vector<double> w;
    std::vector<int> who;
    if (l.pos.extent(0) > 0) {
      auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.pos);
      auto hw = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.w);
      auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.body);
      for (std::size_t m = 0; m < hp.extent(0); ++m) {
        pos.push_back({hp(m, 0), hp(m, 1), hp(m, 2)});
        w.push_back(hw(m));
        who.push_back(hb(m));
      }
    }
    b.local = int(l.bodies.size());
    l.bodies.push_back(k);
    for (std::size_t m = 0; m < ms.pos.size(); ++m) {
      pos.push_back(ms.pos[m]);
      w.push_back(ms.weight[m]);
      who.push_back(b.local);
    }
    const std::size_t n = pos.size();
    l.pos = MView("lattiflow::refined_ibm_pos", n);
    l.force = MView("lattiflow::refined_ibm_force", n);
    l.dforce = MView("lattiflow::refined_ibm_dforce", n);
    l.w = WView("lattiflow::refined_ibm_weight", n);
    l.body = IView("lattiflow::refined_ibm_body", n);
    l.acc = AccView("lattiflow::refined_ibm_sums", n);
    l.state = BView("lattiflow::refined_ibm_state", l.bodies.size());
    l.state_host = Kokkos::create_mirror_view(l.state);
    l.nsub = 0;
    auto hp = Kokkos::create_mirror_view(l.pos);
    auto hw = Kokkos::create_mirror_view(l.w);
    auto hb = Kokkos::create_mirror_view(l.body);
    for (std::size_t m = 0; m < n; ++m) {
      for (int a = 0; a < 3; ++a) hp(m, a) = pos[m][a];
      hw(m) = w[m];
      hb(m) = who[m];
    }
    Kokkos::deep_copy(l.pos, hp);
    Kokkos::deep_copy(l.w, hw);
    Kokkos::deep_copy(l.body, hb);
    if (l.mom.extent(0) == 0)  // + the void block (zeros)
      for (auto& f : l.field) f = CView("lattiflow::refined_ibm_field", Shape::cells, l.nblocks + 1);
    const std::size_t nmom = b.spring && !b.porous ? 7 : 4;
    if (l.mom.extent(1) < nmom)
      l.mom = FView("lattiflow::refined_ibm_moments", Shape::cells, nmom, l.nblocks + 1);
  }

  std::vector<Body> bodies_;
  std::vector<LevelData> lev_;
  std::array<int, 3> nb0_{1, 1, 1};  // level-0 blocks per direction
  std::array<double, 3> gravity_{};  // of the level-0 step, for the free bodies
  bool built_ = false;
  Change next_ = Change::Place;  // at_next_change()
};

}  // namespace lattiflow::detail

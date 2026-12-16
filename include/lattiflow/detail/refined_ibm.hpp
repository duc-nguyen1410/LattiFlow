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
// Per step of level L, in step_level() (refined_impl.hpp):
//   forcing(L)  BlockIbmMoments (rho, u0 in a box around each body; also
//               clears the force field there), then kIbmIterations x
//               (IbmInterpolate, IbmSpread), then IbmAccumulate (force and
//               torque of the step, in level-0 units, for boundary_force())
//   stream + collide with the field added to the cell force (RefinedIbmField)
//   move(L)     IbmMove and the body centres
//
// Units: the user sees level-0 lattice units everywhere (positions in
// level-0 cells, force per level-0 step, angular velocity per level-0 step);
// velocities are the same number on every level (acoustic scaling). Inside,
// a body on level L works in level-L cells and steps.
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

#include "lattiflow/detail/checkpoint.hpp"
#include "lattiflow/detail/ibm.hpp"
#include "lattiflow/detail/refined_blocks.hpp"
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
template <int Dim, int B, class LocView>
struct BlockLocator {
  using Shape = BlockShape<Dim, B>;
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
// uniform force and buoyancy, as in BlockStreamCollide.
template <class S, int B, class FView, class FlagView, class NbrView, class ScalarsT, class Loc,
          class MomV, class CV, class Real>
struct BlockIbmMoments {
  using Shape = BlockShape<S::dim, B>;
  FView g;  // post-collision populations at t (level's cur, halos filled)
  FlagView flags;
  NbrView nbr;
  ScalarsT sc;
  Real fx, fy, fz;
  Loc loc;
  MomV mom;  // (cell, 4, block): rho, u0
  CV f0, f1, f2;
  int x0, y0, z0, bx, by;  // box origin (may be negative) and size in x, y
  int nx, ny, nz;          // level grid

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
                  : double(read_up<S, B>(g, nbr, x, y, z, b, i));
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
    velocity(rho, jx, jy, jz, Fx, Fy, Fz, ux, uy, uz);
    mom(p, 0, b) = Real(rho);
    mom(p, 1, b) = Real(ux);
    mom(p, 2, b) = Real(uy);
    mom(p, 3, b) = Real(uz);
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
template <class S, class Exec, class Real, int B>
class RefinedIbm {
 public:
  static constexpr int D = S::dim;
  using Shape = BlockShape<D, B>;
  using DeviceT = Kokkos::Device<Exec, typename Exec::memory_space>;
  using FView = Kokkos::View<Real***, Kokkos::LayoutLeft, DeviceT>;
  using CView = Kokkos::View<Real**, Kokkos::LayoutLeft, DeviceT>;
  using MView = Kokkos::View<double* [3], Kokkos::LayoutRight, DeviceT>;
  using WView = Kokkos::View<double*, DeviceT>;
  using IView = Kokkos::View<int*, DeviceT>;
  using BView = Kokkos::View<BodyState*, DeviceT>;
  using AccView = Kokkos::View<double* [6], Kokkos::LayoutRight, DeviceT>;
  using LocView = Kokkos::View<int*, DeviceT>;
  using Loc = BlockLocator<D, B, LocView>;
  using Field = RefinedIbmField<Real, DeviceT>;
  // Markers of the body with its placement scaled by f (f = 2^L: level-L cells).
  using MarkerFn = std::function<MarkerSet(double f)>;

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
  // grid exists, else by placed_all() at the end of build().
  void add(CellId id, MarkerFn markers, double volume0, const GeometryOptions& o) {
    if (o.method == WallMethod::Interpolated || o.method == WallMethod::Staircase)
      throw std::invalid_argument(
          "lattiflow::RefinedSolver::add_geometry: WallMethod::Staircase is not available here: "
          "put a staircase body in the geometry function of build(), or use the interpolated "
          "wall (WallMethod::Interpolated, a body at rest) or the immersed boundary method "
          "(WallMethod::IBM)");
    if (o.spring.mass > 0)
      throw std::invalid_argument(
          "lattiflow::RefinedSolver::add_geometry: spring-mounted bodies are not supported on the "
          "refined solver yet (use Solver)");
    Body b;
    b.id = id;
    b.markers = std::move(markers);
    b.volume0 = volume0;
    const MarkerSet ms = b.markers(1.0);
    if (ms.pos.empty())
      throw std::invalid_argument("lattiflow::RefinedSolver::add_geometry: the body has no surface");
    centre_radius(ms, b.c_level0, b.radius0);
    b.radius0 += kIbmRetraction;  // the surface, not the markers
    b.V = o.velocity;
    b.W = o.angular_velocity;
    if (D == 2) b.V[2] = b.W[0] = b.W[1] = 0.0;
    bodies_.push_back(std::move(b));
    if (built_) {
      try {
        place(int(bodies_.size()) - 1, "add_geometry");
      } catch (...) {
        bodies_.pop_back();
        throw;
      }
    }
  }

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

  // After build(): the block lookup of every level (coords: block
  // coordinates per level; nb0: level-0 blocks per direction), then place
  // the bodies.
  void built(const std::vector<std::vector<std::array<int, 3>>>& coords, std::array<int, 3> nb0) {
    nb0_ = nb0;
    lev_.assign(coords.size(), LevelData{});
    for (std::size_t L = 0; L < coords.size(); ++L) {
      LevelData& l = lev_[L];
      l.nblocks = int(coords[L].size());
      int hi[3] = {0, 0, 0};
      for (int a = 0; a < 3; ++a) {
        l.lo[a] = 1 << 30;
        hi[a] = -1;
      }
      for (const auto& c : coords[L])
        for (int a = 0; a < 3; ++a) {
          l.lo[a] = std::min(l.lo[a], c[a]);
          hi[a] = std::max(hi[a], c[a]);
        }
      for (int a = 0; a < 3; ++a) l.n[a] = l.nblocks ? hi[a] - l.lo[a] + 1 : 1;
      if (!l.nblocks) l.lo[0] = l.lo[1] = l.lo[2] = 0;
      l.host_blk.assign(std::size_t(l.n[0]) * l.n[1] * l.n[2], l.nblocks);
      for (int k = 0; k < l.nblocks; ++k) {
        const auto& c = coords[L][k];
        l.host_blk[c[0] - l.lo[0] + std::size_t(l.n[0]) * (c[1] - l.lo[1] + std::size_t(l.n[1]) *
                                                           (c[2] - l.lo[2]))] = k;
      }
    }
    built_ = true;
    for (int b = 0; b < int(bodies_.size()); ++b) place(b, "build");
  }

  void set_motion(CellId id, std::array<double, 3> v, std::array<double, 3> w) {
    Body& b = body(id, "set_body_motion");
    if (D == 2) v[2] = w[0] = w[1] = 0.0;
    b.V = v;
    b.W = w;
    if (b.level >= 0) apply_motion(b);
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
    return b.V;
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

  void save(CheckpointWriter& w) const {
    for (const Body& b : bodies_) {
      w.value(b.V);
      w.value(b.W);
      w.value(b.s);
      w.array(b.v_last, 3);
      w.array(b.inertia_sum, 3);
    }
    for (const LevelData& l : lev_) {
      if (l.bodies.empty()) continue;
      w.value(l.nsub);
      write_view(w, l.pos);
      write_view(w, l.acc);
      for (const CView& f : l.field) write_view(w, f, false);
    }
  }

  void load(CheckpointReader& r) {
    for (Body& b : bodies_) {
      b.V = r.value<std::array<double, 3>>();
      b.W = r.value<std::array<double, 3>>();
      b.s = r.value<BodyState>();
      r.array(b.v_last, 3, "body velocity");
      r.array(b.inertia_sum, 3, "body inertia");
    }
    for (LevelData& l : lev_) {
      if (l.bodies.empty()) continue;
      l.nsub = r.value<int>();
      read_view(r, l.pos, "IBM marker positions");
      read_view(r, l.acc, "IBM marker forces");
      for (const CView& f : l.field) read_view(r, f, "IBM force field", false);
    }
  }

  // ---- time stepping --------------------------------------------------------
  // Start of a level-0 step: clear the force sums of boundary_force().
  void begin_step() {
    for (LevelData& l : lev_) {
      if (l.bodies.empty()) continue;
      Kokkos::deep_copy(l.acc, 0.0);
      l.nsub = 0;
    }
    for (Body& b : bodies_)
      for (double& v : b.inertia_sum) v = 0;
  }

  // IBM force field of level L for the step about to run (before
  // stream-collide): g = the level's populations at t, halos filled.
  template <class FlagView, class NbrView, class ScalarsT>
  void forcing(int L, const FView& g, const FlagView& flags, const NbrView& nbr,
               const ScalarsT& sc, const Real (&fl)[3], std::array<int, 3> n) {
    LevelData& l = lev_[L];
    const double fs = std::ldexp(1.0, -L * (D - 1));
    for (int k : l.bodies) {
      Body& b = bodies_[k];
      check_region(b, "run");
      for (int a = 0; a < 3; ++a) {  // inertia of the enclosed fluid (level-0 units)
        b.inertia_sum[a] += b.volume * (b.s.V[a] - b.v_last[a]) * fs;
        b.v_last[a] = b.s.V[a];
      }
      l.state_host(b.local) = b.s;
    }
    Kokkos::deep_copy(l.state, l.state_host);
    Kokkos::deep_copy(l.force, 0.0);
    const Loc loc = locator(L);
    using Moments = BlockIbmMoments<S, B, FView, FlagView, NbrView, ScalarsT, Loc, FView, CView, Real>;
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
                                   n[0], n[1], n[2]});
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
    Kokkos::parallel_for("lattiflow::refined_ibm_accumulate", markers,
                         IbmAccumulate<MView, WView, AccView>{l.pos, l.force, l.w, l.acc,
                                                               std::ldexp(1.0, -L), fs});
    ++l.nsub;
  }

  // After the stream-collide of level L: move the markers and centres.
  void move(int L) {
    LevelData& l = lev_[L];
    Kokkos::parallel_for("lattiflow::refined_ibm_move",
                         Kokkos::RangePolicy<Exec>(0, int(l.pos.extent(0))),
                         IbmMove<MView, IView, BView>{l.pos, l.body, l.state});
    for (int k : l.bodies)
      for (int a = 0; a < 3; ++a) bodies_[k].s.c[a] += bodies_[k].s.V[a];
  }

 private:
  struct Body {
    CellId id = 0;
    MarkerFn markers;
    double volume0 = 0;                    // enclosed area / volume, level-0 units
    std::array<double, 3> c_level0{};      // centre from level-0 markers (before placing)
    double radius0 = 0;                    // surface radius bound, level-0 units
    std::array<double, 3> V{}, W{};        // prescribed motion (W per level-0 step)
    int level = -1;                        // -1: not placed yet (before build())
    int local = 0;                         // index among the bodies of its level
    BodyState s{};                         // level-L cells, per level-L step
    double c_start[3] = {0, 0, 0};         // centre when placed (level-L cells)
    double radius = 0;                     // largest marker distance (level-L cells)
    double volume = 0;                     // level-L cell volumes
    double v_last[3] = {0, 0, 0};
    double inertia_sum[3] = {0, 0, 0};     // level-0 units, this level-0 step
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
    FView mom;  // (cell, 4, block)
    int nsub = 0;
  };

  static void centre_radius(const MarkerSet& ms, std::array<double, 3>& c, double& radius) {
    double wsum = 0;
    c = {0.0, 0.0, 0.0};
    for (std::size_t m = 0; m < ms.pos.size(); ++m) {
      wsum += ms.weight[m];
      for (int a = 0; a < 3; ++a) c[a] += ms.weight[m] * ms.pos[m][a];
    }
    for (int a = 0; a < 3; ++a) c[a] /= wsum;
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
  // wrapped periodically), or nblocks.
  int host_block(int L, const int* x) const {
    const LevelData& l = lev_[L];
    int bb[3] = {0, 0, 0};
    for (int a = 0; a < D; ++a) {
      const int nl = (nb0_[a] << L) * B;
      bb[a] = wrap_far(x[a], nl) / B - l.lo[a];
      if (bb[a] < 0 || bb[a] >= l.n[a]) return l.nblocks;
    }
    return l.host_blk[bb[0] + std::size_t(l.n[0]) * (bb[1] + std::size_t(l.n[1]) * bb[2])];
  }

  // Every level-L cell within 3 cells of the body's box (the delta support of
  // 2 cells plus one) must belong to level L. Checked per block.
  void check_region(const Body& b, const char* when) const {
    const int L = b.level;
    int lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
    for (int a = 0; a < D; ++a) {
      lo[a] = int(std::floor(b.s.c[a] - b.radius)) - 3;
      hi[a] = int(std::ceil(b.s.c[a] + b.radius)) + 3;
    }
    int x[3] = {0, 0, 0};
    const auto fail = [&]() {
      const double f = std::ldexp(1.0, -L);
      const std::string msg =
          std::string("lattiflow::RefinedSolver::") + when + ": the immersed body " +
          std::to_string(int(b.id)) + " (on level " + std::to_string(L) +
          ") must lie inside level " + std::to_string(L) + " with at least 3 level-" +
          std::to_string(L) + " cells to a level interface, but its region [" +
          std::to_string(lo[0] * f) + ", " + std::to_string(hi[0] * f) + "] x [" +
          std::to_string(lo[1] * f) + ", " + std::to_string(hi[1] * f) +
          "] (level-0 units) leaves it; refine around it with Refinement::near {" +
          std::to_string(int(b.id)) + ", level} or a RefineBox covering its path";
      if (std::string(when) == "run") throw std::runtime_error(msg);  // it moved there
      throw std::invalid_argument(msg);
    };
    // the corners of every block the box touches (box edges included)
    for (x[2] = (D == 3 ? lo[2] : 0); x[2] <= (D == 3 ? hi[2] + B : 0); x[2] += B)
      for (x[1] = lo[1]; x[1] <= hi[1] + B; x[1] += B)
        for (x[0] = lo[0]; x[0] <= hi[0] + B; x[0] += B) {
          int y[3] = {std::min(x[0], hi[0]), std::min(x[1], hi[1]), D == 3 ? std::min(x[2], hi[2]) : 0};
          if (host_block(L, y) == lev_[L].nblocks) fail();
        }
  }

  void apply_motion(Body& b) {
    const double f = std::ldexp(1.0, -b.level);  // level-0 step = 2^L level-L steps
    for (int a = 0; a < 3; ++a) {
      b.s.V[a] = b.V[a];
      b.s.W[a] = b.W[a] * f;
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

  // Put body k on the finest level that holds its centre, make its markers
  // there and add them to that level's marker set.
  void place(int k, const char* when) {
    Body& b = bodies_[k];
    int L = int(lev_.size()) - 1;
    for (; L > 0; --L) {
      int x[3] = {0, 0, 0};
      for (int a = 0; a < D; ++a) x[a] = int(std::floor(std::ldexp(b.c_level0[a], L)));
      if (host_block(L, x) != lev_[L].nblocks) break;
    }
    const double f = std::ldexp(1.0, L);
    const MarkerSet ms = b.markers(f);
    std::array<double, 3> c;
    centre_radius(ms, c, b.radius);
    b.level = L;
    for (int a = 0; a < 3; ++a) b.s.c[a] = b.c_start[a] = c[a];
    b.volume = b.volume0 * std::pow(f, D);
    apply_motion(b);
    for (int a = 0; a < 3; ++a) b.v_last[a] = b.s.V[a];
    check_region(b, when);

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
    if (l.mom.extent(0) == 0) {  // + the void block (zeros)
      for (auto& f : l.field) f = CView("lattiflow::refined_ibm_field", Shape::cells, l.nblocks + 1);
      l.mom = FView("lattiflow::refined_ibm_moments", Shape::cells, 4, l.nblocks + 1);
    }
  }

  std::vector<Body> bodies_;
  std::vector<LevelData> lev_;
  std::array<int, 3> nb0_{1, 1, 1};  // level-0 blocks per direction
  bool built_ = false;
};

}  // namespace lattiflow::detail

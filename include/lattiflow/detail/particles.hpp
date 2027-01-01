// Particles (Solver::add_particles), for both solvers: tracers, points that follow the velocity, and grains,
// small spheres with a weight. A step of its own after each flow step; the kernels of the flow do not know them.
//
//   between ....... the velocity between two points of the grid, one of them maybe in a wall
//   wall_number ... what a cell is for the tracers: fluid, inside a curved wall, wall, slip wall, outlet
//   Square ........ the cells around a point, and the value between them
//   GridSampler ... velocity and wall number at a point of the regular grid
//   BlockSampler .. the same on a refined grid
//   TracerStep .... one time step of a tracer
//   GrainLaw ...... the forces on a grain
//   GrainStep ..... one time step of a grain
//   Tracers ....... the positions, in groups (one per add_particles)
//
// Positions are in level-0 cells (cell i spans [i, i + 1]), in double, and count the crossings of
// periodic sides. Time scheme (Heun, second order), with v the velocity at the tracer before the step and
// U the velocity after it: x* = x + v, x' = x + (v + U(x*)) / 2, then v = U(x'). Grains: docs/algorithms/particles.md.
#pragma once

#include <Kokkos_Core.hpp>

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/output/checkpoint.hpp"

namespace lattiflow::detail {

// The wall number d of a cell: > 0 in the fluid (the distance to a curved wall beside it, else 1), between
// 0 and kAtWall inside a curved wall (minus the distance), or one of these.
constexpr double kAtWall = -10.0, kAtInlet = -20.0, kAtSlip = -30.0, kAtOpen = -40.0;
constexpr double kTracerGone = 1e300;  // in place of v: the tracer has left the flow and stays where it is
constexpr double kWallSlack = 1e-9;    // cells: a point on the wall counts as fluid

struct TracerValue {
  double u[3];
  double d;
};

// A becomes the value at the fraction t of the way from A to B along `axis`. From the fluid to a wall the
// velocity goes linearly to that of the wall, reached at the wall; beyond it the point is not fluid.
KOKKOS_INLINE_FUNCTION void between(int axis, double t, TracerValue& A, const TracerValue& B) {
  const bool fa = A.d > 0.0, fb = B.d > 0.0;
  if (fa == fb && A.d > kAtWall && B.d > kAtWall) {
    for (int k = 0; k < 3; ++k) A.u[k] += t * (B.u[k] - A.u[k]);
    A.d += t * (B.d - A.d);
    return;
  }
  if (!fa && !fb) {
    if (t >= 0.5) A = B;
    return;
  }
  const TracerValue F = fa ? A : B, W = fa ? B : A;
  const double s = fa ? t : 1.0 - t;  // from the fluid
  const bool curved = W.d > kAtWall;
  const double q = curved ? F.d / (F.d - W.d) : 0.5, w = Kokkos::fmin(s / q, 1.0);  // the wall is at q
  const bool inside = s > q + kWallSlack;
  A = F;
  if (W.d == kAtSlip)
    A.u[axis] += w * (W.u[axis] - F.u[axis]);
  else if (W.d != kAtOpen)
    for (int k = 0; k < 3; ++k) A.u[k] += w * (W.u[k] - F.u[k]);
  if (!curved)
    A.d = inside ? W.d : F.d;
  else
    A.d = inside ? Kokkos::fmin(F.d + s * (W.d - F.d), -1e-12) : Kokkos::fmax(F.d + s * (W.d - F.d), 1e-12);
}

// The square or cube of 2^D cells that a point was in (bit a of the index: the upper one along axis a). The
// two places of a step nearly always lie in the same one, which is then read once.
template <int D>
struct Square {
  TracerValue c[1 << D];
  int lo[3];
  int lev = -1;  // of the cells; -1: nothing read yet
  double time;
  KOKKOS_INLINE_FUNCTION bool is(int l, const int* i) const {
    bool same = l == lev;
    for (int a = 0; a < D; ++a) same = same && lo[a] == i[a];
    return same;
  }
  KOKKOS_INLINE_FUNCTION void set(int l, const int* i) {
    lev = l;
    for (int a = 0; a < D; ++a) lo[a] = i[a];
  }
  // The value at the fractions t.
  template <bool Walls>
  KOKKOS_INLINE_FUNCTION TracerValue mix(const double* t) const {
    bool plain = true;
    if constexpr (Walls)
      for (const TracerValue& v : c) plain = plain && v.d >= 1.0;
    if (plain) {
      TracerValue r{{0.0, 0.0, 0.0}, 1.0};
      for (int j = 0; j < D; ++j) {
        double e[1 << D];
        for (int k = 0; k < (1 << D); ++k) e[k] = c[k].u[j];
        for (int a = 0; a < D; ++a)
          for (int k = 0; k < (1 << (D - 1 - a)); ++k) e[k] = e[2 * k] + t[a] * (e[2 * k + 1] - e[2 * k]);
        r.u[j] = e[0];
      }
      return r;
    }
    TracerValue e[1 << D];
    for (int k = 0; k < (1 << D); ++k) e[k] = c[k];
    for (int a = 0; a < D; ++a)
      for (int k = 0; k < (1 << (D - 1 - a)); ++k) {
        between(a, t[a], e[2 * k], e[2 * k + 1]);
        e[k] = e[2 * k];
      }
    return e[0];
  }
};

// The two cells (periodic, n of them) around position p, and where p lies between their centres.
KOKKOS_INLINE_FUNCTION void around(double p, int n, int& lo, int& hi, double& t) {
  const double c = p - 0.5, f = Kokkos::floor(c);
  t = c - f;
  if (f >= 0.0 && f < n) {
    lo = int(f);
  } else {
    lo = int((long long)(f) % n);
    if (lo < 0) lo += n;
  }
  hi = lo + 1 == n ? 0 : lo + 1;
}

// The distance of a cell to a curved wall that its links meet at the fractions s_i: that of the plane
// g . x = 1 with g . c_i = 1 / s_i (least squares).
struct WallPlane {
  double m[6] = {}, r[3] = {};
  bool any = false;
  KOKKOS_INLINE_FUNCTION void add(double cx, double cy, double cz, double s) {
    const double v = 1.0 / Kokkos::fmax(s, 1e-3);
    m[0] += cx * cx, m[1] += cx * cy, m[2] += cx * cz, m[3] += cy * cy, m[4] += cy * cz, m[5] += cz * cz;
    r[0] += v * cx, r[1] += v * cy, r[2] += v * cz;
    any = true;
  }
  KOKKOS_INLINE_FUNCTION double distance() const {
    const double e = 1e-5 * (m[0] + m[3] + m[5]);  // too few links: the shortest g
    const double a = m[0] + e, b = m[1], c = m[2], d = m[3] + e, f = m[4], h = m[5] + e;
    const double c0 = d * h - f * f, c1 = c * f - b * h, c2 = b * f - c * d;
    const double det = a * c0 + b * c1 + c * c2;
    const double g0 = (c0 * r[0] + c1 * r[1] + c2 * r[2]) / det;
    const double g1 = (c1 * r[0] + (a * h - c * c) * r[1] + (b * c - a * f) * r[2]) / det;
    const double g2 = (c2 * r[0] + (b * c - a * f) * r[1] + (a * d - b * b) * r[2]) / det;
    return Kokkos::clamp(1.0 / Kokkos::sqrt(g0 * g0 + g1 * g1 + g2 * g2), 1e-3, 2.0);
  }
};

// The wall number of a cell. kinds(id): that of a boundary without curved walls (wall_kinds). own(i): the
// fraction at which link i of this fluid cell meets a curved wall, beside(i): the same for the link that
// comes from the cell at +c_i to this solid cell; < 0: none.
template <class S, class Kinds, class Own, class Beside>
KOKKOS_INLINE_FUNCTION double wall_number(CellId id, const Kinds& kinds, const Own& own, const Beside& beside) {
  WallPlane plane;
  for (int i = 1; i < S::Q; ++i) {
    const double q = is_boundary(id) ? beside(i) : own(i);
    if (q >= 0.0) plane.add(S::cx(i), S::cy(i), S::cz(i), is_boundary(id) ? 1.0 - q : q);
  }
  if (plane.any) return is_boundary(id) ? -plane.distance() : plane.distance();
  return is_boundary(id) ? double(kinds(id)) : 1.0;
}

// kinds of wall_number(): from the table of the boundaries (host); curved: the ids of the bodies with an
// interpolated wall.
template <class DeviceT, class HostTable, class Ids>
Kokkos::View<float*, DeviceT> wall_kinds(const HostTable& table, const Ids& curved) {
  Kokkos::View<float*, DeviceT> kinds("lattiflow::tracer_kinds", kMaxBoundaryIds);
  const auto h = Kokkos::create_mirror_view(kinds);
  for (int id = 0; id < kMaxBoundaryIds; ++id) {
    const auto& e = table(id);
    h(id) = float(e.type == kBcSlip ? kAtSlip : e.type != kBcBounceBack ? kAtOpen : e.local_rho ? kAtWall : kAtInlet);
  }
  for (CellId id : curved) h(id) = -1.0f;
  Kokkos::deep_copy(kinds, h);
  return kinds;
}

// ---- where the velocity comes from ---------------------------------------------------------------
// Cell(x, y, z) gives the TracerValue of a cell of the regular grid.
template <int D, bool Walls, class Cell>
struct GridSampler {
  Cell cell;
  int n[3];
  KOKKOS_INLINE_FUNCTION int parts(const double*) const { return 1; }
  KOKKOS_INLINE_FUNCTION TracerValue at(const double* p, double, Square<D>& s) const {
    int i[2][3] = {{0, 0, 0}, {0, 0, 0}};
    double t[3];
    for (int a = 0; a < D; ++a) around(p[a], n[a], i[0][a], i[1][a], t[a]);
    if (!s.is(0, i[0])) {
      for (int k = 0; k < (1 << D); ++k) s.c[k] = cell(i[k & 1][0], i[(k >> 1) & 1][1], i[k >> 2][2]);
      s.set(0, i[0]);
    }
    return s.template mix<Walls>(t);
  }
};

// The velocity of all cells, computed before.
template <int D, bool Walls, class VectorView, class WallView>
struct FieldCell {
  VectorView u;
  WallView wall;
  KOKKOS_INLINE_FUNCTION TracerValue operator()(int x, int y, int z) const {
    TracerValue v{{u(0, x, y, z), u(1, x, y, z), 0.0}, 1.0};
    if constexpr (D == 3) v.u[2] = u(2, x, y, z);
    if constexpr (Walls) v.d = wall(x, y, z);
    return v;
  }
};

// The blocks of a refined grid. Values are per level (block, interior cell, component): the velocity
// before and after the level-0 step, and the wall numbers.
template <int D, int B, class ValuesView, class WallView, class TreeView>
struct BlockSampler {
  Kokkos::Array<ValuesView, 8> old, now;
  Kokkos::Array<WallView, 8> wall;  // not allocated: no boundaries
  TreeView tree;                    // node of BlockTree -> its first child or -1, its block
  int nb[3];                        // level-0 blocks

  // The level of the block that holds cell i of level `lev`, at most lev; lev + 1: finer blocks do.
  KOKKOS_INLINE_FUNCTION int leaf(int lev, const int* i, int& block) const {
    const int k[3] = {i[0] / B, i[1] / B, i[2] / B};
    int node = (k[0] >> lev) + nb[0] * ((k[1] >> lev) + nb[1] * (k[2] >> lev));
    for (int s = lev - 1;; --s) {
      if (tree(node, 0) < 0) {
        block = tree(node, 1);
        return lev - 1 - s;
      }
      if (s < 0) return lev + 1;
      node = tree(node, 0) + ((k[0] >> s) & 1) + 2 * ((k[1] >> s) & 1) + 4 * ((k[2] >> s) & 1);
    }
  }
  // Cell i of level `lev` in block b, at the time t of the step (0 .. 1).
  KOKKOS_INLINE_FUNCTION TracerValue cell(int lev, int b, const int* i, double t) const {
    const int r = i[0] % B + B * (i[1] % B + B * (i[2] % B));
    TracerValue v{{now[lev](b, r, 0), now[lev](b, r, 1), now[lev](b, r, 2)}, 1.0};
    if (t < 1.0)
      for (int k = 0; k < D; ++k) v.u[k] = old[lev](b, r, k) + t * (v.u[k] - old[lev](b, r, k));
    if (wall[lev].data() != nullptr) v.d = wall[lev](b, r);
    return v;
  }
  // Cell i of level `lev`; under finer blocks the mean of the cells in it. coarser: a coarser block has it.
  KOKKOS_INLINE_FUNCTION TracerValue value(int lev, const int* i, double t, bool& coarser) const {
    int b = 0;
    const int l = leaf(lev, i, b);
    if (l == lev) return cell(lev, b, i, t);
    if (l < lev) {
      coarser = true;
      return {};
    }
    TracerValue sum{}, solid{};
    int fluid = 0;
    for (int c = 0; c < (1 << D); ++c) {
      int j[3] = {2 * i[0] + (c & 1), 2 * i[1] + ((c >> 1) & 1), 2 * i[2] + (c >> 2)}, m = lev + 1;
      for (; leaf(m, j, b) > m; ++m)
        for (int a = 0; a < 3; ++a) j[a] *= 2;
      const TracerValue v = cell(m, b, j, t);
      if (v.d > 0.0) {
        ++fluid;
        for (int k = 0; k < 3; ++k) sum.u[k] += v.u[k];
        sum.d += v.d;
      } else {
        solid = v;
      }
    }
    if (2 * fluid < (1 << D)) return solid;
    for (int k = 0; k < 3; ++k) sum.u[k] /= fluid;
    sum.d /= fluid;
    return sum;
  }
  // The block at point w (inside the grid): its level and number.
  KOKKOS_INLINE_FUNCTION int find(const double* w, int& block) const {
    int k[3] = {0, 0, 0}, lev = 0;
    for (int a = 0; a < D; ++a) k[a] = int(w[a] / B);
    int node = k[0] + nb[0] * (k[1] + nb[1] * k[2]);
    while (tree(node, 0) >= 0) {
      ++lev;
      node = tree(node, 0);
      for (int a = 0; a < D; ++a) node += (int(w[a] * (1 << lev) / B) & 1) << a;
    }
    block = tree(node, 1);
    return lev;
  }
  KOKKOS_INLINE_FUNCTION void inside(const double* p, double* w) const {
    for (int a = 0; a < D; ++a) {
      const double n = nb[a] * B;
      w[a] = p[a] - n * Kokkos::floor(p[a] / n);
      if (!(w[a] < n)) w[a] = 0.0;
    }
  }
  KOKKOS_INLINE_FUNCTION int parts(const double* p) const {
    double w[3];
    int b;
    inside(p, w);
    return 1 << find(w, b);
  }
  KOKKOS_INLINE_FUNCTION TracerValue at(const double* p, double time, Square<D>& s) const {
    double w[3], t[3];
    int b;
    inside(p, w);
    if (s.lev >= 0 && s.time == time) {
      int lo[3], hi;
      for (int a = 0; a < D; ++a) around(w[a] * (1 << s.lev), (nb[a] * B) << s.lev, lo[a], hi, t[a]);
      if (s.is(s.lev, lo)) return s.template mix<true>(t);
    }
    const int own = find(w, b);
    for (int lev = own;; --lev) {
      int i[2][3] = {{0, 0, 0}, {0, 0, 0}};
      bool here = lev == own, coarser = false;  // here: all in the block of the point
      for (int a = 0; a < D; ++a) {
        around(w[a] * (1 << lev), (nb[a] * B) << lev, i[0][a], i[1][a], t[a]);
        here = here && i[0][a] / B == i[1][a] / B;
      }
      for (int k = 0; k < (1 << D); ++k) {
        const int j[3] = {i[k & 1][0], i[(k >> 1) & 1][1], i[k >> 2][2]};
        s.c[k] = here ? cell(lev, b, j, time) : value(lev, j, time, coarser);
      }
      if (coarser && lev > 0) continue;
      s.time = time;
      s.set(here ? lev : -1, i[0]);  // here: every point between these cells is in this block
      return s.template mix<true>(t);
    }
  }
};

// ---- the step ---------------------------------------------------------------------------------------
// One time step of tracer n, in U.parts() equal parts (2^L on level L of a refined grid, so that no part
// crosses more than one cell). A new place in a wall is not taken: then the tracer moves along one axis
// after the other, where that keeps it in the fluid.
template <int D, class Sampler, class XView>
struct TracerStep {
  Sampler U;
  XView x, v;

  KOKKOS_INLINE_FUNCTION void operator()(const int n) const {
    if (v(n, 0) == kTracerGone) return;
    double p[3] = {x(n, 0), x(n, 1), x(n, 2)}, w[3] = {v(n, 0), v(n, 1), v(n, 2)};
    const int m = U.parts(p);
    const double h = 1.0 / m;
    bool gone = false;
    Square<D> s;
    for (int part = 1; part <= m && !gone; ++part) {
      const double t = part * h;
      double q[3] = {p[0], p[1], p[2]};
      for (int k = 0; k < D; ++k) q[k] = p[k] + h * w[k];
      TracerValue a = U.at(q, t, s);
      for (int k = 0; k < D; ++k) q[k] = p[k] + 0.5 * h * (w[k] + a.u[k]);
      a = U.at(q, t, s);
      if (a.d > 0.0) {
        for (int k = 0; k < D; ++k) p[k] = q[k];
      } else {
        for (int k = 0; k < D && !gone; ++k) {
          const double before = p[k];
          p[k] = q[k];
          a = U.at(p, t, s);
          gone = a.d == kAtOpen || (a.d == kAtInlet && a.u[k] != 0.0);  // through an outlet or an inlet
          if (!(a.d > 0.0) && !gone) p[k] = before;
        }
        a = U.at(p, t, s);
      }
      for (int k = 0; k < D; ++k) w[k] = a.u[k];
    }
    for (int k = 0; k < D; ++k) x(n, k) = p[k], v(n, k) = w[k];
    if (gone) v(n, 0) = kTracerGone;
  }
};

// The velocity at the tracers from `first` on, and how many of them are not in the fluid.
template <int D, class Sampler, class XView>
struct TracerStart {
  Sampler U;
  XView x, v;

  KOKKOS_INLINE_FUNCTION void operator()(const int n, int& outside) const {
    const double p[3] = {x(n, 0), x(n, 1), x(n, 2)};
    Square<D> s;
    const TracerValue a = U.at(p, 1.0, s);
    for (int k = 0; k < 3; ++k) v(n, k) = a.u[k];
    if (a.d > 0.0) return;
    v(n, 0) = kTracerGone;
    ++outside;
  }
};

// ---- grains -----------------------------------------------------------------------------------------
constexpr double kGrainNew = 2e300;  // in place of the velocity: that of the flow at the next start of a run

// The equation of a grain, V its velocity and U that of the flow at its place (docs/algorithms/particles.md):
//   dV/dt = (U - V) phi / tau + a + beta DU/Dt,   phi = 1 + 0.15 Re^0.687,   Re = |U - V| d / nu.
struct GrainLaw {
  double tau;   // response time of a slow grain, with the added mass
  double beta;  // 3 / (2 density + 1), the density over that of the fluid
  double re;    // d / nu
  double a[3];  // (1 - beta) times gravity
  GrainLaw(double diameter, double density, const std::array<double, 3>& g, double nu)
      : beta(3.0 / (2.0 * density + 1.0)), re(diameter / nu) {
    tau = diameter * diameter / (12.0 * beta * nu);
    for (int k = 0; k < 3; ++k) a[k] = (1.0 - beta) * g[k];
  }
  KOKKOS_INLINE_FUNCTION double response(double slip) const {
    return tau / (1.0 + 0.15 * Kokkos::pow(slip * re, 0.687));
  }
};

// The exact solution of dV/dt = (R - V) / tau over a step h, z = h / tau, for R linear in time from R0 to R1:
//   V' = V + e (R0 - V) + c (R1 - R0),   x' = x + h (V + c (R0 - V) + b (R1 - R0)).
struct Relax {
  double e, c, b;
  KOKKOS_INLINE_FUNCTION explicit Relax(double z) {
    e = -Kokkos::expm1(-z);
    if (z > 0.02) {
      c = 1.0 - e / z;
      b = 0.5 - c / z;
    } else {
      c = z * (1.0 / 2 - z * (1.0 / 6 - z * (1.0 / 24 - z * (1.0 / 120 - z / 720))));
      b = z * (1.0 / 6 - z * (1.0 / 24 - z * (1.0 / 120 - z / 720)));
    }
  }
};

template <int D>
KOKKOS_INLINE_FUNCTION double length(const double* a) {
  double s = 0.0;
  for (int k = 0; k < D; ++k) s += a[k] * a[k];
  return Kokkos::sqrt(s);
}

// (S . grad) U at the point p, where U is A: the change over a thousandth of S.
template <int D, class Sampler>
KOKKOS_INLINE_FUNCTION void along(const Sampler& U, const double* p, const double* S, const TracerValue& A, double t,
                                  Square<D>& s, double* out) {
  double q[3] = {p[0], p[1], p[2]};
  for (int k = 0; k < D; ++k) q[k] += 1e-3 * S[k];
  const TracerValue B = U.at(q, t, s);
  for (int k = 0; k < D; ++k) out[k] = (B.u[k] - A.u[k]) / 1e-3;
}

// One time step of grain n, in U.parts() parts. w: its velocity; v: that of the flow at its place; g: the change of
// v along the slip v - w. A grain that meets a wall stays there for good (w = kTracerGone), and so does one that
// has left through an outlet.
template <int D, class Sampler, class XView>
struct GrainStep {
  Sampler U;
  XView x, v, w, g;
  GrainLaw law;

  KOKKOS_INLINE_FUNCTION void operator()(const int n) const {
    if (w(n, 0) == kTracerGone) return;
    double p[3] = {x(n, 0), x(n, 1), x(n, 2)}, u[3], V[3], G[3];
    for (int k = 0; k < 3; ++k) u[k] = v(n, k), V[k] = w(n, k), G[k] = g(n, k);
    const int m = U.parts(p);
    const double h = 1.0 / m;
    bool gone = false;
    Square<D> s;
    for (int part = 1; part <= m && !gone; ++part) {
      const double t = part * h;
      double q[3] = {p[0], p[1], p[2]}, S[3], G1[3] = {G[0], G[1], G[2]}, R0[3], R1[3];
      for (int k = 0; k < D; ++k) S[k] = u[k] - V[k];
      const double slip = length<D>(S);
      double tau = law.response(slip);
      const Relax r(h / tau);
      for (int k = 0; k < D; ++k)  // first with the flow as it was
        q[k] = p[k] + h * (V[k] + r.c * (u[k] + tau * law.a[k] - V[k]));
      const TracerValue A = U.at(q, t, s);
      const auto ends = [&](const TracerValue& E, int k) {  // R at both ends of the step, U going from u to E
        const double f = law.a[k] + law.beta * (E.u[k] - u[k]) / h;
        R0[k] = u[k] + tau * (f + law.beta * G[k]);
        R1[k] = E.u[k] + tau * (f + law.beta * G1[k]);
      };
      for (int k = 0; k < D; ++k) {
        ends(A, k);
        S[k] = A.u[k] - V[k] - r.e * (R0[k] - V[k]) - r.c * (R1[k] - R0[k]);
      }
      along<D>(U, q, S, A, t, s, G1);
      tau = law.response(0.5 * (slip + length<D>(S)));
      const Relax c(h / tau);
      for (int k = 0; k < D; ++k) {
        ends(A, k);
        q[k] = p[k] + h * (V[k] + c.c * (R0[k] - V[k]) + c.b * (R1[k] - R0[k]));
      }
      const TracerValue E = U.at(q, t, s);
      if (!(E.d > 0.0)) {
        gone = true;
        stop(p, q, t, s);
        break;
      }
      for (int k = 0; k < D; ++k) {
        ends(E, k);
        V[k] += c.e * (R0[k] - V[k]) + c.c * (R1[k] - R0[k]);
        p[k] = q[k];
        u[k] = E.u[k];
        S[k] = u[k] - V[k];
      }
      along<D>(U, p, S, E, t, s, G);
    }
    for (int k = 0; k < D; ++k) x(n, k) = p[k], v(n, k) = u[k], w(n, k) = V[k], g(n, k) = G[k];
    if (gone) w(n, 0) = kTracerGone;
  }

  // p becomes the last point in the fluid on the way from p to q, exactly on the face of the cells if the wall
  // is one, or the first point in an outlet.
  KOKKOS_INLINE_FUNCTION void stop(double* p, const double* q, double t, Square<D>& s) const {
    double in = 0.0, out = 1.0, to[3] = {p[0], p[1], p[2]};
    bool open = U.at(q, t, s).d == kAtOpen;
    for (int i = 0; i < 40; ++i) {
      const double mid = 0.5 * (in + out);
      for (int k = 0; k < D; ++k) to[k] = p[k] + mid * (q[k] - p[k]);
      const double d = U.at(to, t, s).d;
      (d > 0.0 ? in : out) = mid;
      if (!(d > 0.0)) open = d == kAtOpen;
    }
    for (int k = 0; k < D; ++k) {
      p[k] += (open ? out : in) * (q[k] - p[k]);
      const double face = Kokkos::round(128.0 * p[k]) / 128.0;  // of a cell of level 7 or coarser
      if (!open && Kokkos::fabs(p[k] - face) < 2.0 * kWallSlack) p[k] = face;
    }
  }
};

// v and g of the grains from the state, as at the end of a step.
template <int D, class Sampler, class XView>
struct GrainStart {
  Sampler U;
  XView x, v, w, g;

  KOKKOS_INLINE_FUNCTION void operator()(const int n) const {
    if (w(n, 0) == kTracerGone) return;
    const double p[3] = {x(n, 0), x(n, 1), x(n, 2)};
    Square<D> s;
    const TracerValue A = U.at(p, 1.0, s);
    if (!(A.d > 0.0)) {  // the wall has come to it
      w(n, 0) = kTracerGone;
      return;
    }
    double S[3] = {0.0, 0.0, 0.0}, G[3] = {0.0, 0.0, 0.0};
    if (w(n, 0) == kGrainNew)
      for (int k = 0; k < 3; ++k) w(n, k) = A.u[k];
    for (int k = 0; k < D; ++k) S[k] = A.u[k] - w(n, k);
    along<D>(U, p, S, A, 1.0, s, G);
    for (int k = 0; k < 3; ++k) v(n, k) = A.u[k], g(n, k) = G[k];
  }
};

template <int D, class Exec>
class Tracers {
 public:
  using XView = Kokkos::View<double* [3], Kokkos::LayoutRight, Kokkos::Device<Exec, typename Exec::memory_space>>;

  bool any() const { return count() > 0; }
  int count() const { return int(x_.extent(0)); }
  bool any_grains() const { return w_.extent(0) > 0; }

  // with(fn) calls fn with the sampler of the flow as it is. diameter, density: 0 for tracers.
  template <class With>
  int add(const std::vector<double>& start, double diameter, double density, const With& with) {
    const bool grains = diameter != 0.0 || density != 0.0;
    if (grains && !(diameter > 0.0 && density > 0.0 && std::isfinite(diameter) && std::isfinite(density)))
      throw std::invalid_argument("lattiflow::add_particles: give both the diameter and the density, each > 0, or none");
    if (start.empty() || start.size() % 3 != 0)
      throw std::invalid_argument("lattiflow::add_particles: the positions must be a list of points (x, y, z), "
                                  "at least one");
    const XView x = x_, v = v_;
    const int old = count(), n = int(start.size() / 3);
    for (std::size_t k = 0; k < start.size(); ++k)
      if (!(std::abs(start[k]) < 1e9)) not_in_the_fluid(int(k / 3), &start[k / 3 * 3]);
    x_ = XView("lattiflow::tracers", old + n);
    v_ = XView("lattiflow::tracer_velocity", old + n);
    const auto added = std::make_pair(old, old + n);
    if (old > 0) Kokkos::deep_copy(Kokkos::subview(x_, std::make_pair(0, old), Kokkos::ALL), x);
    const auto h = Kokkos::create_mirror_view(x_);
    Kokkos::deep_copy(h, x_);
    for (int k = 0; k < n; ++k)
      for (int a = 0; a < 3; ++a) h(old + k, a) = start[std::size_t(k) * 3 + a];
    Kokkos::deep_copy(x_, h);
    int outside = 0;
    with([&](const auto& U) { outside = this->start(U, old, old + n); });
    if (outside > 0) {
      const auto hv = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v_);
      int k = added.first;
      while (hv(k, 0) != kTracerGone) ++k;
      x_ = x;
      v_ = v;
      not_in_the_fluid(k - old, &start[std::size_t(k - old) * 3]);
    }
    size_.push_back(n);
    grain_.push_back({diameter, density});
    if (grains || any_grains()) {
      Kokkos::resize(w_, old + n);
      Kokkos::resize(g_, old + n);
      Kokkos::deep_copy(Kokkos::subview(w_, added, Kokkos::ALL), kGrainNew);
    }
    return int(size_.size()) - 1;
  }

  std::vector<double> positions(int group) const {
    if (group < 0 || group >= int(size_.size()))
      throw std::invalid_argument("lattiflow::particle_positions: no particles with the number " + std::to_string(group));
    int first = 0;
    for (int g = 0; g < group; ++g) first += size_[g];
    const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), x_);
    return std::vector<double>(h.data() + 3 * std::size_t(first), h.data() + 3 * std::size_t(first + size_[group]));
  }

  // Over the grains that move: the largest Reynolds number, and the largest speed (cells per step). 0: tracers.
  std::array<double, 2> limits(int group, double nu) const {
    double slip = 0.0, speed = 0.0;
    int first = 0;
    for (int k = 0; k < group; ++k) first += size_.at(k);
    if (grain_.at(group)[0] == 0.0) return {0.0, 0.0};
    const XView v = v_, w = w_;
    Kokkos::parallel_reduce(
        "lattiflow::grain_limits", Kokkos::RangePolicy<Exec>(first, first + size_[group]),
        KOKKOS_LAMBDA(const int n, double& a, double& b) {
          if (w(n, 0) >= kTracerGone) return;
          const double V[3] = {w(n, 0), w(n, 1), w(n, 2)}, S[3] = {v(n, 0) - V[0], v(n, 1) - V[1], v(n, 2) - V[2]};
          a = Kokkos::fmax(a, length<D>(S));
          b = Kokkos::fmax(b, length<D>(V));
        },
        Kokkos::Max<double>(slip), Kokkos::Max<double>(speed));
    return {slip * grain_[group][0] / nu, speed};
  }

  // The velocity at the tracers `first` to `last`, from the state before a run. Returns how many are not in
  // the fluid: those stay where they are.
  template <class Sampler>
  int start(const Sampler& U, int first, int last) const {
    int outside = 0;
    Kokkos::parallel_reduce("lattiflow::tracers_start", Kokkos::RangePolicy<Exec>(first, last),
                            TracerStart<D, Sampler, XView>{U, x_, v_}, outside);
    return outside;
  }
  // Before the first step of a run.
  template <class Sampler>
  void start_run(const Sampler& U) const {
    each_kind([&](int first, int last, int grain) {
      if (grain < 0)
        this->start(U, first, last);
      else
        Kokkos::parallel_for("lattiflow::grains_start", Kokkos::RangePolicy<Exec>(first, last),
                             GrainStart<D, Sampler, XView>{U, x_, v_, w_, g_});
    });
  }
  // gravity and the viscosity nu of the flow: for the grains.
  template <class Sampler>
  void step(const Sampler& U, const std::array<double, 3>& gravity, double nu) const {
    each_kind([&](int first, int last, int grain) {
      if (grain < 0)
        Kokkos::parallel_for("lattiflow::tracers", Kokkos::RangePolicy<Exec>(first, last),
                             TracerStep<D, Sampler, XView>{U, x_, v_});
      else
        Kokkos::parallel_for("lattiflow::grains", Kokkos::RangePolicy<Exec>(first, last),
                             GrainStep<D, Sampler, XView>{
                                 U, x_, v_, w_, g_, GrainLaw(grain_[grain][0], grain_[grain][1], gravity, nu)});
    });
  }

  // In a checkpoint: the positions, and the velocities of the grains; run() starts from the velocity of the state.
  std::string summary() const {
    std::string s;
    for (std::size_t k = 0; k < size_.size(); ++k)
      s += (s.empty() ? "" : " + ") + std::to_string(size_[k]) + (grain_[k][0] > 0.0 ? " with a weight" : "");
    return s;
  }
  void save(CheckpointWriter& w) const {
    if (any()) write_view(w, x_);
    if (any_grains()) write_view(w, w_);
  }
  void load(CheckpointReader& r) const {
    if (any()) read_view(r, x_, "positions of the particles");
    if (any_grains()) read_view(r, w_, "velocities of the particles");
  }

 private:
  [[noreturn]] static void not_in_the_fluid(int k, const double* p) {
    std::string at = std::to_string(p[0]);
    for (int a = 1; a < D; ++a) at += ", " + std::to_string(p[a]);
    throw std::invalid_argument("lattiflow::add_particles: point " + std::to_string(k) + ", (" + at +
                                ") in cells, is not in the fluid (in a wall or a body, or outside the domain)");
  }
  // fn(first, last, group) for each group of grains, and with group = -1 for the tracers between them.
  template <class Fn>
  void each_kind(const Fn& fn) const {
    int first = 0, last = 0;
    for (std::size_t k = 0; k < size_.size(); ++k) {
      if (grain_[k][0] > 0.0) {
        if (last > first) fn(first, last, -1);
        fn(last, last + size_[k], int(k));
        first = last + size_[k];
      }
      last += size_[k];
    }
    if (last > first) fn(first, last, -1);
  }

  XView x_, v_;
  XView w_, g_;            // GrainStep; empty without grains
  std::vector<int> size_;  // of each group
  std::vector<std::array<double, 2>> grain_;  // diameter and density of each group, 0: tracers
};

}  // namespace lattiflow::detail

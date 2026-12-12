// Immersed boundary method (internal): multi-direct forcing (Wang et al.
// 2008) with Peskin's 4-point delta function, for bodies with prescribed
// rigid motion.
//
// A body is a set of Lagrangian markers X_m on its surface, each standing for
// a patch of area (3D) or length (2D) w_m (lattice units). Every time step,
// before the stream-collide kernel:
//   rho, u0 = (j + F_other / 2) / rho  in a box around each body (IbmMoments)
//   f = 0, F_m = 0; repeat kIbmIterations times
//     u_m  = sum_x (u0 + f / (2 rho)) delta(x - X_m)   (IbmInterpolate)
//     dF_m = 2 rho_m (U_m - u_m)         (U_m: velocity of the body surface)
//     F_m += dF_m,  f(x) += dF_m w_m delta(x - X_m)    (IbmSpread)
// then stream-collide with f added to the body force, and move the markers
// (IbmMove). The force on the body is -sum_m F_m w_m (plus the inertia of the
// fluid enclosed by the body). Details: docs/methods.md §13.
#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <tuple>
#include <vector>

#include "lattiflow/detail/boundary_table.hpp"
#include "lattiflow/detail/grid.hpp"
#include "lattiflow/geometry.hpp"

namespace lattiflow::detail {

inline constexpr int kIbmIterations = 4;
inline constexpr double kIbmSpacing = 0.7;  // largest marker spacing (cells)
// Markers sit this far (cells) inside the surface, which offsets the
// thickness of the diffuse interface (Breugem 2012). 0.5 was calibrated on
// circular Couette flow (torque) and checked on Schafer-Turek 2D-1 (C_D):
// both within 0.6 %, against +9 % and +5.6 % without retraction.
inline constexpr double kIbmRetraction = 0.5;

// Peskin (2002) 4-point regularised delta function, support |r| < 2.
KOKKOS_FORCEINLINE_FUNCTION double peskin4(double r) {
  r = r < 0 ? -r : r;
  if (r < 1) return 0.125 * (3 - 2 * r + Kokkos::sqrt(1 + 4 * r - 4 * r * r));
  if (r < 2) return 0.125 * (5 - 2 * r - Kokkos::sqrt(-7 + 12 * r - 4 * r * r));
  return 0;
}

// Markers of a surface in lattice coordinates, with weights (patch area /
// length); spacing <= max_spacing.
struct MarkerSet {
  std::vector<std::array<double, 3>> pos;
  std::vector<double> weight;
};

// Merge markers closer than about h (a mesh finer than the grid would give
// far more markers than needed): one marker per bin of size h, at the
// weighted mean position, carrying the summed weight.
inline MarkerSet merge_markers(const MarkerSet& in, double h) {
  struct Acc {
    double p[3] = {0, 0, 0}, w = 0;
  };
  std::map<std::tuple<long, long, long>, Acc> bins;
  for (std::size_t m = 0; m < in.pos.size(); ++m) {
    const auto& x = in.pos[m];
    Acc& a = bins[{long(std::floor(x[0] / h)), long(std::floor(x[1] / h)),
                   long(std::floor(x[2] / h))}];
    for (int k = 0; k < 3; ++k) a.p[k] += in.weight[m] * x[k];
    a.w += in.weight[m];
  }
  MarkerSet out;
  for (const auto& [key, a] : bins) {
    if (a.w <= 0) continue;
    out.pos.push_back({a.p[0] / a.w, a.p[1] / a.w, a.p[2] / a.w});
    out.weight.push_back(a.w);
  }
  return out;
}

inline MarkerSet make_markers(const Mesh& mesh, const Placement& p, double max_spacing,
                              double retract) {
  using V3 = std::array<double, 3>;
  std::vector<std::array<V3, 3>> tris;
  double volume = 0;  // signed: > 0 if the triangle normals point outwards
  for (const auto& t : mesh.triangles) {
    std::array<V3, 3> tri;
    for (int k = 0; k < 3; ++k)
      for (int a = 0; a < 3; ++a) tri[k][a] = p.scale * mesh.vertices[t[k]][a] + p.offset[a];
    const V3 &a = tri[0], &b = tri[1], &c = tri[2];
    volume += a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) +
              a[2] * (b[0] * c[1] - b[1] * c[0]);
    tris.push_back(tri);
  }
  const double inward = volume > 0 ? -retract : retract;
  const auto len = [](const V3& a, const V3& b) {
    return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                     (a[2] - b[2]) * (a[2] - b[2]));
  };
  MarkerSet m;
  while (!tris.empty()) {  // split triangles until every edge is short enough
    const auto t = tris.back();
    tris.pop_back();
    if (std::max({len(t[0], t[1]), len(t[1], t[2]), len(t[2], t[0])}) > max_spacing) {
      V3 m01, m12, m20;
      for (int a = 0; a < 3; ++a) {
        m01[a] = 0.5 * (t[0][a] + t[1][a]);
        m12[a] = 0.5 * (t[1][a] + t[2][a]);
        m20[a] = 0.5 * (t[2][a] + t[0][a]);
      }
      tris.push_back({t[0], m01, m20});
      tris.push_back({t[1], m12, m01});
      tris.push_back({t[2], m20, m12});
      tris.push_back({m01, m12, m20});
      continue;
    }
    V3 c, u, v;
    for (int a = 0; a < 3; ++a) {
      c[a] = (t[0][a] + t[1][a] + t[2][a]) / 3;
      u[a] = t[1][a] - t[0][a];
      v[a] = t[2][a] - t[0][a];
    }
    const V3 n = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
    const double nn = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (nn == 0) continue;
    for (int a = 0; a < 3; ++a) c[a] += inward * n[a] / nn;
    m.pos.push_back(c);
    m.weight.push_back(0.5 * nn);
  }
  return merge_markers(m, max_spacing);
}

inline MarkerSet make_markers(const Polygon& poly, const Placement& p, double max_spacing,
                              double retract) {
  MarkerSet m;
  const std::size_t n = poly.points.size();
  double area = 0;  // signed: > 0 counter-clockwise
  for (std::size_t k = 0; k < n; ++k) {
    const auto& a = poly.points[k];
    const auto& b = poly.points[(k + 1) % n];
    area += a[0] * b[1] - a[1] * b[0];
  }
  const double inward = area > 0 ? retract : -retract;  // +-1 scale keeps orientation
  for (std::size_t k = 0; k < n; ++k) {
    const auto& a = poly.points[k];
    const auto& b = poly.points[(k + 1) % n];
    const double ax = p.scale * a[0] + p.offset[0], ay = p.scale * a[1] + p.offset[1];
    const double bx = p.scale * b[0] + p.offset[0], by = p.scale * b[1] + p.offset[1];
    const double l = std::hypot(bx - ax, by - ay);
    if (l == 0) continue;
    const double nx = -(by - ay) / l * inward, ny = (bx - ax) / l * inward;  // left normal
    const int pieces = std::max(1, int(std::ceil(l / max_spacing)));
    for (int s = 0; s < pieces; ++s) {
      const double f = (s + 0.5) / pieces;
      m.pos.push_back({ax + f * (bx - ax) + nx, ay + f * (by - ay) + ny, 0.5});
      m.weight.push_back(l / pieces);
    }
  }
  return merge_markers(m, max_spacing);
}

// Rigid motion of one body during the current time step.
struct BodyState {
  double c[3];     // centre of rotation
  double V[3];     // translational velocity
  double W[3];     // angular velocity
  double R[3][3];  // rotation by W over one time step
};

// Rotation by the angle |W| about W (Rodrigues).
inline void step_rotation(BodyState& s) {
  const double a = std::sqrt(s.W[0] * s.W[0] + s.W[1] * s.W[1] + s.W[2] * s.W[2]);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) s.R[i][j] = i == j;
  if (a == 0) return;
  const double k[3] = {s.W[0] / a, s.W[1] / a, s.W[2] / a}, c = std::cos(a), sn = std::sin(a);
  const double K[3][3] = {{0, -k[2], k[1]}, {k[2], 0, -k[0]}, {-k[1], k[0], 0}};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) s.R[i][j] = c * (i == j) + sn * K[i][j] + (1 - c) * k[i] * k[j];
}

// Density and velocity without the IBM force, u0 = (j + F_other / 2) / rho,
// from the post-streaming moments of the cells in a box around a body
// (once per time step). Boundary cells get rho = 0 and are skipped later.
template <class S, class Real, class FView, class FlagView, class ForcingT, class MomView>
struct IbmMoments {
  FView f;  // post-collision populations of the previous step
  FlagView flags;
  ForcingT forcing;  // every force except the IBM field
  MomView mom;       // (x, y, z, 4): rho, u0
  int x0, y0, z0, bx, by;  // box origin (may be negative) and size in x, y
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const int idx) const {
    const int x = ((x0 + idx % bx) % nx + nx) % nx;
    const int y = ((y0 + (idx / bx) % by) % ny + ny) % ny;
    const int z = S::dim == 3 ? ((z0 + idx / (bx * by)) % nz + nz) % nz : 0;
    if (is_boundary(flags(x, y, z))) {
      mom(x, y, z, 0) = 0;
      return;
    }
    double rho = 0, j[3] = {0, 0, 0};
    for (int i = 0; i < S::Q; ++i) {  // pull streaming, plain bounce-back
      const int xs = wrap(x - S::cx(i), nx), ys = wrap(y - S::cy(i), ny);
      const int zs = S::dim == 3 ? wrap(z - S::cz(i), nz) : 0;
      const double fi = is_boundary(flags(xs, ys, zs)) ? double(f(x, y, z, S::opp(i)))
                                                       : double(f(xs, ys, zs, i));
      rho += fi;
      j[0] += fi * S::cx(i);
      j[1] += fi * S::cy(i);
      j[2] += fi * S::cz(i);
    }
    double fx, fy, fz;
    forcing.at(x, y, z, fx, fy, fz);
    mom(x, y, z, 0) = Real(rho);
    mom(x, y, z, 1) = Real((j[0] + 0.5 * fx) / rho);
    mom(x, y, z, 2) = Real((j[1] + 0.5 * fy) / rho);
    mom(x, y, z, 3) = Real((j[2] + 0.5 * fz) / rho);
  }
};

// Interpolate the velocity at each marker, u = u0 + f / (2 rho) with the IBM
// field f built so far, and add the force correction.
template <int Dim, class MomView, class CView, class MView, class IView, class BView>
struct IbmInterpolate {
  MomView mom;
  CView fx, fy, fz;
  MView pos;
  IView body;
  BView state;
  MView force, dforce;  // accumulated F_m and this iteration's dF_m
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const int m) const {
    const double X[3] = {pos(m, 0), pos(m, 1), pos(m, 2)};
    int i0[3];
    for (int a = 0; a < 3; ++a) i0[a] = int(Kokkos::floor(X[a] - 0.5)) - 1;
    double dx[4], dy[4], dz[4] = {1, 0, 0, 0};
    for (int k = 0; k < 4; ++k) {
      dx[k] = peskin4(X[0] - (i0[0] + k + 0.5));
      dy[k] = peskin4(X[1] - (i0[1] + k + 0.5));
      if constexpr (Dim == 3) dz[k] = peskin4(X[2] - (i0[2] + k + 0.5));
    }
    double rho_m = 0, u_m[3] = {0, 0, 0};
    for (int dk = 0; dk < (Dim == 3 ? 4 : 1); ++dk)
      for (int dj = 0; dj < 4; ++dj)
        for (int di = 0; di < 4; ++di) {
          const double d = dx[di] * dy[dj] * dz[dk];
          if (d == 0) continue;
          const int x = ((i0[0] + di) % nx + nx) % nx, y = ((i0[1] + dj) % ny + ny) % ny;
          const int z = Dim == 3 ? ((i0[2] + dk) % nz + nz) % nz : 0;
          const double rho = mom(x, y, z, 0);
          if (rho == 0) continue;  // boundary cell
          const double h = 0.5 / rho;
          rho_m += d * rho;
          u_m[0] += d * (mom(x, y, z, 1) + h * fx(x, y, z));
          u_m[1] += d * (mom(x, y, z, 2) + h * fy(x, y, z));
          if constexpr (Dim == 3) u_m[2] += d * (mom(x, y, z, 3) + h * fz(x, y, z));
        }
    const BodyState& s = state(body(m));
    const double r[3] = {X[0] - s.c[0], X[1] - s.c[1], X[2] - s.c[2]};
    const double U[3] = {s.V[0] + s.W[1] * r[2] - s.W[2] * r[1],
                         s.V[1] + s.W[2] * r[0] - s.W[0] * r[2],
                         s.V[2] + s.W[0] * r[1] - s.W[1] * r[0]};
    for (int a = 0; a < 3; ++a) {
      const double dF = a < Dim ? 2.0 * rho_m * (U[a] - u_m[a]) : 0.0;
      dforce(m, a) = dF;
      force(m, a) += dF;
    }
  }
};

// Spread dF_m w_m delta(x - X_m) onto the IBM force field.
template <int Dim, class Real, class MView, class WView, class CView>
struct IbmSpread {
  MView pos, dforce;
  WView weight;
  CView fx, fy, fz;
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const int m) const {
    const double X[3] = {pos(m, 0), pos(m, 1), pos(m, 2)};
    const double w = weight(m);
    const double F[3] = {dforce(m, 0) * w, dforce(m, 1) * w, dforce(m, 2) * w};
    int i0[3];
    for (int a = 0; a < 3; ++a) i0[a] = int(Kokkos::floor(X[a] - 0.5)) - 1;
    for (int dk = 0; dk < (Dim == 3 ? 4 : 1); ++dk)
      for (int dj = 0; dj < 4; ++dj)
        for (int di = 0; di < 4; ++di) {
          const int gx = i0[0] + di, gy = i0[1] + dj, gz = i0[2] + dk;
          double d = peskin4(X[0] - (gx + 0.5)) * peskin4(X[1] - (gy + 0.5));
          if constexpr (Dim == 3) d *= peskin4(X[2] - (gz + 0.5));
          if (d == 0) continue;
          const int x = (gx % nx + nx) % nx, y = (gy % ny + ny) % ny;
          const int z = Dim == 3 ? (gz % nz + nz) % nz : 0;
          Kokkos::atomic_add(&fx(x, y, z), Real(F[0] * d));
          Kokkos::atomic_add(&fy(x, y, z), Real(F[1] * d));
          if constexpr (Dim == 3) Kokkos::atomic_add(&fz(x, y, z), Real(F[2] * d));
        }
  }
};

// Move the markers over one time step: X <- c + V + R (X - c).
template <class MView, class IView, class BView>
struct IbmMove {
  MView pos;
  IView body;
  BView state;
  KOKKOS_FUNCTION void operator()(const int m) const {
    const BodyState& s = state(body(m));
    const double r[3] = {pos(m, 0) - s.c[0], pos(m, 1) - s.c[1], pos(m, 2) - s.c[2]};
    for (int a = 0; a < 3; ++a)
      pos(m, a) = s.c[a] + s.V[a] + s.R[a][0] * r[0] + s.R[a][1] * r[1] + s.R[a][2] * r[2];
  }
};

}  // namespace lattiflow::detail

// Immersed boundary method, host side (internal): Lagrangian markers on a
// body surface and the body's rigid motion over one time step. The per-step
// kernels are in ibm.hpp. Details: docs/algorithms/ibm.md, docs/methods.md §13.
//
// A body is a set of markers X_m on its surface, each standing for a patch of
// area (3D) or length (2D) w_m, in lattice units:
//   make_markers(mesh | polygon)  split the surface until every piece is
//                                 shorter than kIbmSpacing, one marker per
//                                 piece, moved kIbmRetraction inwards
//   merge_markers()               one marker per bin of size h
//   cells_inside()                centres of the cells inside the body
//   BodyState, step_rotation()    velocity and rotation of a body over a step
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <tuple>
#include <type_traits>
#include <vector>

#include "lattiflow/geometry.hpp"

namespace lattiflow::detail {

inline constexpr double kIbmSpacing = 0.7;  // largest marker spacing (cells)
// Markers sit this far (cells) inside the surface, which offsets the
// thickness of the diffuse interface (Breugem 2012). 0.5 was calibrated on
// circular Couette flow (torque) and checked on Schafer-Turek 2D-1 (C_D):
// both within 0.6 %, against +9 % and +5.6 % without retraction.
inline constexpr double kIbmRetraction = 0.5;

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

inline const std::vector<std::array<double, 3>>& corners(const Mesh& m) { return m.vertices; }
inline const std::vector<std::array<double, 2>>& corners(const Polygon& p) { return p.points; }

// Centres of the cells inside a body, in cells of a lattice of `grid` cells. A body across a side of the box
// keeps its cells beyond it, with coordinates outside the box as its markers have: the kernels wrap both. Only
// a body longer than the box is cut there, because its cells would count twice.
template <class Shape>
std::vector<std::array<double, 3>> cells_inside(const Shape& shape, const Placement& place,
                                                const std::array<int, 3>& grid) {
  constexpr int dim = std::is_same_v<Shape, Mesh> ? 3 : 2;
  const auto& points = corners(shape);
  std::array<int, 3> lo{0, 0, 0}, n{1, 1, 1};
  for (int a = 0; a < dim && !points.empty(); ++a) {  // rasterize() refuses a shape without points
    double least = INFINITY, most = -INFINITY;
    for (const auto& x : points) {
      least = std::min(least, place.scale * x[a] + place.offset[a]);
      most = std::max(most, place.scale * x[a] + place.offset[a]);
    }
    const bool cut = most - least > grid[a];
    lo[a] = cut ? 0 : int(std::floor(least)) - 1;
    n[a] = cut ? grid[a] : int(std::ceil(most)) + 1 - lo[a];
  }
  Directions rest;  // no links
  rest.q = 1;
  std::vector<std::array<double, 3>> cells;
  for (const std::int64_t i : rasterize(shape, place, n, rest, lo, false, grid).inside)
    cells.push_back({double(lo[0] + i / (std::int64_t(n[1]) * n[2])) + 0.5, double(lo[1] + i / n[2] % n[1]) + 0.5,
                     double(lo[2] + i % n[2]) + 0.5});
  return cells;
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

// Volume (2D: area), centre and moment of inertia about it of a shape of density 1 (lattice
// coordinates): the sum over the simplices (triangles, tetrahedra) between its faces and its first point.
struct ShapeMass {
  double volume = 0;
  std::array<double, 3> c{};
  double I[3][3] = {};
};
inline ShapeMass shape_mass(const std::vector<std::array<std::array<double, 3>, 3>>& faces, int dim) {
  ShapeMass s;
  if (faces.empty()) return s;
  const std::array<double, 3> o = faces[0][0];
  double first[3] = {}, S[3][3] = {};  // integrals of x and x x from o
  for (const auto& f : faces) {        // dim corners each
    double v[3][3] = {}, sum[3] = {};
    for (int k = 0; k < dim; ++k)
      for (int a = 0; a < dim; ++a) sum[a] += v[k][a] = f[k][a] - o[a];
    const double V = dim == 2 ? (v[0][0] * v[1][1] - v[0][1] * v[1][0]) / 2
                              : (v[0][0] * (v[1][1] * v[2][2] - v[1][2] * v[2][1]) -
                                 v[0][1] * (v[1][0] * v[2][2] - v[1][2] * v[2][0]) +
                                 v[0][2] * (v[1][0] * v[2][1] - v[1][1] * v[2][0])) / 6;
    s.volume += V;
    for (int a = 0; a < 3; ++a) {
      first[a] += V * sum[a] / (dim + 1);
      for (int b = 0; b < 3; ++b) {
        double t = sum[a] * sum[b];
        for (int k = 0; k < dim; ++k) t += v[k][a] * v[k][b];
        S[a][b] += V * t / ((dim + 1) * (dim + 2));
      }
    }
  }
  const double sign = s.volume < 0 ? -1 : 1;  // the other sense of rotation of the faces
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) S[a][b] = sign * (S[a][b] - first[a] * first[b] / s.volume);
  for (int a = 0; a < 3; ++a) {
    s.c[a] = o[a] + first[a] / s.volume;
    for (int b = 0; b < 3; ++b) s.I[a][b] = (a == b ? S[0][0] + S[1][1] + S[2][2] : 0.0) - S[a][b];
  }
  s.volume *= sign;
  return s;
}
inline ShapeMass shape_mass(const Polygon& poly, const Placement& p) {
  std::vector<std::array<std::array<double, 3>, 3>> f;
  const std::size_t n = poly.points.size();
  for (std::size_t k = 0; k < n; ++k) {
    const auto &a = poly.points[k], &b = poly.points[(k + 1) % n];
    f.push_back({{{p.scale * a[0] + p.offset[0], p.scale * a[1] + p.offset[1], 0.5},
                  {p.scale * b[0] + p.offset[0], p.scale * b[1] + p.offset[1], 0.5}, {}}});
  }
  return shape_mass(f, 2);
}
inline ShapeMass shape_mass(const Mesh& mesh, const Placement& p) {
  std::vector<std::array<std::array<double, 3>, 3>> f(mesh.triangles.size());
  for (std::size_t t = 0; t < f.size(); ++t)
    for (int k = 0; k < 3; ++k)
      for (int a = 0; a < 3; ++a) f[t][k][a] = p.scale * mesh.vertices[mesh.triangles[t][k]][a] + p.offset[a];
  return shape_mass(f, 3);
}

// Spring-mounted bodies: markers of a small weight on the fluid deep inside, one per 2^dim
// cells (the delta function sums to 1 on that spacing too). They keep it from sloshing: sound
// that runs to and fro inside the body, which the force on the body would feel through the
// smooth surface; without them light bodies become unstable after some 10^4 steps. What they
// give to the fluid inside is not part of the force on the body (spring_coupling.hpp).
// inside: the centres of the cells inside; deep: the cells a quarter of the body (at least 3
// cells) further along each axis are inside too. Nearer to the surface they would hold the
// fluid there as well and change the motion of the body.
inline constexpr double kInnerWeight = 0.0125;  // per cell
inline void add_inner_markers(MarkerSet& ms, const std::vector<std::array<double, 3>>& inside, int dim) {
  const auto cell = [](const std::array<double, 3>& p) {
    return std::array<int, 3>{int(std::floor(p[0])), int(std::floor(p[1])), int(std::floor(p[2]))};
  };
  std::set<std::array<int, 3>> cells;
  for (const auto& p : inside) cells.insert(cell(p));
  int step[3] = {0, 0, 0};
  for (int a = 0; a < dim && !inside.empty(); ++a) {
    const auto [lo, hi] = std::minmax_element(inside.begin(), inside.end(),
                                              [a](const auto& p, const auto& q) { return p[a] < q[a]; });
    step[a] = std::max(3, int(((*hi)[a] - (*lo)[a] + 1) / 4));
  }
  for (const auto& p : inside) {
    bool deep = true;
    for (int a = 0; a < dim; ++a) {
      std::array<int, 3> lo = cell(p), hi = lo;
      lo[a] -= step[a];
      hi[a] += step[a];
      deep = deep && cell(p)[a] % 2 == 0 && cells.count(lo) && cells.count(hi);
    }
    if (!deep) continue;
    ms.pos.push_back(p);
    ms.weight.push_back(kInnerWeight * (1 << dim));
  }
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

}  // namespace lattiflow::detail

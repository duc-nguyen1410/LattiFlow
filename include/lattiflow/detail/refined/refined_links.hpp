// Interpolated bounce-back for resting bodies on the refined solver
// (docs/algorithms/refined_step.md, "Curved walls"; the rule itself:
// boundary.hpp, Bouzidi et al. 2001).
//
//   BlockLinks ....... per level: the wall fractions q of the fluid cells next
//                      to a body, read by the kernels (device)
//   WallBody ......... a body added with RefinedSolver::add_geometry
//                      (WallMethod::Interpolated, or Auto at rest)
//   rasterize_body ... its cells and link fractions at one level (host)
//   make_block_links . the link table of one level from the block tables (host)
//
// A body is rasterised once per level, with the cell size of that level, by
// the regular solver's rasterize() (geometry.hpp) on a window around the
// body: a level-L cell is inside when its centre is, and q is the fraction of
// the link, in level-L cells, at which the true surface lies. The rule is
// local (the populations of one cell and of one neighbour at the same time)
// and has no time step or relaxation time in it, so every level uses it
// unchanged with its own q.
//
// The surface must lie inside one level: every fluid cell with a link to the
// body must have all its neighbours on its own level, and no fluid cell may
// have a cell of the body among its neighbours of another level (a halo cell
// has the id of the other level's cell, which is a different staircase).
// make_block_links() reports the place otherwise.
#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/refined/refined_blocks.hpp"
#include "lattiflow/detail/refined/refined_layout.hpp"
#include "lattiflow/geometry.hpp"

namespace lattiflow::detail {

// Link fractions of one level, as link_row / link_q of the regular solver
// (time_step.hpp). Empty views: no interpolated wall on this level.
template <class Device>
struct BlockLinks {
  Kokkos::View<int**, Kokkos::LayoutLeft, Device> row;   // (padded cell, block) -> row of q, or -1
  Kokkos::View<float**, Kokkos::LayoutRight, Device> q;  // (row, k): fraction of link k, < 0 = none
  // Row of padded cell p of block b, or -1.
  KOKKOS_FORCEINLINE_FUNCTION int at(int p, int b) const {
    return row.data() != nullptr ? row(p, b) : -1;
  }
  // Fraction of link k of row r (r = at(p, b)); < 0: plain bounce-back.
  KOKKOS_FORCEINLINE_FUNCTION double frac(int r, int k) const {
    return r >= 0 ? double(q(r, k)) : -1.0;
  }
};

// A resting body with an interpolated wall. Placement and box in level-0 units.
struct WallBody {
  CellId id = kFluid;
  std::variant<Polygon, Mesh> shape;
  Placement place;
  std::array<double, 3> lo{0.0, 0.0, 0.0}, hi{0.0, 0.0, 0.0};  // box around the placed body
  bool fluid_inside = false;  // GeometryOptions::fluid_inside: the cells outside the shape are solid
};

inline WallBody make_wall_body(CellId id, std::variant<Polygon, Mesh> shape, const Placement& place,
                               bool fluid_inside = false) {
  WallBody b;
  b.fluid_inside = fluid_inside;
  b.id = id;
  b.place = place;
  bool first = true;
  const auto add = [&](const double* x, int dim) {
    for (int a = 0; a < dim; ++a) {
      const double v = place.scale * x[a] + place.offset[a];
      b.lo[a] = first ? v : std::min(b.lo[a], v);
      b.hi[a] = first ? v : std::max(b.hi[a], v);
    }
    first = false;
  };
  if (const Polygon* p = std::get_if<Polygon>(&shape))
    for (const auto& x : p->points) add(x.data(), 2);
  else
    for (const auto& x : std::get<Mesh>(shape).vertices) add(x.data(), 3);
  b.shape = std::move(shape);
  return b;
}

// The body at one level: the window (lower corner and size, in that level's
// cells) that holds it, which cells of the window are solid, and the links.
struct WallRaster {
  bool outside = false;  // whether the cells around the window are solid (fluid inside the shape)
  std::array<int, 3> lo{0, 0, 0}, n{0, 0, 0};
  std::array<int, 3> grid{0, 0, 0};  // cells of this level over the whole domain
  std::vector<std::uint8_t> inside;  // window cells, C order: solid
  std::vector<Raster::Link> links;   // cell: index in `grid` (C order)
  bool has(int x, int y, int z) const {
    x -= lo[0];
    y -= lo[1];
    z -= lo[2];
    if (x < 0 || y < 0 || z < 0 || x >= n[0] || y >= n[1] || z >= n[2]) return outside;
    return inside[(std::size_t(x) * n[1] + y) * n[2] + z] != 0;
  }
};

// Window of the body at `level`: its box plus 2 cells, cut at the grid
// (`grid`: cells of that level; a body is not wrapped periodically, as on
// Solver). n = 0 in a direction: the body is outside the grid.
inline void body_window(const WallBody& b, int level, const std::array<int, 3>& grid, int dim,
                        std::array<int, 3>& lo, std::array<int, 3>& n) {
  const double f = std::ldexp(1.0, level);
  lo = {0, 0, 0};
  n = {1, 1, 1};
  for (int a = 0; a < dim; ++a) {
    const double l = std::floor(b.lo[a] * f) - 2.0, h = std::ceil(b.hi[a] * f) + 2.0;
    lo[a] = int(std::clamp(l, 0.0, double(grid[a])));
    n[a] = int(std::clamp(h, 0.0, double(grid[a]))) - lo[a];
  }
}

inline WallRaster rasterize_body(const WallBody& b, int level, const std::array<int, 3>& grid,
                                 int dim, const Directions& dirs) {
  WallRaster w;
  w.outside = b.fluid_inside;
  w.grid = grid;
  body_window(b, level, grid, dim, w.lo, w.n);
  if (w.n[0] <= 0 || w.n[1] <= 0 || w.n[2] <= 0) {
    w.n = {0, 0, 0};
    return w;
  }
  const double f = std::ldexp(1.0, level);  // exact: the level-L body is 2^L times the level-0 body
  Placement p = b.place;
  p.scale *= f;
  for (double& v : p.offset) v *= f;
  Raster r = std::visit([&](const auto& s) { return rasterize(s, p, w.n, dirs, w.lo, b.fluid_inside, grid); },
                        b.shape);
  w.inside.assign(std::size_t(w.n[0]) * w.n[1] * w.n[2], 0);
  for (std::int64_t c : r.inside) w.inside[std::size_t(c)] = 1;
  w.links = std::move(r.links);
  return w;
}

// Link table of one level (host): row per padded cell of every block (-1:
// none; empty when the level has no link) and q per row and direction.
struct LinkTable {
  std::vector<int> row;
  std::vector<float> q;  // rows x Q
};

[[noreturn]] inline void wall_touches_interface(CellId id, int level, const std::array<int, 3>& g,
                                                int dim) {
  std::string at = std::to_string(g[0] >> level) + ", " + std::to_string(g[1] >> level);
  if (dim == 3) at += ", " + std::to_string(g[2] >> level);
  throw std::runtime_error(
      "lattiflow: the interpolated wall of body " + std::to_string(int(id)) +
      " touches a refinement interface near level-0 point (" + at +
      "). A body with an interpolated wall must lie inside one level, its surface at least 2 "
      "cells of that level away from the other levels: refine around the body (a refinement "
      "box that holds it with that margin, or Refinement::near, refine_near={id: level} in "
      "Python), or use the staircase wall (method='staircase') or an immersed body "
      "(WallMethod::IBM)");
}

// The links of level `level` (tables t, from make_tables()) for the bodies
// with their rasters at this level (rasters[w] may be empty: body w has no
// cell near this level's blocks). c[k]: lattice directions, Q of them.
template <int D, int B, class Real>
LinkTable make_block_links(int level, const LevelTables& t, const std::vector<WallBody>& bodies,
                           const std::vector<const WallRaster*>& rasters, const Directions& dirs) {
  using Shape = BlockShape<D, B, Real>;
  LinkTable out;
  if (bodies.empty() || t.nblocks == 0) return out;
  std::set<CellId> ids;
  for (const WallBody& b : bodies) ids.insert(b.id);
  const auto flag = [&](int b, int p) { return t.flags[std::size_t(b) * Shape::cells + p]; };
  // Direction (dx, dy, dz) of the neighbour block that holds local cell c
  // (each -1 .. B), 13 = this block.
  const auto side = [](const int* c) {
    int d = 0, f = 1;
    for (int a = 0; a < 3; ++a, f *= 3) d += ((a < D ? (c[a] < 0 ? -1 : (c[a] >= B ? 1 : 0)) : 0) + 1) * f;
    return d;
  };
  const auto global = [&](int b, const int* c) {
    return std::array<int, 3>{t.coords[b][0] * B + c[0], t.coords[b][1] * B + c[1],
                              D == 3 ? t.coords[b][2] * B + c[2] : 0};
  };
  // 1. No fluid cell next to a cell of a body on another level.
  const auto next_to_fluid = [&](int b, const int* c) {  // halo cell c of block b
    for (int dz = (D == 3 ? -1 : 0); dz <= (D == 3 ? 1 : 0); ++dz)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
          const int n[3] = {c[0] + dx, c[1] + dy, c[2] + dz};
          if (side(n) == 13 && !is_boundary(flag(b, Shape::index(n[0], n[1], n[2])))) return true;
        }
    return false;
  };
  for (int b = 0; b < t.nblocks; ++b)
    for (int p = 0; p < Shape::cells; ++p) {
      int c[3];
      Shape::place(p, c[0], c[1], c[2]);
      const int d = side(c);
      if (d == 13 || t.nbrs[std::size_t(b) * 27 + d] >= 0) continue;
      if (ids.count(flag(b, p)) && next_to_fluid(b, c)) wall_touches_interface(flag(b, p), level, global(b, c), D);
    }
  // 2. The links, each at the fluid cell that owns it.
  std::map<std::array<int, 3>, int> index;
  for (int b = 0; b < t.nblocks; ++b) index[t.coords[b]] = b;
  for (std::size_t w = 0; w < bodies.size(); ++w) {
    if (rasters[w] == nullptr) continue;
    const WallRaster& r = *rasters[w];
    for (const Raster::Link& l : r.links) {
      const int g[3] = {int(l.cell / (std::int64_t(r.grid[1]) * r.grid[2])),
                        int((l.cell / r.grid[2]) % r.grid[1]), int(l.cell % r.grid[2])};
      const auto it = index.find({g[0] / B, g[1] / B, D == 3 ? g[2] / B : 0});
      if (it == index.end()) continue;  // a cell of another level
      const int b = it->second;
      const int c[3] = {g[0] % B, g[1] % B, D == 3 ? g[2] % B : 0};
      const int p = Shape::index(c[0], c[1], c[2]);
      if (is_boundary(flag(b, p))) continue;
      const auto& ck = dirs.c[std::size_t(l.dir)];
      if (flag(b, p - Shape::up(ck[0], ck[1], ck[2])) != bodies[w].id) continue;  // another boundary's cell
      for (int dz = (D == 3 ? -1 : 0); dz <= (D == 3 ? 1 : 0); ++dz)
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) {
            const int nc[3] = {c[0] + dx, c[1] + dy, c[2] + dz};
            const int d = side(nc);
            if (d != 13 && t.nbrs[std::size_t(b) * 27 + d] < 0)
              wall_touches_interface(bodies[w].id, level, {g[0], g[1], g[2]}, D);
          }
      if (out.row.empty()) out.row.assign(std::size_t(t.nblocks) * Shape::cells, -1);
      int& row = out.row[std::size_t(b) * Shape::cells + p];
      if (row < 0) {
        row = int(out.q.size() / dirs.q);
        out.q.insert(out.q.end(), std::size_t(dirs.q), -1.0f);
      }
      out.q[std::size_t(row) * dirs.q + l.dir] = l.q;
    }
  }
  return out;
}

}  // namespace lattiflow::detail

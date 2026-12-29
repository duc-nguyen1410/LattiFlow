// Body geometries: triangle meshes (3D, STL) and polygons (2D), and their
// rasterisation onto the lattice.
//
// Coordinates are in lattice units of the level-0 grid: cell (i, j, k) spans
// [i, i+1) x [j, j+1) x [k, k+1) and its centre is (i + 1/2, j + 1/2, k + 1/2).
// Place a CAD part with a scale and an offset (see Placement).
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace lattiflow {

// Closed triangle surface (3D). Triangles are vertex index triples.
struct Mesh {
  std::vector<std::array<double, 3>> vertices;
  std::vector<std::array<int, 3>> triangles;
};

// Closed polygon (2D), points in order; the last point connects to the first.
struct Polygon {
  std::vector<std::array<double, 2>> points;
};

// STL files, binary or ASCII (detected automatically). Duplicate vertices are
// merged. Throws std::runtime_error on unreadable files.
Mesh load_stl(const std::string& path);
// Binary. Throws std::runtime_error if the file cannot be written completely; an
// earlier file at `path` then stays as it was.
void save_stl(const Mesh& mesh, const std::string& path);

// Simple shapes.
Mesh sphere_mesh(std::array<double, 3> centre, double radius, int subdivisions = 4);
Polygon circle_polygon(std::array<double, 2> centre, double radius, int points = 256);

// x_lattice = scale * x + offset (applied to a mesh or polygon when added).
struct Placement {
  double scale = 1.0;
  std::array<double, 3> offset{0.0, 0.0, 0.0};
};

// A flat cut through a vessel (GeometryOptions::fluid_inside) where fluid enters or leaves: a disc,
// in 2D a line. Its boundary cells are those up to 2 level-0 cells behind it; around and behind them
// a layer of 2 cells of wall closes off what the vessel holds behind the cut. See mark_opening().
struct Opening {
  std::array<double, 3> centre{0.0, 0.0, 0.0};
  std::array<double, 3> normal{1.0, 0.0, 0.0};  // points into the fluid; any length
  double radius = 0.0;
};

// `mesh` with a flat lid on every flat end where its surface is cut open, as the ends of a scanned
// vessel often are. A mesh without holes comes back as it is. std::invalid_argument for a hole that is
// not flat.
Mesh close_ends(const Mesh& mesh);

namespace detail {

// The opening with a normal of length 1; std::invalid_argument for one without size or direction.
Opening checked_opening(Opening o, int dim);
// The way from the cut to x along the normal: > 0 on the side of the fluid.
inline double before_opening(const Opening& o, const std::array<double, 3>& x) {
  return (x[0] - o.centre[0]) * o.normal[0] + (x[1] - o.centre[1]) * o.normal[1] +
         (x[2] - o.centre[2]) * o.normal[2];
}
// Cells whose centre lies in the cut (to rounding) belong to the opening.
constexpr double kOpeningEdge = 1e-3;
enum class OpeningCell { None, Opening, Wall };  // Wall: only a cell of fluid becomes one
inline OpeningCell opening_cell(const Opening& o, const std::array<double, 3>& x) {
  const double s = before_opening(o, x);
  if (s > kOpeningEdge || s < -4.0) return OpeningCell::None;
  double r2 = -s * s;
  for (int a = 0; a < 3; ++a) r2 += (x[a] - o.centre[a]) * (x[a] - o.centre[a]);
  if (s >= -2.0 && r2 <= o.radius * o.radius) return OpeningCell::Opening;
  return r2 <= (o.radius + 2.0) * (o.radius + 2.0) ? OpeningCell::Wall : OpeningCell::None;
}
[[noreturn]] void opening_without_fluid();

// Lattice directions for link fractions: c[i] = (cx, cy, cz).
struct Directions {
  int q = 0;
  std::vector<std::array<int, 3>> c;
};

// Result of rasterising a body on an nx x ny x nz grid. Periodic wrap is not
// applied to the cells: parts of a body outside the grid are cut off. lo: the lattice cell
// that is cell (0, 0, 0) of the grid (a window of a larger lattice of `whole` cells;
// whole = 0: the grid is the lattice). A window gives the cells and fractions of the whole
// lattice exactly, for the cells it holds.
//   inside: cell indices of the grid (C order) whose centre is inside the body, or with fluid_inside
//           (the shape is a vessel, all around it is solid) those whose centre is outside it;
//   links:  for fluid cells next to the body, the fraction q in (0, 1] of the
//           link from the cell centre along c[i] to the surface. cell: index in the lattice
//           (C order). Links that leave the lattice go on at the other side, as the
//           populations do.
struct Raster {
  std::vector<std::int64_t> inside;
  struct Link {
    std::int64_t cell;
    int dir;
    float q;
  };
  std::vector<Link> links;
};

Raster rasterize(const Mesh& mesh, const Placement& place, std::array<int, 3> n,
                 const Directions& dirs, std::array<int, 3> lo = {0, 0, 0}, bool fluid_inside = false,
                 std::array<int, 3> whole = {0, 0, 0});
Raster rasterize(const Polygon& poly, const Placement& place, std::array<int, 3> n,
                 const Directions& dirs, std::array<int, 3> lo = {0, 0, 0}, bool fluid_inside = false,
                 std::array<int, 3> whole = {0, 0, 0});

}  // namespace detail
}  // namespace lattiflow

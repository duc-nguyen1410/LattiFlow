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

namespace detail {

// Lattice directions for link fractions: c[i] = (cx, cy, cz).
struct Directions {
  int q = 0;
  std::vector<std::array<int, 3>> c;
};

// Result of rasterising a body on an nx x ny x nz grid. Periodic wrap is not
// applied: parts of a body outside the grid are cut off. lo: the lattice cell
// that is cell (0, 0, 0) of the grid (a window of a larger lattice; cell
// indices count from it). A window gives the cells and fractions of the whole
// lattice exactly, for the cells it holds.
//   inside: cell indices (C order) whose centre is inside the body, or with fluid_inside
//           (the shape is a vessel, all around it is solid) those whose centre is outside it;
//   links:  for fluid cells next to the body, the fraction q in (0, 1] of the
//           link from the cell centre along c[i] to the surface.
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
                 const Directions& dirs, std::array<int, 3> lo = {0, 0, 0}, bool fluid_inside = false);
Raster rasterize(const Polygon& poly, const Placement& place, std::array<int, 3> n,
                 const Directions& dirs, std::array<int, 3> lo = {0, 0, 0}, bool fluid_inside = false);

}  // namespace detail
}  // namespace lattiflow

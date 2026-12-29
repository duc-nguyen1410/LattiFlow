// Body geometries: STL I/O, simple shapes and rasterisation (see geometry.hpp).
#include "lattiflow/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <vector>

namespace lattiflow {

namespace {

using V3 = std::array<double, 3>;

V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
V3 cross(const V3& a, const V3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// Vertex index with duplicates merged (STL stores every triangle's corners).
int vertex_id(Mesh& m, std::map<V3, int>& ids, const V3& v) {
  auto [it, added] = ids.try_emplace(v, int(m.vertices.size()));
  if (added) m.vertices.push_back(v);
  return it->second;
}

}  // namespace

Mesh load_stl(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("lattiflow::load_stl: cannot open '" + path + "'");
  const std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  Mesh m;
  std::map<V3, int> ids;
  // Binary if the size matches the triangle count (ASCII files start with
  // "solid", but so do many binary headers).
  std::uint32_t count = 0;
  if (data.size() >= 84) std::memcpy(&count, data.data() + 80, 4);
  const bool binary = data.size() >= 84 && data.size() == 84 + std::size_t(count) * 50;
  if (binary) {
    for (std::uint32_t t = 0; t < count; ++t) {
      const char* p = data.data() + 84 + std::size_t(t) * 50 + 12;  // skip the normal
      std::array<int, 3> tri;
      for (int k = 0; k < 3; ++k) {
        float v[3];
        std::memcpy(v, p + 12 * k, 12);
        tri[k] = vertex_id(m, ids, {v[0], v[1], v[2]});
      }
      m.triangles.push_back(tri);
    }
  } else {
    std::istringstream in(data);
    in.imbue(std::locale::classic());
    std::string word;
    std::array<int, 3> tri;
    int k = 0;
    while (in >> word) {
      if (word == "vertex") {
        V3 v;
        in >> v[0] >> v[1] >> v[2];
        if (!in) throw std::runtime_error("lattiflow::load_stl: bad vertex in '" + path + "'");
        tri[k++] = vertex_id(m, ids, v);
        if (k == 3) {
          m.triangles.push_back(tri);
          k = 0;
        }
      }
    }
  }
  if (m.triangles.empty())
    throw std::runtime_error("lattiflow::load_stl: no triangles in '" + path + "'");
  return m;
}

void save_stl(const Mesh& m, const std::string& path) {
  const std::string tmp = path + ".tmp";  // renamed when it is complete, as write_vtk()
  std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
  if (!f) throw std::runtime_error("lattiflow::save_stl: cannot open '" + tmp + "' for writing");
  char header[80] = "LattiFlow binary STL";
  f.write(header, 80);
  const std::uint32_t count = std::uint32_t(m.triangles.size());
  f.write(reinterpret_cast<const char*>(&count), 4);
  for (const auto& t : m.triangles) {
    const V3 n = cross(sub(m.vertices[t[1]], m.vertices[t[0]]), sub(m.vertices[t[2]], m.vertices[t[0]]));
    const double len = std::sqrt(dot(n, n));
    float buf[12];
    for (int a = 0; a < 3; ++a) buf[a] = float(len > 0 ? n[a] / len : 0.0);
    for (int k = 0; k < 3; ++k)
      for (int a = 0; a < 3; ++a) buf[3 + 3 * k + a] = float(m.vertices[t[k]][a]);
    f.write(reinterpret_cast<const char*>(buf), 48);
    const std::uint16_t attr = 0;
    f.write(reinterpret_cast<const char*>(&attr), 2);
  }
  f.close();
  if (!f) {
    std::error_code ignored;
    std::filesystem::remove(tmp, ignored);
    throw std::runtime_error("lattiflow::save_stl: error while writing '" + path + "' (disk full?)");
  }
  std::filesystem::rename(tmp, path);
}

Mesh sphere_mesh(std::array<double, 3> c, double r, int subdivisions) {
  // Icosahedron, subdivided, projected on the sphere.
  const double t = (1.0 + std::sqrt(5.0)) / 2.0;
  Mesh m;
  m.vertices = {{-1, t, 0}, {1, t, 0},  {-1, -t, 0}, {1, -t, 0}, {0, -1, t},  {0, 1, t},
                {0, -1, -t}, {0, 1, -t}, {t, 0, -1},  {t, 0, 1},  {-t, 0, -1}, {-t, 0, 1}};
  m.triangles = {{0, 11, 5}, {0, 5, 1},  {0, 1, 7},   {0, 7, 10}, {0, 10, 11}, {1, 5, 9},  {5, 11, 4},
                 {11, 10, 2}, {10, 7, 6}, {7, 1, 8},   {3, 9, 4},  {3, 4, 2},   {3, 2, 6},  {3, 6, 8},
                 {3, 8, 9},  {4, 9, 5},  {2, 4, 11},  {6, 2, 10}, {8, 6, 7},   {9, 8, 1}};
  for (auto& v : m.vertices) {
    const double l = std::sqrt(dot(v, v));
    for (auto& x : v) x /= l;
  }
  for (int s = 0; s < subdivisions; ++s) {
    std::map<std::pair<int, int>, int> mid;
    const auto midpoint = [&](int a, int b) {
      const auto key = std::minmax(a, b);
      auto [it, added] = mid.try_emplace({key.first, key.second}, int(m.vertices.size()));
      if (added) {
        V3 v;
        for (int k = 0; k < 3; ++k) v[k] = 0.5 * (m.vertices[a][k] + m.vertices[b][k]);
        const double l = std::sqrt(dot(v, v));
        for (auto& x : v) x /= l;
        m.vertices.push_back(v);
      }
      return it->second;
    };
    std::vector<std::array<int, 3>> next;
    for (const auto& tr : m.triangles) {
      const int a = midpoint(tr[0], tr[1]), b = midpoint(tr[1], tr[2]), d = midpoint(tr[2], tr[0]);
      next.push_back({tr[0], a, d});
      next.push_back({tr[1], b, a});
      next.push_back({tr[2], d, b});
      next.push_back({a, b, d});
    }
    m.triangles = std::move(next);
  }
  for (auto& v : m.vertices)
    for (int k = 0; k < 3; ++k) v[k] = c[k] + r * v[k];
  return m;
}

Polygon circle_polygon(std::array<double, 2> c, double r, int points) {
  Polygon p;
  for (int k = 0; k < points; ++k) {
    const double a = 2 * M_PI * k / points;
    p.points.push_back({c[0] + r * std::cos(a), c[1] + r * std::sin(a)});
  }
  return p;
}

Mesh close_ends(const Mesh& mesh) {
  // Edges that belong to an odd number of triangles, with equal vertices taken as one (an STL file
  // that was not read by load_stl() may repeat them).
  std::map<V3, int> ids;
  std::map<std::pair<int, int>, bool> open;
  for (const auto& t : mesh.triangles) {
    int id[3];
    for (int k = 0; k < 3; ++k) id[k] = ids.try_emplace(mesh.vertices[t[k]], t[k]).first->second;
    for (int k = 0; k < 3; ++k)
      if (id[k] != id[(k + 1) % 3]) open[std::minmax(id[k], id[(k + 1) % 3])] ^= true;
  }
  std::map<int, std::vector<int>> next;
  for (const auto& [edge, is_open] : open)
    if (is_open) {
      next[edge.first].push_back(edge.second);
      next[edge.second].push_back(edge.first);
    }
  Mesh out = mesh;
  // Every vertex has an even number of these edges, so that a walk along them comes back to its start.
  while (!next.empty()) {
    const int start = next.begin()->first;
    std::vector<int> ring;
    int at = start;
    do {
      ring.push_back(at);
      const int to = next[at].back();
      next[at].pop_back();
      auto& back = next[to];
      back.erase(std::find(back.begin(), back.end(), at));
      for (int v : {at, to})
        if (next[v].empty()) next.erase(v);
      at = to;
    } while (at != start);
    V3 m{0, 0, 0}, normal{0, 0, 0};
    for (int v : ring)
      for (int a = 0; a < 3; ++a) m[a] += mesh.vertices[v][a] / double(ring.size());
    const auto corner = [&](std::size_t k) { return sub(mesh.vertices[ring[k % ring.size()]], m); };
    for (std::size_t k = 0; k < ring.size(); ++k) {
      const V3 c = cross(corner(k), corner(k + 1));
      for (int a = 0; a < 3; ++a) normal[a] += c[a];
    }
    const double size = std::sqrt(dot(normal, normal));  // twice the area
    double off = 0;
    for (std::size_t k = 0; k < ring.size(); ++k) off = std::max(off, std::abs(dot(corner(k), normal)));
    if (!(size > 0) || off > 0.02 * size * std::sqrt(size / 2))
      throw std::invalid_argument(
          "lattiflow::add_geometry: fluid inside a shape needs a closed surface, and this mesh has a hole with " +
          std::to_string(ring.size()) + " edges that is not flat, near (" + std::to_string(m[0]) + ", " +
          std::to_string(m[1]) + ", " + std::to_string(m[2]) + ") in the units of the mesh. Close it, or cut the "
          "end of the vessel flat: flat ends are closed here");
    const int centre = int(out.vertices.size());
    out.vertices.push_back(m);
    for (std::size_t k = 0; k < ring.size(); ++k)
      out.triangles.push_back({ring[k], ring[(k + 1) % ring.size()], centre});
  }
  return out;
}

namespace detail {

namespace {

std::int64_t cell_index(const std::array<int, 3>& n, int x, int y, int z) {
  return (std::int64_t(x) * n[1] + y) * n[2] + z;
}

// Cells whose centre lies between consecutive crossings (even-odd rule) of a
// ray along +x through (y, z) = centre of the row; crossings[row] holds the x
// positions. The tiny offsets keep the ray off mesh edges and vertices.
constexpr double kJitterY = 1.234567e-7, kJitterZ = 7.654321e-8;
// A crossing this close to a cell centre is at the centre (a flat face, up to round-off).
constexpr double kOnCentre = 1e-9;

// lo: the lower corner of the grid (see rasterize()): crossings are positions
// on the whole lattice, cell indices count from lo.
void fill_rows(std::vector<std::vector<double>>& crossings, const std::array<int, 3>& n,
               const std::array<int, 3>& lo, std::vector<std::uint8_t>& inside,
               std::vector<std::int64_t>& list) {
  for (int y = 0; y < n[1]; ++y)
    for (int z = 0; z < n[2]; ++z) {
      auto& xs = crossings[std::size_t(y) * n[2] + z];
      std::sort(xs.begin(), xs.end());
      for (std::size_t k = 0; k + 1 < xs.size(); k += 2) {
        const int x0 = std::max(lo[0], int(std::ceil(xs[k] - 0.5 - kOnCentre)));
        const int x1 = std::min(lo[0] + n[0] - 1, int(std::ceil(xs[k + 1] - 0.5 - kOnCentre)) - 1);
        for (int x = x0; x <= x1; ++x) {
          const std::int64_t c = cell_index(n, x - lo[0], y, z);
          if (!inside[c]) {
            inside[c] = 1;
            list.push_back(c);
          }
        }
      }
    }
}

// Fluid inside the shape: the cells outside it are the solid ones.
void swap_sides(std::vector<std::uint8_t>& inside, std::vector<std::int64_t>& list) {
  list.clear();
  for (std::size_t c = 0; c < inside.size(); ++c)
    if ((inside[c] ^= 1) != 0) list.push_back(std::int64_t(c));
}

// A link ends at the surface if it meets it within kOnLink of its ends or of an edge: a surface
// through a cell centre or a corner on a link must not be missed by round-off.
constexpr double kOnLink = 1e-6;
inline bool on_unit(double s) { return s >= -kOnLink && s <= 1.0 + kOnLink; }

// Links: for every inside cell s and direction k, the fluid cell f = s - c_k
// gets the fraction q of its link f -> f + c_k at which `hit` finds the surface.
// hit(a, dir, from, to): the first crossing a + s dir with s in [from, to], NaN if there is none.
// A link that leaves the lattice belongs to the fluid cell on the other side, as the populations
// do. It goes through the side at its middle: up to there it sees the shape at that cell, behind it
// the shape at the inside cell. Without a crossing in these halves, the part of the shape that goes
// on beyond the side counts (a shape that is given once per side it crosses).
template <class Hit>
void make_links(const std::vector<std::uint8_t>& inside, const std::vector<std::int64_t>& list,
                const std::array<int, 3>& n, const std::array<int, 3>& lo,
                const std::array<int, 3>& whole, bool fluid_inside, const Directions& d, Hit&& hit,
                std::vector<Raster::Link>& links) {
  for (std::int64_t s : list) {
    const int sx = int(s / (std::int64_t(n[1]) * n[2])), sy = int((s / n[2]) % n[1]),
              sz = int(s % n[2]);
    for (int k = 1; k < d.q; ++k) {
      const std::array<int, 3> at = {lo[0] + sx - d.c[k][0], lo[1] + sy - d.c[k][1],
                                     lo[2] + sz - d.c[k][2]};
      std::array<int, 3> f = at, w;  // the fluid cell on the lattice and in the window
      bool in_window = true;
      for (int a = 0; a < 3; ++a) {
        f[a] = (at[a] + whole[a]) % whole[a];
        w[a] = f[a] - lo[a];
        in_window = in_window && w[a] >= 0 && w[a] < n[a];
      }
      const bool around = f != at;
      if (!in_window && !around) continue;
      if (in_window ? inside[cell_index(n, w[0], w[1], w[2])] != 0 : fluid_inside) continue;
      const V3 dir = {double(d.c[k][0]), double(d.c[k][1]), double(d.c[k][2])};
      double q = std::nan("");
      const V3 a = {at[0] + 0.5, at[1] + 0.5, at[2] + 0.5};
      if (around) q = hit({f[0] + 0.5, f[1] + 0.5, f[2] + 0.5}, dir, -kOnLink, 0.5 - kOnLink);
      if (around && std::isnan(q)) q = hit(a, dir, 0.5 + kOnLink, 1.0 + kOnLink);
      if (std::isnan(q)) q = hit(a, dir, -kOnLink, 1.0 + kOnLink);
      if (std::isnan(q)) q = 0.5;  // grazing / missed: plain bounce-back
      links.push_back({cell_index(whole, f[0], f[1], f[2]), k, float(std::clamp(q, 1e-3, 1.0))});
    }
  }
}

}  // namespace

Opening checked_opening(Opening o, int dim) {
  if (dim == 2) o.centre[2] = o.normal[2] = 0;
  const double size = std::sqrt(dot(o.normal, o.normal));
  if (!(size > 0 && std::isfinite(size)) || !(o.radius > 0 && std::isfinite(o.radius)))
    throw std::invalid_argument("lattiflow::mark_opening: an opening needs a normal that is not zero and a radius > 0");
  for (double& a : o.normal) a /= size;
  return o;
}

void opening_without_fluid() {
  throw std::invalid_argument("lattiflow::mark_opening: no fluid in front of an opening. Its centre must lie in the end of "
                              "the vessel and its normal must point into the vessel");
}

Raster rasterize(const Mesh& mesh_given, const Placement& place, std::array<int, 3> n,
                 const Directions& d, std::array<int, 3> lo, bool fluid_inside,
                 std::array<int, 3> whole) {
  if (whole[0] == 0) whole = n;
  if (mesh_given.triangles.empty()) throw std::invalid_argument("lattiflow: empty mesh");
  const Mesh closed = fluid_inside ? close_ends(mesh_given) : Mesh{};
  const Mesh& mesh_in = fluid_inside ? closed : mesh_given;
  std::vector<V3> v(mesh_in.vertices.size());
  for (std::size_t k = 0; k < v.size(); ++k)
    for (int a = 0; a < 3; ++a) v[k][a] = place.scale * mesh_in.vertices[k][a] + place.offset[a];
  const auto& tris = mesh_in.triangles;

  // Crossings of the +x ray through every (y, z) row centre.
  std::vector<std::vector<double>> crossings(std::size_t(n[1]) * n[2]);
  for (const auto& t : tris) {
    const V3 &A = v[t[0]], &B = v[t[1]], &C = v[t[2]];
    const double ylo = std::min({A[1], B[1], C[1]}), yhi = std::max({A[1], B[1], C[1]});
    const double zlo = std::min({A[2], B[2], C[2]}), zhi = std::max({A[2], B[2], C[2]});
    for (int y = std::max(lo[1], int(std::floor(ylo - 0.5)));
         y <= std::min(lo[1] + n[1] - 1, int(yhi)); ++y)
      for (int z = std::max(lo[2], int(std::floor(zlo - 0.5)));
           z <= std::min(lo[2] + n[2] - 1, int(zhi)); ++z) {
        const double py = y + 0.5 + kJitterY, pz = z + 0.5 + kJitterZ;
        // point in the (y, z) projection of the triangle (signed areas)
        const auto edge = [&](const V3& P, const V3& Q) {
          return (Q[1] - P[1]) * (pz - P[2]) - (Q[2] - P[2]) * (py - P[1]);
        };
        const double e0 = edge(A, B), e1 = edge(B, C), e2 = edge(C, A);
        if (!((e0 >= 0 && e1 >= 0 && e2 >= 0) || (e0 <= 0 && e1 <= 0 && e2 <= 0))) continue;
        const double area = e0 + e1 + e2;
        if (area == 0) continue;
        // barycentric weights: e1 belongs to A, e2 to B, e0 to C
        const double x = (e1 * A[0] + e2 * B[0] + e0 * C[0]) / area;
        crossings[std::size_t(y - lo[1]) * n[2] + (z - lo[2])].push_back(x);
      }
  }
  Raster r;
  std::vector<std::uint8_t> inside(std::size_t(n[0]) * n[1] * n[2], 0);
  fill_rows(crossings, n, lo, inside, r.inside);
  if (fluid_inside) swap_sides(inside, r.inside);

  // Triangles binned in boxes of 4 cells for the link intersections.
  constexpr int kBin = 4;
  const std::array<int, 3> nb = {n[0] / kBin + 1, n[1] / kBin + 1, n[2] / kBin + 1};
  std::vector<std::vector<int>> bins(std::size_t(nb[0]) * nb[1] * nb[2]);
  const auto bin_of = [&](double x, int a) {
    return std::clamp(int(std::floor((x - lo[a]) / kBin)), 0, nb[a] - 1);
  };
  for (int t = 0; t < int(tris.size()); ++t) {
    V3 lo, hi;
    for (int a = 0; a < 3; ++a) {
      lo[a] = std::min({v[tris[t][0]][a], v[tris[t][1]][a], v[tris[t][2]][a]});
      hi[a] = std::max({v[tris[t][0]][a], v[tris[t][1]][a], v[tris[t][2]][a]});
    }
    for (int i = bin_of(lo[0], 0); i <= bin_of(hi[0], 0); ++i)
      for (int j = bin_of(lo[1], 1); j <= bin_of(hi[1], 1); ++j)
        for (int k = bin_of(lo[2], 2); k <= bin_of(hi[2], 2); ++k)
          bins[(std::size_t(i) * nb[1] + j) * nb[2] + k].push_back(t);
  }
  // First crossing of the segment a + s dir, s in [from, to] (Moller-Trumbore).
  const auto hit = [&](const V3& a, const V3& dir, double from, double to) {
    double best = std::nan("");
    V3 lo, hi;
    for (int k = 0; k < 3; ++k) {
      lo[k] = std::min(a[k], a[k] + dir[k]);
      hi[k] = std::max(a[k], a[k] + dir[k]);
    }
    for (int i = bin_of(lo[0], 0); i <= bin_of(hi[0], 0); ++i)
      for (int j = bin_of(lo[1], 1); j <= bin_of(hi[1], 1); ++j)
        for (int k = bin_of(lo[2], 2); k <= bin_of(hi[2], 2); ++k)
          for (int t : bins[(std::size_t(i) * nb[1] + j) * nb[2] + k]) {
            const V3 &A = v[tris[t][0]], &B = v[tris[t][1]], &C = v[tris[t][2]];
            const V3 e1 = sub(B, A), e2 = sub(C, A), p = cross(dir, e2);
            const double det = dot(e1, p);
            if (std::abs(det) < 1e-14) continue;
            const V3 s = sub(a, A);
            const double u = dot(s, p) / det;
            if (!on_unit(u)) continue;
            const V3 qv = cross(s, e1);
            const double w = dot(dir, qv) / det;
            if (w < -kOnLink || u + w > 1.0 + kOnLink) continue;
            const double tt = dot(e2, qv) / det;
            if (tt >= from && tt <= to) best = std::fmin(best, tt);
          }
    return best;
  };
  make_links(inside, r.inside, n, lo, whole, fluid_inside, d, hit, r.links);
  return r;
}

Raster rasterize(const Polygon& poly, const Placement& place, std::array<int, 3> n,
                 const Directions& d, std::array<int, 3> lo, bool fluid_inside,
                 std::array<int, 3> whole) {
  if (whole[0] == 0) whole = n;
  const std::size_t np = poly.points.size();
  if (np < 3) throw std::invalid_argument("lattiflow: a polygon needs at least 3 points");
  std::vector<std::array<double, 2>> p(np);
  for (std::size_t k = 0; k < np; ++k)
    for (int a = 0; a < 2; ++a) p[k][a] = place.scale * poly.points[k][a] + place.offset[a];

  // Crossings of the +x ray through every row centre (2D: z is a single row).
  std::vector<std::vector<double>> crossings(std::size_t(n[1]) * n[2]);
  for (std::size_t k = 0; k < np; ++k) {
    const auto &P = p[k], &Q = p[(k + 1) % np];
    const double ylo = std::min(P[1], Q[1]), yhi = std::max(P[1], Q[1]);
    for (int y = std::max(lo[1], int(std::floor(ylo - 0.5)));
         y <= std::min(lo[1] + n[1] - 1, int(yhi)); ++y) {
      const double py = y + 0.5 + kJitterY;
      if (!((P[1] <= py && py < Q[1]) || (Q[1] <= py && py < P[1]))) continue;
      const double x = P[0] + (py - P[1]) / (Q[1] - P[1]) * (Q[0] - P[0]);
      for (int z = 0; z < n[2]; ++z) crossings[std::size_t(y - lo[1]) * n[2] + z].push_back(x);
    }
  }
  Raster r;
  std::vector<std::uint8_t> inside(std::size_t(n[0]) * n[1] * n[2], 0);
  fill_rows(crossings, n, lo, inside, r.inside);
  if (fluid_inside) swap_sides(inside, r.inside);
  // First crossing of the segment a + s dir, s in [from, to], with the polygon edges.
  const auto hit = [&](const V3& a, const V3& dir, double from, double to) {
    double best = std::nan("");
    for (std::size_t k = 0; k < np; ++k) {
      const auto &P = p[k], &Q = p[(k + 1) % np];
      const double ex = Q[0] - P[0], ey = Q[1] - P[1];
      const double den = dir[0] * ey - dir[1] * ex;
      if (std::abs(den) < 1e-14) continue;
      const double wx = P[0] - a[0], wy = P[1] - a[1];
      const double s = (wx * ey - wy * ex) / den;  // along the link
      const double t = (wx * dir[1] - wy * dir[0]) / den;  // along the edge
      if (s >= from && s <= to && on_unit(t)) best = std::fmin(best, s);
    }
    return best;
  };
  make_links(inside, r.inside, n, lo, whole, fluid_inside, d, hit, r.links);
  return r;
}

}  // namespace detail
}  // namespace lattiflow

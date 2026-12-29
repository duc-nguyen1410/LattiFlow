// Interpolated bounce-back of resting bodies on the block-refined solver
// (RefinedSolver::add_geometry with WallMethod::Interpolated or Auto).
//
//  1. No refinement: velocity, force and torque equal the regular solver's,
//     for a cylinder in a channel (2D), a cylinder that cuts a channel wall
//     and a sphere (3D).
//  2. Level 1 everywhere: the same as the regular solver with twice the cells;
//     level 1 around the cylinder or sphere: close to it.
//  3. Plane Poiseuille flow in a channel inclined by atan(1/2), walls on
//     level 1, centre on level 0: second order in the cell size (the
//     staircase walls of the same polygons: first order).
//  4. Fluid at rest: no force on a closed body, whatever its position.
//  5. What is refused: a surface that crosses or touches a level interface, a
//     moving body, a body outside the grid, a body added after build().
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/geometry.hpp"
#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"
#include "precisions.hpp"

#include "worst.hpp"

namespace {

using lattiflow::BoundaryType, lattiflow::CellId, lattiflow::Device, lattiflow::GeometryOptions,
    lattiflow::Lattice, lattiflow::Polygon, lattiflow::Precision, lattiflow::WallMethod;

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[200];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

lattiflow::Config config(Lattice lat, Device d, Precision p, int nx, int ny, int nz, double tau) {
  lattiflow::Config cfg;
  cfg.lattice = lat;
  cfg.device = d;
  cfg.precision = p;
  cfg.nx = nx;
  cfg.ny = ny;
  cfg.nz = nz;
  cfg.tau = tau;
  return cfg;
}

lattiflow::Refinement box(std::array<double, 3> lo, std::array<double, 3> hi, int level = 1) {
  lattiflow::Refinement r;
  r.boxes.push_back({lo, hi, level});
  return r;
}

// Placement of a body given in level-0 cells on a grid with `scale` cells per
// level-0 cell.
GeometryOptions scaled(double scale, WallMethod method = WallMethod::Auto) {
  GeometryOptions o;
  o.method = method;
  o.placement.scale = scale;
  return o;
}

// max over components first .. first + 2 of |a - b|, divided by |a|
double rel_diff(const std::array<double, 6>& a, const std::array<double, 6>& b, int first) {
  double d = 0, n = 0;
  for (int k = first; k < first + 3; ++k) {
    d = worst(d, std::abs(a[k] - b[k]));
    n += a[k] * a[k];
  }
  return d / std::sqrt(n);
}

double max_diff(const std::vector<double>& a, const std::vector<double>& b) {
  double d = a.size() == b.size() ? 0 : 1e300;
  for (std::size_t k = 0; k < std::min(a.size(), b.size()); ++k) d = worst(d, std::abs(a[k] - b[k]));
  return d;
}

// Channel walls in the bottom and top rows of level-0 cells.
lattiflow::GeometryFn channel(CellId wall, int ny) {
  return [wall, ny](std::size_t n, const double*, const double* y, const double*, CellId* ids) {
    for (std::size_t k = 0; k < n; ++k) ids[k] = y[k] < 1 || y[k] > ny - 1 ? wall : lattiflow::kFluid;
  };
}
void channel(lattiflow::Solver& sim, CellId wall, int scale) {
  const int nx = sim.config().nx, ny = sim.config().ny;
  std::vector<CellId> ids(std::size_t(nx) * ny, lattiflow::kFluid);
  for (int i = 0; i < nx; ++i)
    for (int j = 0; j < ny; ++j)
      if (j < scale || j >= ny - scale) ids[std::size_t(i) * ny + j] = wall;
  sim.set_geometry(ids);
}

// ---------------------------------------------------------------------------
// 1. No refinement: same as the regular solver
// ---------------------------------------------------------------------------
void matches_regular_2d(Device d, Precision p, double cy, const char* what) {
  constexpr int NX = 64, NY = 32;
  const auto cfg = config(Lattice::D2Q9, d, p, NX, NY, 1, 0.8);
  auto reg = lattiflow::make_solver(cfg);
  auto ref = lattiflow::make_refined_solver(cfg);
  const Polygon circle = lattiflow::circle_polygon({20.3, cy}, 4.2, 200);
  channel(*reg, reg->add_boundary({BoundaryType::Wall}), 1);
  const CellId a = reg->add_geometry(circle);
  const CellId wall = ref->add_boundary({BoundaryType::Wall});
  const CellId b = ref->add_geometry(circle);
  ref->build(channel(wall, NY), {});
  reg->set_body_force(2e-5, 0.0);
  ref->set_body_force(2e-5, 0.0);
  reg->run(400);
  ref->run(400);
  const std::array<double, 3> c = {20.3, cy, 0.0};
  const auto fa = reg->boundary_force(a, c), fb = ref->boundary_force(b, c);
  const double du = max_diff(reg->velocity(), ref->velocity(0));
  const double tol = p == Precision::Single ? 2e-5 : 1e-12;
  std::printf("No refinement vs regular solver, %s (%s on %s)\n", what,
              lattiflow::to_string(p).c_str(), lattiflow::to_string(d).c_str());
  check(a == b && reg->num_fluid_cells() == ref->num_fluid_cells(), "same id, %g fluid cells",
        double(ref->num_fluid_cells()));
  check(du < (p == Precision::Single ? 1e-7 : 1e-15), "velocity: max difference %.2e", du);
  check(rel_diff(fa, fb, 0) < tol, "force: relative difference %.2e", rel_diff(fa, fb, 0));
  check(rel_diff(fa, fb, 3) < tol, "torque: relative difference %.2e", rel_diff(fa, fb, 3));
}

// ---------------------------------------------------------------------------
// 1, 2. Sphere in a periodic box driven by a body force (3D)
// ---------------------------------------------------------------------------
void sphere(Device d) {
  constexpr int N = 48, steps = 150;
  constexpr double G = 1e-5, tau0 = 0.6;
  const std::array<double, 3> c = {24.2, 23.7, 24.1}, c2 = {48.4, 47.4, 48.2};
  const auto mesh = lattiflow::sphere_mesh(c, 4.3, 3);
  const auto cfg = config(Lattice::D3Q19, d, Precision::Double, N, N, N, tau0);
  auto reg = lattiflow::make_solver(cfg);
  auto none = lattiflow::make_refined_solver(cfg), ref = lattiflow::make_refined_solver(cfg);
  auto uni = lattiflow::make_solver(config(Lattice::D3Q19, d, Precision::Double, 2 * N, 2 * N, 2 * N,
                                           2 * (tau0 - 0.5) + 0.5));
  const CellId a = reg->add_geometry(mesh), b = none->add_geometry(mesh), r = ref->add_geometry(mesh),
               u = uni->add_geometry(mesh, scaled(2));
  none->build({}, {});
  ref->build({}, box({16, 16, 16}, {32, 32, 32}));  // the middle one of 27 blocks
  reg->set_body_force(G, 0, 0);
  none->set_body_force(G, 0, 0);
  ref->set_body_force(G, 0, 0);
  uni->set_body_force(G / 2, 0, 0);
  reg->run(steps);
  none->run(steps);
  ref->run(steps);
  uni->run(2 * steps);
  const auto fa = reg->boundary_force(a, c), fb = none->boundary_force(b, c);
  std::printf("Sphere of radius 4.3 cells (D3Q19 on %s)\n", lattiflow::to_string(d).c_str());
  check(max_diff(reg->velocity(), none->velocity(0)) < 1e-15,
        "no refinement vs regular solver, velocity: max difference %.2e",
        max_diff(reg->velocity(), none->velocity(0)));
  // The round-off of the force is that of the pressure on the body, rho
  // c_s^2 pi R^2, much larger than the drag; it depends on the number of threads.
  const double pressure = 3.14159 * 4.3 * 4.3 / 3, drag = std::hypot(fa[0], fa[1], fa[2]);
  check(rel_diff(fa, fb, 0) * drag / pressure < 1e-13,
        "  force: difference / pressure force on the cross-section %.2e",
        rel_diff(fa, fb, 0) * drag / pressure);
  const auto fr = ref->boundary_force(r, c);
  auto fu = uni->boundary_force(u, c2);
  for (double& v : fu) v /= 4;  // fine -> level-0 units in 3D, force
  check(rel_diff(fu, fr, 0) < 1e-2, "level 1 around it vs uniform fine grid: force differs by %.2e",
        rel_diff(fu, fr, 0));
}

// ---------------------------------------------------------------------------
// 2. Cylinder in a channel, level 1, vs the uniform fine grid
// ---------------------------------------------------------------------------
void cylinder(Device d) {
  constexpr int NX = 96, NY = 48, steps = 3000;
  constexpr double tau0 = 0.6, G = 1e-5;
  const std::array<double, 3> c = {24.1, 22.6, 0.0}, c2 = {48.2, 45.2, 0.0};
  const Polygon circle = lattiflow::circle_polygon({c[0], c[1]}, 3.0, 200);
  const auto cfg = config(Lattice::D2Q9, d, Precision::Double, NX, NY, 1, tau0);
  auto uni = lattiflow::make_solver(
      config(Lattice::D2Q9, d, Precision::Double, 2 * NX, 2 * NY, 1, 2 * (tau0 - 0.5) + 0.5));
  channel(*uni, uni->add_boundary({BoundaryType::Wall}), 2);
  const CellId u = uni->add_geometry(circle, scaled(2));
  uni->set_body_force(G / 2, 0.0);
  uni->set_uniform(1.0, 0.0, 0.0);  // after the force: the same start on both grids
  uni->run(2 * steps);
  auto fu = uni->boundary_force(u, c2);
  for (int k = 0; k < 6; ++k) fu[k] /= k < 3 ? 2 : 4;  // fine -> level-0 units

  std::printf("Cylinder in a channel (D = 12 fine cells) vs uniform fine grid\n");
  for (int all = 0; all < 3; ++all) {
    auto sim = lattiflow::make_refined_solver(cfg);
    const CellId wall = sim->add_boundary({BoundaryType::Wall}), id = sim->add_geometry(circle);
    lattiflow::Refinement r;
    if (all == 2) r.near.push_back({id, 1});
    else r = all ? box({0, 0, 0}, {NX, NY, 0}) : box({16, 16, 0}, {32, 32, 0});
    sim->build(channel(wall, NY), r);
    sim->set_body_force(G, 0.0);
    sim->set_uniform(1.0, 0.0, 0.0);
    sim->run(steps);
    const auto f = sim->boundary_force(id, c);
    if (all == 1) {
      check(rel_diff(fu, f, 0) < 2e-12, "level 1 everywhere, force: relative difference %.2e",
            rel_diff(fu, f, 0));
      const double dT = std::abs(fu[5] - f[5]) / (3.0 * std::abs(fu[0]));  // the torque itself is near 0
      check(dT < 1e-11, "  torque: difference / (drag * radius) %.2e", dT);
      check(max_diff(uni->velocity(), sim->velocity(1)) < 1e-14, "  velocity: max difference %.2e",
            max_diff(uni->velocity(), sim->velocity(1)));
    } else {
      check(std::abs(f[0] / fu[0] - 1) < 5e-3,
            all == 2 ? "level 1 near it (Refinement::near), drag / uniform - 1 = %.2e"
                     : "level 1 in a box around it, drag / uniform - 1 = %.2e",
            f[0] / fu[0] - 1);
      check(std::abs(f[1] - fu[1]) / fu[0] < 8e-3, "  lift: (F_y - F_y,uniform) / F_x = %.2e",
            (f[1] - fu[1]) / fu[0]);
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Inclined channel
// ---------------------------------------------------------------------------
// Fluid between the lines y = x / 2 + a and y = x / 2 + b, periodic in the box
// 2N x N (the lines shifted by N are the same channel again). The solid is
// three bands, cut at the grid. The walls keep their position within a cell
// when N grows (the error depends on it by some 10 %). Returns the L2 error of
// the velocity, relative to the maximum of the exact parabola, on level 1; or
// on the uniform grid as fine as level 1.
double inclined(Device d, int N, WallMethod method, bool uniform = false) {
  const double a = 3 * N / 16.0 + 0.18, b = 13 * N / 16.0 + 0.36, s5 = std::sqrt(5.0);
  const double H = (b - a) * 2 / s5, nu = 0.1, umax = 0.02 * 32 / N, G = 8 * nu * umax / (H * H);
  auto sim = lattiflow::make_refined_solver(
      config(Lattice::D2Q9, d, Precision::Double, 2 * N, N, 1, 3 * nu + 0.5), 16);
  auto uni = lattiflow::make_solver(
      config(Lattice::D2Q9, d, Precision::Double, 4 * N, 2 * N, 1, 6 * nu + 0.5));
  std::vector<CellId> ids;
  std::vector<Polygon> bands;
  lattiflow::Refinement r;
  for (int m = -1; m <= 1; ++m) {  // solid: b + (m - 1) N < y - x / 2 < a + m N
    const double lo = b + (m - 1) * N, hi = a + m * N, x0 = -8, x1 = 2 * N + 8;
    bands.push_back({{{x0, x0 / 2 + lo}, {x1, x1 / 2 + lo}, {x1, x1 / 2 + hi}, {x0, x0 / 2 + hi}}});
    if (method == WallMethod::Staircase) ids.push_back(sim->add_boundary({BoundaryType::Wall}));
    else ids.push_back(sim->add_geometry(bands.back(), scaled(1, method)));
    r.near.push_back({ids.back(), 1});
    if (uniform) uni->add_geometry(bands.back(), scaled(2, method));
  }
  lattiflow::GeometryFn stairs;
  if (method == WallMethod::Staircase)
    stairs = [&](std::size_t n, const double* x, const double* y, const double*, CellId* out) {
      for (std::size_t k = 0; k < n; ++k) {
        out[k] = lattiflow::kFluid;
        for (int m = -1; m <= 1; ++m) {
          const double v = y[k] - x[k] / 2;
          if (v > b + (m - 1) * N && v < a + m * N) out[k] = ids[std::size_t(m + 1)];
        }
      }
    };
  sim->build(stairs, r);
  sim->set_body_force(G * 2 / s5, G / s5);
  uni->set_body_force(G / s5, G / s5 / 2);
  const int steps = int(1.5 * H * H / nu);  // transient left: exp(-1.5 pi^2) = 4e-7
  if (uniform) uni->run(2 * steps);
  else sim->run(steps);
  const auto u = uniform ? uni->velocity() : sim->velocity(1);
  const auto level = sim->level_map(1);
  const std::size_t cells = std::size_t(8) * N * N;
  double e2 = 0;
  long long n = 0, coarse = 0;
  for (int i = 0; i < 4 * N; ++i)
    for (int j = 0; j < 2 * N; ++j) {
      const std::size_t k = std::size_t(i) * 2 * N + j;
      if (level[k] == 0 && !uniform) {
        ++coarse;
        continue;
      }
      const double v = std::fmod((j + 0.5) / 2 - (i + 0.5) / 4 + 2 * N, double(N));
      if (v <= a || v >= b) continue;
      const double eta = (v - a) / (b - a), ex = 4 * umax * eta * (1 - eta);
      e2 += std::pow(u[k] - ex * 2 / s5, 2) + std::pow(u[cells + k] - ex / s5, 2);
      ++n;
    }
  const double err = std::sqrt(e2 / n) / umax;
  std::printf("  N = %3d, %s: L2 error / u_max = %.3e (%.0f %% of the area on level 0)\n", N,
              uniform ? "interpolated, uniform fine grid" : method == WallMethod::Staircase
                  ? "staircase" : "interpolated", err, 100.0 * coarse / (8.0 * N * N));
  return err;
}

void convergence(Device d, bool full) {
  std::printf("Poiseuille flow in a channel inclined by atan(1/2), walls on level 1\n");
  std::vector<double> e, s;
  for (int N : full ? std::vector<int>{16, 32, 64, 128} : std::vector<int>{16, 32, 64}) {
    e.push_back(inclined(d, N, WallMethod::Interpolated));
    s.push_back(inclined(d, N, WallMethod::Staircase));
  }
  for (std::size_t k = 1; k < e.size(); ++k)
    std::printf("  order from N = %d to %d: interpolated %.2f, staircase %.2f\n", 8 << k, 16 << k,
                std::log2(e[k - 1] / e[k]), std::log2(s[k - 1] / s[k]));
  const double n = double(e.size() - 1), p = std::log2(e.front() / e.back()) / n;
  check(p > 1.6, "interpolated: mean order %.2f", p);
  check(std::log2(s.front() / s.back()) / n < 1.2, "staircase: mean order %.2f",
        std::log2(s.front() / s.back()) / n);
  // Everything on level 1: the uniform grid. N = 64: level 0 in the middle, and its edge adds its own error (measured 5.4e-5
  // against 3.3e-5; 2.7e-4 against 2.4e-4 when links over the periodic sides did not see the walls).
  const double same = std::abs(e[1] / inclined(d, 32, WallMethod::Interpolated, true) - 1);
  check(same < 1e-3, "N = 32, all on level 1: error / error of the uniform fine grid - 1 = %.1e", same);
  check(e[2] < 7e-5, "N = 64, level 0 in the middle: L2 error / u_max = %.2e", e[2]);
}

// ---------------------------------------------------------------------------
// 4. Fluid at rest
// ---------------------------------------------------------------------------
void at_rest(Device d) {
  std::printf("Fluid at rest: force and torque on a closed body\n");
  auto sim = lattiflow::make_refined_solver(config(Lattice::D2Q9, d, Precision::Double, 64, 64, 1, 0.7));
  const CellId id = sim->add_geometry(lattiflow::circle_polygon({31.3, 32.6}, 5.2, 100));
  sim->build({}, box({16, 16, 0}, {48, 48, 0}));
  sim->run(50);
  auto f = sim->boundary_force(id, {31.3, 32.6, 0.0});
  double m = 0;
  for (double v : f) m = worst(m, std::abs(v));
  check(m < 1e-13, "2D: max |F|, |T| = %.2e", m);
  auto s3 = lattiflow::make_refined_solver(config(Lattice::D3Q27, d, Precision::Double, 64, 64, 64, 0.7));
  const CellId b = s3->add_geometry(lattiflow::sphere_mesh({31.8, 32.3, 32.1}, 3.4, 3));
  s3->build({}, box({24, 24, 24}, {40, 40, 40}));
  s3->run(10);
  f = s3->boundary_force(b, {31.8, 32.3, 32.1});
  m = 0;
  for (double v : f) m = worst(m, std::abs(v));
  check(m < 1e-12, "3D: max |F|, |T| = %.2e", m);
}

// ---------------------------------------------------------------------------
// 5. Errors
// ---------------------------------------------------------------------------
template <class Fn>
bool throws(Fn&& fn, const std::string& with) {
  try {
    fn();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(with) != std::string::npos) return true;
    std::printf("  unexpected message: %s\n", e.what());
  }
  return false;
}

void errors() {
  std::printf("Errors\n");
  const auto cfg = config(Lattice::D2Q9, Device::CPU, Precision::Double, 64, 64, 1, 0.7);
  const auto build = [&](double x, double r, GeometryOptions o = {}) {
    auto sim = lattiflow::make_refined_solver(cfg);
    sim->add_geometry(lattiflow::circle_polygon({x, 32.0}, r, 64), o);
    sim->build({}, box({16, 16, 0}, {48, 48, 0}));
  };
  check(throws([&] { build(16.0, 4.0); }, "refinement interface near level-0 point (1"),
        "a body across a level interface (%g)", 1);
  check(throws([&] { build(20.5, 4.0); }, "a boundary crosses a refinement interface near level-0 point (16"),
        "a body one fine cell from the interface (%g)", 1);
  check(throws([&] { build(11.9, 4.0); }, "interpolated wall of body 1 touches a refinement interface"),
        "a body on level 0 next to the fine box (%g)", 1);
  bool ok = true;
  try {
    build(21.5, 4.0);
    build(8.0, 4.0);
  } catch (const std::exception& e) {
    ok = false;
    std::printf("  %s\n", e.what());
  }
  check(ok, "a body 1.5 level-0 cells inside the box, or 4 outside it: accepted (%g)", 1);
  check(throws([&] { build(200.0, 4.0); }, "covers no cell centre"), "a body outside the grid (%g)", 1);
  GeometryOptions o = scaled(1, WallMethod::Interpolated);
  o.velocity = {0.01, 0, 0};
  check(throws([&] { build(32.0, 4.0, o); }, "a moving body needs WallMethod::IBM"),
        "a moving body with WallMethod::Interpolated (%g)", 1);
  check(throws([&] { build(32.0, 4.0, scaled(1, WallMethod::Staircase)); }, "WallMethod::Staircase"),
        "WallMethod::Staircase (%g)", 1);
  auto sim = lattiflow::make_refined_solver(cfg);
  sim->build({}, {});
  check(throws([&] { sim->add_geometry(lattiflow::circle_polygon({32, 32}, 4.0)); }, "before build()"),
        "a resting body after build() (%g)", 1);
}

}  // namespace

// --full: one resolution more in case 3 (about 16 times the work).
int main(int argc, char** argv) {
  const bool full = argc > 1 && std::string(argv[argc - 1]) == "--full";
  lattiflow::ScopeGuard kokkos(argc, argv);
  const Device fast = lattiflow::gpu_available() ? Device::GPU : Device::CPU;
  for (Precision p : precisions()) {
    matches_regular_2d(fast, p, 14.6, "cylinder in a channel");
    matches_regular_2d(fast, p, 2.7, "cylinder that cuts the bottom wall");
  }
  if (fast == Device::GPU) matches_regular_2d(Device::CPU, Precision::Double, 14.6, "cylinder in a channel");
  sphere(fast);
  cylinder(fast);
  convergence(fast, full);
  at_rest(fast);
  errors();
  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

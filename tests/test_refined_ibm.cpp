// Immersed-boundary (IBM) bodies on the refined solver.
//
//  1. Without refinement the refined solver runs the same IBM as the regular
//     Solver: a translating and rotating cylinder in a periodic box gives the
//     same velocity field, force, torque and position (round-off).
//  2. A cylinder oscillating in fluid at rest, on level 1 of a refined grid,
//     against the regular solver on a uniform grid of the fine resolution:
//     the same force history (level-0 units) within a few percent.
//  3. Placement: Refinement::near with the body's id puts the body on the
//     requested level; a body too close to a level interface, a body that
//     moves out of its level, and bounce-back methods are refused; positions
//     and velocities are reported in level-0 units.
//  4. 3D: a sphere moving through fluid at rest on level 1 against the
//     regular solver on the fine grid (drag).
//  5. Spring-mounted bodies: without refinement the same history as Solver
//     (round-off); on level 1, free oscillation in fluid at rest against the
//     uniform fine grid (period, decay and the history itself, 2D, mass
//     ratios 2, 1 and 0.5) and a
//     short run of a sphere (3D); a body that swings out of its level stops
//     the run; errors.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/geometry.hpp"
#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"
#include "precisions.hpp"

#include "worst.hpp"

namespace {

using lattiflow::CellId, lattiflow::Device, lattiflow::Lattice, lattiflow::Precision,
    lattiflow::WallMethod;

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

lattiflow::GeometryOptions ibm(std::array<double, 3> v = {0, 0, 0}, double omega = 0.0) {
  lattiflow::GeometryOptions o;
  o.method = WallMethod::IBM;
  o.velocity = v;
  o.angular_velocity = {0, 0, omega};
  return o;
}

lattiflow::Refinement boxes(std::vector<lattiflow::RefineBox> b) {
  lattiflow::Refinement r;
  r.boxes = std::move(b);
  return r;
}

// ---------------------------------------------------------------------------
// 1. No refinement: same as the regular solver
// ---------------------------------------------------------------------------
void matches_regular(Device d, Precision p) {
  constexpr int N = 64;
  const auto cfg = config(Lattice::D2Q9, d, p, N, N, 1, 0.7);
  const auto circle = lattiflow::circle_polygon({30.3, 33.6}, 6.0, 96);
  const auto opt = ibm({0.02, -0.01, 0}, 0.003);

  auto reg = lattiflow::make_solver(cfg);
  const CellId a = reg->add_geometry(circle, opt);
  auto ref = lattiflow::make_refined_solver(cfg);
  const CellId b = ref->add_geometry(circle, opt);
  ref->build({}, {});
  for (int k = 0; k < 4; ++k) {  // with a change of motion
    reg->run(50);
    ref->run(50);
    reg->set_body_motion(a, {0.01, 0.015, 0}, {0, 0, -0.002});
    ref->set_body_motion(b, {0.01, 0.015, 0}, {0, 0, -0.002});
  }
  const auto u1 = reg->velocity(), u2 = ref->velocity(0);
  double diff = 0, umax = 0;
  for (std::size_t k = 0; k < u1.size(); ++k) {
    diff = worst(diff, std::abs(u1[k] - u2[k]));
    umax = worst(umax, std::abs(u1[k]));
  }
  const auto f1 = reg->boundary_force(a, {32, 32, 0}), f2 = ref->boundary_force(b, {32, 32, 0});
  const double fn = std::hypot(f1[0], f1[1]);
  const double df = std::max({std::abs(f1[0] - f2[0]), std::abs(f1[1] - f2[1])}) / fn;
  const double dt = std::abs(f1[5] - f2[5]) / std::max(std::abs(f1[5]), 1e-30);
  const auto c1 = reg->body_position(a), c2 = ref->body_position(b);
  const double dc = std::hypot(c1[0] - c2[0], c1[1] - c2[1]);
  std::printf("No refinement vs regular solver, moving IBM cylinder (%s on %s)\n",
              lattiflow::to_string(p).c_str(), lattiflow::to_string(d).c_str());
  const double tol = p == Precision::Single ? 1e-3 : 1e-10;
  check(diff / umax < tol, "max |u_refined - u_regular| / u_max = %.2e", diff / umax);
  check(df < tol, "force: max |F_refined - F_regular| / |F| = %.2e", df);
  check(dt < tol, "torque: relative difference %.2e", dt);
  check(dc < 1e-9, "centre: |c_refined - c_regular| = %.2e", dc);
}

// The same body speeding up every step: the inertia of the enclosed fluid is
// part of the force, so both solvers must take the same enclosed volume.
void accelerating_matches_regular(Device d) {
  const auto cfg = config(Lattice::D2Q9, d, Precision::Double, 64, 64, 1, 0.7);
  const auto circle = lattiflow::circle_polygon({30.3, 33.6}, 6.0, 96);
  auto reg = lattiflow::make_solver(cfg);
  const CellId a = reg->add_geometry(circle, ibm());
  auto ref = lattiflow::make_refined_solver(cfg);
  const CellId b = ref->add_geometry(circle, ibm());
  ref->build({}, {});
  double diff = 0, fmax = 0;
  for (int k = 1; k <= 40; ++k) {
    reg->set_body_motion(a, {5e-4 * k, 0, 0});
    ref->set_body_motion(b, {5e-4 * k, 0, 0});
    reg->run(1);
    ref->run(1);
    const double f1 = reg->boundary_force(a)[0], f2 = ref->boundary_force(b)[0];
    diff = worst(diff, std::abs(f1 - f2));
    fmax = worst(fmax, std::abs(f1));
  }
  std::printf("No refinement vs regular solver, accelerating IBM cylinder (%s)\n",
              lattiflow::to_string(d).c_str());
  check(diff / fmax < 1e-10, "force: max |F_refined - F_regular| / max |F| = %.2e", diff / fmax);
}

// ---------------------------------------------------------------------------
// 2. Oscillating cylinder on level 1 vs the uniform fine grid
// ---------------------------------------------------------------------------
void oscillating_cylinder(Device d) {
  constexpr int N0 = 64;                // level-0 cells
  constexpr double tau0 = 0.6;          // fine grid: 2 (tau0 - 1/2) + 1/2 = 0.7
  constexpr double R0 = 3.0;            // radius, level-0 cells (6 fine cells)
  constexpr double A0 = 1.0, T0 = 200;  // amplitude (level-0 cells), period (level-0 steps)
  const double w = 2 * M_PI / T0;
  const auto vel = [&](int step) { return A0 * w * std::sin(w * (step + 0.5)); };

  auto ref = lattiflow::make_refined_solver(
      config(Lattice::D2Q9, d, Precision::Double, N0, N0, 1, tau0));
  const CellId b = ref->add_geometry(lattiflow::circle_polygon({32, 32}, R0, 128), ibm());
  ref->build({}, boxes({{{16, 16, 0}, {48, 48, 0}, 1}}));
  auto uni = lattiflow::make_solver(
      config(Lattice::D2Q9, d, Precision::Double, 2 * N0, 2 * N0, 1, 2 * (tau0 - 0.5) + 0.5));
  lattiflow::GeometryOptions o = ibm();
  o.placement.scale = 2.0;
  const CellId a = uni->add_geometry(lattiflow::circle_polygon({32, 32}, R0, 128), o);

  std::vector<double> fr, fu;
  for (int s = 0; s < 2 * int(T0); ++s) {
    ref->set_body_motion(b, {vel(s), 0, 0});
    uni->set_body_motion(a, {vel(s), 0, 0});
    ref->run(1);
    double f = 0;
    for (int k = 0; k < 2; ++k) {
      uni->run(1);
      f += uni->boundary_force(a)[0] / 2;  // mean of the two fine steps
    }
    fu.push_back(f / 2);  // fine -> level-0 units (2D: 2^-L)
    fr.push_back(ref->boundary_force(b)[0]);
  }
  double diff = 0, fmax = 0;
  for (std::size_t k = fr.size() / 2; k < fr.size(); ++k) {  // second period
    diff = worst(diff, std::abs(fr[k] - fu[k]));
    fmax = worst(fmax, std::abs(fu[k]));
  }
  const double dx = ref->body_displacement(b)[0] - uni->body_displacement(a)[0] / 2;
  std::printf("Oscillating cylinder on level 1 vs uniform fine grid (D = 12 fine cells, "
              "%d levels, body on level %d)\n", ref->num_levels(), ref->body_level(b));
  check(ref->body_level(b) == 1, "body on level 1: %g", ref->body_level(b));
  check(diff / fmax < 0.03, "max |F_refined - F_uniform| / max |F| = %.4f (second period)",
        diff / fmax);
  check(std::abs(dx) < 1e-9, "same displacement (level-0 units): difference %.2e", dx);
}

// ---------------------------------------------------------------------------
// 3. Placement, region checks and units
// ---------------------------------------------------------------------------
template <class Fn>
bool throws(Fn&& fn, const char* want) {
  try {
    fn();
  } catch (const std::exception& e) {
    return std::string(e.what()).find(want) != std::string::npos;
  }
  return false;
}

void placement(Device d) {
  std::printf("Placement, region checks and units\n");
  const auto cfg = config(Lattice::D2Q9, d, Precision::Double, 64, 64, 1, 0.6);
  {  // Refinement::near with the body id
    auto sim = lattiflow::make_refined_solver(cfg);
    const CellId b = sim->add_geometry(lattiflow::circle_polygon({30, 33}, 4.0, 64), ibm());
    check(sim->body_level(b) == -1, "level before build(): %g", sim->body_level(b));
    lattiflow::Refinement r;
    r.near.push_back({b, 2});
    sim->build({}, r);
    check(sim->body_level(b) == 2 && sim->num_levels() == 3,
          "refine near the body id: body on level %g of 3", sim->body_level(b));
    const auto c = sim->body_position(b);
    check(std::hypot(c[0] - 30, c[1] - 33) < 1e-9, "centre in level-0 units, error %.2e",
          std::hypot(c[0] - 30, c[1] - 33));
    sim->set_body_motion(b, {0.05, 0, 0});
    sim->run(10);
    const auto dx = sim->body_displacement(b);
    check(std::abs(dx[0] - 0.5) < 1e-12, "10 level-0 steps at u = 0.05: displacement %.6f",
          dx[0]);
    check(sim->body_velocity(b)[0] == 0.05, "body velocity %.3f", sim->body_velocity(b)[0]);
    const auto f = sim->boundary_force(b);
    check(std::isfinite(f[0]) && std::isfinite(f[1]), "finite force %g", f[0]);
  }
  {  // too close to an interface
    auto sim = lattiflow::make_refined_solver(cfg);
    sim->build({}, boxes({{{16, 16, 0}, {48, 48, 0}, 1}}));
    check(throws([&] { sim->add_geometry(lattiflow::circle_polygon({19, 32}, 2.0, 32), ibm()); },
                  "must lie inside level 1"),
          "a body 1 level-0 cell from the interface is refused (%g)", 1);
    const CellId b = sim->add_geometry(lattiflow::circle_polygon({32, 32}, 2.0, 32), ibm());
    check(sim->body_level(b) == 1, "a body in the middle of the box is accepted, level %g",
          sim->body_level(b));
    sim->set_body_motion(b, {0.1, 0, 0});
    check(throws([&] { sim->run(200); }, "must lie inside level 1"),
          "a body that moves out of its level stops the run (%g)", 1);
  }
  {
    auto sim = lattiflow::make_refined_solver(cfg);
    lattiflow::GeometryOptions o;
    o.method = WallMethod::Staircase;
    check(throws([&] { sim->add_geometry(lattiflow::circle_polygon({32, 32}, 4.0, 32), o); },
                 "immersed boundary"),
          "WallMethod::Staircase is refused (%g)", 1);
  }
}

// ---------------------------------------------------------------------------
// 4. 3D: sphere on level 1 vs the uniform fine grid
// ---------------------------------------------------------------------------
void sphere(Device d) {
  constexpr int N0 = 32;
  constexpr double tau0 = 0.55, R0 = 2.5, U = 0.02;
  auto ref = lattiflow::make_refined_solver(
      config(Lattice::D3Q19, d, Precision::Double, N0, N0, N0, tau0));
  const CellId b = ref->add_geometry(lattiflow::sphere_mesh({16, 16, 16}, R0, 3), ibm({U, 0, 0}));
  ref->build({}, boxes({{{8, 8, 8}, {24, 24, 24}, 1}}));
  auto uni = lattiflow::make_solver(
      config(Lattice::D3Q19, d, Precision::Double, 2 * N0, 2 * N0, 2 * N0, 2 * (tau0 - 0.5) + 0.5));
  lattiflow::GeometryOptions o = ibm({U, 0, 0});
  o.placement.scale = 2.0;
  const CellId a = uni->add_geometry(lattiflow::sphere_mesh({16, 16, 16}, R0, 3), o);
  constexpr int steps = 60;  // level-0 steps (the body moves 1.2 level-0 cells)
  double fr = 0, fu = 0;
  for (int s = 0; s < steps; ++s) {
    ref->run(1);
    for (int k = 0; k < 2; ++k) {
      uni->run(1);
      if (s >= steps / 2) fu += uni->boundary_force(a)[0] / 4;  // fine -> level 0: 2^-2L
    }
    if (s >= steps / 2) fr += ref->boundary_force(b)[0];
  }
  fr /= steps / 2;
  fu /= steps;  // 2 fine steps per level-0 step
  const auto u = ref->velocity(1);
  bool finite = true;
  for (double v : u) finite = finite && std::isfinite(v);
  std::printf("3D sphere on level 1 vs uniform fine grid (D = 10 fine cells, moving at U): "
              "mean F_x refined %.6e, uniform %.6e (level-0 units)\n", fr, fu);
  check(finite, "no NaN in the velocity field (%g)", 1);
  check(fr < 0, "drag opposes the motion: F_x = %.3e", fr);
  check(std::abs(fr - fu) / std::abs(fu) < 0.03, "mean drag, refined vs uniform: %.2e relative",
        std::abs(fr - fu) / std::abs(fu));
}

// ---------------------------------------------------------------------------
// 5. Spring-mounted bodies
// ---------------------------------------------------------------------------
using History = std::vector<lattiflow::BodyRecord>;

// Largest difference of displacement, velocity and force, each over its
// largest value in a.
double difference(const History& a, const History& b) {
  if (a.size() != b.size() || a.empty()) return INFINITY;
  double diff[3] = {0, 0, 0}, size[3] = {0, 0, 0};
  for (std::size_t n = 0; n < a.size(); ++n) {
    const std::array<double, 3>* x[3] = {&a[n].displacement, &a[n].velocity, &a[n].force};
    const std::array<double, 3>* y[3] = {&b[n].displacement, &b[n].velocity, &b[n].force};
    for (int q = 0; q < 3; ++q)
      for (int k = 0; k < 3; ++k) {
        const double d = std::abs((*x[q])[k] - (*y[q])[k]);
        if (!std::isfinite(d)) return INFINITY;
        diff[q] = std::max(diff[q], d);
        size[q] = std::max(size[q], std::abs((*x[q])[k]));
      }
  }
  return std::max({diff[0] / size[0], diff[1] / size[1], diff[2] / size[2]});
}

void springs_match_regular(Device d) {
  const auto cfg = config(Lattice::D2Q9, d, Precision::Double, 64, 64, 1, 0.6);
  lattiflow::GeometryOptions both, across;  // Auto: a spring mount is a moving body
  both.velocity = {0.003, -0.005, 0};
  both.spring.mass = 3 * M_PI * 25;
  both.spring.stiffness = both.spring.mass * std::pow(2 * M_PI / 150.0, 2);
  both.spring.damping = 0.05;
  both.spring.dof = {true, true, false};
  across = both;  // free in y, given velocity in x
  across.spring.dof = {false, true, false};
  across.spring.damping = 0;
  const auto run = [&](auto& sim, auto&& build) {
    const CellId a = sim.add_geometry(lattiflow::circle_polygon({18.3, 24.6}, 5.0, 96), both);
    const CellId b = sim.add_geometry(lattiflow::circle_polygon({42.2, 40.4}, 5.0, 96), across);
    build();
    sim.set_body_force(2e-5, 0);
    sim.run(100);
    sim.set_body_motion(b, {-0.004, 0.02, 0});  // the free axis y keeps its own velocity
    sim.run(100);
    History h = sim.body_history(a), g = sim.body_history(b);
    const auto f = sim.boundary_force(b);
    double off = 0;  // the last record against the other calls
    for (int k = 0; k < 2; ++k)
      off = std::max({off, std::abs(g.back().force[k] - f[k]),
                      std::abs(g.back().velocity[k] - sim.body_velocity(b)[k]),
                      std::abs(g.back().displacement[k] - sim.body_displacement(b)[k])});
    check(h.size() == 200 && g.size() == 200, "one record per step: %g", double(h.size()));
    check(off < 1e-12, "last record = boundary_force, body_velocity, body_displacement: %.2e", off);
    h.insert(h.end(), g.begin(), g.end());
    check(sim.body_history(a, true).size() == 200 && sim.body_history(a).empty(),
          "clear = true empties the history (%g)", 1);
    return h;
  };
  std::printf("No refinement vs regular solver, two spring-mounted cylinders (%s)\n",
              lattiflow::to_string(d).c_str());
  auto reg = lattiflow::make_solver(cfg);
  auto ref = lattiflow::make_refined_solver(cfg);
  const History h1 = run(*reg, [] {});
  const History h2 = run(*ref, [&] { ref->build({}, {}); });
  check(difference(h1, h2) < 1e-10, "history: largest relative difference %.2e", difference(h1, h2));
}

// Mean period (zero up-crossings) and logarithmic decrement (maxima, through
// parabolas) of a decaying oscillation.
void period_decrement(const std::vector<double>& x, double& period, double& decrement) {
  std::vector<double> up, peaks;
  for (std::size_t n = 1; n + 1 < x.size(); ++n) {
    if (x[n - 1] < 0 && x[n] >= 0) up.push_back(n - x[n] / (x[n] - x[n - 1]));
    if (x[n] > 0 && x[n] > x[n - 1] && x[n] >= x[n + 1]) {
      const double b = (x[n + 1] - x[n - 1]) / 2, a = (x[n + 1] + x[n - 1]) / 2 - x[n];
      peaks.push_back(x[n] - b * b / (4 * a));
    }
  }
  period = up.size() > 1 ? (up.back() - up.front()) / (up.size() - 1) : 0;
  decrement = peaks.size() > 1 ? std::log(peaks.front() / peaks.back()) / (peaks.size() - 1) : 0;
}

// A body released with a velocity in fluid at rest, in a closed box: on level
// 1 of a refined grid and on the uniform fine grid. Returns y / R0 after every
// level-0 step of both.
void release(Lattice lat, Device d, int N0, int lo, int hi, double tau0, double R0, double mstar,
             double Tn, double v0, int steps, History& ref_h, History& uni_h) {
  const bool d3 = lat != Lattice::D2Q9;
  const double c = N0 / 2.0 + 0.1;  // not a symmetric place on the grid
  const double volume = d3 ? 4 * M_PI / 3 * R0 * R0 * R0 : M_PI * R0 * R0;
  lattiflow::GeometryOptions o;
  o.velocity = {0, v0, 0};
  o.spring.mass = mstar * volume;
  o.spring.stiffness = o.spring.mass * std::pow(2 * M_PI / Tn, 2);
  const auto add = [&](auto& sim, const lattiflow::GeometryOptions& opt) {
    return d3 ? sim.add_geometry(lattiflow::sphere_mesh({c, c, c}, R0, 3), opt)
              : sim.add_geometry(lattiflow::circle_polygon({c, c}, R0, 256), opt);
  };
  auto ref = lattiflow::make_refined_solver(
      config(lat, d, Precision::Double, N0, N0, d3 ? N0 : 1, tau0));
  const CellId wall = ref->add_boundary({lattiflow::BoundaryType::Wall});
  const auto in_wall = [&](double x, double y) { return x < 1 || y < 1 || x > N0 - 1 || y > N0 - 1; };
  const CellId b = add(*ref, o);
  ref->build([&](std::size_t n, const double* x, const double* y, const double*, CellId* ids) {
               for (std::size_t k = 0; k < n; ++k)
                 ids[k] = in_wall(x[k], y[k]) ? wall : lattiflow::kFluid;
             },
             boxes({{{double(lo), double(lo), double(d3 ? lo : 0)},
                     {double(hi), double(hi), double(d3 ? hi : 0)}, 1}}));
  check(ref->body_level(b) == 1 && ref->num_levels() == 2, "body on level %g of 2",
        ref->body_level(b));
  ref->run(steps);
  ref_h = ref->body_history(b);

  const int N = 2 * N0, NZ = d3 ? N : 1, dim = d3 ? 3 : 2;
  auto uni = lattiflow::make_solver(
      config(lat, d, Precision::Double, N, N, NZ, 2 * (tau0 - 0.5) + 0.5));
  const CellId w = uni->add_boundary({lattiflow::BoundaryType::Wall});
  std::vector<CellId> ids(uni->num_cells(), lattiflow::kFluid);
  for (int x = 0; x < N; ++x)
    for (int y = 0; y < N; ++y)
      for (int z = 0; z < NZ; ++z)
        if (in_wall((x + 0.5) / 2, (y + 0.5) / 2)) ids[(std::size_t(x) * N + y) * NZ + z] = w;
  uni->set_geometry(ids);
  o.placement.scale = 2.0;  // fine units: m 2^d, k 2^(d-2)
  o.spring.mass *= std::pow(2.0, dim);
  o.spring.stiffness *= std::pow(2.0, dim - 2);
  const CellId a = add(*uni, o);
  uni->run(2 * steps);
  const History h = uni->body_history(a);
  uni_h.clear();
  for (int s = 0; s < steps; ++s) {  // in level-0 units, one record per level-0 step
    lattiflow::BodyRecord r = h[2 * s + 1];
    for (int k = 0; k < 3; ++k) {
      r.displacement[k] /= 2;
      r.force[k] = (h[2 * s].force[k] + h[2 * s + 1].force[k]) / 2 * std::pow(2.0, -(dim - 1));
    }
    uni_h.push_back(r);
  }
}

double displacement_difference(const History& a, const History& b) {
  double diff = 0, size = 0;
  for (std::size_t n = 0; n < a.size(); ++n) {
    diff = worst(diff, std::abs(a[n].displacement[1] - b[n].displacement[1]));
    size = worst(size, std::abs(b[n].displacement[1]));
  }
  return diff / size;
}

void spring_release(Device d, double mstar) {
  constexpr double Tn = 600;
  constexpr int steps = 4000;  // level-0 steps, about 5 periods
  History ref, uni;
  std::printf("Spring-mounted cylinder released in fluid at rest, level 1 (box 16..48 of 64) vs "
              "uniform fine grid (D = 24 fine cells, m* = %g)\n", mstar);
  release(Lattice::D2Q9, d, 64, 16, 48, 0.53, 6.0, mstar, Tn, 0.01, steps, ref, uni);
  const auto measure = [](const History& h, double& T, double& delta) {
    std::vector<double> y;  // mean of 51 steps: without the jitter of the explicit coupling
    for (std::size_t n = 25; n + 25 < h.size(); ++n) {
      double s = 0;
      for (std::size_t j = n - 25; j <= n + 25; ++j) s += h[j].displacement[1];
      y.push_back(s / 51);
    }
    period_decrement(y, T, delta);
  };
  double T1, T2, d1, d2;
  measure(ref, T1, d1);
  measure(uni, T2, d2);
  std::printf("  period / T_n: refined %.5f, uniform %.5f; decrement: refined %.5f, uniform %.5f\n",
              T1 / Tn, T2 / Tn, d1, d2);
  if (mstar >= 1) {  // the lighter body has stopped long before the end
    check(T1 > 0 && std::abs(T1 / T2 - 1) < 0.01, "period, refined vs uniform: %.2e relative",
          std::abs(T1 / T2 - 1));
    check(d1 > 0 && std::abs(d1 / d2 - 1) < 0.02, "decrement, refined vs uniform: %.2e relative",
          std::abs(d1 / d2 - 1));
  }
  const double diff = displacement_difference(ref, uni);
  check(diff < 0.02, "max |y_refined - y_uniform| / max |y| = %.2e", diff);
}

void spring_sphere(Device d) {
  History ref, uni;
  std::printf("3D: spring-mounted sphere released in fluid at rest, level 1 (box 16..32 of 48) vs "
              "uniform fine grid (D = 10 fine cells, m* = 3)\n");
  release(Lattice::D3Q19, d, 48, 16, 32, 0.55, 2.5, 3.0, 80, 0.02, 60, ref, uni);
  const double diff = displacement_difference(ref, uni);
  check(diff < 0.02, "max |y_refined - y_uniform| / max |y| = %.2e", diff);
}

void spring_errors(Device d) {
  std::printf("Spring-mounted bodies: errors\n");
  const auto cfg = config(Lattice::D2Q9, d, Precision::Double, 64, 64, 1, 0.6);
  lattiflow::GeometryOptions o;
  o.velocity = {0, 0.05, 0};
  o.spring.mass = 10 * M_PI * 9;
  o.spring.stiffness = 1e-4;  // the body would swing much further than its level
  auto sim = lattiflow::make_refined_solver(cfg);
  const CellId b = sim->add_geometry(lattiflow::circle_polygon({32, 32}, 3.0, 64), o);
  const CellId still = sim->add_geometry(lattiflow::circle_polygon({24, 24}, 2.0, 64), ibm());
  sim->build({}, boxes({{{16, 16, 0}, {48, 48, 0}, 1}}));
  check(throws([&] { sim->body_history(still); }, "is not a spring-mounted body"),
        "body_history() of a body without a spring is refused (%g)", 1);
  check(throws([&] { sim->run(1000); }, "must lie inside level 1"),
        "a body that swings out of its level stops the run (%g)", 1);
  const double y = sim->body_position(b)[1] + 3.0;
  check(y > 46.0 && y < 47.5, "at the place where 3 cells to the interface are left: top at %.2f", y);
  o.spring.stiffness = -1;
  check(throws([&] { sim->add_geometry(lattiflow::circle_polygon({32, 32}, 3.0, 64), o); },
               "stiffness and damping must be >= 0"),
        "negative stiffness is refused (%g)", 1);
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::vector<Device> devices{Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);
  for (auto d : devices)
    for (auto p : precisions()) matches_regular(d, p);
  const Device fast = devices.back();
  accelerating_matches_regular(fast);
  oscillating_cylinder(fast);
  placement(fast);
  sphere(fast);
  springs_match_regular(fast);
  for (double mstar : {2.0, 1.0, 0.5}) spring_release(fast, mstar);
  spring_sphere(fast);
  spring_errors(fast);
  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

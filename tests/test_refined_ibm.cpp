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
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/geometry.hpp"
#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"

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
    diff = std::max(diff, std::abs(u1[k] - u2[k]));
    umax = std::max(umax, std::abs(u1[k]));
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
    diff = std::max(diff, std::abs(fr[k] - fu[k]));
    fmax = std::max(fmax, std::abs(fu[k]));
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
    o.method = WallMethod::Interpolated;
    check(throws([&] { sim->add_geometry(lattiflow::circle_polygon({32, 32}, 4.0, 32), o); },
                 "immersed boundary"),
          "WallMethod::Interpolated is refused (%g)", 1);
    o.method = WallMethod::IBM;
    o.spring.mass = 1;
    check(throws([&] { sim->add_geometry(lattiflow::circle_polygon({32, 32}, 4.0, 32), o); },
                 "spring"),
          "spring mounts are refused (%g)", 1);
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

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::vector<Device> devices{Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);
  for (auto d : devices)
    for (auto p : {Precision::Double, Precision::Single}) matches_regular(d, p);
  const Device fast = devices.back();
  oscillating_cylinder(fast);
  placement(fast);
  sphere(fast);
  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

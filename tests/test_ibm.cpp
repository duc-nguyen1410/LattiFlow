// Validation of the immersed boundary method (bodies added with
// WallMethod::IBM or with a prescribed motion).
//
//  1. Schafer & Turek (1996) 2D-1 with an IBM cylinder (static): C_D vs 5.5795.
//  2. Galilean check: a cylinder moving at U through fluid at rest (periodic
//     box) feels the same force as a fixed cylinder in fluid moving at -U.
//  3. Circular Couette flow: inner IBM cylinder rotating at Omega, outer IBM
//     cylinder at rest; u_theta = A r + B / r and the torque per unit length
//     T = 4 pi mu Omega R1^2 R2^2 / (R2^2 - R1^2).
//  4. Stokes flow through a simple cubic array of IBM spheres (3D, STL mesh
//     path): drag factor vs Sangani & Acrivos (1982).
#include <cmath>
#include <cstdio>
#include <vector>

#include "lattiflow/geometry.hpp"
#include "lattiflow/lattiflow.hpp"

namespace {

using lattiflow::Boundary, lattiflow::BoundaryType, lattiflow::CellId, lattiflow::Device, lattiflow::Lattice,
    lattiflow::WallMethod;

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[200];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

lattiflow::Config config2d(Device d, int nx, int ny, double tau) {
  lattiflow::Config cfg;
  cfg.lattice = Lattice::D2Q9;
  cfg.device = d;
  cfg.nx = nx;
  cfg.ny = ny;
  cfg.tau = tau;
  return cfg;
}

// ---------------------------------------------------------------------------
void schafer_turek(Device d) {
  constexpr int D = 20;
  constexpr double dx = 0.1 / D;
  constexpr int H = int(0.41 / dx + 0.5), L = int(2.2 / dx + 0.5);
  constexpr int NX = L + 2, NY = H + 2;
  constexpr double Um = 0.05, Ubar = 2.0 / 3.0 * Um, nu = Ubar * D / 20.0;
  auto sim = lattiflow::make_solver(config2d(d, NX, NY, 3 * nu + 0.5));
  const CellId wall = sim->add_boundary({BoundaryType::Wall});
  const CellId outlet = sim->add_boundary({BoundaryType::Pressure});
  std::vector<CellId> ids(sim->num_cells(), lattiflow::kFluid);
  for (int x = 0; x < NX; ++x) ids[x * NY] = ids[x * NY + NY - 1] = wall;
  for (int y = 1; y < NY - 1; ++y) {
    const double yc = y - 0.5;
    ids[y] = sim->add_boundary({BoundaryType::Velocity, {4 * Um * yc * (H - yc) / (H * H), 0, 0}});
    ids[(NX - 1) * NY + y] = outlet;
  }
  sim->set_geometry(ids);
  lattiflow::GeometryOptions o;
  o.method = WallMethod::IBM;
  const double cx = 1 + 0.2 / dx, cy = 1 + 0.2 / dx;
  const CellId cyl = sim->add_geometry(lattiflow::circle_polygon({cx, cy}, 0.05 / dx, 256), o);
  sim->set_uniform(1.0, 0.0, 0.0);
  sim->run(int(5 * L / Ubar));
  const auto F = sim->boundary_force(cyl, {cx, cy, 0.0});
  const double cd = 2 * F[0] / (Ubar * Ubar * D), cl = 2 * F[1] / (Ubar * Ubar * D);
  std::printf("Schafer-Turek 2D-1 with IBM, D = %d cells: C_D = %.4f (5.5795), C_L = %.4f\n", D,
              cd, cl);
  check(std::abs(cd / 5.5795 - 1) < 0.015, "|C_D / 5.5795 - 1| = %.2e", std::abs(cd / 5.5795 - 1));
}

// ---------------------------------------------------------------------------
void galilean(Device d) {
  constexpr int N = 96;
  constexpr double R = 6, U = 0.03, tau = 0.6;
  constexpr int steps = 1500;  // the moving body crosses about half the box
  double fx[2], dist = 0;
  for (int moving = 0; moving < 2; ++moving) {
    auto sim = lattiflow::make_solver(config2d(d, N, N, tau));
    lattiflow::GeometryOptions o;
    o.method = WallMethod::IBM;
    if (moving) o.velocity = {U, 0, 0};
    const CellId c = sim->add_geometry(lattiflow::circle_polygon({N / 2.0, N / 2.0}, R, 128), o);
    sim->set_uniform(1.0, moving ? 0.0 : -U, 0.0);
    sim->run(steps);
    fx[moving] = sim->boundary_force(c)[0];
    if (moving) dist = sim->body_position(c)[0] - N / 2.0;
  }
  std::printf("Galilean check: F_x fixed body = %.4e, moving body = %.4e, moved %.2f cells\n",
              fx[0], fx[1], dist);
  check(std::abs(dist - U * steps) < 1e-9, "|distance - U t| = %.2e", std::abs(dist - U * steps));
  check(fx[0] < 0 && fx[1] < 0, "drag opposes the relative motion (F_x = %.3e)", fx[1]);
  check(std::abs(fx[1] / fx[0] - 1) < 0.02, "|F_moving / F_fixed - 1| = %.2e",
        std::abs(fx[1] / fx[0] - 1));
}

// ---------------------------------------------------------------------------
void couette(Device d) {
  constexpr int N = 96;
  constexpr double R1 = 12, R2 = 36, tau = 0.8, nu = (tau - 0.5) / 3, Omega = 0.02 / R1;
  auto sim = lattiflow::make_solver(config2d(d, N, N, tau));
  const double c = N / 2.0;
  // Outer wall: plain bounce-back on the cells outside R2 (the torque hardly
  // depends on R2: dT/T = -0.007 dR2 here, against 0.19 dR1).
  const CellId wall = sim->add_boundary({BoundaryType::Wall});
  std::vector<CellId> ids(sim->num_cells(), lattiflow::kFluid);
  for (int x = 0; x < N; ++x)
    for (int y = 0; y < N; ++y)
      if (std::hypot(x + 0.5 - c, y + 0.5 - c) > R2) ids[std::size_t(x) * N + y] = wall;
  sim->set_geometry(ids);
  lattiflow::GeometryOptions inner;
  inner.angular_velocity = {0, 0, Omega};  // Auto + motion -> IBM
  const CellId in = sim->add_geometry(lattiflow::circle_polygon({c, c}, R1, 256), inner);
  sim->run(int(4 * (R2 - R1) * (R2 - R1) / nu));
  const auto u = sim->velocity();
  const double A = -Omega * R1 * R1 / (R2 * R2 - R1 * R1), B = Omega * R1 * R1 * R2 * R2 /
                                                               (R2 * R2 - R1 * R1);
  double err = 0, ref = 0;
  for (int x = 0; x < N; ++x)
    for (int y = 0; y < N; ++y) {
      const double rx = x + 0.5 - c, ry = y + 0.5 - c, r = std::hypot(rx, ry);
      if (r < R1 + 2 || r > R2 - 2) continue;
      const std::size_t k = std::size_t(x) * N + y;
      const double uth = (-ry * u[k] + rx * u[std::size_t(N) * N + k]) / r;
      const double exact = A * r + B / r;
      err += (uth - exact) * (uth - exact);
      ref += exact * exact;
    }
  const auto F = sim->boundary_force(in, {c, c, 0});
  const double T_exact = -4 * M_PI * nu * Omega * R1 * R1 * R2 * R2 / (R2 * R2 - R1 * R1);
  std::printf("Circular Couette: L2 error of u_theta = %.3e, torque = %.4e (exact %.4e)\n",
              std::sqrt(err / ref), F[5], T_exact);
  check(std::sqrt(err / ref) < 0.02, "relative L2 error of u_theta = %.2e", std::sqrt(err / ref));
  check(std::abs(F[5] / T_exact - 1) < 0.015, "|T / T_exact - 1| = %.2e",
        std::abs(F[5] / T_exact - 1));
}

// ---------------------------------------------------------------------------
void sphere_array(Device d) {
  constexpr int N = 48;
  constexpr double a = 8.0, tau = 0.6, nu = (tau - 0.5) / 3, G = 1e-7;
  lattiflow::Config cfg;
  cfg.lattice = Lattice::D3Q19;
  cfg.device = d;
  cfg.nx = cfg.ny = cfg.nz = N;
  cfg.tau = tau;
  auto sim = lattiflow::make_solver(cfg);
  lattiflow::GeometryOptions o;
  o.method = WallMethod::IBM;
  o.placement.scale = a;
  o.placement.offset = {N / 2.0, N / 2.0, N / 2.0};
  const CellId sphere = sim->add_geometry(lattiflow::sphere_mesh({0.0, 0.0, 0.0}, 1.0, 5), o);
  sim->set_body_force(G, 0.0, 0.0);
  sim->run(int(1.5 * N * N / nu));
  const auto u = sim->velocity();
  double flux = 0;
  long long inside = 0;
  for (int x = 0; x < N; ++x)
    for (int y = 0; y < N; ++y)
      for (int z = 0; z < N; ++z) {
        const double r = std::hypot(x + 0.5 - N / 2.0, y + 0.5 - N / 2.0, z + 0.5 - N / 2.0);
        if (r < a) ++inside;
        else flux += u[(std::size_t(x) * N + y) * N + z];
      }
  const double U = flux / (double(N) * N * N);  // superficial velocity
  // The markers also hold the body force on the fluid inside the sphere.
  const double F = sim->boundary_force(sphere)[0] - G * inside;
  const double c = 4.0 / 3.0 * M_PI * a * a * a / (double(N) * N * N);
  const double K_sa = 1.0 / (1 - 1.7601 * std::cbrt(c) + c - 1.5593 * c * c +
                             3.9799 * std::pow(c, 8.0 / 3.0) - 3.0734 * std::pow(c, 10.0 / 3.0));
  const double K = F / (6 * M_PI * nu * a * U);
  std::printf("IBM sphere array (D3Q19, a = %g): K = %.4f (Sangani-Acrivos %.4f)\n", a, K, K_sa);
  check(std::abs(K / K_sa - 1) < 0.03, "|K / K_SA - 1| = %.2e", std::abs(K / K_sa - 1));
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  const Device fast = lattiflow::gpu_available() ? Device::GPU : Device::CPU;
  schafer_turek(fast);
  galilean(fast);
  couette(fast);
  sphere_array(fast);
  galilean(Device::CPU);  // the CPU backend runs the same kernels
  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

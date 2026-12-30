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
//  5. Spring-mounted body, the integrator alone (no fluid): free decay of
//     m x'' + c x' + k x = 0 against the exact solution (frequency, damping,
//     energy, second order).
//  6. Spring-mounted cylinder (R1) in fluid at rest inside a circular wall
//     (R2): it oscillates at f_n sqrt(m / (m + C_A m_f)), with the potential-
//     flow added mass C_A = (R2^2 + R1^2) / (R2^2 - R1^2) plus the Stokes-Wang
//     viscous part 4 / sqrt(pi beta), beta = D^2 / (nu T).
//  7. The same cylinder at the mass ratios 0.5, 1 and 2: the first swing against the
//     exact solution of the linear flow equations.
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

#include "lattiflow/geometry.hpp"
#include "lattiflow/detail/bodies/spring.hpp"
#include "lattiflow/lattiflow.hpp"

#include "worst.hpp"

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
  for (int x = 0; x < N; ++x)
    for (int y = 0; y < N; ++y)
      for (int z = 0; z < N; ++z) {
        const double r = std::hypot(x + 0.5 - N / 2.0, y + 0.5 - N / 2.0, z + 0.5 - N / 2.0);
        if (r >= a) flux += u[(std::size_t(x) * N + y) * N + z];
      }
  const double U = flux / (double(N) * N * N);  // superficial velocity
  // The markers also hold the body force on the fluid inside the sphere. It
  // belongs to the drag of the formula, which balances the mean pressure
  // gradient (here G) over the whole cell, sphere included.
  const double F = sim->boundary_force(sphere)[0];
  const double c = 4.0 / 3.0 * M_PI * a * a * a / (double(N) * N * N);
  const double K_sa = 1.0 / (1 - 1.7601 * std::cbrt(c) + c - 1.5593 * c * c +
                             3.9799 * std::pow(c, 8.0 / 3.0) - 3.0734 * std::pow(c, 10.0 / 3.0));
  const double K = F / (6 * M_PI * nu * a * U);
  std::printf("IBM sphere array (D3Q19, a = %g): K = %.4f (Sangani-Acrivos %.4f)\n", a, K, K_sa);
  check(std::abs(K / K_sa - 1) < 0.03, "|K / K_SA - 1| = %.2e", std::abs(K / K_sa - 1));
}

// ---------------------------------------------------------------------------
// Zero up-crossings of x (linear interpolation) -> mean period; and the
// ratio of successive maxima (parabola through the three samples around
// each) -> logarithmic decrement.
void period_decrement(const std::vector<double>& x, double& period, double& decrement) {
  std::vector<double> up, peaks;
  for (std::size_t n = 1; n + 1 < x.size(); ++n) {
    if (x[n - 1] < 0 && x[n] >= 0) up.push_back(n - 1 + x[n - 1] / (x[n - 1] - x[n]));
    if (x[n] > x[n - 1] && x[n] >= x[n + 1] && x[n] > 0) {
      const double a = x[n - 1] - 2 * x[n] + x[n + 1], b = x[n + 1] - x[n - 1];
      peaks.push_back(x[n] - b * b / (8 * a));
    }
  }
  period = up.size() > 1 ? (up.back() - up.front()) / (up.size() - 1) : 0;
  decrement = peaks.size() > 1 ? std::log(peaks.front() / peaks.back()) / (peaks.size() - 1) : 0;
}

void spring_free_decay() {
  std::printf("Spring integrator alone (Newmark average acceleration), x(0) = 0, v(0) = v0:\n");
  double err_max[2][2];
  for (int r = 0; r < 2; ++r) {
    const double Tn = r == 0 ? 50 : 100, m = 3.0, w = 2 * M_PI / Tn, k = m * w * w;
    for (int z = 0; z < 2; ++z) {
      const double zeta = z == 0 ? 0.0 : 0.05;
      lattiflow::detail::SpringBody b;
      b.m = m;
      b.k = k;
      b.c = 2 * zeta * std::sqrt(k * m);
      b.v[1] = 0.01;
      const double wd = w * std::sqrt(1 - zeta * zeta), A = b.v[1] / wd;
      const double E0 = m * b.v[1] * b.v[1];  // m v^2 + k x^2
      std::vector<double> x;
      double err = 0;
      for (int n = 1; n <= int(20 * Tn); ++n) {
        const double F[3] = {0, 0, 0};
        double dx[3], Fh[3];
        b.step(F, 1.0, dx, Fh);
        x.push_back(b.x[1]);
        err = worst(err, std::abs(b.x[1] - A * std::exp(-zeta * w * n) * std::sin(wd * n)));
      }
      err_max[r][z] = err / A;
      double T, delta;
      period_decrement(x, T, delta);
      const double ef = 2 * M_PI / wd / T - 1;  // f / f_d - 1
      std::printf("  T_n = %3.0f steps, zeta = %.2f: f/f_d - 1 = %+.3e, decrement %.6f (exact "
                  "%.6f), max |x - x_exact| / A = %.2e over 20 periods\n",
                  Tn, zeta, ef, delta, 2 * M_PI * zeta / std::sqrt(1 - zeta * zeta), err / A);
      if (zeta == 0) {
        // trapezoidal rule: tan(Omega / 2) = w / 2, energy kept exactly
        const double ef_theory = 2 * std::atan(w / 2) / w - 1;
        const double E = m * b.v[1] * b.v[1] + k * b.x[1] * b.x[1];
        check(std::abs(ef - ef_theory) < 1e-6, "|f/f_n - 2 atan(w/2)/w| = %.2e (period error of "
              "the trapezoidal rule, -(w dt)^2/12)", std::abs(ef - ef_theory));
        check(std::abs(E / E0 - 1) < 1e-12, "no numerical damping: |E / E0 - 1| = %.2e",
              std::abs(E / E0 - 1));
      } else {
        const double delta_exact = 2 * M_PI * zeta / std::sqrt(1 - zeta * zeta);
        // second-order errors, of order (w dt)^2 / 6
        check(std::abs(delta / delta_exact - 1) < w * w / 4,
              "|decrement / exact - 1| = %.2e (< (w dt)^2 / 4)", std::abs(delta / delta_exact - 1));
        check(std::abs(ef) < w * w / 4, "|f / f_d - 1| = %.2e", std::abs(ef));
      }
    }
  }
  for (int z = 0; z < 2; ++z)
    check(std::abs(err_max[0][z] / err_max[1][z] - 4) < 0.3,
          "max error ratio for dt / 2 = %.3f (second order: 4)", err_max[0][z] / err_max[1][z]);
}

// A spring-mounted cylinder (R1 = 12) in fluid at rest inside a circular wall (R2 = 60)
// starts with the velocity v0. T_n is far above the acoustic crossing time of the box
// (about 200 steps).
std::unique_ptr<lattiflow::Solver> release_in_circle(Device d, double mstar, CellId& cyl, int steps) {
  constexpr int N = 128;
  constexpr double R1 = 12, R2 = 60, tau = 0.52, Tn = 3000, v0 = 0.005;
  const double c = N / 2.0, m = mstar * M_PI * R1 * R1;
  auto sim = lattiflow::make_solver(config2d(d, N, N, tau));
  const CellId wall = sim->add_boundary({BoundaryType::Wall});
  std::vector<CellId> ids(sim->num_cells(), lattiflow::kFluid);
  for (int x = 0; x < N; ++x)
    for (int y = 0; y < N; ++y)
      if (std::hypot(x + 0.5 - c, y + 0.5 - c) > R2) ids[std::size_t(x) * N + y] = wall;
  sim->set_geometry(ids);
  lattiflow::GeometryOptions o;
  o.method = WallMethod::IBM;
  o.velocity = {0, v0, 0};  // initial velocity on the free axis y
  o.spring.mass = m;
  o.spring.stiffness = m * std::pow(2 * M_PI / Tn, 2);
  cyl = sim->add_geometry(lattiflow::circle_polygon({c, c}, R1, 256), o);
  sim->run(steps);
  return sim;
}

void spring_in_fluid(Device d) {
  constexpr int steps = 12000;
  constexpr double R1 = 12, R2 = 60, tau = 0.52, mstar = 2, Tn = 3000;
  CellId cyl;
  const auto sim = release_in_circle(d, mstar, cyl, steps);
  const auto h = sim->body_history(cyl);
  // moving average over 101 steps: removes the step-to-step jitter of the
  // explicit coupling before the zero crossings are taken
  std::vector<double> y;
  for (std::size_t n = 50; n + 50 < h.size(); ++n) {
    double s = 0;
    for (std::size_t j = n - 50; j <= n + 50; ++j) s += h[j].displacement[1];
    y.push_back(s / 101);
  }
  double T, delta;
  period_decrement(y, T, delta);
  const double CA = (std::pow(T / Tn, 2) - 1) * mstar;  // (f_n / f)^2 = 1 + C_A / m*
  const double CA_pot = (R2 * R2 + R1 * R1) / (R2 * R2 - R1 * R1);
  const double beta = 4 * R1 * R1 / ((tau - 0.5) / 3 * T);  // Stokes number D^2 / (nu T)
  // From the period of the exact linear flow for this start between two cylinders (stream function
  // A / r + B r + C I1 + D K1, inverse Laplace transform), for the numbers of this case only.
  const double CA_ref = 1.669;
  std::printf("Spring-mounted cylinder in a closed circular box, m* = %g, D = %g, beta = %.1f: "
              "T / T_n = %.4f, C_A = %.3f (potential flow %.3f, exact linear flow %.3f), "
              "%zu records\n", mstar, 2 * R1, beta, T / Tn, CA, CA_pot, CA_ref, h.size());
  check(h.size() == steps, "one history record per step (%g)", double(h.size()));
  check(std::abs(sim->body_displacement(cyl)[0]) < 1e-12, "x is not free: |x| = %.2e",
        std::abs(sim->body_displacement(cyl)[0]));
  // Without the inertia of the enclosed fluid C_A would be about 1 larger. Measured 0.085.
  check(std::abs(CA - CA_ref) < 0.10, "|C_A - C_A,ref| = %.3f (C_A,ref: exact linear flow)",
        std::abs(CA - CA_ref));
}

// 7. First swing against the exact solution of the linear flow equations between two
// cylinders (Bessel functions; the body starts with v0, the fluid at rest).
void light_bodies(Device d) {
  struct Case { double mstar, peak, trough; };  // y / (v0 T_n)
  std::printf("Light spring-mounted cylinders, first swing y / (v0 T_n) against the exact linear flow:\n");
  for (const Case& c : {Case{0.5, 0.0609, -0.0343}, Case{1, 0.0836, -0.0555}, Case{2, 0.1070, -0.0819}}) {
    CellId cyl;
    const auto sim = release_in_circle(d, c.mstar, cyl, 5000);
    double hi = 0, lo = 0;
    for (const auto& r : sim->body_history(cyl)) {
      hi = worst(hi, r.displacement[1]);
      lo = -worst(-lo, -r.displacement[1]);
    }
    hi /= 0.005 * 3000;
    lo /= 0.005 * 3000;
    std::printf("  m* = %g: %.4f, then %.4f (exact %.4f, %.4f)\n", c.mstar, hi, lo, c.peak, c.trough);
    check(std::abs(hi / c.peak - 1) < 0.05, "first maximum: %.3f relative", std::abs(hi / c.peak - 1));
    check(std::abs(lo / c.trough - 1) < 0.05, "first minimum: %.3f relative", std::abs(lo / c.trough - 1));
  }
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
  spring_free_decay();
  spring_in_fluid(fast);
  light_bodies(fast);
  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

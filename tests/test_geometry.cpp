// Validation of bodies added with add_geometry() (interpolated bounce-back)
// and of the momentum-exchange force.
//
//  1. Schafer & Turek (1996) benchmark 2D-1: cylinder in a channel at Re = 20,
//     parabolic inflow. Reference C_D = 5.5795, C_L = 0.0106. Interpolated
//     bounce-back vs plain (staircase) bounce-back.
//  2. Stokes flow through a simple cubic array of spheres (sphere from an STL
//     file written and read back): the momentum-exchange drag equals the
//     driving body force, and the drag factor K = F / (6 pi mu a U), F the
//     body force times the volume of the whole cell, matches the dilute
//     expansion of Sangani & Acrivos (1982).
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

#include "lattiflow/geometry.hpp"
#include "lattiflow/lattiflow.hpp"

namespace {

using lattiflow::Boundary, lattiflow::BoundaryType, lattiflow::CellId, lattiflow::Device, lattiflow::Lattice,
    lattiflow::Precision, lattiflow::WallMethod;

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[200];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

// ---------------------------------------------------------------------------
// 1. Schafer-Turek 2D-1
// ---------------------------------------------------------------------------
void schafer_turek(Device d, WallMethod method, double tol_cd) {
  constexpr int D = 20;                      // cells per diameter
  constexpr double dx = 0.1 / D;             // physical cell size
  constexpr int H = int(0.41 / dx + 0.5);    // 82 cells between the walls
  constexpr int L = int(2.2 / dx + 0.5);     // 440 cells inlet to outlet
  constexpr int NX = L + 2, NY = H + 2;      // + inlet / outlet and wall cells
  constexpr double Um = 0.05, Ubar = 2.0 / 3.0 * Um, nu = Ubar * D / 20.0;  // Re = 20
  lattiflow::Config cfg;
  cfg.lattice = Lattice::D2Q9;
  cfg.device = d;
  cfg.nx = NX;
  cfg.ny = NY;
  cfg.tau = 3 * nu + 0.5;
  auto sim = lattiflow::make_solver(cfg);
  const CellId wall = sim->add_boundary({BoundaryType::Wall});
  const CellId outlet = sim->add_boundary({BoundaryType::Pressure});
  std::vector<CellId> ids(sim->num_cells(), lattiflow::kFluid);
  for (int x = 0; x < NX; ++x) ids[x * NY] = ids[x * NY + NY - 1] = wall;
  for (int y = 1; y < NY - 1; ++y) {  // parabolic inlet: one velocity boundary per row
    const double yc = y - 0.5;          // distance from the wall plane at y = 1
    Boundary in{BoundaryType::Velocity, {4 * Um * yc * (H - yc) / (H * H), 0.0, 0.0}};
    ids[0 * NY + y] = sim->add_boundary(in);
    ids[(NX - 1) * NY + y] = outlet;
  }
  sim->set_geometry(ids);
  // cylinder centre at (0.2, 0.2) from the inlet / bottom wall planes (x = y = 1)
  lattiflow::GeometryOptions o;
  o.method = method;
  const double cx = 1 + 0.2 / dx, cy = 1 + 0.2 / dx;
  const CellId cyl = sim->add_geometry(lattiflow::circle_polygon({cx, cy}, 0.05 / dx, 512), o);
  sim->set_uniform(1.0, 0.0, 0.0);
  sim->run(int(5 * L / Ubar));
  const auto F = sim->boundary_force(cyl, {cx, cy, 0.0});
  const double cd = 2 * F[0] / (Ubar * Ubar * D), cl = 2 * F[1] / (Ubar * Ubar * D);
  std::printf("Schafer-Turek 2D-1, D = %d cells, %s: C_D = %.4f (5.5795), C_L = %.4f (0.0106)\n",
              D, method == WallMethod::Staircase ? "staircase bounce-back"
                                                 : "interpolated bounce-back",
              cd, cl);
  check(std::abs(cd / 5.5795 - 1) < tol_cd, "|C_D / 5.5795 - 1| = %.2e", std::abs(cd / 5.5795 - 1));
  // measured 1.75e-3 (interpolated) and 3.22e-3 (staircase)
  check(std::abs(cl - 0.0106) < 5e-3, "|C_L - 0.0106| = %.2e", std::abs(cl - 0.0106));
}

// ---------------------------------------------------------------------------
// 2. Periodic array of spheres in Stokes flow
// ---------------------------------------------------------------------------
void sphere_array(Device d, Lattice l) {
  constexpr int N = 48;
  // With BGK the effective wall position of bounce-back drifts with tau
  // (for this radius K is 1.3 % high at tau = 0.6, 0.7 % low at tau = 1.0);
  // with a radius of 12 cells the errors are +0.6 % and -0.4 %.
  constexpr double a = 8.0, tau = 0.6, nu = (tau - 0.5) / 3, G = 1e-7;
  // a sphere written to STL and read back (tests the STL round trip too)
  const std::string stl = "test_sphere.stl";
  lattiflow::save_stl(lattiflow::sphere_mesh({0.0, 0.0, 0.0}, 1.0, 5), stl);
  const lattiflow::Mesh mesh = lattiflow::load_stl(stl);
  lattiflow::Config cfg;
  cfg.lattice = l;
  cfg.device = d;
  cfg.nx = cfg.ny = cfg.nz = N;
  cfg.tau = tau;
  auto sim = lattiflow::make_solver(cfg);
  lattiflow::GeometryOptions o;
  o.placement.scale = a;
  o.placement.offset = {N / 2.0, N / 2.0, N / 2.0};
  const CellId sphere = sim->add_geometry(mesh, o);
  sim->set_body_force(G, 0.0, 0.0);
  sim->run(int(1.5 * N * N / nu));
  const auto u = sim->velocity();
  const auto ids = sim->geometry();
  double flux = 0;
  long long fluid = 0;
  for (std::size_t k = 0; k < ids.size(); ++k)
    if (ids[k] == lattiflow::kFluid) {
      flux += u[k];
      ++fluid;
    }
  const double U = flux / (double(N) * N * N);  // superficial velocity
  const auto F = sim->boundary_force(sphere);
  const double balance = G * fluid;               // body force on the fluid
  const double c = 4.0 / 3.0 * M_PI * a * a * a / (double(N) * N * N);
  const double K_sa = 1.0 / (1 - 1.7601 * std::cbrt(c) + c - 1.5593 * c * c +
                             3.9799 * std::pow(c, 8.0 / 3.0) - 3.0734 * std::pow(c, 10.0 / 3.0));
  // The drag of the formula balances the mean pressure gradient (here G) over
  // the whole cell, sphere included; G acts on the fluid only, so the force on
  // the surface lacks G times the volume of the sphere.
  const double K = (F[0] + G * c * N * N * N) / (6 * M_PI * nu * a * U);
  std::printf("Sphere array (%s, a = %g, solid fraction %.4f): K = %.4f (Sangani-Acrivos %.4f)\n",
              lattiflow::to_string(l).c_str(), a, c, K, K_sa);
  check(std::abs(F[0] / balance - 1) < 1e-2, "|F_drag / body force - 1| = %.2e",
        std::abs(F[0] / balance - 1));
  check(std::abs(K / K_sa - 1) < 1.5e-2, "|K / K_SA - 1| = %.2e", std::abs(K / K_sa - 1));
  std::remove(stl.c_str());
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  const Device fast = lattiflow::gpu_available() ? Device::GPU : Device::CPU;
  schafer_turek(fast, WallMethod::Auto, 1e-2);
  schafer_turek(fast, WallMethod::Staircase, 3e-2);  // measured 1.70e-2
  sphere_array(fast, Lattice::D3Q19);
  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

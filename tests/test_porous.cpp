// Validation of porous zones (Guo & Zhao 2002, generalized LBM for the
// Brinkman-Forchheimer equation). With a body force G (force per volume,
// rho = 1), steady flow obeys
//   nu u'' - eps nu / K u - eps F_eps / sqrt(K) |u| u + eps G = 0   (porous)
//   nu u'' + G = 0                                                  (clear fluid)
// with u the superficial velocity, continuous with its derivative.
//
//  1. Uniform periodic medium (no walls): u = G K / nu (Darcy), or the root of
//     nu / K u + F_eps / sqrt(K) u^2 = G (Forchheimer). All lattices,
//     precisions, devices.
//  2. Channel filled with the medium: u = (G K / nu)(1 - cosh(r (y - H/2)) /
//     cosh(r H / 2)), r = sqrt(eps / K) (Brinkman).
//  3. Channel with a porous layer under clear fluid: exact coupled solution.
//  4. Refined solver: porous block inside a refined box vs the regular solver
//     on the fine grid; a zone touching a level interface is rejected.
//  5. The force on the medium, boundary_force(zone): eps G per cell in the
//     uniform medium (1), the block of (4) on both grids.
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"
#include "precisions.hpp"

#include "worst.hpp"

namespace {

using lattiflow::BoundaryType, lattiflow::Collision, lattiflow::CellId, lattiflow::Device, lattiflow::Lattice, lattiflow::Precision;

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[200];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

lattiflow::Config config(Lattice l, Device d, Precision p, int nx, int ny, int nz, double tau) {
  lattiflow::Config c;
  c.lattice = l;
  c.device = d;
  c.precision = p;
  c.nx = nx;
  c.ny = ny;
  c.nz = nz;
  c.tau = tau;
  return c;
}

lattiflow::PorousZone zone(double eps, double K, double fe) {
  lattiflow::PorousZone z;
  z.porosity = eps;
  z.permeability = K;
  z.forchheimer = fe;
  return z;
}

// ---------------------------------------------------------------------------
// 1. Darcy / Forchheimer in a uniform medium
// ---------------------------------------------------------------------------
void uniform_medium(Lattice l, Device d, Precision p, bool forchheimer) {
  constexpr double tau = 0.8, nu = (tau - 0.5) / 3, eps = 0.5, K = 4.0, G = 1e-4;
  const bool is3d = l != Lattice::D2Q9;
  auto sim = lattiflow::make_solver(config(l, d, p, 16, 16, is3d ? 16 : 1, tau));
  const double Fe = forchheimer ? 1.75 / std::sqrt(150 * eps * eps * eps) : 0.0;
  const CellId z = sim->add_porous(zone(eps, K, Fe));
  sim->set_geometry(std::vector<CellId>(sim->num_cells(), z));
  sim->set_body_force(G, 0.0, 0.0);
  sim->run(3000);
  const auto u = sim->velocity();
  double umin = 1e9, umax = -1e9;
  for (long long k = 0; k < sim->num_cells(); ++k) {
    umin = std::min(umin, u[k]);
    umax = worst(umax, u[k]);
  }
  const double a = Fe / std::sqrt(K), b = nu / K;  // a u^2 + b u = G
  const double exact = forchheimer ? (-b + std::sqrt(b * b + 4 * a * G)) / (2 * a) : G * K / nu;
  std::printf("%s %s, %s %s on %s\n", forchheimer ? "Forchheimer" : "Darcy",
              lattiflow::to_string(l).c_str(), "uniform medium", lattiflow::to_string(p).c_str(),
              lattiflow::to_string(d).c_str());
  // Single: storing f ~ w_i keeps few digits of the flow signal (methods §3);
  // measured up to 6.7e-4.
  const double tol = p == Precision::Double ? 1e-6 : 3e-3;
  check(std::abs(umax / exact - 1) < tol && std::abs(umin / exact - 1) < tol,
        "max |u / u_exact - 1| = %.2e",
        std::max(std::abs(umax / exact - 1), std::abs(umin / exact - 1)));
  // The force on the medium, boundary_force(zone): in a steady flow the drag balances the
  // body force on the fluid in the pores, eps G per cell; no torque about the middle.
  const auto f = sim->boundary_force(z, {8.0, 8.0, is3d ? 8.0 : 0.0});
  const double total = eps * G * double(sim->num_cells());
  double off = 0;
  for (int k = 1; k < 6; ++k) off = worst(off, std::abs(f[k]) / total);
  check(std::abs(f[0] / total - 1) < tol, "|F_x / (eps G N) - 1| = %.2e", std::abs(f[0] / total - 1));
  check(off < (p == Precision::Double ? 1e-9 : 2e-2),
        "largest other component of force and torque / (eps G N) = %.2e", off);
}

// ---------------------------------------------------------------------------
// 2 + 3. Channels: wall planes at y = 1 and y = H + 1, porous for y < 1 + a
// ---------------------------------------------------------------------------
struct Layer {
  double eps, K, a;  // a = porous layer thickness (H = whole channel)
};

// Exact u(y), y measured from the bottom wall plane.
double layered_exact(const Layer& L, double H, double nu, double G, double y) {
  const double r = std::sqrt(L.eps / L.K), Ud = G * L.K / nu;
  if (L.a >= H)  // Brinkman: symmetric
    return Ud * (1 - std::cosh(r * (y - H / 2)) / std::cosh(r * H / 2));
  // porous: Ud (1 - cosh(r y)) + B sinh(r y);  clear: -G/(2nu) (y^2 - H^2) + C (y - H)
  const double a = L.a;
  // u and u' continuous at y = a:  [sinh(ra), -(a - H)] [B; C] = rhs1, [r cosh(ra), -1] [B; C] = rhs2
  const double m11 = std::sinh(r * a), m12 = -(a - H), r1 = -G / (2 * nu) * (a * a - H * H) -
                                                         Ud * (1 - std::cosh(r * a));
  const double m21 = r * std::cosh(r * a), m22 = -1.0, r2 = -G * a / nu + Ud * r * std::sinh(r * a);
  const double det = m11 * m22 - m12 * m21;
  const double B = (r1 * m22 - m12 * r2) / det, C = (m11 * r2 - r1 * m21) / det;
  return y < a ? Ud * (1 - std::cosh(r * y)) + B * std::sinh(r * y)
               : -G / (2 * nu) * (y * y - H * H) + C * (y - H);
}

// Returns max |u - exact| / u_max. Resolution factor s: H = 32 s, K and the
// layer thickness scale with it (same physical problem), tau fixed.
double channel_error(const Layer& L0, Device d, int s, Collision col = Collision::BGK) {
  const int NX = 8, H = 32 * s, NY = H + 2;
  constexpr double tau = 0.8, nu = (tau - 0.5) / 3, G = 1e-6;
  const Layer L{L0.eps, L0.K * s * s, L0.a * s};
  auto c = config(Lattice::D2Q9, d, Precision::Double, NX, NY, 1, tau);
  c.collision = col;
  auto sim = lattiflow::make_solver(c);
  const CellId wall = sim->add_boundary({BoundaryType::Wall});
  const CellId z = sim->add_porous(zone(L.eps, L.K, 0.0));
  std::vector<CellId> ids(sim->num_cells(), lattiflow::kFluid);
  for (int x = 0; x < NX; ++x)
    for (int y = 0; y < NY; ++y)
      ids[x * NY + y] = (y == 0 || y == NY - 1) ? wall : (y - 0.5 < L.a ? z : lattiflow::kFluid);
  sim->set_geometry(ids);
  sim->set_body_force(G, 0.0);
  sim->run(int(4.0 * H * H / nu));
  const auto u = sim->velocity();
  double e = 0, umax = 0;
  for (int y = 1; y <= H; ++y) {
    const double ex = layered_exact(L, H, nu, G, y - 0.5);
    e = worst(e, std::abs(u[3 * NY + y] - ex));
    umax = worst(umax, ex);
  }
  return e / umax;
}

// A thin Brinkman layer (r dx ~ 1) is under-resolved at H = 32; check the
// second-order convergence instead of the error itself. With BGK the
// bounce-back wall error in a Brinkman layer depends on tau and spoils the
// rate (ratio 2.80 at tau = 0.8), so the check uses TRT (wall error
// independent of tau); BGK is printed for reference.
void channel_convergence(const char* what, const Layer& L, Device d) {
  const double b1 = channel_error(L, d, 1), b2 = channel_error(L, d, 2);
  const double e1 = channel_error(L, d, 1, Collision::TRT), e2 = channel_error(L, d, 2, Collision::TRT);
  std::printf("%s (eps = %.1f, K = %g at H = 32): BGK error %.2e / %.2e (ratio %.2f), "
              "TRT error %.2e / %.2e at H = 32 / 64\n", what, L.eps, L.K, b1, b2, b1 / b2, e1, e2);
  check(e1 / e2 > 3.0, "convergence ratio %.2f (> 3, second order)", e1 / e2);
  check(e2 < 1e-2, "error %.2e at H = 64 (< 1e-2)", e2);
}

void channel(const char* what, const Layer& L, Device d) {
  constexpr int NX = 8, H = 32, NY = H + 2;
  constexpr double tau = 0.8, nu = (tau - 0.5) / 3, G = 1e-6;
  auto sim = lattiflow::make_solver(config(Lattice::D2Q9, d, Precision::Double, NX, NY, 1, tau));
  const CellId wall = sim->add_boundary({BoundaryType::Wall});
  const CellId z = sim->add_porous(zone(L.eps, L.K, 0.0));
  std::vector<CellId> ids(sim->num_cells(), lattiflow::kFluid);
  for (int x = 0; x < NX; ++x)
    for (int y = 0; y < NY; ++y)
      ids[x * NY + y] = (y == 0 || y == NY - 1) ? wall : (y - 0.5 < L.a ? z : lattiflow::kFluid);
  sim->set_geometry(ids);
  sim->set_body_force(G, 0.0);
  sim->run(int(4 * H * H / nu));
  const auto u = sim->velocity();
  double e = 0, umax = 0;
  for (int y = 1; y <= H; ++y) {
    const double ex = layered_exact(L, H, nu, G, y - 0.5);
    e = worst(e, std::abs(u[3 * NY + y] - ex));
    umax = worst(umax, ex);
  }
  std::printf("%s (eps = %.1f, K = %g, layer %g of %d)\n", what, L.eps, L.K, L.a, H);
  check(e / umax < 1e-2, "max |u - exact| / u_max = %.2e (< 1e-2)", e / umax);
}

// ---------------------------------------------------------------------------
// 4. Refined solver
// ---------------------------------------------------------------------------
void refined(Device d) {
  constexpr int NX = 64, NY = 48;
  constexpr double tau = 0.8, G = 1e-6, eps = 0.6, K = 2.0;
  const auto in_block = [](double x, double y) { return x >= 24 && x < 40 && y >= 16 && y < 32; };
  // refined: block inside a level-1 box
  auto ref = lattiflow::make_refined_solver(config(Lattice::D2Q9, d, Precision::Double, NX, NY, 1, tau));
  const CellId wall = ref->add_boundary({BoundaryType::Wall});
  const CellId z = ref->add_porous(zone(eps, K, 0.0));
  const auto geom = [=](std::size_t n, const double* x, const double* y, const double*,
                        CellId* ids) {
    for (std::size_t k = 0; k < n; ++k)
      ids[k] = (y[k] < 1 || y[k] > NY - 1) ? wall : in_block(x[k], y[k]) ? z : 0;
  };
  lattiflow::Refinement r;
  r.boxes.push_back({{16, 8, 0}, {48, 40, 0}, 1});
  ref->build(geom, r);
  ref->set_body_force(G, 0.0);
  // regular solver on the level-1 grid: tau_1, force G / 2, K * 4 (lattice units)
  auto reg = lattiflow::make_solver(
      config(Lattice::D2Q9, d, Precision::Double, 2 * NX, 2 * NY, 1, 2 * (tau - 0.5) + 0.5));
  const CellId w2 = reg->add_boundary({BoundaryType::Wall});
  const CellId z2 = reg->add_porous(zone(eps, 4 * K, 0.0));
  std::vector<CellId> ids(reg->num_cells());
  for (int x = 0; x < 2 * NX; ++x)
    for (int y = 0; y < 2 * NY; ++y) {
      const double xc = (x + 0.5) / 2, yc = (y + 0.5) / 2;
      ids[x * 2 * NY + y] = (yc < 1 || yc > NY - 1) ? w2 : in_block(xc, yc) ? z2 : 0;
    }
  reg->set_geometry(ids);
  reg->set_body_force(G / 2, 0.0);
  const double nu = (tau - 0.5) / 3, t = 3 * (NY - 2.0) * (NY - 2.0) / nu;
  ref->run(int(t));
  reg->run(int(2 * t));
  // level-1 cells against the fine cells, level-0 cells against the average
  // of their 2 x 2 fine cells (u_x)
  const auto b = reg->velocity();
  const int FY = 2 * NY;
  double e = 0, umax = 0;
  for (std::size_t k = 0; k < b.size() / 2; ++k) umax = worst(umax, std::abs(b[k]));
  for (int M = 0; M < 2; ++M) {
    const auto a = ref->velocity(M);
    const auto lev = ref->level_map(M);
    const int nx = NX << M, ny = NY << M, s = 2 >> M;  // fine cells per cell and direction
    for (int x = 0; x < nx; ++x)
      for (int y = 0; y < ny; ++y) {
        if (lev[x * ny + y] != M) continue;
        double avg = 0;
        for (int i = 0; i < s; ++i)
          for (int j = 0; j < s; ++j) avg += b[(x * s + i) * FY + (y * s + j)];
        e = worst(e, std::abs(a[x * ny + y] - avg / (s * s)));
      }
  }
  std::printf("Refined solver, porous block inside a level-1 box vs the regular solver on the "
              "fine grid\n");
  check(e / umax < 5e-3, "max |u_refined - u_fine| / u_max = %.2e (< 5e-3)", e / umax);
  // The force on the block: cells of level 1 with their volume. The regular solver on the
  // fine grid gives it in units of level 1: F_0 = F_1 / 2, T_0 = T_1 / 4 (the arm in cells).
  const auto f0 = ref->boundary_force(z), f1 = reg->boundary_force(z2);
  std::printf("  force on the block: refined %.6e, fine grid %.6e (level-0 units)\n", f0[0],
              f1[0] / 2);
  check(f0[0] > 0 && std::abs(f0[0] / (f1[0] / 2) - 1) < 5e-3,
        "|F_refined / F_fine - 1| = %.2e (< 5e-3)", std::abs(f0[0] / (f1[0] / 2) - 1));
  check(std::abs(f0[5] / (f1[5] / 4) - 1) < 5e-3,
        "|T_refined / T_fine - 1| about the origin = %.2e (< 5e-3)",
        std::abs(f0[5] / (f1[5] / 4) - 1));
  bool none = false;  // an id that is no zone
  try {
    ref->boundary_force(CellId(z + 1));
  } catch (const std::invalid_argument&) {
    none = true;
  }
  check(none, "boundary_force of an id without a zone rejected (%g)", none ? 1.0 : 0.0);

  // a zone crossing a level interface is reported
  auto bad = lattiflow::make_refined_solver(config(Lattice::D2Q9, d, Precision::Double, NX, NY, 1, tau));
  bad->add_boundary({BoundaryType::Wall});
  bad->add_porous(zone(eps, K, 0.0));
  lattiflow::Refinement r2;
  r2.boxes.push_back({{0, 0, 0}, {28, NY, 0}, 1});  // ends inside the block
  bool thrown = false;
  try {
    bad->build(geom, r2);
  } catch (const std::runtime_error&) {
    thrown = true;
  }
  check(thrown, "porous zone across a level interface rejected (%g)", thrown ? 1.0 : 0.0);
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::vector<Device> devices{Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);
  for (auto l : {Lattice::D2Q9, Lattice::D3Q19, Lattice::D3Q27})
    for (auto p : precisions())
      for (auto d : devices)
        for (bool f : {false, true}) uniform_medium(l, d, p, f);
  const Device fast = devices.back();
  channel("Brinkman channel", {0.6, 4.0, 32.0}, fast);
  channel_convergence("Brinkman channel, low permeability", {0.4, 0.5, 32.0}, fast);
  channel("Clear fluid over a porous layer", {0.6, 4.0, 16.0}, fast);
  channel("Clear fluid over a porous layer, low permeability", {0.4, 0.5, 16.0}, fast);
  refined(fast);
  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

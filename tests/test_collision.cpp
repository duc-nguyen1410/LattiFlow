// Validation of the collision models (Config::collision, trt_lambda,
// smagorinsky; docs/methods.md §4.1).
//
//  1. Poiseuille channel, body force + half-way bounce-back walls, tau from
//     0.6 to 2.5. BGK: the wall moves with tau, so the error grows with tau.
//     TRT and MRT with Lambda = 3/16: the parabola is exact for every tau.
//  2. Taylor-Green vortex: TRT and MRT decay at the rate of nu = (tau - 1/2)/3;
//     CPU and GPU agree.
//  3. TRT with Lambda = (tau - 1/2)^2 (omega_- = omega_+) is BGK.
//  4. LES: Cs = 0 is the default BGK bit for bit; a 3D Taylor-Green vortex at
//     Re ~ 19 000 on 32^3 blows up with BGK and stays bounded with the
//     Smagorinsky model (BGK and TRT), its energy decaying.
//  5. HRR (hybrid recursive regularized): Poiseuille converges at second
//     order (D2Q9 / D3Q19 / D3Q27), the Taylor-Green vortex decays at the rate
//     of nu and converges at second order, CPU and GPU agree, and the 3D
//     Taylor-Green vortex at Re = 19 200 on 32^3 stays bounded without LES.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"

#include "worst.hpp"

namespace {

using lattiflow::BoundaryType, lattiflow::CellId, lattiflow::Collision, lattiflow::Device,
    lattiflow::Lattice;

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[200];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

lattiflow::Config config(Lattice l, Device d, int nx, int ny, int nz, double tau, Collision c,
                         double cs = 0.0) {
  lattiflow::Config cfg;
  cfg.lattice = l;
  cfg.device = d;
  cfg.nx = nx;
  cfg.ny = ny;
  cfg.nz = nz;
  cfg.tau = tau;
  cfg.collision = c;
  cfg.smagorinsky = cs;
  return cfg;
}

const char* name(Collision c) {
  switch (c) {
    case Collision::BGK: return "BGK";
    case Collision::TRT: return "TRT";
    case Collision::MRT: return "MRT";
    case Collision::HRR: return "HRR";
  }
  return "?";
}

// ---------------------------------------------------------------------------
// 1. Poiseuille: walls at y = 0 and y = H + 1 (wall planes at 0.5, H + 0.5).
// Returns max |u - exact| / u_max.
// ---------------------------------------------------------------------------
double poiseuille_error(Lattice l, Collision c, double tau, Device d, int H = 16) {
  const int NY = H + 2;
  constexpr double G = 1e-6;
  const bool is3d = l != Lattice::D2Q9;
  const int nz = is3d ? 2 : 1;
  auto sim = lattiflow::make_solver(config(l, d, 2, NY, nz, tau, c));
  const double nu = sim->viscosity();
  const CellId wall = sim->add_boundary({BoundaryType::Wall});
  std::vector<CellId> ids(sim->num_cells(), lattiflow::kFluid);
  for (int x = 0; x < 2; ++x)
    for (int z = 0; z < nz; ++z) {
      ids[(x * NY + 0) * nz + z] = wall;
      ids[(x * NY + NY - 1) * nz + z] = wall;
    }
  sim->set_geometry(ids);
  sim->set_body_force(G, 0.0, 0.0);
  sim->run(int(6.0 * H * H / nu));
  const auto u = sim->velocity();
  const double umax = G / (8 * nu) * H * H;
  double e = 0;
  for (int y = 1; y <= H; ++y) {
    const double yw = y - 0.5, ex = G / (2 * nu) * yw * (H - yw);
    e = worst(e, std::abs(u[(0 * NY + y) * nz + 0] - ex));
  }
  return e / umax;
}

void poiseuille(Lattice l, Collision c, Device d) {
  const double taus[] = {0.6, 1.0, 1.5, 2.5};
  double e[4];
  for (int k = 0; k < 4; ++k) e[k] = poiseuille_error(l, c, taus[k], d);
  std::printf("Poiseuille, %s %s, max |u - exact| / u_max at tau = 0.6 / 1 / 1.5 / 2.5: "
              "%.2e / %.2e / %.2e / %.2e\n",
              lattiflow::to_string(l).c_str(), name(c), e[0], e[1], e[2], e[3]);
  if (c == Collision::BGK) {  // the reference behaviour TRT removes
    check(e[3] > 10 * e[0], "BGK: error grows with tau (ratio 2.5 / 0.6 = %.0f)", e[3] / e[0]);
  } else {
    const double emax = *std::max_element(e, e + 4);
    check(emax < 1e-8, "exact for every tau (max error %.1e < 1e-8)", emax);
  }
}

// HRR: the wall error, like BGK's, depends on tau (as TRT's with
// Lambda = (tau - 1/2) / 2: the regularization sets the odd non-equilibrium
// part to zero), and drops 4x per doubling of H (second order). tau = 0.8:
// at tau = 1 the regularized part is multiplied by 1 - omega = 0.
void poiseuille_order(Lattice l, Collision c, Device d) {
  const double tau = 0.8, lam = (tau - 0.5) / 2;
  const bool is2d = l == Lattice::D2Q9;
  const double e1 = poiseuille_error(l, c, tau, d, 8), e2 = poiseuille_error(l, c, tau, d, 16),
               e3 = is2d ? poiseuille_error(l, c, tau, d, 32) : 0.0;
  std::printf("Poiseuille, %s %s, tau = %.1f, max |u - exact| / u_max at H = 8 / 16%s: "
              "%.3e / %.3e",
              lattiflow::to_string(l).c_str(), name(c), tau, is2d ? " / 32" : "", e1, e2);
  if (is2d) std::printf(" / %.3e", e3);
  std::printf("\n");
  const double order = is2d ? std::log2(e2 / e3) : std::log2(e1 / e2);
  check(order > 1.95 && order < 2.05, "second order (observed order %.3f)", order);
  const double pred = std::abs(16 * lam - 3) / (3.0 * 16 * 16);
  check(std::abs(e2 - pred) < 1e-3 * pred, "H = 16 error = |16 Lambda - 3| / (3 H^2) = %.4e",
        pred);
}

// ---------------------------------------------------------------------------
// 2. Taylor-Green vortex in the x-y plane (3D: uniform in z).
// ---------------------------------------------------------------------------
constexpr double kU = 0.01;

std::vector<double> taylor_green(Lattice l, Collision c, Device d, double tau, int steps,
                                 double lambda, double& amp_error) {
  constexpr int N = 64;
  lattiflow::Config cfg = config(l, d, N, N, 4, tau, c);
  cfg.trt_lambda = lambda;
  auto sim = lattiflow::make_solver(cfg);
  const auto [nx, ny, nz] = sim->shape();
  const std::size_t n = std::size_t(sim->num_cells());
  const double k = 2.0 * M_PI / N;
  auto at = [&](int x, int y, int z) { return (std::size_t(x) * ny + y) * nz + z; };
  std::vector<double> rho(n), u(n * sim->dim(), 0.0);
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z) {
        rho[at(x, y, z)] = 1.0 - 0.75 * kU * kU * (std::cos(2 * k * x) + std::cos(2 * k * y));
        u[at(x, y, z)] = -kU * std::cos(k * x) * std::sin(k * y);
        u[n + at(x, y, z)] = kU * std::sin(k * x) * std::cos(k * y);
      }
  sim->set_fields(rho, u);
  sim->run(steps);
  const auto v = sim->velocity();
  double num = 0, den = 0;
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z) {
        const double s = -std::cos(k * x) * std::sin(k * y);
        num += v[at(x, y, z)] * s;
        den += s * s;
      }
  const double exact = kU * std::exp(-2.0 * sim->viscosity() * k * k * steps);
  amp_error = std::abs(num / den - exact) / exact;
  return v;
}

double max_diff(const std::vector<double>& a, const std::vector<double>& b) {
  double m = 0;
  for (std::size_t i = 0; i < a.size(); ++i) m = worst(m, std::abs(a[i] - b[i]));
  return m;
}

void taylor_green_decay(Lattice l, Collision c, const std::vector<Device>& devices) {
  std::vector<double> u0;
  for (Device d : devices) {
    double err;
    auto u = taylor_green(l, c, d, 0.8, 500, 3.0 / 16.0, err);
    std::printf("Taylor-Green, %s %s on %s\n", lattiflow::to_string(l).c_str(), name(c),
                lattiflow::to_string(d).c_str());
    check(err < 1e-2, "amplitude error %.2e (< 1 %%, exact decay with nu)", err);
    if (u0.empty())
      u0 = u;
    else
      check(max_diff(u0, u) < 1e-10, "CPU and GPU agree (max |du| = %.1e)", max_diff(u0, u));
  }
}

// Relative L2 error of the velocity field of a Taylor-Green vortex on N^2
// (diffusive scaling: tau fixed, U = 0.64 / N, the same time in viscous units).
double tgv_l2_error(Lattice l, Collision c, int N, Device d) {
  const double tau = 0.8, U = 0.64 / N, k = 2.0 * M_PI / N;
  const bool is3d = l != Lattice::D2Q9;
  auto sim = lattiflow::make_solver(config(l, d, N, N, is3d ? 4 : 1, tau, c));
  const auto [nx, ny, nz] = sim->shape();
  const std::size_t n = std::size_t(sim->num_cells());
  auto at = [&](int x, int y, int z) { return (std::size_t(x) * ny + y) * nz + z; };
  std::vector<double> rho(n), u(n * sim->dim(), 0.0);
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z) {
        rho[at(x, y, z)] = 1.0 - 0.75 * U * U * (std::cos(2 * k * x) + std::cos(2 * k * y));
        u[at(x, y, z)] = -U * std::cos(k * x) * std::sin(k * y);
        u[n + at(x, y, z)] = U * std::sin(k * x) * std::cos(k * y);
      }
  sim->set_fields(rho, u);
  const double nu = sim->viscosity();
  const int steps = int(std::lround(0.25 / (nu * k * k)));  // amplitude decays to e^-1/2
  sim->run(steps);
  const auto v = sim->velocity();
  const double a = U * std::exp(-2.0 * nu * k * k * steps);
  double num = 0, den = 0;
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z) {
        const double ex = -a * std::cos(k * x) * std::sin(k * y);
        const double ey = a * std::sin(k * x) * std::cos(k * y);
        num += std::pow(v[at(x, y, z)] - ex, 2) + std::pow(v[n + at(x, y, z)] - ey, 2);
        den += ex * ex + ey * ey;
      }
  return std::sqrt(num / den);
}

void taylor_green_order(Lattice l, Collision c, Device d) {
  const double e1 = tgv_l2_error(l, c, 16, d), e2 = tgv_l2_error(l, c, 32, d),
               e3 = tgv_l2_error(l, c, 64, d);
  std::printf("Taylor-Green convergence, %s %s, L2 error at N = 16 / 32 / 64: %.2e / %.2e / %.2e\n",
              lattiflow::to_string(l).c_str(), name(c), e1, e2, e3);
  const double order = std::log2(e2 / e3);
  check(order > 1.8, "second order (observed order %.2f)", order);
}

// ---------------------------------------------------------------------------
// 3. TRT with omega_- = omega_+ reduces to BGK.
// ---------------------------------------------------------------------------
void trt_equals_bgk(Device d) {
  const double tau = 0.8, lambda = (tau - 0.5) * (tau - 0.5);
  double e;
  const auto ub = taylor_green(Lattice::D2Q9, Collision::BGK, d, tau, 200, lambda, e);
  const auto ut = taylor_green(Lattice::D2Q9, Collision::TRT, d, tau, 200, lambda, e);
  std::printf("TRT with Lambda = (tau - 1/2)^2 vs BGK (Taylor-Green, D2Q9)\n");
  check(max_diff(ub, ut) < 1e-15, "max |du| = %.1e (< 1e-15)", max_diff(ub, ut));
}

// ---------------------------------------------------------------------------
// 4. LES
// ---------------------------------------------------------------------------
// The LES kernel with Cs -> 0 is BGK.
void les_off_is_bgk(Device d) {
  std::vector<double> f[2];
  for (int k = 0; k < 2; ++k) {
    lattiflow::Config cfg = config(Lattice::D2Q9, d, 24, 18, 1, 0.7, Collision::BGK);
    if (k == 1) cfg.smagorinsky = 1e-9;
    auto sim = lattiflow::make_solver(cfg);
    const CellId wall = sim->add_boundary({BoundaryType::Wall});
    std::vector<CellId> ids(sim->num_cells(), lattiflow::kFluid);
    for (int x = 0; x < 24; ++x) ids[x * 18] = ids[x * 18 + 17] = wall;
    sim->set_geometry(ids);
    sim->set_body_force(1e-5, 0.0);
    std::vector<double> rho(sim->num_cells(), 1.0), u(2 * sim->num_cells(), 0.0);
    for (std::size_t i = 0; i < rho.size(); ++i) u[rho.size() + i] = 0.01 * std::sin(0.3 * i);
    sim->set_fields(rho, u);
    sim->run(100);
    f[k] = sim->populations();
  }
  std::printf("LES with Cs = 1e-9 vs BGK (channel with a body force)\n");
  check(max_diff(f[0], f[1]) < 1e-14, "populations: max difference %.1e (< 1e-14)", max_diff(f[0], f[1]));
}

// 3D Taylor-Green vortex, u = U (sin x cos y cos z, -cos x sin y cos z, 0)
// with k = 2 pi / N. Returns the kinetic energy after each of `chunks` runs
// (NaN once the run has blown up).
std::vector<double> tgv3d(Collision c, double cs, Device d, int chunks, int steps) {
  constexpr int N = 32;
  constexpr double U = 0.1, tau = 0.5005;  // Re = U N / nu = 19 200
  auto sim = lattiflow::make_solver(config(Lattice::D3Q19, d, N, N, N, tau, c, cs));
  const std::size_t n = std::size_t(sim->num_cells());
  const double k = 2.0 * M_PI / N;
  std::vector<double> rho(n, 1.0), u(3 * n, 0.0);
  for (int x = 0; x < N; ++x)
    for (int y = 0; y < N; ++y)
      for (int z = 0; z < N; ++z) {
        const std::size_t i = (std::size_t(x) * N + y) * N + z;
        u[i] = U * std::sin(k * x) * std::cos(k * y) * std::cos(k * z);
        u[n + i] = -U * std::cos(k * x) * std::sin(k * y) * std::cos(k * z);
        rho[i] = 1.0 + 3.0 * U * U / 16.0 * (std::cos(2 * k * x) + std::cos(2 * k * y)) *
                           (std::cos(2 * k * z) + 2.0);
      }
  sim->set_fields(rho, u);
  std::vector<double> energy;
  for (int s = 0; s < chunks; ++s) {
    sim->run(steps);
    const auto v = sim->velocity();
    double e = 0;
    for (double x : v) e += x * x;
    energy.push_back(std::isfinite(e) && e < 1e3 * n ? 0.5 * e / n : NAN);
  }
  return energy;
}

void les_stability(Device d) {
  constexpr int chunks = 6, steps = 500;
  const double e0 = 0.5 * 0.1 * 0.1 / 4;  // initial mean kinetic energy U^2 / 8
  const auto bgk = tgv3d(Collision::BGK, 0.0, d, chunks, steps);
  std::printf("3D Taylor-Green vortex, D3Q19 32^3, U = 0.1, tau = 0.5005 (Re = 19 200), "
              "%d steps\n", chunks * steps);
  const bool bgk_blew = std::isnan(bgk.back());
  std::printf("  BGK:  E / E0 after each %d steps:", steps);
  for (double e : bgk) std::printf(" %.3f", e / e0);
  std::printf("\n");
  check(bgk_blew, "BGK without LES blows up (%g)", bgk_blew ? 1.0 : 0.0);
  for (Collision c : {Collision::BGK, Collision::TRT}) {
    const auto les = tgv3d(c, 0.17, d, chunks, steps);
    std::printf("  %s + Smagorinsky Cs = 0.17: E / E0:", name(c));
    for (double e : les) std::printf(" %.3f", e / e0);
    std::printf("\n");
    bool decays = std::isfinite(les[0]) && les[0] < e0;
    for (int s = 1; s < chunks; ++s) decays = decays && std::isfinite(les[s]) && les[s] < les[s - 1];
    check(decays, "stable, energy decays monotonically (final E / E0 = %.3f)", les.back() / e0);
  }
  const auto hrr = tgv3d(Collision::HRR, 0.0, d, chunks, steps);
  std::printf("  HRR (no LES): E / E0:");
  for (double e : hrr) std::printf(" %.3f", e / e0);
  std::printf("\n");
  bool decays = std::isfinite(hrr[0]) && hrr[0] < e0;
  for (int s = 1; s < chunks; ++s) decays = decays && std::isfinite(hrr[s]) && hrr[s] < hrr[s - 1];
  check(decays, "stable, energy decays monotonically (final E / E0 = %.3f)", hrr.back() / e0);
}

// HRR configuration errors.
void hrr_errors(Device d) {
  const auto rejected = [&](double sigma, double cs) {
    lattiflow::Config cfg = config(Lattice::D2Q9, d, 8, 8, 1, 0.8, Collision::HRR, cs);
    cfg.hrr_sigma = sigma;
    bool thrown = false;
    try {
      lattiflow::make_solver(cfg);
    } catch (const std::invalid_argument&) {
      thrown = true;
    }
    return thrown;
  };
  std::printf("HRR configuration\n");
  check(rejected(1.5, 0.0) && rejected(-0.1, 0.0), "hrr_sigma outside [0, 1] rejected (%g)", 1.0);
  check(rejected(0.995, 0.1), "HRR with smagorinsky > 0 rejected (%g)", 1.0);
  check(!rejected(0.0, 0.0) && !rejected(1.0, 0.0), "hrr_sigma = 0 and 1 accepted (%g)", 1.0);
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::vector<Device> devices{Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);
  const Device cpu = Device::CPU;

  for (Collision c : {Collision::BGK, Collision::TRT, Collision::MRT})
    poiseuille(Lattice::D2Q9, c, cpu);
  for (Collision c : {Collision::TRT, Collision::MRT}) poiseuille(Lattice::D3Q19, c, cpu);
  poiseuille(Lattice::D3Q27, Collision::TRT, cpu);
  poiseuille_order(Lattice::D2Q9, Collision::HRR, cpu);
  poiseuille_order(Lattice::D3Q19, Collision::HRR, cpu);
  poiseuille_order(Lattice::D3Q27, Collision::HRR, cpu);

  taylor_green_decay(Lattice::D2Q9, Collision::TRT, devices);
  taylor_green_decay(Lattice::D2Q9, Collision::MRT, devices);
  taylor_green_decay(Lattice::D3Q19, Collision::TRT, devices);
  taylor_green_decay(Lattice::D3Q19, Collision::MRT, devices);
  taylor_green_decay(Lattice::D3Q27, Collision::TRT, devices);
  taylor_green_decay(Lattice::D2Q9, Collision::HRR, devices);
  taylor_green_decay(Lattice::D3Q19, Collision::HRR, devices);
  taylor_green_decay(Lattice::D3Q27, Collision::HRR, devices);
  taylor_green_order(Lattice::D2Q9, Collision::BGK, cpu);
  taylor_green_order(Lattice::D2Q9, Collision::HRR, cpu);
  taylor_green_order(Lattice::D3Q19, Collision::HRR, devices.back());
  taylor_green_order(Lattice::D3Q27, Collision::HRR, devices.back());

  trt_equals_bgk(cpu);
  les_off_is_bgk(cpu);
  les_stability(devices.back());
  hrr_errors(cpu);

  // MRT is not implemented for D3Q27: a clear error.
  bool thrown = false;
  try {
    lattiflow::make_solver(config(Lattice::D3Q27, cpu, 8, 8, 8, 0.8, Collision::MRT));
  } catch (const std::invalid_argument&) {
    thrown = true;
  }
  std::printf("MRT on D3Q27\n");
  check(thrown, "rejected with std::invalid_argument (%g)", thrown ? 1.0 : 0.0);
  thrown = false;  // the refined solver: same rule (TRT / MRT / LES: test_refined)
  try {
    lattiflow::make_refined_solver(config(Lattice::D3Q27, cpu, 16, 16, 16, 0.8, Collision::MRT));
  } catch (const std::invalid_argument&) {
    thrown = true;
  }
  std::printf("RefinedSolver with MRT on D3Q27\n");
  check(thrown, "rejected with std::invalid_argument (%g)", thrown ? 1.0 : 0.0);
  thrown = false;
  try {
    lattiflow::make_refined_solver(config(Lattice::D2Q9, cpu, 32, 32, 1, 0.8, Collision::HRR, 0.1));
  } catch (const std::invalid_argument&) {
    thrown = true;
  }
  std::printf("RefinedSolver with HRR and LES\n");
  check(thrown, "rejected with std::invalid_argument (%g)", thrown ? 1.0 : 0.0);

  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

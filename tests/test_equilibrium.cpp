// The corrected equilibrium of D3Q19 (Config::equilibrium = Equilibrium::Corrected,
// docs/methods.md §1.1).
//
// With the standard second-order equilibrium D3Q19 gives, for two axes a, b and
// the third axis g,
//   sum_i c_a^2 c_b^2 f_i^eq = rho (1/9 + (u_a^2 + u_b^2) / 3 - u_g^2 / 6);
// the Maxwell distribution, rho (1/3 + u_a^2)(1/3 + u_b^2), has no term in u_g^2.
//
//  1. Moments of the equilibrium populations (CPU and GPU): the corrected one has
//     the Maxwell fourth moment up to the term rho u_a^2 u_b^2, and the same
//     mass, momentum, momentum flux and third moments as the standard one.
//  2. Kolmogorov flow u = U sin(2 pi y / ny) with a streak u' = a cos(2 pi z / nz):
//     the Navier-Stokes equations give no rolls (v', w'). The standard
//     equilibrium makes rolls of about 2e-3 a after 200 steps. With the
//     corrected one they are 2e-6 of that with BGK and TRT, 1e-4 with HRR and
//     2e-2 with MRT (measured; the limits below are 1e-5, 1e-3 and 5e-2). MRT
//     and HRR do not relax the moments above the momentum flux as BGK does,
//     and a part of the coupling comes back through them.
//  3. Equilibrium::Standard is the default, bit for bit.
//  4. What the option does not support is refused: other lattices, the refined
//     solver, MPI, a phase field, the adjoint and tangent steps.
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"

namespace {

using lattiflow::Collision, lattiflow::Device, lattiflow::Equilibrium, lattiflow::Lattice;

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[200];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

lattiflow::Config config(Device d, int nx, int ny, int nz, double tau, Collision c, Equilibrium e,
                         Lattice l = Lattice::D3Q19) {
  lattiflow::Config cfg;
  cfg.lattice = l;
  cfg.device = d;
  cfg.nx = nx;
  cfg.ny = ny;
  cfg.nz = nz;
  cfg.tau = tau;
  cfg.collision = c;
  cfg.equilibrium = e;
  return cfg;
}

// The velocity set in the order of the library: rest, 6 along the axes, 12 diagonals.
const int C[19][3] = {{0, 0, 0},  {1, 0, 0},  {-1, 0, 0},  {0, 1, 0},  {0, -1, 0},
                      {0, 0, 1},  {0, 0, -1}, {1, 1, 0},   {-1, 1, 0}, {1, -1, 0},
                      {-1, -1, 0}, {1, 0, 1}, {-1, 0, 1},  {1, 0, -1}, {-1, 0, -1},
                      {0, 1, 1},  {0, -1, 1}, {0, 1, -1},  {0, -1, -1}};

// Populations of one cell at equilibrium.
std::vector<double> equilibrium(Device d, Equilibrium e, double rho, const double* u) {
  auto sim = lattiflow::make_solver(config(d, 4, 4, 4, 0.6, Collision::BGK, e));
  sim->set_uniform(rho, u[0], u[1], u[2]);
  const auto f = sim->populations();
  return std::vector<double>(f.begin() + 19 * 27, f.begin() + 19 * 28);
}

void moments(Device d) {
  std::printf("Moments of the equilibrium, D3Q19 on %s\n", lattiflow::to_string(d).c_str());
  const double rho = 1.1, u[3] = {0.05, -0.08, 0.11};
  const auto fs = equilibrium(d, Equilibrium::Standard, rho, u);
  const auto fc = equilibrium(d, Equilibrium::Corrected, rho, u);
  double mass = 0, mom = 0, flux = 0, third = 0, change = 0;
  double dm = 0, dj[3] = {0, 0, 0}, dp[3][3] = {}, dq[3][3][3] = {};
  for (int i = 0; i < 19; ++i) {
    const double d_i = fc[i] - fs[i];
    change = std::max(change, std::abs(d_i));
    dm += d_i;
    for (int a = 0; a < 3; ++a) {
      dj[a] += C[i][a] * d_i;
      for (int b = 0; b < 3; ++b) {
        dp[a][b] += C[i][a] * C[i][b] * d_i;
        for (int g = 0; g < 3; ++g) dq[a][b][g] += C[i][a] * C[i][b] * C[i][g] * d_i;
      }
    }
  }
  mass = std::abs(dm);
  for (int a = 0; a < 3; ++a) {
    mom = std::max(mom, std::abs(dj[a]));
    for (int b = 0; b < 3; ++b) {
      flux = std::max(flux, std::abs(dp[a][b]));
      for (int g = 0; g < 3; ++g) third = std::max(third, std::abs(dq[a][b][g]));
    }
  }
  check(change > 1e-4, "the option changes the populations (max %.1e)", change);
  check(mass < 1e-15, "mass unchanged (%.1e)", mass);
  check(mom < 1e-15, "momentum unchanged (%.1e)", mom);
  check(flux < 1e-15, "momentum flux unchanged (%.1e)", flux);
  check(third < 1e-15, "third moments unchanged (%.1e)", third);
  double defect = 0, err = 0, maxwell = 0;
  for (int g = 0; g < 3; ++g) {
    const int a = (g + 1) % 3, b = (g + 2) % 3;
    double ms = 0, mc = 0;
    for (int i = 0; i < 19; ++i) {
      const double w = C[i][a] * C[i][a] * C[i][b] * C[i][b];
      ms += w * fs[i];
      mc += w * fc[i];
    }
    const double second = rho * (1.0 / 9.0 + (u[a] * u[a] + u[b] * u[b]) / 3.0);
    defect = std::max(defect, std::abs(ms - second + rho * u[g] * u[g] / 6.0));
    err = std::max(err, std::abs(mc - second));
    maxwell = std::max(maxwell, std::abs(mc - rho * (1.0 / 3.0 + u[a] * u[a]) * (1.0 / 3.0 + u[b] * u[b])) /
                                    (rho * u[a] * u[a] * u[b] * u[b]));
  }
  check(defect < 1e-15, "standard: sum c_a^2 c_b^2 f^eq has the term -rho u_g^2 / 6 (%.1e)", defect);
  check(err < 1e-15, "corrected: it is rho (1/9 + (u_a^2 + u_b^2) / 3) (%.1e)", err);
  check(std::abs(maxwell - 1.0) < 1e-8, "corrected: Maxwell value up to rho u_a^2 u_b^2 (ratio %.9f)", maxwell);
}

// rms of (v', w') / a after `steps` steps.
double rolls(Device d, Collision c, Equilibrium e, int steps = 200) {
  const int nx = 2, ny = 24, nz = 30;
  const double tau = 0.509, U = 0.1, amp = 1e-6;
  std::vector<double> v[2];
  for (int run = 0; run < 2; ++run) {
    auto sim = lattiflow::make_solver(config(d, nx, ny, nz, tau, c, e));
    const std::size_t n = std::size_t(nx) * ny * nz;
    std::vector<double> rho(n, 1.0), u(3 * n, 0.0), force(3 * n, 0.0);
    for (int x = 0; x < nx; ++x)
      for (int y = 0; y < ny; ++y)
        for (int z = 0; z < nz; ++z) {
          const std::size_t at = (std::size_t(x) * ny + y) * nz + z;
          const double base = U * std::sin(2 * M_PI * (y + 0.5) / ny);
          u[at] = base + (run == 0 ? amp * std::cos(2 * M_PI * (z + 0.5) / nz) : 0.0);
          force[at] = sim->viscosity() * std::pow(2 * M_PI / ny, 2) * base;
        }
    sim->set_body_force_field(force);
    sim->set_fields(rho, u);
    sim->run(steps);
    v[run] = sim->velocity();
  }
  const std::size_t n = v[0].size() / 3;
  double s = 0;
  for (std::size_t k = n; k < 3 * n; ++k) s += std::pow(v[0][k] - v[1][k], 2);
  return std::sqrt(s / (2 * n)) / amp;
}

void streak(Device d, Collision c, const char* name, double limit) {
  const double s = rolls(d, c, Equilibrium::Standard), k = rolls(d, c, Equilibrium::Corrected);
  std::printf("Rolls from a pure streak in a Kolmogorov flow, D3Q19 %s on %s\n", name,
              lattiflow::to_string(d).c_str());
  check(s > 1e-3, "standard equilibrium: rms (v', w') / a = %.2e (> 1e-3, the defect)", s);
  check(k < limit * s, "corrected equilibrium: %.2e", k);
  check(k < limit * s, "ratio to the standard one %.1e (below the limit of this collision model)", k / s);
}

void standard_is_default(Device d, Collision c, const char* name) {
  std::vector<double> f[2];
  for (int run = 0; run < 2; ++run) {
    lattiflow::Config cfg = config(d, 6, 5, 4, 0.6, c, Equilibrium::Standard);
    if (run == 0) cfg = [&] {
      lattiflow::Config plain;  // the option not named at all
      plain.lattice = Lattice::D3Q19;
      plain.device = d;
      plain.nx = 6, plain.ny = 5, plain.nz = 4;
      plain.collision = c;
      return plain;
    }();
    auto sim = lattiflow::make_solver(cfg);
    const std::size_t n = 6 * 5 * 4;
    std::vector<double> rho(n, 1.0), u(3 * n);
    for (std::size_t k = 0; k < 3 * n; ++k) u[k] = 0.05 * std::sin(0.7 * double(k));
    sim->set_fields(rho, u);
    sim->run(20);
    f[run] = sim->populations();
  }
  std::printf("Equilibrium::Standard is the default, D3Q19 %s\n", name);
  check(f[0] == f[1], "populations equal bit for bit (%g)", f[0] == f[1] ? 1.0 : 0.0);
}

template <class F>
void refused(const char* what, const F& f) {
  bool thrown = false;
  std::string msg;
  try {
    f();
  } catch (const std::logic_error& e) {  // std::invalid_argument, or the adjoint's std::logic_error
    thrown = true;
    msg = e.what();
  }
  std::printf("%s\n", what);
  check(thrown && msg.find("equilibrium") != std::string::npos,
        "refused with an error that names the equilibrium (%g)", thrown ? 1.0 : 0.0);
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::vector<Device> devices{Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);
  const Device cpu = Device::CPU;
  const Equilibrium corrected = Equilibrium::Corrected;

  for (Device d : devices) moments(d);
  streak(cpu, Collision::BGK, "BGK", 1e-5);
  streak(cpu, Collision::TRT, "TRT", 1e-5);
  streak(cpu, Collision::MRT, "MRT", 5e-2);
  streak(cpu, Collision::HRR, "HRR", 1e-3);
  if (devices.size() > 1) streak(devices.back(), Collision::BGK, "BGK", 1e-5);
  standard_is_default(cpu, Collision::BGK, "BGK");
  standard_is_default(cpu, Collision::MRT, "MRT");
  standard_is_default(cpu, Collision::HRR, "HRR");

  std::printf("parse_equilibrium\n");
  check(lattiflow::parse_equilibrium("Corrected") == corrected &&
            lattiflow::parse_equilibrium("standard") == Equilibrium::Standard &&
            lattiflow::to_string(corrected) == "corrected",
        "names (%g)", 1.0);
  refused("Unknown name", [] { lattiflow::parse_equilibrium("maxwell"); });
  refused("Corrected equilibrium on D3Q27", [&] {
    lattiflow::make_solver(config(cpu, 8, 8, 8, 0.8, Collision::BGK, corrected, Lattice::D3Q27));
  });
  refused("Corrected equilibrium on D2Q9", [&] {
    lattiflow::make_solver(config(cpu, 8, 8, 1, 0.8, Collision::BGK, corrected, Lattice::D2Q9));
  });
  refused("Corrected equilibrium on a 2D grid with Lattice::Auto", [&] {
    lattiflow::make_solver(config(cpu, 8, 8, 1, 0.8, Collision::BGK, corrected, Lattice::Auto));
  });
  refused("Corrected equilibrium with the refined solver", [&] {
    lattiflow::make_refined_solver(config(cpu, 16, 16, 16, 0.8, Collision::BGK, corrected));
  });
  refused("Corrected equilibrium with MPI (Config::mpi_comm)", [&] {
    int comm = 0;  // never read: the option is refused first
    lattiflow::Config cfg = config(cpu, 8, 8, 8, 0.8, Collision::BGK, corrected);
    cfg.mpi_comm = &comm;
    lattiflow::make_solver(cfg);
  });
  refused("Corrected equilibrium with a phase field", [&] {
    auto sim = lattiflow::make_solver(config(cpu, 8, 8, 8, 0.8, Collision::BGK, corrected));
    sim->add_phase_field(lattiflow::PhaseField{});
  });
  refused("Corrected equilibrium with a tangent step", [&] {
    auto sim = lattiflow::make_solver(config(cpu, 8, 8, 8, 0.8, Collision::BGK, corrected));
    sim->set_uniform(1.0, 0.01, 0.0, 0.0);
    sim->tangent_step(std::vector<double>(8 * 8 * 8 * 19, 0.0), {}, {}, "step", {}, {});
  });
  refused("Corrected equilibrium with the adjoint", [&] {
    auto sim = lattiflow::make_solver(config(cpu, 8, 8, 8, 0.8, Collision::BGK, corrected));
    sim->set_uniform(1.0, 0.01, 0.0, 0.0);
    sim->adjoint(lattiflow::Objective{}, lattiflow::AdjointOptions{});
  });

  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

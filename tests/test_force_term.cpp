// The force term of first order (Config::forcing = ForceTerm::FirstOrder, docs/methods.md §5.1).
//
// The force term of Guo, Zheng & Shi (2002) is
//   F_i = w_i [ 3 c.F + 9 (c.u)(c.F) - 3 u.F ];
// the option leaves out the part 9 (c.u)(c.F) - 3 u.F, whose second moment is u F + F u.
//
//  1. One step from the same state: the populations of the two options differ by that part
//     alone, times 1 - omega/2 (BGK, TRT). Every collision model: mass and momentum are the
//     same, the shear components of the momentum flux differ by (1 - omega/2)(u F + F u).
//  2. A steady flow under a force that differs from place to place, with TRT: in units of the
//     viscosity it should not depend on the time step. With Guo it changes, with the option
//     it changes much less (what is left is the compressibility).
//  3. Poiseuille flow between bounce-back walls, uniform force, TRT: exact with both.
//  4. ForceTerm::Guo is the default, bit for bit.
//  5. What the option does not support is refused: the HRR collision, MPI, a phase field, the
//     adjoint and tangent steps.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "lattiflow/detail/cell/stencils.hpp"
#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"

#include "worst.hpp"

namespace {

using lattiflow::Collision, lattiflow::Device, lattiflow::ForceTerm, lattiflow::Lattice;
using lattiflow::detail::D2Q9, lattiflow::detail::D3Q19, lattiflow::detail::D3Q27;

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[200];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

lattiflow::Config config(Lattice l, Device d, int nx, int ny, int nz, double tau, Collision c,
                         ForceTerm force) {
  lattiflow::Config cfg;
  cfg.lattice = l;
  cfg.device = d;
  cfg.nx = nx;
  cfg.ny = ny;
  cfg.nz = nz;
  cfg.tau = tau;
  cfg.collision = c;
  cfg.forcing = force;
  return cfg;
}

// 1. One step of a uniform flow with a uniform force.
template <class S>
void one_step(Lattice l, Device d, Collision c, const char* name) {
  const double rho = 1.1, tau = 1.7, F[3] = {2e-3, -3e-3, S::dim == 3 ? 1.5e-3 : 0.0};
  const double u0[3] = {0.05, -0.08, S::dim == 3 ? 0.03 : 0.0};
  std::vector<double> f[2];
  for (int k = 0; k < 2; ++k) {
    auto sim = lattiflow::make_solver(config(l, d, 4, 4, S::dim == 3 ? 4 : 1, tau, c,
                                             k ? ForceTerm::FirstOrder : ForceTerm::Guo));
    sim->set_body_force(F[0], F[1], F[2]);
    sim->set_uniform(rho, u0[0], u0[1], u0[2]);
    sim->run(1);
    f[k] = sim->populations();
  }
  // Velocity that was collided: the momentum after the collision is rho u + F / 2.
  double v[3] = {-0.5 * F[0], -0.5 * F[1], -0.5 * F[2]}, uF = 0;
  for (int i = 0; i < S::Q; ++i) {
    v[0] += S::cx(i) * f[0][i];
    v[1] += S::cy(i) * f[0][i];
    v[2] += S::cz(i) * f[0][i];
  }
  for (int a = 0; a < 3; ++a) {
    v[a] /= rho;
    uF += v[a] * F[a];
  }
  const double share = 1.0 - 0.5 / tau;
  double part = 0, mass = 0, mom[3] = {0, 0, 0}, flux[3][3] = {}, size = 0;
  for (int i = 0; i < S::Q; ++i) {
    const double e[3] = {double(S::cx(i)), double(S::cy(i)), double(S::cz(i))};
    const double change = f[1][i] - f[0][i];
    double cu = 0, cF = 0;
    for (int a = 0; a < 3; ++a) cu += e[a] * v[a], cF += e[a] * F[a];
    part = std::max(part, std::abs(change + share * S::w(i) * (9 * cu * cF - 3 * uF)));
    size = std::max(size, std::abs(change));
    mass += change;
    for (int a = 0; a < 3; ++a) {
      mom[a] += e[a] * change;
      for (int b = 0; b < 3; ++b) flux[a][b] += e[a] * e[b] * change;
    }
  }
  std::printf("One step with a force, %s %s on %s\n", lattiflow::to_string(l).c_str(), name,
              lattiflow::to_string(d).c_str());
  check(size > 1e-5, "the option changes the populations (%.1e)", size);
  if (c == Collision::BGK || c == Collision::TRT)
    check(part < 1e-15, "by the second-order part of the force term alone (%.1e)", part);
  check(std::abs(mass) < 1e-15, "same mass (%.1e)", mass);
  double dj = 0, shear = 0;
  for (int a = 0; a < S::dim; ++a) {
    dj = std::max(dj, std::abs(mom[a]));
    for (int b = 0; b < S::dim; ++b)
      if (a != b) shear = std::max(shear, std::abs(flux[a][b] + share * (v[a] * F[b] + v[b] * F[a])));
  }
  check(dj < 1e-15, "same momentum (%.1e)", dj);
  check(shear < 1e-15, "shear stress changed by (1 - omega/2)(u F + F u) (%.1e)", shear);
}

// 2. Momentum / viscosity of two crossed shear waves, u = (cos 2ky, cos kx), Re = a n / nu,
// kept by the force of the Navier-Stokes equations for them plus a gradient.
std::vector<double> steady(Lattice l, Device d, double nu, ForceTerm force) {
  const int n = 24, nz = l == Lattice::D2Q9 ? 1 : 2, dim = l == Lattice::D2Q9 ? 2 : 3;
  const double k = 2 * M_PI / n, a = 0.5 * nu / n;
  auto sim = lattiflow::make_solver(config(l, d, n, n, nz, 3 * nu + 0.5, Collision::TRT, force));
  const std::size_t cells = std::size_t(n) * n * nz;
  std::vector<double> F(dim * cells, 0.0);
  for (int x = 0; x < n; ++x)
    for (int y = 0; y < n; ++y)
      for (int z = 0; z < nz; ++z) {
        const std::size_t at = (std::size_t(x) * n + y) * nz + z;
        const double X = k * (x + 0.5), Y = k * (y + 0.5);
        const double grad = 3 * nu * a * k * k;  // balanced by the pressure
        F[at] = nu * 4 * k * k * a * std::cos(2 * Y) - 2 * a * a * k * std::cos(X) * std::sin(2 * Y) -
                grad * std::sin(X) * std::cos(Y);
        F[cells + at] = nu * k * k * a * std::cos(X) - a * a * k * std::sin(X) * std::cos(2 * Y) -
                        grad * std::cos(X) * std::sin(Y);
      }
  sim->set_body_force_field(F);
  sim->run(int(20 / (nu * k * k)));
  std::vector<double> j = sim->velocity();
  const std::vector<double> rho = sim->density();
  for (std::size_t m = 0; m < j.size(); ++m) j[m] *= rho[m % cells] / nu;
  return j;
}

void steady_flow(Lattice l, Device d) {
  double change[2];
  for (int k = 0; k < 2; ++k) {
    const ForceTerm force = k ? ForceTerm::FirstOrder : ForceTerm::Guo;
    const auto big = steady(l, d, 0.5, force), small = steady(l, d, 1.0 / 6, force);
    double e = 0, s = 0;
    for (std::size_t m = 0; m < big.size(); ++m) {
      e = worst(e, std::abs(big[m] - small[m]));
      s = worst(s, std::abs(small[m]));
    }
    change[k] = 100 * e / s;
  }
  std::printf("Steady flow with TRT, viscosity 1/2 against 1/6, %s on %s\n",
              lattiflow::to_string(l).c_str(), lattiflow::to_string(d).c_str());
  check(change[0] > 0.1, "Guo: the flow changes by %.3f %% (> 0.1, the false stress)", change[0]);
  check(change[1] < 0.2 * change[0], "first order: by %.4f %% (less than a fifth of that)", change[1]);
}

// 3. Poiseuille flow: largest error over the largest velocity.
void channel(Device d, ForceTerm force) {
  const int ny = 12;
  const double tau = 2.0, nu = (tau - 0.5) / 3, u_max = 0.05, f = 8 * nu * u_max / ((ny - 2.0) * (ny - 2.0));
  auto sim = lattiflow::make_solver(config(Lattice::D2Q9, d, 4, ny, 1, tau, Collision::TRT, force));
  const lattiflow::CellId wall = sim->add_boundary({lattiflow::BoundaryType::Wall});
  std::vector<lattiflow::CellId> ids(4 * ny, 0);
  for (int x = 0; x < 4; ++x) ids[x * ny] = ids[x * ny + ny - 1] = wall;
  sim->set_geometry(ids);
  sim->set_body_force(f, 0.0, 0.0);
  sim->run(4000);
  const auto u = sim->velocity();
  double e = 0;
  for (int y = 1; y < ny - 1; ++y) {
    const double s = (y - 0.5) / (ny - 2.0);
    e = worst(e, std::abs(u[y] - 4 * u_max * s * (1 - s)));
  }
  std::printf("Poiseuille flow, TRT, tau = 2, %s on %s\n", lattiflow::to_string(force).c_str(),
              lattiflow::to_string(d).c_str());
  check(e < 1e-10 * u_max, "parabola exact (error / u_max = %.1e)", e / u_max);
}

// 4. The option not named, and named as Guo.
void guo_is_default(Device d, Lattice l, Collision c, const char* name) {
  const int nz = l == Lattice::D2Q9 ? 1 : 4, dim = l == Lattice::D2Q9 ? 2 : 3;
  std::vector<double> f[2];
  for (int run = 0; run < 2; ++run) {
    lattiflow::Config cfg = config(l, d, 6, 5, nz, 0.8, c, ForceTerm::Guo);
    if (run == 0) {
      lattiflow::Config plain;
      plain.lattice = l;
      plain.device = d;
      plain.nx = 6, plain.ny = 5, plain.nz = nz;
      plain.tau = 0.8;
      plain.collision = c;
      cfg = plain;
    }
    auto sim = lattiflow::make_solver(cfg);
    const std::size_t n = 6 * 5 * nz;
    std::vector<double> rho(n, 1.0), u(dim * n), F(dim * n);
    for (std::size_t k = 0; k < dim * n; ++k) {
      u[k] = 0.05 * std::sin(0.7 * double(k));
      F[k] = 1e-3 * std::cos(1.3 * double(k));
    }
    sim->set_body_force_field(F);
    sim->set_fields(rho, u);
    sim->run(20);
    f[run] = sim->populations();
  }
  std::printf("ForceTerm::Guo is the default, %s %s on %s\n", lattiflow::to_string(l).c_str(), name,
              lattiflow::to_string(d).c_str());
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
  check(thrown && msg.find("forcing") != std::string::npos,
        "refused with an error that names the option (%g)", thrown ? 1.0 : 0.0);
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::vector<Device> devices{Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);
  const Device cpu = Device::CPU;
  const ForceTerm first = ForceTerm::FirstOrder;
  const std::pair<Collision, const char*> models[] = {{Collision::BGK, "BGK"},
                                                      {Collision::TRT, "TRT"},
                                                      {Collision::MRT, "MRT"},
                                                      {Collision::HRR, "HRR"}};
  for (Device d : devices) {
    for (const auto& [c, name] : models) {
      if (c != Collision::HRR) {
        one_step<D2Q9>(Lattice::D2Q9, d, c, name);
        one_step<D3Q19>(Lattice::D3Q19, d, c, name);
        if (c != Collision::MRT) one_step<D3Q27>(Lattice::D3Q27, d, c, name);
      }
      guo_is_default(d, Lattice::D2Q9, c, name);
      guo_is_default(d, Lattice::D3Q19, c, name);
    }
    steady_flow(Lattice::D2Q9, d);
    steady_flow(Lattice::D3Q19, d);
    channel(d, ForceTerm::Guo);
    channel(d, first);
  }
  steady_flow(Lattice::D3Q27, cpu);

  std::printf("parse_force_term\n");
  check(lattiflow::parse_force_term("First_Order") == first &&
            lattiflow::parse_force_term("guo") == ForceTerm::Guo &&
            lattiflow::to_string(first) == "first_order",
        "names (%g)", 1.0);
  refused("Unknown name", [] { lattiflow::parse_force_term("second_order"); });
  refused("First-order force term with the HRR collision", [&] {
    lattiflow::make_solver(config(Lattice::D2Q9, cpu, 8, 8, 1, 0.8, Collision::HRR, first));
  });
  refused("First-order force term with the HRR collision, refined solver", [&] {
    lattiflow::make_refined_solver(config(Lattice::D2Q9, cpu, 16, 16, 1, 0.8, Collision::HRR, first));
  });
  refused("First-order force term with MPI (Config::mpi_comm)", [&] {
    int comm = 0;  // never read: the option is refused first
    lattiflow::Config cfg = config(Lattice::D2Q9, cpu, 8, 8, 1, 0.8, Collision::TRT, first);
    cfg.mpi_comm = &comm;
    lattiflow::make_solver(cfg);
  });
  refused("First-order force term with a phase field", [&] {
    auto sim = lattiflow::make_solver(config(Lattice::D2Q9, cpu, 8, 8, 1, 0.8, Collision::TRT, first));
    sim->add_phase_field(lattiflow::PhaseField{});
  });
  refused("First-order force term with a tangent step", [&] {
    auto sim = lattiflow::make_solver(config(Lattice::D2Q9, cpu, 8, 8, 1, 0.8, Collision::TRT, first));
    sim->tangent_step(std::vector<double>(8 * 8 * 9, 0.0), {}, {}, "step", {}, {});
  });
  refused("First-order force term with the adjoint", [&] {
    auto sim = lattiflow::make_solver(config(Lattice::D2Q9, cpu, 8, 8, 1, 0.8, Collision::TRT, first));
    sim->adjoint(lattiflow::Objective{}, lattiflow::AdjointOptions{});
  });

  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

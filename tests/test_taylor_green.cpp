// Validation: decaying Taylor-Green vortex on a periodic box.
//
//   ux = -U cos(kx) sin(ky),  uy = U sin(kx) cos(ky),  k = 2 pi / N
//
// has the exact solution  u(t) = u(0) exp(-2 nu k^2 t).  3D lattices run the
// same vortex in the x-y plane, uniform in z.
//
// For every lattice, precision and available device the test checks
//   * the vortex amplitude against the exact decay   (< 1 % error),
//   * mass conservation       (relative drift < 1e-12 double, < 5e-5 single),
//   * CPU and GPU agree       (max |du| < 1e-10 double, < 1e-7 single),
//   * single precision tracks double (max |du| / U < 1e-4).
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "precisions.hpp"

#include "worst.hpp"

namespace {

constexpr double U = 0.01;

struct Result {
  double amp_error = 0, mass_drift = 0;
  std::vector<double> u;
};

Result taylor_green(lattiflow::Lattice lattice, lattiflow::Device device, lattiflow::Precision precision) {
  constexpr int N = 64, steps = 500;
  constexpr double tau = 0.8;
  lattiflow::Config cfg;
  cfg.lattice = lattice;
  cfg.device = device;
  cfg.precision = precision;
  cfg.nx = cfg.ny = N;
  cfg.nz = 4;
  cfg.tau = tau;
  auto sim = lattiflow::make_solver(cfg);
  const auto [nx, ny, nz] = sim->shape();
  const int dim = sim->dim();
  const std::size_t n = std::size_t(sim->num_cells());
  const double k = 2.0 * M_PI / N;

  auto at = [&](int x, int y, int z) { return (std::size_t(x) * ny + y) * nz + z; };
  std::vector<double> rho(n), u(n * dim, 0.0);
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z) {
        // Pressure of the vortex, p = -U^2/4 (cos 2kx + cos 2ky), rho = 1 + 3p.
        rho[at(x, y, z)] = 1.0 - 0.75 * U * U * (std::cos(2 * k * x) + std::cos(2 * k * y));
        u[at(x, y, z)] = -U * std::cos(k * x) * std::sin(k * y);
        u[n + at(x, y, z)] = U * std::sin(k * x) * std::cos(k * y);
      }
  sim->set_fields(rho, u);
  const double mass0 = sim->total_mass();
  sim->run(steps);

  Result r;
  r.u = sim->velocity();
  // Project the computed ux onto the initial shape to get the amplitude.
  double num = 0, den = 0;
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z) {
        const double s = -std::cos(k * x) * std::sin(k * y);
        num += r.u[at(x, y, z)] * s;
        den += s * s;
      }
  const double exact = U * std::exp(-2.0 * sim->viscosity() * k * k * steps);
  r.amp_error = std::abs(num / den - exact) / exact;
  r.mass_drift = std::abs(sim->total_mass() - mass0) / mass0;
  return r;
}

double max_diff(const std::vector<double>& a, const std::vector<double>& b) {
  double d = 0;
  for (std::size_t i = 0; i < a.size(); ++i) d = worst(d, std::abs(a[i] - b[i]));
  return d;
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  using lattiflow::Device, lattiflow::Lattice, lattiflow::Precision;
  int failures = 0;
  auto check = [&](bool ok, const char* fmt, double value) {
    char what[160];
    std::snprintf(what, sizeof what, fmt, value);
    std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
    if (!ok) ++failures;
  };

  std::vector<Device> devices{Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);

  for (auto lattice : {Lattice::D2Q9, Lattice::D3Q19, Lattice::D3Q27}) {
    std::map<std::pair<Precision, Device>, Result> res;
    for (auto precision : precisions()) {
      const bool sp = precision == Precision::Single;
      for (auto device : devices) {
        std::printf("%s %s on %s\n", lattiflow::to_string(lattice).c_str(),
                    lattiflow::to_string(precision).c_str(), lattiflow::to_string(device).c_str());
        Result r = taylor_green(lattice, device, precision);
        check(r.amp_error < 1e-2, "amplitude error %.2e (< 1e-2)", r.amp_error);
        // Single: round-off of f ~ w_i every step (methods §3); measured up to 7.7e-6.
        check(r.mass_drift < (sp ? 5e-5 : 1e-12),
              sp ? "mass drift %.2e (< 5e-5)" : "mass drift %.2e (< 1e-12)", r.mass_drift);
        res[{precision, device}] = std::move(r);
      }
      if (devices.size() == 2) {
        const double d = max_diff(res[{precision, Device::CPU}].u, res[{precision, Device::GPU}].u);
        check(d < (sp ? 1e-7 : 1e-10),
              sp ? "CPU vs GPU max |du| %.2e (< 1e-7)" : "CPU vs GPU max |du| %.2e (< 1e-10)", d);
      }
    }
    if (lattiflow::single_precision_available()) {
      const double d = max_diff(res[{Precision::Single, Device::CPU}].u,
                                res[{Precision::Double, Device::CPU}].u);
      check(d / U < 1e-4, "single vs double max |du|/U %.2e (< 1e-4)", d / U);
    }
  }
  {  // the default lattice follows the grid dimension
    lattiflow::Config c;
    c.device = Device::CPU; c.nx = 8; c.ny = 8;
    check(lattiflow::make_solver(c)->config().lattice == Lattice::D2Q9, "default lattice with nz = 1 is D2Q9 (%.0f dimensions)", 2.0);
    c.nz = 8;
    check(lattiflow::make_solver(c)->config().lattice == Lattice::D3Q19, "default lattice with nz = 8 is D3Q19 (%.0f dimensions)", 3.0);
    c.lattice = Lattice::D3Q27;
    check(lattiflow::make_solver(c)->config().lattice == Lattice::D3Q27, "a named lattice is kept (D3Q27, %.0f dimensions)", 3.0);
  }
  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

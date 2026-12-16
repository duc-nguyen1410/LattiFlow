// Stability of the exchange between grid levels at tau close to 1/2.
//
//  1. Two tanh shear layers in a periodic box (D2Q9, 80 x 192, layer half
//     thickness 9 cells, U = 0.05, tau = 0.50135), with level edges along and
//     across the layers: the transverse velocity, started at 1e-6, must not
//     grow beyond what the physical instability of the layer allows (billows
//     of 1e-2 with the edges across it, at all collision models). With a
//     fixed Lambda the odd relaxation time of TRT and MRT is 139 there and
//     they end in NaN (known issue 24).
#include <cmath>
#include <cstdio>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"

#include "worst.hpp"

namespace {

using lattiflow::Collision, lattiflow::Device;

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[200];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

// max |u_y| over every level after `steps` level-0 steps (NaN: returned as it is)
double shear_layers(Device d, Collision k, const lattiflow::Refinement& r, int steps) {
  constexpr double U = 0.05, delta = 9.0;
  lattiflow::Config c;
  c.lattice = lattiflow::Lattice::D2Q9;
  c.device = d;
  c.collision = k;
  c.nx = 80;
  c.ny = 192;
  c.tau = 0.50135;
  auto s = lattiflow::make_refined_solver(c);
  s->build({}, r);
  s->set_fields(
      [](std::size_t n, const double*, const double*, const double*, double* rho) {
        for (std::size_t i = 0; i < n; ++i) rho[i] = 1.0;
      },
      [=](std::size_t n, const double* x, const double* y, const double*, double* u) {
        for (std::size_t i = 0; i < n; ++i) {
          u[3 * i] = U * (std::tanh((y[i] - 48) / delta) - std::tanh((y[i] - 144) / delta) - 1);
          u[3 * i + 1] = 1e-6 * std::sin(2 * M_PI * x[i] / 80);
          u[3 * i + 2] = 0;
        }
      });
  s->run(steps);
  double m = 0;
  for (int L = 0; L < s->num_levels(); ++L) {
    const auto v = s->velocity(L);
    for (std::size_t i = v.size() / 2; i < v.size(); ++i)
      m = worst(m, std::abs(v[i]));
  }
  return m;
}

void shear_layers(Device d) {
  const struct {
    const char* what;
    std::vector<lattiflow::RefineBox> boxes;
    int steps;
    double limit;
  } grids[] = {
      {"edges along the layers", {{{0, 16, 0}, {80, 80, 0}, 1}, {{0, 112, 0}, {80, 176, 0}, 1}}, 1600, 1e-5},
      {"edges across the layers", {{{32, 0, 0}, {64, 192, 0}, 1}}, 7200, 0.02},
      {"edges in the middle of the layers", {{{0, 48, 0}, {80, 144, 0}, 1}}, 1600, 1e-5}};
  for (const auto& g : grids)
    for (Collision k : {Collision::BGK, Collision::TRT, Collision::MRT}) {
      lattiflow::Refinement r;
      r.boxes = g.boxes;
      const double v = shear_layers(d, k, r, g.steps);
      std::printf("Shear layers, tau = 0.50135, %s, %s (%s)\n", g.what,
                  lattiflow::to_string(k).c_str(), lattiflow::to_string(d).c_str());
      std::printf("  %d steps, limit %.0e\n", g.steps, g.limit);
      check(v < g.limit, "max |u_y| = %.2e (start 1e-6)", v);
    }
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  shear_layers(lattiflow::gpu_available() ? Device::GPU : Device::CPU);
  if (failures) std::printf("%d check(s) FAILED\n", failures);
  else std::printf("All checks passed\n");
  return failures ? 1 : 0;
}

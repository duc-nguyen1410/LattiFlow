// Validation of buoyancy coupling (Boussinesq), one and two scalars.
//
//  1. Differentially heated square cavity: average Nusselt number vs the
//     benchmark of de Vahl Davis (1983), Ra = 1e3, 1e4, 1e5, Pr = 0.71.
//  2. Rayleigh-Benard onset: a layer between rigid walls, heated from below,
//     becomes unstable at Ra_c = 1707.76 (linear theory). Growth rates of the
//     critical mode at two Ra are interpolated to find Ra_c.
//  3. Salt fingers (double diffusion): warm salty water over cold fresh water,
//     stably stratified overall (density ratio 2), still convects because
//     heat diffuses faster than salt. Linear theory (stationary mode, both
//     scalars fixed at the walls): onset at Ra_S - Ra_T = 1707.76. With equal
//     diffusivities the same layer is stable.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <memory>
#include <vector>

#include "lattiflow/lattiflow.hpp"

#include "worst.hpp"

namespace {

using lattiflow::Boundary, lattiflow::BoundaryType, lattiflow::CellId, lattiflow::Device, lattiflow::Precision,
    lattiflow::ScalarBC;

constexpr double kRaC = 1707.76;

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[200];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

std::unique_ptr<lattiflow::Solver> make_2d(Device d, Precision p, int nx, int ny, double tau) {
  lattiflow::Config cfg;
  cfg.lattice = lattiflow::Lattice::D2Q9;
  cfg.device = d;
  cfg.precision = p;
  cfg.nx = nx;
  cfg.ny = ny;
  cfg.tau = tau;
  return lattiflow::make_solver(cfg);
}

// A no-slip wall holding the given value of each scalar.
Boundary wall_at(std::vector<double> values) {
  Boundary b{BoundaryType::Wall};
  for (std::size_t s = 0; s < values.size(); ++s) {
    b.scalar_bc[s] = ScalarBC::Value;
    b.scalar_value[s] = values[s];
  }
  return b;
}

// ---------------------------------------------------------------------------
// 1. Differentially heated cavity
// ---------------------------------------------------------------------------
void heated_cavity(double Ra, double nu_ref, int N, Device d, Precision p) {
  constexpr double Pr = 0.71, U = 0.1;  // U = sqrt(g beta dT H): free-fall velocity
  const double nu = U * N * std::sqrt(Pr / Ra), kappa = nu / Pr;
  const int n = N + 2;
  auto sim = make_2d(d, p, n, n, 3 * nu + 0.5);
  const CellId hot = sim->add_boundary(wall_at({1.0})), cold = sim->add_boundary(wall_at({0.0}));
  const CellId insulated = sim->add_boundary({BoundaryType::Wall});
  std::vector<CellId> ids(sim->num_cells(), lattiflow::kFluid);
  auto at = [n](int x, int y) { return std::size_t(x) * n + y; };
  for (int i = 0; i < n; ++i) ids[at(i, 0)] = ids[at(i, n - 1)] = insulated;
  for (int y = 1; y <= N; ++y) {
    ids[at(0, y)] = hot;
    ids[at(n - 1, y)] = cold;
  }
  sim->set_geometry(ids);
  sim->add_scalar(kappa);
  sim->set_scalar_uniform(0.5);
  sim->set_buoyancy(0, 1.0, 0.5);
  sim->set_gravity(0.0, -U * U / N);

  // Nu = <q_x> / (kappa dT / H) = 1 + H <u_x T> / (kappa dT) over the cavity.
  auto nusselt = [&] {
    const auto T = sim->scalar();
    const auto u = sim->velocity();  // u_x = first n*n values
    double sum = 0;
    for (int x = 1; x <= N; ++x)
      for (int y = 1; y <= N; ++y) sum += u[at(x, y)] * T[at(x, y)];
    return 1.0 + N / kappa * sum / (double(N) * N);
  };
  double nu_num = 0, prev = -1;
  while (sim->time_step() < 400000) {
    sim->run(2000);
    nu_num = nusselt();
    if (std::abs(nu_num - prev) < 2e-6) break;
    prev = nu_num;
  }
  const double err = std::abs(nu_num / nu_ref - 1);
  std::printf("Heated cavity Ra=%.0e, %dx%d, %s on %s: Nu = %.4f (de Vahl Davis %.3f), %lld steps\n",
              Ra, N, N, lattiflow::to_string(p).c_str(), lattiflow::to_string(d).c_str(), nu_num, nu_ref,
              sim->time_step());
  check(err < 1e-2, "|Nu / Nu_ref - 1| = %.2e (< 1e-2)", err);
}

// ---------------------------------------------------------------------------
// 2 + 3. Onset in a layer: growth rate of the critical mode
// ---------------------------------------------------------------------------
struct LayerScalar {
  double kappa, expansion, bottom, top;
};

// Layer of height H (walls at y = 0 and H + 1), periodic in x over one
// critical wavelength 2 pi / (3.117 / H), gravity (0, -1). Returns the growth
// rate per step of the vertical-velocity mode sin(2 pi x / nx).
double growth_rate(Device d, int H, double nu, const std::vector<LayerScalar>& scalars,
                   int steps) {
  const int nx = int(std::lround(2 * M_PI / 3.117 * H)), ny = H + 2;
  auto sim = make_2d(d, Precision::Double, nx, ny, 3 * nu + 0.5);
  std::vector<double> bottom, top;
  for (const auto& s : scalars) {
    bottom.push_back(s.bottom);
    top.push_back(s.top);
  }
  const CellId wb = sim->add_boundary(wall_at(bottom)), wt = sim->add_boundary(wall_at(top));
  std::vector<CellId> ids(sim->num_cells(), lattiflow::kFluid);
  for (int x = 0; x < nx; ++x) {
    ids[std::size_t(x) * ny] = wb;
    ids[std::size_t(x) * ny + ny - 1] = wt;
  }
  sim->set_geometry(ids);
  for (std::size_t i = 0; i < scalars.size(); ++i) {
    const auto& s = scalars[i];
    const int k = sim->add_scalar(s.kappa);
    sim->set_buoyancy(k, s.expansion, 0.5 * (s.bottom + s.top));
    // Conduction profile + a small perturbation of the critical mode.
    std::vector<double> c(sim->num_cells());
    for (int x = 0; x < nx; ++x)
      for (int y = 0; y < ny; ++y) {
        const double z = std::clamp((y - 0.5) / H, 0.0, 1.0);
        c[std::size_t(x) * ny + y] = s.bottom + (s.top - s.bottom) * z +
                                     1e-3 * std::sin(2 * M_PI * x / nx) * std::sin(M_PI * z);
      }
    sim->set_scalar(c, k);
  }
  sim->set_gravity(0.0, -1.0);

  // log amplitude of the mode, sampled every `chunk` steps; fit the slope over
  // [steps/4, steps/2]: after the start-up transient, before saturation.
  constexpr int chunk = 500;
  std::vector<double> t, a;
  while (sim->time_step() < steps / 2) {
    sim->run(chunk);
    if (sim->time_step() < steps / 4) continue;
    const auto u = sim->velocity();
    const std::size_t uy0 = std::size_t(nx) * ny;  // start of u_y
    double amp = 0;
    for (int y = 1; y <= H; ++y) {
      std::complex<double> m = 0;
      for (int x = 0; x < nx; ++x)
        m += u[uy0 + std::size_t(x) * ny + y] * std::polar(1.0, -2 * M_PI * x / nx);
      amp = worst(amp, std::abs(m));
    }
    t.push_back(double(sim->time_step()));
    a.push_back(std::log(amp));
  }
  // least-squares slope
  double mt = 0, ma = 0;
  for (std::size_t i = 0; i < t.size(); ++i) mt += t[i], ma += a[i];
  mt /= t.size();
  ma /= t.size();
  double num = 0, den = 0;
  for (std::size_t i = 0; i < t.size(); ++i) num += (t[i] - mt) * (a[i] - ma), den += (t[i] - mt) * (t[i] - mt);
  return num / den;
}

// Critical Rayleigh number from growth rates at Ra1 < Ra_c < Ra2.
double onset(double ra1, double ra2, auto&& rate) {
  const double s1 = rate(ra1), s2 = rate(ra2);
  return ra1 - s1 * (ra2 - ra1) / (s2 - s1);
}

void rayleigh_benard(Device d) {
  constexpr int H = 48;
  constexpr double nu = 0.1, kappa = nu / 0.71;
  const double ra_c = onset(1550, 1850, [&](double Ra) {
    return growth_rate(d, H, nu, {{kappa, Ra * nu * kappa / (H * H * H), 1.0, 0.0}}, 80000);
  });
  std::printf("Rayleigh-Benard onset, H=%d on %s: Ra_c = %.1f (theory %.2f)\n", H,
              lattiflow::to_string(d).c_str(), ra_c, kRaC);
  check(std::abs(ra_c / kRaC - 1) < 1e-2, "|Ra_c / 1707.76 - 1| = %.2e (< 1e-2)",
        std::abs(ra_c / kRaC - 1));
}

// Warm salty layer on top: T stabilising (beta_T > 0, hot on top), S
// destabilising (salt is heavy: expansion < 0, salty on top).
std::vector<LayerScalar> finger_layer(double RaS, double Le, int H, double nu) {
  constexpr double R = 2.0;  // density ratio beta_T dT / (beta_S dS) > 1: stable overall
  const double kT = nu, kS = kT / Le;  // Pr = 1
  const double gbS = RaS * nu * kS / (H * H * H);
  return {{kT, R * gbS, 0.0, 1.0}, {kS, -gbS, 0.0, 1.0}};
}

void salt_fingers(Device d) {
  constexpr int H = 32;
  constexpr double nu = 0.1, Le = 4.0, R = 2.0;
  const double theory = kRaC / (1 - R / Le);  // Ra_S - Ra_T = Ra_c, Ra_T = R Ra_S / Le
  const double ra_c = onset(3100, 3700, [&](double RaS) {
    return growth_rate(d, H, nu, finger_layer(RaS, Le, H, nu), 80000);
  });
  std::printf("Salt-finger onset (T + S, Le=4, density ratio 2), H=%d on %s: Ra_S,c = %.1f "
              "(theory %.1f)\n",
              H, lattiflow::to_string(d).c_str(), ra_c, theory);
  check(std::abs(ra_c / theory - 1) < 2e-2, "|Ra_S,c / theory - 1| = %.2e (< 2e-2)",
        std::abs(ra_c / theory - 1));
  // Same stratification with equal diffusivities: no double diffusion, stable.
  // The mode decays fast (1e-5 to 1e-13 in 10000 steps) and then sits at the
  // round-off floor, so fit over steps 2000-4000, while it is still decaying.
  const double s_equal = growth_rate(d, H, nu, finger_layer(3700, 1.0, H, nu), 8000);
  check(s_equal < 0, "equal diffusivities at Ra_S = 3700: growth rate %.2e (< 0, stable)",
        s_equal);
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  const Device fast = lattiflow::gpu_available() ? Device::GPU : Device::CPU;

  heated_cavity(1e3, 1.118, 32, Device::CPU, Precision::Double);
  const bool single = lattiflow::single_precision_available();
  if (single) heated_cavity(1e3, 1.118, 32, fast, Precision::Single);
  heated_cavity(1e4, 2.243, 64, fast, Precision::Double);
  if (single) heated_cavity(1e4, 2.243, 64, fast, Precision::Single);
  heated_cavity(1e5, 4.519, 64, fast, Precision::Double);
  rayleigh_benard(fast);
  salt_fingers(fast);

  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

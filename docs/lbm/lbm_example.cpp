// LBM fundamentals from C++ (docs/lbm-guide.md, "Usage"): a 2D Taylor-Green
// vortex on a periodic 64 x 64 D2Q9 grid. The decay rate of the vortex gives
// the viscosity, which must be nu = cs^2 (tau - 1/2), not cs^2 tau.
//
//   bash docs/lbm/build_cpp.sh build/release     # compile against a build
//   ./build/release/lbm_example
#include <cmath>
#include <cstdio>
#include <vector>

#include <lattiflow/lattiflow.hpp>

int main(int argc, char* argv[]) {
  lattiflow::ScopeGuard kokkos(argc, argv);  // starts and stops Kokkos (GPU / OpenMP)
  const int N = 64;
  const double U = 0.01, pi = std::acos(-1.0), k = 2 * pi / N;
  for (double tau : {0.6, 0.8, 1.0}) {
    lattiflow::Config cfg;            // lattice D2Q9, double precision by default
    cfg.nx = N;
    cfg.ny = N;
    cfg.tau = tau;
    auto sim = lattiflow::make_solver(cfg);

    // Initial state: rho and u in C order, u as (dim, nx, ny).
    std::vector<double> rho(N * N), u(2 * N * N), pattern(N * N);
    for (int x = 0; x < N; ++x)
      for (int y = 0; y < N; ++y) {
        const int c = x * N + y;
        pattern[c] = -std::cos(k * x) * std::sin(k * y);
        u[c] = U * pattern[c];
        u[N * N + c] = U * std::sin(k * x) * std::cos(k * y);
        rho[c] = 1 - 0.75 * U * U * (std::cos(2 * k * x) + std::cos(2 * k * y));
      }
    sim->set_fields(rho, u);

    // Amplitude of the vortex after t_end steps -> decay rate -> viscosity.
    const double nu = sim->viscosity();  // (tau - 1/2) / 3
    const int t_end = int(std::lround(1 / (2 * nu * k * k)));
    sim->run(t_end);
    const std::vector<double> v = sim->velocity();
    double num = 0, den = 0;
    for (int c = 0; c < N * N; ++c) {
      num += v[c] * pattern[c];
      den += pattern[c] * pattern[c];
    }
    const double amp = num / den / U;
    const double nu_measured = -std::log(amp) / (2 * k * k * t_end);
    std::printf("tau = %.1f  steps = %5d  nu measured = %.6f  cs^2 (tau - 1/2) = %.6f  cs^2 tau = %.4f\n",
                tau, t_end, nu_measured, nu, tau / 3);
  }
  return 0;
}

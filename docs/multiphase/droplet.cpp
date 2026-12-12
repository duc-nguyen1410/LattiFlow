// Two-phase flow from C++ (docs/multiphase-guide.md, "Usage"): a static 2D
// drop at density ratio 1000 on a periodic 128 x 128 D2Q9 grid. Prints the
// pressure jump against the Laplace law sigma / R, the largest spurious
// velocity and the drift of the phase mass sum(phi).
//
//   bash docs/multiphase/build_cpp.sh build/release     # compile against a build
//   ./build/release/multiphase_droplet
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include <lattiflow/lattiflow.hpp>

int main(int argc, char* argv[]) {
  lattiflow::ScopeGuard kokkos(argc, argv);  // starts and stops Kokkos (GPU / OpenMP)
  const int N = 128;
  const double R = 20, W = 4, sigma = 1e-3;

  lattiflow::Config cfg;  // D2Q9, double precision, BGK
  cfg.nx = N;
  cfg.ny = N;
  auto sim = lattiflow::make_solver(cfg);

  lattiflow::PhaseField pf;
  pf.rho_light = 1.0;  // phi = 0
  pf.rho_heavy = 1000.0;  // phi = 1
  pf.nu_light = pf.nu_heavy = 0.1;
  pf.sigma = sigma;
  pf.width = W;
  pf.mobility = 0.02;
  sim->add_phase_field(pf);

  // phi in C order (x slowest): a heavy drop of radius R in the centre.
  std::vector<double> phi(N * N), r(N * N);
  for (int x = 0; x < N; ++x)
    for (int y = 0; y < N; ++y) {
      const int c = x * N + y;
      r[c] = std::hypot(x + 0.5 - N / 2.0, y + 0.5 - N / 2.0);
      phi[c] = 0.5 - 0.5 * std::tanh(2 * (r[c] - R) / W);
    }
  sim->set_phase(phi);  // fluid at rest, p = 0
  double mass0 = 0;
  for (double v : sim->phase()) mass0 += v;

  sim->run(20000);

  const std::vector<double> p = sim->pressure(), u = sim->velocity(), ph = sim->phase();
  double pin = 0, pout = 0, umax = 0, mass = 0;
  int nin = 0, nout = 0;
  for (int c = 0; c < N * N; ++c) {
    if (r[c] < R - 2 * W) pin += p[c], ++nin;
    if (r[c] > R + 2 * W) pout += p[c], ++nout;
    umax = std::max(umax, std::hypot(u[c], u[N * N + c]));  // u is (dim, nx, ny)
    mass += ph[c];
  }
  const double dp = pin / nin - pout / nout;
  std::printf("dp = %.4e  sigma/R = %.4e  error %+.2f %%  max|u| = %.1e  mass drift = %.1e\n", dp,
              sigma / R, 100 * (dp / (sigma / R) - 1), umax, mass / mass0 - 1);
  return 0;
}

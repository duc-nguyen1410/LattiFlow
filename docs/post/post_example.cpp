// Post-processing from C++ (docs/post-guide.md, "Usage from C++"): a 3D
// Taylor-Green vortex at Re = 200 on 48^3 cells, then
//   1. derived fields (vorticity, Q, lambda2, strain rate by two methods),
//   2. reductions (integrate, mean, max with its cell, a box region),
//   3. the energy budget: -dE/dt against the integral of the dissipation,
//   4. time averages and the Reynolds stresses over one interval,
//   5. a VTK file with extra derived fields.
// Each line prints a number and the value it should match.
//
//   bash docs/post/build_cpp.sh build/release   # compile against a build
//   ./build/release/post_example
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include <lattiflow/lattiflow.hpp>
#include <lattiflow/vtk.hpp>

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  const int N = 48;
  const double U = 0.04, Re = 200, L = N / (2 * M_PI), nu = U * L / Re;

  lattiflow::Config cfg;
  cfg.lattice = lattiflow::Lattice::D3Q19;
  cfg.nx = cfg.ny = cfg.nz = N;
  cfg.tau = 3 * nu + 0.5;
  auto sim = lattiflow::make_solver(cfg);

  // Taylor-Green initial state with its pressure, C order (x, y, z)
  const std::size_t n = sim->num_cells();
  std::vector<double> rho(n), u(3 * n, 0.0);
  for (int x = 0; x < N; ++x)
    for (int y = 0; y < N; ++y)
      for (int z = 0; z < N; ++z) {
        const std::size_t s = (std::size_t(x) * N + y) * N + z;
        const double X = x / L, Y = y / L, Z = z / L;
        u[s] = U * std::sin(X) * std::cos(Y) * std::cos(Z);
        u[n + s] = -U * std::cos(X) * std::sin(Y) * std::cos(Z);
        rho[s] = 1 + 3 * U * U / 16 * (std::cos(2 * X) + std::cos(2 * Y)) * (std::cos(2 * Z) + 2);
      }
  sim->set_fields(rho, u);

  // 1. Derived fields. At t = 0: vorticity_z = -2 U/L cos x cos y cos z ... and the
  //    strain rate S_xx = (U/L) cos x cos y cos z, so max S_xx = U / L.
  const lattiflow::FieldData S = sim->derived("strain_rate");        // (3, 3, N, N, N)
  const lattiflow::FieldData Q = sim->q_criterion();                 // (N, N, N)
  const lattiflow::FieldData l2 = sim->derived("lambda2");
  double smax = 0;
  for (std::size_t s = 0; s < n; ++s) smax = std::max(smax, S.values[s]);
  std::printf("max S_xx = %.6e   (U/L sin(k)/k = %.6e, the central-difference value)\n", smax,
              U / L * std::sin(1 / L) * L);
  std::size_t agree = 0;
  for (std::size_t s = 0; s < n; ++s) agree += (Q.values[s] > 0) == (l2.values[s] < 0);
  std::printf("Q > 0 and lambda2 < 0 mark the same cells: %.2f%%\n", 100.0 * agree / n);

  // 2. Reductions: the kinetic energy, a mean, the largest |omega| and its cell,
  //    and the mean of rho over a box (lo <= x < hi).
  const double E0 = sim->kinetic_energy();
  std::printf("kinetic energy = %.6e   (U^2 N^3 / 8 = %.6e)\n", E0, U * U * n / 8.0);
  const std::vector<double> wmax = sim->reduce("max", "vorticity");  // value, x, y, z
  std::printf("max |omega| = %.6e at cell (%g, %g, %g)\n", wmax[0], wmax[1], wmax[2], wmax[3]);
  lattiflow::ReduceOptions box;
  box.lo = {0, 0, 0};
  box.hi = {N / 2, N, N};
  std::printf("mean rho over the half box x < N/2 = %.12f\n", sim->reduce("mean", "density", box)[0]);

  // 3. Energy budget at t = 2 L/U: -dE/dt (centred difference) vs int 2 nu S:S
  const int T = int(std::lround(2 * L / U));
  sim->run(T - 1);
  const double Ea = sim->kinetic_energy();
  sim->run(1);
  const double eps = sim->reduce("integrate", "dissipation")[0];
  lattiflow::PostOptions moments{1.0, "moments"};
  const lattiflow::FieldData Sm = sim->derived("strain_rate", {}, moments);
  sim->run(1);
  const double Eb = sim->kinetic_energy();
  std::printf("t = 2 L/U: -dE/dt = %.6e, int eps = %.6e (ratio %.4f; -> 1 as N grows)\n",
              -(Eb - Ea) / 2, eps, -(Eb - Ea) / 2 / eps);
  double eps_m = 0;  // 2 nu S:S with S from the non-equilibrium moments
  for (double v : Sm.values) eps_m += 2 * nu * v * v;
  std::printf("int eps with S from moments = %.6e (ratio to -dE/dt %.4f)\n", eps_m,
              -(Eb - Ea) / 2 / eps_m);

  // 4. Time averages over 200 steps, sampled every 4 steps
  sim->start_averaging({"velocity"}, 4);
  sim->run(200);
  const lattiflow::FieldData avg = sim->time_average("velocity");    // (3, N, N, N)
  const lattiflow::FieldData rs = sim->reynolds_stress();            // (3, 3, N, N, N)
  double rs_max = 0;
  for (std::size_t s = 0; s < n; ++s) rs_max = std::max(rs_max, rs.values[s]);
  std::printf("%lld samples; max <u'u'> = %.3e (the decay of u over the window)\n",
              sim->averaging_samples(), rs_max);
  std::printf("time_average has %zu values (3 x N^3 = %zu)\n", avg.values.size(), 3 * n);
  sim->stop_averaging();

  // 5. VTK with extra fields; ParaView reads them as point data
  lattiflow::VtkOptions vo;
  vo.extra = {"vorticity", "q_criterion", "lambda2", "avg:velocity", "reynolds_stress"};
  std::printf("wrote %s\n", lattiflow::write_vtk(*sim, "post_example_tg", vo).c_str());
  return 0;
}

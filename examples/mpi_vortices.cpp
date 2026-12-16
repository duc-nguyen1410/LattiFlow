// lattiflow_mpi: decaying vortices on several processes with MPI, against the exact solution.
//
//   bash scripts/build.sh mpi --no-test
//   mpiexec -n 2 --bind-to none ./build/mpi/lattiflow_mpi --device cpu --kokkos-num-threads=4
//
// The flow is the two-dimensional Taylor-Green vortex in a periodic box of side L,
//   u =  U sin(kx) cos(ky) exp(-2 nu k^2 t),   v = -U cos(kx) sin(ky) exp(-2 nu k^2 t),
// with k = 2 pi / L, an exact solution of the Navier-Stokes equations. The input is the
// Reynolds number Re = U L / nu. The run ends at t = --time, in L / U.
//
// Lattiflow cuts the grid into slabs along x, one per process, and exchanges the cells at the
// cuts after every time step. The program is written as for one process: every process makes
// the same calls with the arrays of the whole grid. Only three things are new: MPI_Init and
// MPI_Finalize, cfg.mpi_comm, and printing from process 0 only.
//
// Prints the largest error of the velocity against the exact solution. It is the same on any
// number of processes. With --vtk PREFIX, process 0 writes the final fields for ParaView.
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "lattiflow/vtk.hpp"

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);  // before Kokkos
  int N = 256;
  double Re = 100.0, time = 1.0;
  std::string vtk;
  lattiflow::Config cfg;
  for (int i = 1; i + 1 < argc; ++i) {
    const std::string a = argv[i], value = argv[i + 1];
    if (a == "--cells") N = std::stoi(value);
    if (a == "--reynolds") Re = std::stod(value);
    if (a == "--time") time = std::stod(value);
    if (a == "--device") cfg.device = lattiflow::parse_device(value);
    if (a == "--vtk") vtk = value;
  }
  {
    lattiflow::ScopeGuard kokkos(argc, argv);
    MPI_Comm comm = MPI_COMM_WORLD;
    const double U = 0.02;          // largest speed in cells per step: slow against sound
    const double nu = U * N / Re;   // viscosity in lattice units
    cfg.lattice = lattiflow::Lattice::D2Q9;
    cfg.nx = cfg.ny = N;
    cfg.tau = 0.5 + 3.0 * nu;
    cfg.mpi_comm = &comm;           // this line distributes the grid
    auto sim = lattiflow::make_solver(cfg);
    const bool print = sim->mpi_rank() == 0;

    // The exact velocity on the whole grid, (u, v) one after the other, index x * N + y.
    const double k = 2.0 * M_PI / N;
    const auto exact = [&](double t) {
      std::vector<double> u(2 * std::size_t(N) * N);
      const double size = U * std::exp(-2.0 * nu * k * k * t);
      for (int x = 0; x < N; ++x)
        for (int y = 0; y < N; ++y) {
          const std::size_t cell = std::size_t(x) * N + y;
          u[cell] = size * std::sin(k * x) * std::cos(k * y);
          u[cell + std::size_t(N) * N] = -size * std::cos(k * x) * std::sin(k * y);
        }
      return u;
    };
    // The density carries the pressure, rho = 1 + 3 p with p = U^2 (cos 2kx + cos 2ky) / 4;
    // a uniform density would start sound waves.
    std::vector<double> rho(std::size_t(N) * N);
    for (int x = 0; x < N; ++x)
      for (int y = 0; y < N; ++y)
        rho[std::size_t(x) * N + y] =
            1.0 + 0.75 * U * U * (std::cos(2.0 * k * x) + std::cos(2.0 * k * y));
    sim->set_fields(rho, exact(0.0));

    const int steps = int(std::lround(time * N / U));
    if (print)
      std::printf("Re = %g, %d x %d cells on %d process(es), %s, %d steps\n", Re, N, N,
                  sim->mpi_size(), lattiflow::to_string(sim->config().device).c_str(), steps);
    for (int part = 1; part <= 5; ++part) {
      sim->run(steps * part / 5 - int(sim->time_step()));
      if (print) std::printf("step %lld/%d  %.0f MLUPS\n", sim->time_step(), steps, sim->last_mlups());
    }

    // velocity() collects the whole field on every process: all of them must call it.
    const std::vector<double> u = sim->velocity(), ue = exact(double(steps));
    double error = 0.0;
    for (std::size_t i = 0; i < u.size(); ++i) error = std::max(error, std::abs(u[i] - ue[i]));
    const double left = std::exp(-2.0 * nu * k * k * steps);
    if (print)
      std::printf("speed left %.4f U, largest error against the exact solution %.6e of it\n", left,
                  error / (U * left));
    if (!vtk.empty()) lattiflow::write_vtk(*sim, vtk);  // all processes call it, process 0 writes
  }  // the solver and Kokkos end here, before MPI
  MPI_Finalize();
  return 0;
}

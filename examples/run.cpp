// lattiflow_run: run a periodic shear-wave simulation and report speed (MLUPS).
//
//   lattiflow_run --lattice D2Q9 --device gpu --nx 2048 --ny 2048 --steps 1000
//   lattiflow_run --dim 3 --device gpu --size 256   (D3Q19)
//   lattiflow_run --lattice D3Q27 --device cpu --size 128 --steps 100
//
// Kokkos options (e.g. --kokkos-num-threads=16) are passed through.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "lattiflow/lattiflow.hpp"

namespace {

void usage() {
  std::cout << "usage: lattiflow_run [options]\n"
               "  --dim 2|3              2 -> D2Q9, 3 -> D3Q19   (default 2)\n"
               "  --lattice D2Q9|D3Q19|D3Q27  velocity set (overrides --dim)\n"
               "  --device auto|cpu|gpu  where to run            (default auto)\n"
               "  --precision double|single                      (default double)\n"
               "  --size N               nx = ny (= nz in 3D) = N\n"
               "  --nx N --ny N --nz N   grid size               (default 1024x1024, 3D nz=nx)\n"
               "  --tau T                relaxation time > 0.5   (default 0.6)\n"
               "  --steps S              time steps              (default 1000)\n"
               "  --walls                add no-slip walls at y = 0, ny-1 and a small body\n"
               "                         force (benchmarks the boundary-aware kernel)\n";
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::Config cfg;
  cfg.lattice = lattiflow::Lattice::D2Q9;
  cfg.nx = cfg.ny = 1024;
  cfg.nz = -1;  // "not given"
  int steps = 1000;
  bool walls = false;

  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto value = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument("missing value after " + a);
        return argv[++i];
      };
      if (a == "-h" || a == "--help") {
        usage();
        return 0;
      } else if (a == "--dim") {
        const std::string d = value();
        if (d != "2" && d != "3") throw std::invalid_argument("--dim must be 2 or 3");
        cfg.lattice = d == "3" ? lattiflow::Lattice::D3Q19 : lattiflow::Lattice::D2Q9;
      } else if (a == "--lattice") {
        cfg.lattice = lattiflow::parse_lattice(value());
      } else if (a == "--device") {
        cfg.device = lattiflow::parse_device(value());
      } else if (a == "--precision") {
        cfg.precision = lattiflow::parse_precision(value());
      } else if (a == "--size") {
        cfg.nx = cfg.ny = cfg.nz = std::stoi(value());
      } else if (a == "--nx") {
        cfg.nx = std::stoi(value());
      } else if (a == "--ny") {
        cfg.ny = std::stoi(value());
      } else if (a == "--nz") {
        cfg.nz = std::stoi(value());
      } else if (a == "--tau") {
        cfg.tau = std::stod(value());
      } else if (a == "--steps") {
        steps = std::stoi(value());
      } else if (a == "--walls") {
        walls = true;
      } else if (a.rfind("--kokkos", 0) != 0) {
        throw std::invalid_argument("unknown option " + a + " (see --help)");
      }
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 2;
  }
  if (cfg.nz < 1) cfg.nz = (cfg.lattice == lattiflow::Lattice::D2Q9) ? 1 : cfg.nx;

  lattiflow::ScopeGuard kokkos(argc, argv);
  try {
    auto sim = lattiflow::make_solver(cfg);
    const auto [nx, ny, nz] = sim->shape();
    std::printf("LattiFlow  lattice %s  on %s (%s), %s precision\n",
                lattiflow::to_string(sim->config().lattice).c_str(),
                lattiflow::to_string(sim->config().device).c_str(), sim->backend().c_str(),
                lattiflow::to_string(sim->config().precision).c_str());
    std::printf("grid   %d x %d x %d = %lld cells, %.2f GiB, tau %.3f (nu %.4f)\n", nx, ny, nz,
                sim->num_cells(), sim->memory_bytes() / 1073741824.0, cfg.tau, sim->viscosity());

    // Shear wave ux = U sin(2 pi y / ny): smooth, periodic, decays viscously.
    const double U = 0.05, k = 2.0 * M_PI / ny;
    const std::size_t n = std::size_t(sim->num_cells());
    std::vector<double> rho(n, 1.0), u(n * sim->dim(), 0.0);
    for (int x = 0; x < nx; ++x)
      for (int y = 0; y < ny; ++y)
        for (int z = 0; z < nz; ++z) u[(std::size_t(x) * ny + y) * nz + z] = U * std::sin(k * y);
    sim->set_fields(rho, u);
    if (walls) {
      const auto wall = sim->add_boundary({lattiflow::BoundaryType::Wall});
      std::vector<lattiflow::CellId> ids(n, lattiflow::kFluid);
      for (int x = 0; x < nx; ++x)
        for (int z = 0; z < nz; ++z)
          ids[(std::size_t(x) * ny + 0) * nz + z] = ids[(std::size_t(x) * ny + ny - 1) * nz + z] =
              wall;
      sim->set_geometry(ids);
      sim->set_body_force(1e-7, 0.0, 0.0);
      std::printf("walls  at y = 0 and y = %d, body force 1e-7 (boundary-aware kernel)\n", ny - 1);
    }

    const double mass0 = sim->total_mass();
    sim->run(std::min(steps, 10));  // warm-up (first launch compiles/loads kernels)
    sim->run(steps);

    // Amplitude check against the analytic decay U exp(-nu k^2 t).
    const auto uf = sim->velocity();
    double num = 0, den = 0;
    for (int x = 0; x < nx; ++x)
      for (int y = 0; y < ny; ++y)
        for (int z = 0; z < nz; ++z) {
          const double s = std::sin(k * y);
          num += uf[(std::size_t(x) * ny + y) * nz + z] * s;
          den += s * s;
        }
    const double amp = num / den;
    const double amp_exact = U * std::exp(-sim->viscosity() * k * k * sim->time_step());

    std::printf("ran    %d steps in %.3f s  ->  %.1f MLUPS\n", steps, sim->last_run_seconds(),
                sim->last_mlups());
    if (walls)
      std::printf("check  mass drift %.2e\n", std::abs(sim->total_mass() - mass0) / mass0);
    else
      std::printf("check  mass drift %.2e, shear-wave amplitude error %.2e\n",
                  std::abs(sim->total_mass() - mass0) / mass0,
                  std::abs(amp - amp_exact) / amp_exact);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}

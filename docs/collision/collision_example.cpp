// The collision choices from C++ (docs/collision-guide.md, "Usage"):
// a body-force channel (half-way bounce-back walls) run with BGK, TRT, MRT,
// TRT + Smagorinsky LES and HRR; prints the error against the exact parabola.
//
//   bash docs/collision/build_cpp.sh build/release   # compile against a build
//   ./build/release/collision_example
#include <cmath>
#include <cstdio>
#include <vector>

#include <lattiflow/lattiflow.hpp>

double channel(lattiflow::Config cfg) {
  const int H = cfg.ny - 2;                    // fluid cells between the walls
  auto sim = lattiflow::make_solver(cfg);
  auto wall = sim->add_boundary({lattiflow::BoundaryType::Wall});
  std::vector<lattiflow::CellId> ids(sim->num_cells(), lattiflow::kFluid);
  for (int x = 0; x < cfg.nx; ++x) ids[x * cfg.ny] = ids[x * cfg.ny + cfg.ny - 1] = wall;
  sim->set_geometry(ids);
  const double G = 1e-6, nu = sim->viscosity();
  sim->set_body_force(G, 0.0);
  sim->run(int(6.0 * H * H / nu));
  const std::vector<double> u = sim->velocity();  // (dim, nx, ny), C order: ux(0, y) = u[y]
  const double umax = G / (8 * nu) * H * H;
  double err = 0;
  for (int y = 1; y <= H; ++y) {                   // wall planes at y = 0.5 and H + 0.5
    const double yw = y - 0.5, exact = G / (2 * nu) * yw * (H - yw);
    err = std::fmax(err, std::abs(u[y] - exact) / umax);
  }
  return err;  // max |u - u_exact| / u_max
}

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);

  lattiflow::Config cfg;
  cfg.lattice = lattiflow::Lattice::D2Q9;
  cfg.device = lattiflow::Device::CPU;  // or GPU / Auto
  cfg.nx = 2;
  cfg.ny = 18;
  cfg.tau = 1.5;

  // 1. BGK (the default)
  cfg.collision = lattiflow::Collision::BGK;
  std::printf("BGK        : error %.2e\n", channel(cfg));

  // 2. TRT, walls exactly half-way for any tau
  cfg.collision = lattiflow::Collision::TRT;
  cfg.trt_lambda = 3.0 / 16.0;
  std::printf("TRT 3/16   : error %.2e\n", channel(cfg));

  // 3. MRT (D2Q9 and D3Q19 only); odd moments use trt_lambda too
  cfg.collision = lattiflow::Collision::MRT;
  std::printf("MRT        : error %.2e\n", channel(cfg));

  // 4. TRT + Smagorinsky LES (Cs = 0.15; 0 = off)
  cfg.collision = lattiflow::Collision::TRT;
  cfg.smagorinsky = 0.15;
  std::printf("TRT + LES  : error %.2e (the eddy viscosity changes the profile)\n", channel(cfg));

  // 5. HRR (hybrid recursive regularized BGK), sigma = 0.995; no LES
  cfg.collision = lattiflow::Collision::HRR;
  cfg.smagorinsky = 0.0;
  cfg.hrr_sigma = 0.995;
  std::printf("HRR        : error %.2e\n", channel(cfg));
  return 0;
}

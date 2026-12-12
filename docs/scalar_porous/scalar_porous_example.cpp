// Scalars, buoyancy and porous zones from C++ (docs/scalar-porous-guide.md,
// "Usage"). Two short runs:
//   1. Rayleigh-Benard convection at Ra = 1e4, Pr = 0.71 (one buoyant scalar);
//   2. a Brinkman channel (porous zone filling a channel) vs the exact profile.
//
//   bash docs/scalar_porous/build_cpp.sh build/release   # compile against a build
//   ./build/release/scalar_porous_example
#include <cmath>
#include <cstdio>
#include <vector>

#include <lattiflow/lattiflow.hpp>

using lattiflow::Boundary, lattiflow::BoundaryType, lattiflow::CellId, lattiflow::ScalarBC;

// A no-slip wall holding scalar 0 at `value`.
Boundary wall_at(double value) {
  Boundary b{BoundaryType::Wall};
  b.scalar_bc[0] = ScalarBC::Value;
  b.scalar_value[0] = value;
  return b;
}

void rayleigh_benard() {
  const double Ra = 1e4, Pr = 0.71, U = 0.1;   // U = sqrt(g beta dT H), free-fall velocity
  const int H = 32, nx = 2 * H, ny = H + 2;
  const double nu = U * H * std::sqrt(Pr / Ra), kappa = nu / Pr;

  lattiflow::Config cfg;
  cfg.lattice = lattiflow::Lattice::D2Q9;      // the scalar uses D2Q5
  cfg.nx = nx;
  cfg.ny = ny;
  cfg.tau = 3 * nu + 0.5;
  auto sim = lattiflow::make_solver(cfg);
  const CellId hot = sim->add_boundary(wall_at(1.0)), cold = sim->add_boundary(wall_at(0.0));
  std::vector<CellId> ids(sim->num_cells(), lattiflow::kFluid);
  for (int x = 0; x < nx; ++x) {
    ids[x * ny] = hot;                         // index (x * ny + y) in 2D
    ids[x * ny + ny - 1] = cold;
  }
  sim->set_geometry(ids);
  const int T = sim->add_scalar(kappa);
  sim->set_buoyancy(T, 1.0, 0.5);              // beta = 1 (dT = 1), reference 0.5
  sim->set_gravity(0.0, -U * U / H);           // g beta dT = U^2 / H
  std::vector<double> c(sim->num_cells());
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y) {
      const double z = std::fmin(std::fmax((y - 0.5) / H, 0.0), 1.0);
      c[x * ny + y] = 1 - z + 1e-3 * std::sin(2 * M_PI * x / nx) * std::sin(M_PI * z);
    }
  sim->set_scalar(c, T);
  sim->run(int(60 * H / U));
  const lattiflow::Nusselt n = sim->nusselt(T, 1);
  std::printf("Rayleigh-Benard Ra = %.0f, Pr = %.2f: Nu (wall) = %.3f, Nu (volume) = %.3f\n",
              n.rayleigh, n.prandtl, n.wall, n.volume);
}

void brinkman_channel() {
  const int H = 32, ny = H + 2;
  const double eps = 0.6, K = 0.01 * H * H, G = 1e-5;   // Da = K / H^2 = 0.01
  lattiflow::Config cfg;
  cfg.lattice = lattiflow::Lattice::D2Q9;
  cfg.nx = 4;
  cfg.ny = ny;
  cfg.tau = 0.8;
  cfg.collision = lattiflow::Collision::TRT;   // Lambda = 3/16: walls exact for any tau
  auto sim = lattiflow::make_solver(cfg);
  const CellId wall = sim->add_boundary({BoundaryType::Wall});
  const CellId bed = sim->add_porous({eps, K, 0.0});   // porosity, permeability, F_eps (0: Darcy-Brinkman)
  std::vector<CellId> ids(sim->num_cells(), bed);
  for (int x = 0; x < cfg.nx; ++x) ids[x * ny] = ids[x * ny + ny - 1] = wall;
  sim->set_geometry(ids);
  sim->set_body_force(G, 0.0);
  const double nu = sim->viscosity();
  sim->run(int(8 * K / eps / nu) + 2000);
  const std::vector<double> u = sim->velocity();     // (dim, nx, ny): ux(0, y) = u[y]
  const double r = std::sqrt(eps / K), ud = G * K / nu;
  double err = 0;
  for (int y = 1; y <= H; ++y) {
    const double yw = y - 0.5;                       // wall planes half-way
    const double exact = ud * (1 - std::cosh(r * (yw - H / 2.0)) / std::cosh(r * H / 2.0));
    err = std::fmax(err, std::abs(u[y] - exact) / ud);
  }
  std::printf("Brinkman channel Da = 0.01, eps = 0.6: max |u - exact| / (G K / nu) = %.2e\n", err);
}

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  rayleigh_benard();
  brinkman_channel();
  return 0;
}

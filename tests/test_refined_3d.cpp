// Validation of the block-refined solver in 3D (D3Q19 and D3Q27).
//
//  1. No refinement: identical to the regular solver.
//  2. Couette flow (exact linear profile) with level interfaces normal to y
//     (along the shear), x (across the flow) and z (along flow and shear).
//  3. Poiseuille flow driven by a body force through the same interfaces:
//     exercises the third-order non-equilibrium transfer, which differs
//     between D3Q19 and D3Q27.
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"
#include "precisions.hpp"

#include "worst.hpp"

namespace {

using lattiflow::BoundaryType, lattiflow::CellId, lattiflow::Device, lattiflow::Lattice, lattiflow::Precision;

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[200];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

// Channel 32 x 32 x 32 (level 0): walls in the bottom and top y rows (wall
// planes at y = 1 and 31, H = 30), periodic in x and z, flow along x.
constexpr int N = 32;
constexpr double H = N - 2.0;

lattiflow::Config config(Lattice l, Device d, Precision p, double tau) {
  lattiflow::Config c;
  c.lattice = l;
  c.device = d;
  c.precision = p;
  c.nx = c.ny = c.nz = N;
  c.tau = tau;
  return c;
}

lattiflow::Refinement box(std::array<double, 3> lo, std::array<double, 3> hi) {
  lattiflow::Refinement r;
  if (lo != hi) r.boxes.push_back({lo, hi, 1});
  return r;
}

std::unique_ptr<lattiflow::RefinedSolver> channel(Lattice l, Device d, Precision p, double tau,
                                                  const lattiflow::Refinement& r, double lid,
                                                  double force) {
  auto sim = lattiflow::make_refined_solver(config(l, d, p, tau));
  const CellId wall = sim->add_boundary({BoundaryType::Wall});
  const CellId top = sim->add_boundary({BoundaryType::Wall, {lid, 0.0, 0.0}});
  sim->build(
      [=](std::size_t n, const double*, const double* y, const double*, CellId* ids) {
        for (std::size_t k = 0; k < n; ++k) ids[k] = y[k] < 1.0 ? wall : y[k] > N - 1.0 ? top : 0;
      },
      r);
  sim->set_body_force(force, 0.0, 0.0);
  return sim;
}

// max |u_x - exact(y)| over all fluid cells, each at its own level
template <class Exact>
double max_error(const lattiflow::RefinedSolver& sim, Exact&& exact) {
  double e = 0;
  for (int M = 0; M < sim.num_levels(); ++M) {
    const int n = N << M, s = 1 << M;
    const auto u = sim.velocity(M);  // (3, n, n, n), u_x first
    const auto lev = sim.level_map(M);
    for (int x = 0; x < n; ++x)
      for (int y = s; y < n - s; ++y)
        for (int z = 0; z < n; ++z) {
          const std::size_t k = (std::size_t(x) * n + y) * n + z;
          if (lev[k] == M) e = worst(e, std::abs(u[k] - exact((y + 0.5) / s - 1.0)));
        }
  }
  return e;
}

const struct Layout {
  const char* what;
  std::array<double, 3> lo, hi;
} kLayouts[] = {
    {"uniform", {0, 0, 0}, {0, 0, 0}},
    {"interface normal to y (along the shear)", {0, 0, 0}, {N, 16, N}},
    {"interface normal to x (across the flow)", {0, 0, 0}, {16, N, N}},
    {"interface normal to z", {0, 0, 0}, {N, N, 16}},
};

// ---------------------------------------------------------------------------
void matches_regular_solver(Lattice l, Device d, Precision p) {
  constexpr double F = 1e-6;
  auto ref = channel(l, d, p, 0.8, box({0, 0, 0}, {0, 0, 0}), 0.0, F);
  auto reg = lattiflow::make_solver(config(l, d, p, 0.8));
  const CellId w = reg->add_boundary({BoundaryType::Wall});
  std::vector<CellId> ids(reg->num_cells(), lattiflow::kFluid);
  for (int x = 0; x < N; ++x)
    for (int z = 0; z < N; ++z) ids[(x * N + 0) * N + z] = ids[(x * N + N - 1) * N + z] = w;
  reg->set_geometry(ids);
  reg->set_body_force(F, 0.0, 0.0);
  ref->run(200);
  reg->run(200);
  const auto a = ref->velocity(0), b = reg->velocity();
  double diff = 0, umax = 0;
  for (std::size_t k = 0; k < a.size(); ++k) {
    diff = worst(diff, std::abs(a[k] - b[k]));
    umax = worst(umax, std::abs(b[k]));
  }
  std::printf("%s, no refinement vs regular solver (%s on %s)\n", lattiflow::to_string(l).c_str(),
              lattiflow::to_string(p).c_str(), lattiflow::to_string(d).c_str());
  check(diff / umax < (p == Precision::Double ? 1e-12 : 1e-5),
        "max |u_refined - u_regular| / u_max = %.2e", diff / umax);
}

void couette(Lattice l, Device d) {
  constexpr double U = 0.01, tau = 1.0, nu = (tau - 0.5) / 3;
  for (const auto& c : kLayouts) {
    if (c.lo == c.hi) continue;
    auto sim = channel(l, d, Precision::Double, tau, box(c.lo, c.hi), U, 0.0);
    sim->run(int(1.5 * H * H / nu));
    const double e = max_error(*sim, [](double y) { return U * y / H; }) / U;
    std::printf("%s Couette, %s (%d blocks)\n", lattiflow::to_string(l).c_str(), c.what,
                int(sim->blocks().size()));
    check(e < 2e-5, "max |u - exact| / U = %.2e", e);
  }
}

// layouts: how many of kLayouts to run (the first is the uniform reference).
void poiseuille(Lattice l, Device d, int layouts) {
  constexpr double tau = 0.8, F = 1e-6, nu = (tau - 0.5) / 3, umax = F * H * H / (8 * nu);
  double uniform = 0;
  for (int k = 0; k < layouts; ++k) {
    const Layout& c = kLayouts[k];
    auto sim = channel(l, d, Precision::Double, tau, box(c.lo, c.hi), 0.0, F);
    sim->run(int(2 * H * H / nu));
    const double e =
        max_error(*sim, [&](double y) { return F / (2 * nu) * y * (H - y); }) / umax;
    std::printf("%s Poiseuille, %s\n", lattiflow::to_string(l).c_str(), c.what);
    if (sim->num_levels() == 1) {
      uniform = e;
      check(e < 1e-3, "max error %.2e of u_max", e);
    } else {
      check(e < 3 * uniform, "max error %.2e of u_max (< 3x the uniform grid's)", e);
    }
  }
}

// Scalars in 3D (D3Q7): without refinement identical to the regular solver,
// and steady conduction through an interface normal to y is exactly linear.
lattiflow::Boundary wall_at(double value) {
  lattiflow::Boundary b{BoundaryType::Wall};
  b.scalar_bc[0] = lattiflow::ScalarBC::Value;
  b.scalar_value[0] = value;
  return b;
}

void scalars(Lattice l, Device d) {
  constexpr double F = 1e-5, Dc = 0.2;
  const auto geom = [](CellId hot, CellId cold) {
    return [=](std::size_t n, const double*, const double* y, const double*, CellId* ids) {
      for (std::size_t k = 0; k < n; ++k) ids[k] = y[k] < 1.0 ? hot : y[k] > N - 1.0 ? cold : 0;
    };
  };
  {  // no refinement vs the regular solver
    auto ref = lattiflow::make_refined_solver(config(l, d, Precision::Double, 0.8));
    const CellId hot = ref->add_boundary(wall_at(1.0)), cold = ref->add_boundary(wall_at(0.0));
    ref->build(geom(hot, cold), {});
    ref->add_scalar(Dc);
    ref->set_scalar_uniform(0.5);
    ref->set_body_force(F, 0.0, 0.0);
    auto reg = lattiflow::make_solver(config(l, d, Precision::Double, 0.8));
    const CellId h2 = reg->add_boundary(wall_at(1.0)), c2 = reg->add_boundary(wall_at(0.0));
    std::vector<CellId> ids(reg->num_cells(), lattiflow::kFluid);
    for (int x = 0; x < N; ++x)
      for (int z = 0; z < N; ++z) {
        ids[(x * N + 0) * N + z] = h2;
        ids[(x * N + N - 1) * N + z] = c2;
      }
    reg->set_geometry(ids);
    reg->set_body_force(F, 0.0, 0.0);
    reg->add_scalar(Dc);
    reg->set_scalar_uniform(0.5);
    ref->run(200);
    reg->run(200);
    const auto a = ref->scalar(0), b = reg->scalar();
    double diff = 0;
    for (std::size_t k = 0; k < a.size(); ++k) diff = worst(diff, std::abs(a[k] - b[k]));
    std::printf("%s scalar, no refinement vs regular solver\n", lattiflow::to_string(l).c_str());
    check(diff < 1e-12, "max |C_refined - C_regular| = %.2e", diff);
  }
  {  // conduction through an interface
    auto sim = lattiflow::make_refined_solver(config(l, d, Precision::Double, 0.8));
    const CellId hot = sim->add_boundary(wall_at(1.0)), cold = sim->add_boundary(wall_at(0.0));
    sim->build(geom(hot, cold), box({0, 0, 0}, {N, 16, N}));
    sim->add_scalar(Dc);
    sim->set_scalar_uniform(0.5);
    sim->run(int(1.5 * H * H / Dc));
    double e = 0;
    for (int M = 0; M < sim->num_levels(); ++M) {
      const int n = N << M, s = 1 << M;
      const auto c = sim->scalar(M, 0);
      const auto lev = sim->level_map(M);
      for (int x = 0; x < n; x += 3)
        for (int y = s; y < n - s; ++y)
          for (int z = 0; z < n; z += 3) {
            const std::size_t k = (std::size_t(x) * n + y) * n + z;
            if (lev[k] == M) e = worst(e, std::abs(c[k] - (1.0 - ((y + 0.5) / s - 1.0) / H)));
          }
    }
    std::printf("%s scalar conduction through an interface\n", lattiflow::to_string(l).c_str());
    check(e < 1e-5, "max |C - linear| = %.2e", e);
  }
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::vector<Device> devices{Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);
  for (auto l : {Lattice::D3Q19, Lattice::D3Q27})
    for (auto d : devices)
      for (auto p : precisions()) matches_regular_solver(l, d, p);
  // Full set on D3Q19. D3Q27 shares everything but the third-order transfer,
  // which the forced flow through the interface normal to y exercises.
  couette(Lattice::D3Q19, devices.back());
  poiseuille(Lattice::D3Q19, devices.back(), 4);
  poiseuille(Lattice::D3Q27, devices.back(), 2);
  scalars(Lattice::D3Q19, devices.back());
  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

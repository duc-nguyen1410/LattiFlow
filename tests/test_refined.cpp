// Validation of the block-refined solver (2D, D2Q9).
//
//  1. No refinement: the refined solver must reproduce the regular solver
//     (same physics, different memory layout) to round-off.
//  2. Couette flow (linear profile, which the LBM represents exactly) with
//     interfaces along and across the shear: must stay exact.
//  3. Poiseuille flow, steady: with interfaces along / across the flow and
//     with three levels, the error must stay at the uniform grid's level.
//  4. Start-up Poiseuille flow (time-dependent) vs the series solution:
//     checks the time interpolation between levels.
//  5. Mass: the interface is not exactly conservative; the drift with flow
//     through refined regions is O(Ma^2) and must stay small.
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"

namespace {

using lattiflow::BoundaryType, lattiflow::CellId, lattiflow::Device, lattiflow::Precision;

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[200];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

lattiflow::Config config(Device d, Precision p, int nx, int ny, double tau) {
  lattiflow::Config c;
  c.lattice = lattiflow::Lattice::D2Q9;
  c.device = d;
  c.precision = p;
  c.nx = nx;
  c.ny = ny;
  c.tau = tau;
  return c;
}

lattiflow::Refinement boxes(std::vector<lattiflow::RefineBox> b) {
  lattiflow::Refinement r;
  r.boxes = std::move(b);
  return r;
}

// Channel 64 x 48 (level 0): walls in the bottom and top rows (wall planes at
// y = 1 and y = 47, H = 46), periodic in x. The top wall may move (Couette).
constexpr int NX = 64, NY = 48;
constexpr double H = NY - 2.0;

struct Channel {
  std::unique_ptr<lattiflow::RefinedSolver> sim;
  Channel(Device d, Precision p, double tau, const lattiflow::Refinement& r, double lid = 0.0,
          double force = 0.0) {
    sim = lattiflow::make_refined_solver(config(d, p, NX, NY, tau));
    const CellId wall = sim->add_boundary({BoundaryType::Wall});
    const CellId top = sim->add_boundary({BoundaryType::Wall, {lid, 0.0, 0.0}});
    sim->build(
        [=](std::size_t n, const double*, const double* y, const double*, CellId* ids) {
          for (std::size_t k = 0; k < n; ++k) ids[k] = y[k] < 1.0 ? wall : y[k] > NY - 1.0 ? top : 0;
        },
        r);
    sim->set_body_force(force, 0.0);
  }
  // max |u_x - exact(y)| over every fluid cell, each at its own level
  template <class Exact>
  double max_error(Exact&& exact) const {
    double e = 0;
    for (int M = 0; M < sim->num_levels(); ++M) {
      const int nx = NX << M, ny = NY << M, s = 1 << M;
      const auto u = sim->velocity(M);
      const auto lev = sim->level_map(M);
      for (int x = 0; x < nx; ++x)
        for (int y = s; y < ny - s; ++y)
          if (lev[x * ny + y] == M)
            e = std::max(e, std::abs(u[x * ny + y] - exact((y + 0.5) / s - 1.0)));
    }
    return e;
  }
};

// ---------------------------------------------------------------------------
// 1. Without refinement the two solvers agree
// ---------------------------------------------------------------------------
void matches_regular_solver(Device d, Precision p) {
  constexpr double F = 1e-6;
  Channel ref(d, p, 0.8, {}, 0.0, F);
  auto reg = lattiflow::make_solver(config(d, p, NX, NY, 0.8));
  const CellId w = reg->add_boundary({BoundaryType::Wall});
  std::vector<CellId> ids(reg->num_cells(), lattiflow::kFluid);
  for (int x = 0; x < NX; ++x) ids[x * NY] = ids[x * NY + NY - 1] = w;
  reg->set_geometry(ids);
  reg->set_body_force(F, 0.0);
  ref.sim->run(500);
  reg->run(500);
  const auto a = ref.sim->velocity(0), b = reg->velocity();
  double diff = 0, umax = 0;
  for (std::size_t k = 0; k < a.size(); ++k) {
    diff = std::max(diff, std::abs(a[k] - b[k]));
    umax = std::max(umax, std::abs(b[k]));
  }
  std::printf("No refinement vs regular solver (%s on %s)\n", lattiflow::to_string(p).c_str(),
              lattiflow::to_string(d).c_str());
  check(diff / umax < (p == Precision::Double ? 1e-12 : 1e-5),
        "max |u_refined - u_regular| / u_max = %.2e", diff / umax);
}

// ---------------------------------------------------------------------------
// 2. Couette flow stays exact
// ---------------------------------------------------------------------------
void couette(Device d) {
  constexpr double U = 0.01;
  for (double tau : {0.7, 1.0}) {
    const double nu = (tau - 0.5) / 3;
    for (const auto& [what, r] :
         {std::pair{"interface along the shear", boxes({{{0, 0, 0}, {NX, 24, 0}, 1}})},
          std::pair{"interfaces across the shear", boxes({{{16, 0, 0}, {48, NY, 0}, 1}})}}) {
      Channel c(d, Precision::Double, tau, r, U);
      c.sim->run(int(1.5 * H * H / nu));  // transient left: exp(-1.5 pi^2) ~ 4e-7
      const double e = c.max_error([](double y) { return U * y / H; }) / U;
      std::printf("Couette, %s, tau = %.1f (%d levels)\n", what, tau, c.sim->num_levels());
      check(e < 2e-5, "max |u - exact| / U = %.2e", e);
    }
  }
}

// ---------------------------------------------------------------------------
// 3 + 4. Poiseuille flow, steady and start-up
// ---------------------------------------------------------------------------
void poiseuille(Device d) {
  constexpr double tau = 0.8, F = 1e-6, nu = (tau - 0.5) / 3, umax = F * H * H / (8 * nu);
  const auto steady = [&](double y) { return F / (2 * nu) * y * (H - y); };
  const struct {
    const char* what;
    lattiflow::Refinement r;
  } cases[] = {
      {"uniform level 0", {}},
      {"refined band across the flow", boxes({{{16, 0, 0}, {48, NY, 0}, 1}})},
      {"lower half refined (interface along the flow)", boxes({{{0, 0, 0}, {NX, 24, 0}, 1}})},
      {"3 levels, nested boxes",
       boxes({{{16, 8, 0}, {48, 40, 0}, 1}, {{24, 16, 0}, {40, 32, 0}, 2}})},
      {"3 levels along the flow", boxes({{{0, 0, 0}, {NX, 32, 0}, 1}, {{0, 0, 0}, {NX, 16, 0}, 2}})},
  };
  double uniform = 0;
  for (const auto& c : cases) {
    Channel ch(d, Precision::Double, tau, c.r, 0.0, F);
    ch.sim->run(int(2 * H * H / nu));  // transient left: exp(-2 pi^2) ~ 3e-9
    const double e = ch.max_error(steady) / umax;
    std::printf("Poiseuille, %s (%d levels, %d blocks)\n", c.what, ch.sim->num_levels(),
                int(ch.sim->blocks().size()));
    if (ch.sim->num_levels() == 1) {
      uniform = e;
      check(e < 1e-3, "max error %.2e of u_max", e);
    } else {
      check(e < 3 * uniform, "max error %.2e of u_max (< 3x the uniform grid's)", e);
    }
  }

  // Start-up from rest: series solution at t = 0.02 H^2 / nu.
  const int t = int(0.02 * H * H / nu);
  const auto startup = [&](double y) {
    double u = steady(y);
    for (int k = 0; k < 200; ++k) {
      const int n = 2 * k + 1;
      u -= 4 * F * H * H / (nu * M_PI * M_PI * M_PI * n * n * n) * std::sin(n * M_PI * y / H) *
           std::exp(-n * n * M_PI * M_PI * nu * t / (H * H));
    }
    return u;
  };
  double base = 0;
  for (const auto& c : {cases[0], cases[1], cases[2]}) {
    Channel ch(d, Precision::Double, tau, c.r, 0.0, F);
    ch.sim->run(t);
    const double e = ch.max_error(startup) / umax;
    std::printf("Start-up Poiseuille at t = %d, %s\n", t, c.what);
    if (ch.sim->num_levels() == 1) {
      base = e;
      check(e < 1e-3, "max error %.2e of u_max", e);
    } else {
      check(e < 2 * base, "max error %.2e of u_max (< 2x the uniform grid's)", e);
    }
  }
}

// ---------------------------------------------------------------------------
// Block sizes 16, 32, 64: Couette flow in a 64 x 64 box, lower half refined
// ---------------------------------------------------------------------------
void block_sizes(Device d) {
  constexpr int N = 64;
  constexpr double U = 0.01, tau = 1.0, nu = (tau - 0.5) / 3, h = N - 2.0;
  for (int bs : {16, 32, 64}) {
    auto sim = lattiflow::make_refined_solver(config(d, Precision::Double, N, N, tau), bs);
    const CellId wall = sim->add_boundary({BoundaryType::Wall});
    const CellId lid = sim->add_boundary({BoundaryType::Wall, {U, 0.0, 0.0}});
    sim->build(
        [=](std::size_t n, const double*, const double* y, const double*, CellId* ids) {
          for (std::size_t k = 0; k < n; ++k) ids[k] = y[k] < 1.0 ? wall : y[k] > N - 1.0 ? lid : 0;
        },
        boxes({{{0, 0, 0}, {N, N / 2.0, 0}, 1}}));
    sim->run(int(1.5 * h * h / nu));
    double e = 0;
    for (int M = 0; M < sim->num_levels(); ++M) {
      const int n = N << M, s = 1 << M;
      const auto u = sim->velocity(M);
      const auto lev = sim->level_map(M);
      for (int x = 0; x < n; x += 7)
        for (int y = s; y < n - s; ++y)
          if (lev[x * n + y] == M)
            e = std::max(e, std::abs(u[x * n + y] - U * ((y + 0.5) / s - 1.0) / h));
    }
    std::printf("Couette with block size %d (%d levels, %d blocks)\n", sim->block_size(),
                sim->num_levels(), int(sim->blocks().size()));
    check(e / U < 2e-5, "max |u - exact| / U = %.2e", e / U);
  }
}

// ---------------------------------------------------------------------------
// 6. Scalars on refined grids
// ---------------------------------------------------------------------------
lattiflow::Boundary wall_at(double value) {
  lattiflow::Boundary b{BoundaryType::Wall};
  b.scalar_bc[0] = lattiflow::ScalarBC::Value;
  b.scalar_value[0] = value;
  return b;
}

// Without refinement: same scalar as the regular solver (flow + hot / cold walls).
void scalar_matches_regular(Device d) {
  constexpr double F = 1e-5, Dc = 0.05;
  auto ref = lattiflow::make_refined_solver(config(d, Precision::Double, NX, NY, 0.8));
  const CellId hot = ref->add_boundary(wall_at(1.0)), cold = ref->add_boundary(wall_at(0.0));
  ref->add_scalar(Dc);
  ref->build(
      [=](std::size_t n, const double*, const double* y, const double*, CellId* ids) {
        for (std::size_t k = 0; k < n; ++k) ids[k] = y[k] < 1.0 ? hot : y[k] > NY - 1.0 ? cold : 0;
      },
      {});
  ref->set_body_force(F, 0.0);
  ref->set_scalar_uniform(0.5);

  auto reg = lattiflow::make_solver(config(d, Precision::Double, NX, NY, 0.8));
  const CellId h2 = reg->add_boundary(wall_at(1.0)), c2 = reg->add_boundary(wall_at(0.0));
  std::vector<CellId> ids(reg->num_cells(), lattiflow::kFluid);
  for (int x = 0; x < NX; ++x) {
    ids[x * NY] = h2;
    ids[x * NY + NY - 1] = c2;
  }
  reg->set_geometry(ids);
  reg->set_body_force(F, 0.0);
  reg->add_scalar(Dc);
  reg->set_scalar_uniform(0.5);
  ref->run(500);
  reg->run(500);
  const auto a = ref->scalar(0), b = reg->scalar();
  double diff = 0;
  for (std::size_t k = 0; k < a.size(); ++k) diff = std::max(diff, std::abs(a[k] - b[k]));
  std::printf("Scalar, no refinement vs regular solver (%s)\n", lattiflow::to_string(d).c_str());
  check(diff < 1e-12, "max |C_refined - C_regular| = %.2e", diff);
}

// Steady conduction between a hot (C = 1, y = 1) and a cold (C = 0, y = 47)
// wall through an interface along the walls: exact linear profile.
void scalar_conduction(Device d) {
  constexpr double Dc = 0.2;
  auto sim = lattiflow::make_refined_solver(config(d, Precision::Double, NX, NY, 0.8));
  const CellId hot = sim->add_boundary(wall_at(1.0)), cold = sim->add_boundary(wall_at(0.0));
  sim->build(
      [=](std::size_t n, const double*, const double* y, const double*, CellId* ids) {
        for (std::size_t k = 0; k < n; ++k) ids[k] = y[k] < 1.0 ? hot : y[k] > NY - 1.0 ? cold : 0;
      },
      boxes({{{0, 0, 0}, {NX, 24, 0}, 1}}));
  sim->add_scalar(Dc);
  sim->set_scalar_uniform(0.5);
  sim->run(int(1.5 * H * H / Dc));
  double e = 0;
  for (int M = 0; M < sim->num_levels(); ++M) {
    const int nx = NX << M, ny = NY << M, s = 1 << M;
    const auto c = sim->scalar(M, 0);
    const auto lev = sim->level_map(M);
    for (int x = 0; x < nx; x += 5)
      for (int y = s; y < ny - s; ++y)
        if (lev[x * ny + y] == M)
          e = std::max(e, std::abs(c[x * ny + y] - (1.0 - ((y + 0.5) / s - 1.0) / H)));
  }
  std::printf("Scalar conduction across an interface (%d levels)\n", sim->num_levels());
  check(e < 1e-5, "max |C - linear| = %.2e", e);
}

// Diffusion of a sine mode C = 1 + A sin(k x) through a refined band
// (interfaces across the gradient): exact decay exp(-D k^2 t).
void scalar_diffusion(Device d) {
  constexpr int nx = 64, ny = 16, steps = 1000;
  constexpr double Dc = 0.05, A = 0.1, k = 2 * M_PI / nx;
  auto sim = lattiflow::make_refined_solver(config(d, Precision::Double, nx, ny, 0.8));
  sim->build({}, boxes({{{16, 0, 0}, {48, ny, 0}, 1}}));
  sim->add_scalar(Dc);
  sim->set_scalar([](std::size_t n, const double* x, const double*, const double*, double* v) {
    for (std::size_t i = 0; i < n; ++i) v[i] = 1.0 + A * std::sin(k * x[i]);
  });
  const double s0 = sim->total_scalar();
  sim->run(steps);
  // amplitude of the sin(kx) mode on the level-1 grid
  const int M = 1, mx = nx << M, my = ny << M;
  const auto c = sim->scalar(M, 0);
  double a = 0, b = 0;
  for (int x = 0; x < mx; ++x)
    for (int y = 0; y < my; ++y) {
      const double xc = (x + 0.5) / 2.0;
      a += (c[x * my + y] - 1) * std::sin(k * xc);
      b += (c[x * my + y] - 1) * std::cos(k * xc);
    }
  const double amp = std::hypot(a, b) * 2.0 / (mx * my);
  const double exact = A * std::exp(-Dc * k * k * steps);
  std::printf("Scalar diffusion through a refined band\n");
  check(std::abs(amp / exact - 1) < 1e-2, "amplitude error %.2e (< 1e-2)",
        std::abs(amp / exact - 1));
  const double drift = std::abs(sim->total_scalar() / s0 - 1);
  check(drift < 1e-6, "total scalar drift %.2e (< 1e-6)", drift);
}

// Differentially heated cavity, Ra = 1e4, Pr = 0.71, with the hot and cold
// walls refined to level 1: Nu vs de Vahl Davis (1983), 2.243.
void heated_cavity(Device d) {
  constexpr int N = 64;            // level-0 cells incl. the walls
  constexpr double L = N - 2.0;    // cavity size (wall planes at 1 and N - 1)
  constexpr double Ra = 1e4, Pr = 0.71, U = 0.1;
  const double nu = U * L * std::sqrt(Pr / Ra), kappa = nu / Pr;
  auto sim = lattiflow::make_refined_solver(config(d, Precision::Double, N, N, 3 * nu + 0.5));
  const CellId hot = sim->add_boundary(wall_at(1.0)), cold = sim->add_boundary(wall_at(0.0));
  const CellId insulated = sim->add_boundary({BoundaryType::Wall});
  lattiflow::Refinement r;
  r.near = {{hot, 1}, {cold, 1}};
  sim->build(
      [=](std::size_t n, const double* x, const double* y, const double*, CellId* ids) {
        for (std::size_t k = 0; k < n; ++k)
          ids[k] = (y[k] < 1.0 || y[k] > N - 1.0) ? insulated
                   : x[k] < 1.0                   ? hot
                   : x[k] > N - 1.0               ? cold
                                                  : 0;
      },
      r);
  const int s = sim->add_scalar(kappa);
  sim->set_scalar_uniform(0.5, s);
  sim->set_buoyancy(s, 1.0, 0.5);
  sim->set_gravity(0.0, -U * U / L);
  // Nu = 1 + L <u_x T> / kappa over the cavity (level-1 grid, 2 x 2 per level-0 cell)
  auto nusselt = [&] {
    const int M = 1, n = N << M;
    const auto T = sim->scalar(M, 0);
    const auto u = sim->velocity(M);
    double sum = 0;
    for (int x = 2; x < n - 2; ++x)
      for (int y = 2; y < n - 2; ++y) sum += u[x * n + y] * T[x * n + y];
    return 1.0 + L / kappa * sum / double((n - 4) * (n - 4));
  };
  double nu_num = 0, prev = -1;
  while (sim->time_step() < 200000) {
    sim->run(2000);
    nu_num = nusselt();
    if (std::abs(nu_num - prev) < 2e-6) break;
    prev = nu_num;
  }
  std::printf("Heated cavity Ra = 1e4, walls refined (%d levels, %d blocks): Nu = %.4f "
              "(de Vahl Davis 2.243), %lld steps\n",
              sim->num_levels(), int(sim->blocks().size()), nu_num, sim->time_step());
  check(std::abs(nu_num / 2.243 - 1) < 1e-2, "|Nu / 2.243 - 1| = %.2e (< 1e-2)",
        std::abs(nu_num / 2.243 - 1));
}

// ---------------------------------------------------------------------------
// 5. Mass
// ---------------------------------------------------------------------------
void mass(Device d) {
  constexpr double tau = 0.7, nu = (tau - 0.5) / 3, umax = 0.05;
  Channel ch(d, Precision::Double, tau, boxes({{{20, 10, 0}, {40, 30, 0}, 1}}), 0.0,
             umax * 8 * nu / (H * H));
  const double m0 = ch.sim->total_mass();
  ch.sim->run(20000);
  const double drift = std::abs(ch.sim->total_mass() / m0 - 1);
  std::printf("Mass, flow at u_max = 0.05 through a refined patch, 20000 steps\n");
  check(drift < 1e-4, "relative mass drift %.2e (< 1e-4; O(Ma^2) at the interfaces)", drift);
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::vector<Device> devices{Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);
  for (auto d : devices)
    for (auto p : {Precision::Double, Precision::Single}) matches_regular_solver(d, p);
  const Device fast = devices.back();
  couette(fast);
  block_sizes(fast);
  poiseuille(fast);
  mass(fast);
  for (auto d : devices) scalar_matches_regular(d);
  scalar_conduction(fast);
  scalar_diffusion(fast);
  heated_cavity(fast);
  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

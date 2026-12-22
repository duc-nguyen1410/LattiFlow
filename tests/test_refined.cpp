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
//  6. TRT / MRT / Smagorinsky: without refinement equal to the regular
//     solver; Poiseuille with TRT does not depend on tau (BGK does); a
//     refined start-up channel agrees with the regular solver as well as
//     BGK does.
//  7. Zero-copy arrays and probes equal the getters (CPU: the memory is
//     readable from here).
//  8. Boundary catalogue with interfaces crossing the boundaries: partial
//     and free slip channels against the exact profiles, a parabolic inlet
//     profile into a pressure outlet, plug flow through a free-slip channel
//     into a zero-gradient outlet, a fixed-flux scalar wall.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <initializer_list>
#include <memory>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"
#include "precisions.hpp"

#include "worst.hpp"

namespace {

using lattiflow::BoundaryType, lattiflow::CellId, lattiflow::Device, lattiflow::Precision;

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[200];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

// Collision model of the tests (default: BGK)
struct Model {
  lattiflow::Collision kind = lattiflow::Collision::BGK;
  double cs = 0.0;  // Smagorinsky constant
};
Model model;  // the model config() uses

const char* name(const Model& m) {
  static char s[64];
  std::snprintf(s, sizeof s, "%s%s", lattiflow::to_string(m.kind).c_str(),
                m.cs > 0 ? " + LES" : "");
  return s;
}

lattiflow::Config config(Device d, Precision p, int nx, int ny, double tau) {
  lattiflow::Config c;
  c.collision = model.kind;
  c.smagorinsky = model.cs;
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
            e = worst(e, std::abs(u[x * ny + y] - exact((y + 0.5) / s - 1.0)));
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
    diff = worst(diff, std::abs(a[k] - b[k]));
    umax = worst(umax, std::abs(b[k]));
  }
  std::printf("No refinement vs regular solver (%s on %s)\n", lattiflow::to_string(p).c_str(),
              lattiflow::to_string(d).c_str());
  // (LES on a GPU: the two kernels round the sqrt chain differently, ~1e-12)
  const double tol = p == Precision::Single ? 1e-5 : model.cs > 0 ? 1e-10 : 1e-12;
  check(diff / umax < tol,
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
// Block sizes of this build (16, 32, 64): Couette flow in a 64 x 64 box, lower half refined
// ---------------------------------------------------------------------------
void block_sizes(Device d) {
  constexpr int N = 64;
  constexpr double U = 0.01, tau = 1.0, nu = (tau - 0.5) / 3, h = N - 2.0;
  const std::vector<int> built = lattiflow::refined_block_sizes();
  for (int bs : {16, 32, 64}) {
    if (std::find(built.begin(), built.end(), bs) == built.end()) {
      bool refused = false;
      try {
        lattiflow::make_refined_solver(config(d, Precision::Double, N, N, tau), bs);
      } catch (const std::runtime_error& e) {
        refused = std::string(e.what()).find("LATTIFLOW_BLOCK_SIZES") != std::string::npos;
      }
      check(refused, "block size %d is not in this build: the error names the option", bs);
      continue;
    }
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
            e = worst(e, std::abs(u[x * n + y] - U * ((y + 0.5) / s - 1.0) / h));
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
  for (std::size_t k = 0; k < a.size(); ++k) diff = worst(diff, std::abs(a[k] - b[k]));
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
          e = worst(e, std::abs(c[x * ny + y] - (1.0 - ((y + 0.5) / s - 1.0) / H)));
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

// ---------------------------------------------------------------------------
// 6. TRT / MRT / Smagorinsky
// ---------------------------------------------------------------------------
// Start-up channel (t = 0.02 H^2 / nu) with the given refinement; returns
// max |u_refined - u_regular| / u_max on level 0, the regular solver using
// the same collision model.
double startup_vs_regular(Device d, const lattiflow::Refinement& r) {
  constexpr double tau = 0.8, F = 1e-6, nu = (tau - 0.5) / 3, umax = F * H * H / (8 * nu);
  const int t = int(0.02 * H * H / nu);
  Channel ref(d, Precision::Double, tau, r, 0.0, F);
  auto reg = lattiflow::make_solver(config(d, Precision::Double, NX, NY, tau));
  const CellId w = reg->add_boundary({BoundaryType::Wall});
  std::vector<CellId> ids(reg->num_cells(), lattiflow::kFluid);
  for (int x = 0; x < NX; ++x) ids[x * NY] = ids[x * NY + NY - 1] = w;
  reg->set_geometry(ids);
  reg->set_body_force(F, 0.0);
  ref.sim->run(t);
  reg->run(t);
  const auto a = ref.sim->velocity(0), b = reg->velocity();
  double diff = 0;
  for (std::size_t k = 0; k < a.size() / 2; ++k) diff = worst(diff, std::abs(a[k] - b[k]));
  return diff / umax;
}

void collision_models(const std::vector<Device>& devices) {
  using lattiflow::Collision;
  const Model models[] = {{Collision::TRT, 0.0}, {Collision::MRT, 0.0}, {Collision::BGK, 0.17},
                          {Collision::TRT, 0.17}};
  // 6a. without refinement: the regular solver's numbers
  for (const Model& m : models)
    for (Device d : devices) {
      model = m;
      std::printf("%s: ", name(m));
      matches_regular_solver(d, Precision::Double);
    }

  // 6b. Poiseuille with TRT: the wall stays put for every tau
  const struct {
    const char* what;
    lattiflow::Refinement r;
  } cases[] = {
      {"uniform level 0", {}},
      {"refined band across the flow", boxes({{{16, 0, 0}, {48, NY, 0}, 1}})},
      {"lower half refined", boxes({{{0, 0, 0}, {NX, 24, 0}, 1}})},
  };
  const Device fast = devices.back();
  for (const auto& c : cases)
    for (Collision k : {Collision::BGK, Collision::TRT}) {
      model = {k, 0.0};
      double e[3];
      const double taus[] = {0.8, 1.5, 2.5};
      for (int n = 0; n < 3; ++n) {
        const double tau = taus[n], F = 1e-6, nu = (tau - 0.5) / 3, umax = F * H * H / (8 * nu);
        Channel ch(fast, Precision::Double, tau, c.r, 0.0, F);
        ch.sim->run(int(2 * H * H / nu));
        e[n] = ch.max_error([&](double y) { return F / (2 * nu) * y * (H - y); }) / umax;
      }
      std::printf("Poiseuille %s, %s: error / u_max at tau = 0.8 / 1.5 / 2.5: %.2e / %.2e / %.2e\n",
                  name(model), c.what, e[0], e[1], e[2]);
      if (k == Collision::BGK)
        check(e[2] > 10 * e[0], "BGK: error grows with tau (ratio 2.5 / 0.8 = %.0f)", e[2] / e[0]);
      else if (c.r.boxes.empty())
        check(worst(e[0], e[2]) < 1e-8, "TRT: exact for every tau (%.1e, the transient left)",
              worst(e[0], e[2]));
      else
        check(e[2] < 2 * e[0], "TRT: error does not grow with tau (ratio 2.5 / 0.8 = %.2f)",
              e[2] / e[0]);
    }

  // 6c. refined start-up channel vs the regular solver, as close as BGK
  const auto band = boxes({{{16, 0, 0}, {48, NY, 0}, 1}});
  model = {};
  const double bgk = startup_vs_regular(fast, band);
  std::printf("Start-up channel, refined band vs regular solver: BGK %.2e\n", bgk);
  for (const Model& m : models) {
    model = m;
    const double e = startup_vs_regular(fast, band);
    char what[120];
    std::snprintf(what, sizeof what, "%s: max |u - u_regular| / u_max = %%.2e (< 2x BGK's)", name(m));
    check(e < 2 * bgk, what, e);
  }
  model = {};
}

// ---------------------------------------------------------------------------
// 7. Zero-copy arrays and probes
// ---------------------------------------------------------------------------
// Element (i0, i1, ...) of a DeviceArray of doubles in host memory.
double at(const lattiflow::DeviceArray& a, std::initializer_list<long long> idx) {
  long long o = 0, k = 0;
  for (long long i : idx) o += i * a.strides[k++];
  return static_cast<const double*>(a.data)[o];
}

void views_and_probes() {
  // 3 levels, a scalar with a gradient, flow driven by a body force
  Channel ch(Device::CPU, Precision::Double, 0.8,
             boxes({{{16, 8, 0}, {48, 40, 0}, 1}, {{24, 16, 0}, {40, 32, 0}, 2}}), 0.0, 1e-5);
  auto& sim = *ch.sim;
  const int s = sim.add_scalar(0.05);
  sim.set_scalar([](std::size_t n, const double* x, const double*, const double*, double* v) {
    for (std::size_t k = 0; k < n; ++k) v[k] = x[k] / NX;
  }, s);
  sim.run(40);
  constexpr int B = lattiflow::RefinedSolver::kDefaultBlockSize, P = B + 2;
  const auto blocks = sim.blocks();
  double dmax = 0, pmax = 0;
  long long owned = 0;
  for (int L = 0; L < sim.num_levels(); ++L) {
    const int n0 = NX << L, n1 = NY << L;
    const auto rho = sim.density(L), u = sim.velocity(L), c = sim.scalar(L, s);
    const auto lev = sim.level_map(L);
    const auto dr = sim.device_density(L), du = sim.device_velocity(L), dc = sim.device_scalar(L, s);
    const auto df = sim.device_populations(L);
    int b = 0;
    for (const auto& bi : blocks) {
      if (bi.level != L) continue;
      const int x0 = int(bi.lo[0] / bi.size) * B, y0 = int(bi.lo[1] / bi.size) * B;
      for (int x = 0; x < B; ++x)
        for (int y = 0; y < B; ++y) {
          const std::size_t o = std::size_t(x0 + x) * n1 + (y0 + y);
          if (lev[o] != L) continue;  // (every cell of a leaf block is owned)
          ++owned;
          dmax = std::max({dmax, std::abs(at(dr, {b, x, y}) - rho[o]),
                           std::abs(at(du, {0, b, x, y}) - u[o]),
                           std::abs(at(du, {1, b, x, y}) - u[std::size_t(n0) * n1 + o]),
                           std::abs(at(dc, {b, x, y}) - c[o])});
          double sum = 0;
          for (int i = 0; i < 9; ++i) sum += at(df, {b, x + 1, y + 1, i});
          pmax = worst(pmax, std::abs(sum - rho[o]));
        }
      ++b;
    }
  }
  std::printf("Zero-copy arrays per level (%lld cells, %d levels)\n", owned, sim.num_levels());
  check(owned == sim.num_cells() && dmax == 0.0,
        "device_density / velocity / scalar == getters at every cell (max diff %g)", dmax);
  check(pmax < 1e-14, "sum of device_populations == density (max diff %.1e)", pmax);

  // probes on the finest grid and on level 0, at cells of every level
  const int F = sim.num_levels() - 1;
  const std::vector<std::array<int, 3>> fine = {{5, 7, 0}, {64, 50, 0}, {100, 70, 0}, {128, 96, 0},
                                                {255, 191, 0}, {80, 40, 0}};
  const auto pf = sim.probe(fine, F);
  const int nv = 1 + 2 + 1, n1 = NY << F, N = (NX << F) * n1;
  const auto rho = sim.density(F), u = sim.velocity(F), c = sim.scalar(F, s);
  double e = 0;
  for (std::size_t k = 0; k < fine.size(); ++k) {
    const std::size_t o = std::size_t(fine[k][0]) * n1 + fine[k][1];
    e = std::max({e, std::abs(pf[k * nv] - rho[o]), std::abs(pf[k * nv + 1] - u[o]),
                  std::abs(pf[k * nv + 2] - u[N + o]), std::abs(pf[k * nv + 3] - c[o])});
  }
  std::printf("Probes\n");
  check(e == 0.0, "probe(cells, finest) == density / velocity / scalar (max diff %g)", e);
  // level 0: cells owned by level 0 equal density(0); a refined cell gives
  // the value of the finest cell containing its centre
  const auto p0 = sim.probe({{2, 2, 0}, {32, 24, 0}}, 0);
  const auto pc = sim.probe({{2 * 4 + 2, 2 * 4 + 2, 0}, {32 * 4 + 2, 24 * 4 + 2, 0}}, F);
  const auto rho0 = sim.density(0);
  check(p0[0] == rho0[2 * NY + 2] && p0[nv] == pc[nv],
        "probe(cells, 0): level-0 cell == density(0), refined cell == its finest cell (%g)",
        std::abs(p0[nv] - pc[nv]));
  // run_probes: the last sample is probe() after the run
  const auto series = sim.run_probes(10, fine, F, 5);
  const auto after = sim.probe(fine, F);
  bool same = series.size() == 2 * after.size();
  for (std::size_t k = 0; same && k < after.size(); ++k) same = series[after.size() + k] == after[k];
  check(same && sim.time_step() == 50, "run_probes: last sample == probe() after the run (%g)",
        same ? 1.0 : 0.0);
}


// ---------------------------------------------------------------------------
// 8. Boundary catalogue across level interfaces
// ---------------------------------------------------------------------------
// Force-driven channel between `bottom` and `top` (rows y < 1, y > NY - 1);
// max |u - exact| / max exact over all fluid cells, each at its own level.
double slip_channel(Device d, const lattiflow::Boundary& bottom, const lattiflow::Boundary& top,
                    const lattiflow::Refinement& r, double F, int steps,
                    const std::function<double(double)>& exact, int* levels) {
  auto sim = lattiflow::make_refined_solver(config(d, Precision::Double, NX, NY, 0.8));
  const CellId b = sim->add_boundary(bottom), t = sim->add_boundary(top);
  sim->build(
      [=](std::size_t n, const double*, const double* y, const double*, CellId* ids) {
        for (std::size_t k = 0; k < n; ++k) ids[k] = y[k] < 1.0 ? b : y[k] > NY - 1.0 ? t : 0;
      },
      r);
  sim->set_body_force(F, 0.0);
  sim->run(steps);
  *levels = sim->num_levels();
  double e = 0, m = 0;
  for (int M = 0; M < sim->num_levels(); ++M) {
    const int nx = NX << M, ny = NY << M, s = 1 << M;
    const auto u = sim->velocity(M);
    const auto lev = sim->level_map(M);
    for (int x = 0; x < nx; ++x)
      for (int y = s; y < ny - s; ++y)
        if (lev[x * ny + y] == M) {
          const double ex = exact((y + 0.5) / s - 1.0);
          e = worst(e, std::abs(u[x * ny + y] - ex));
          m = worst(m, std::abs(ex));
        }
  }
  return e / m;
}

void boundary_types(Device d) {
  constexpr double F = 1e-6, nu = 0.1, ls = 4.0;
  const lattiflow::Refinement band = boxes({{{16, 0, 0}, {48, NY, 0}, 1}});  // crosses both walls
  const lattiflow::Refinement lower = boxes({{{0, 0, 0}, {NX, 24, 0}, 1}});  // along the bottom wall
  lattiflow::Boundary slip{BoundaryType::PartialSlip}, free{BoundaryType::FreeSlip},
      wall{BoundaryType::Wall};
  slip.slip_length = ls;
  int levels = 0;
  for (const auto& [what, r] : {std::pair{"uniform", lattiflow::Refinement{}},
                                std::pair{"band across the walls", band},
                                std::pair{"lower half refined", lower}}) {
    const double e = slip_channel(
        d, slip, slip, r, F, 40000,
        [&](double y) { return F / (2 * nu) * (y * (H - y) + H * ls); }, &levels);
    std::printf("Partial slip l_s = %g, %s (%d levels)\n", ls, what, levels);
    check(e < 1e-2, "max |u - u_exact| / u_max %.2e (< 1e-2)", e);
    const double f = slip_channel(
        d, wall, free, r, F, 60000, [&](double y) { return F / (2 * nu) * y * (2 * H - y); },
        &levels);
    std::printf("Wall + free slip (half channel), %s (%d levels)\n", what, levels);
    check(f < 1e-2, "max |u - u_exact| / u_max %.2e (< 1e-2)", f);
  }

  // Parabolic inlet profile (a function of the cell centres) into a pressure
  // outlet; level 1 covers the lower half of the inlet.
  {
    constexpr double U = 0.04;
    auto sim = lattiflow::make_refined_solver(config(d, Precision::Double, NX, NY, 0.8));
    const CellId w = sim->add_boundary({BoundaryType::Wall});
    const CellId in = sim->add_boundary({BoundaryType::Velocity});
    const CellId out = sim->add_boundary({BoundaryType::Pressure});
    const auto parabola = [](double y) {  // y: level-0 coordinate, walls at 1 and NY - 1
      const double s = y - 1.0;
      return s > 0 && s < H ? 4 * U * s * (H - s) / (H * H) : 0.0;
    };
    sim->set_boundary_profile(in, [=](std::size_t n, const double*, const double* y,
                                      const double*, double* u) {
      for (std::size_t k = 0; k < n; ++k) u[3 * k] = parabola(y[k]), u[3 * k + 1] = u[3 * k + 2] = 0;
    });
    sim->build(
        [=](std::size_t n, const double* x, const double* y, const double*, CellId* ids) {
          for (std::size_t k = 0; k < n; ++k)
            ids[k] = y[k] < 1.0 || y[k] > NY - 1.0 ? w : x[k] < 1.0 ? in : x[k] > NX - 1.0 ? out : 0;
        },
        boxes({{{0, 0, 0}, {32, 24, 0}, 1}}));
    sim->run(30000);
    const auto u = sim->velocity(0);
    const auto rho = sim->density(0);
    const auto flux = [&](int x) {
      double q = 0;
      for (int y = 1; y < NY - 1; ++y) q += rho[x * NY + y] * u[x * NY + y];
      return q;
    };
    double q_in = 0, mean = 0;
    for (int y = 1; y < NY - 1; ++y) q_in += parabola(y + 0.5), mean += u[40 * NY + y];
    mean /= H;
    double qerr = 0, perr = 0;
    for (int x = 40; x < NX - 1; ++x) qerr = worst(qerr, std::abs(flux(x) / flux(40) - 1));
    for (int y = 1; y < NY - 1; ++y)
      perr = worst(perr, std::abs(u[40 * NY + y] / mean - parabola(y + 0.5) / (q_in / H)));
    std::printf("Parabolic inlet profile into a pressure outlet, inlet half refined\n");
    check(qerr < 1e-9, "mass flux downstream / at x = 40 - 1: max %.2e (< 1e-9)", qerr);
    check(std::abs(flux(40) / q_in - 1) < 1e-2, "mass flux / inlet profile flux - 1 = %.2e (< 1e-2)",
          flux(40) / q_in - 1);
    check(perr < 1e-2, "profile shape at x = 40 vs parabola: max |u/mean - exact| %.2e (< 1e-2)", perr);
  }

  // Uniform inlet, free-slip walls, zero-gradient outlet (plug flow, no
  // streamwise pressure gradient); level 1 covers the outlet end, so the
  // interface crosses both slip walls and the outlet sits on level 1.
  {
    constexpr double U = 0.04;
    auto sim = lattiflow::make_refined_solver(config(d, Precision::Double, NX, NY, 0.8));
    const CellId side = sim->add_boundary({BoundaryType::FreeSlip});
    const CellId in = sim->add_boundary({BoundaryType::Velocity, {U, 0.0, 0.0}});
    const CellId out = sim->add_boundary({BoundaryType::ZeroGradient});
    sim->build(
        [=](std::size_t n, const double* x, const double* y, const double*, CellId* ids) {
          for (std::size_t k = 0; k < n; ++k)
            ids[k] = y[k] < 1.0 || y[k] > NY - 1.0 ? side : x[k] < 1.0 ? in : x[k] > NX - 1.0 ? out : 0;
        },
        boxes({{{40, 0, 0}, {NX, NY, 0}, 1}}));
    const auto mean_density = [&] {
      const auto rho = sim->density(0);
      double m = 0;
      for (int x = 1; x < 39; ++x)
        for (int y = 1; y < NY - 1; ++y) m += rho[x * NY + y];
      return m / (38 * H);
    };
    sim->run(6000);
    const double m0 = mean_density();
    sim->run(2000);
    const double m1 = mean_density();
    // mass flux per column on level 0 (x < 40) and on level 1 (cells of
    // height 1/2), against the coarse flux at x = 1
    const auto u0 = sim->velocity(0), r0 = sim->density(0);
    const auto u1 = sim->velocity(1), r1 = sim->density(1);
    const auto lev = sim->level_map(1);
    const auto flux0 = [&](int x) {
      double q = 0;
      for (int y = 1; y < NY - 1; ++y) q += r0[x * NY + y] * u0[x * NY + y];
      return q;
    };
    const auto flux1 = [&](int x) {
      double q = 0;
      for (int y = 2; y < 2 * NY - 2; ++y)
        if (lev[x * 2 * NY + y] == 1) q += 0.5 * r1[x * 2 * NY + y] * u1[x * 2 * NY + y];
      return q;
    };
    double qerr = 0;
    for (int x = 1; x < 39; ++x) qerr = worst(qerr, std::abs(flux0(x) / flux0(1) - 1));
    for (int x = 82; x < 2 * NX - 2; ++x) qerr = worst(qerr, std::abs(flux1(x) / flux0(1) - 1));
    std::printf("Uniform inlet, free-slip walls, zero-gradient outlet on level 1 (%d levels)\n",
                sim->num_levels());
    check(qerr < 1e-8, "mass flux at every column (both levels) / at x = 1 - 1: max %.2e (< 1e-8)", qerr);
    check(std::abs(flux0(1) / (U * (H - 1.0 / 3.0)) - 1) < 1e-9, "mass flux / (U (H - 1/3)) - 1 = %.2e (< 1e-9)",
          flux0(1) / (U * (H - 1.0 / 3.0)) - 1);
    check(std::abs(m1 / m0 - 1) < 1e-9, "mean density, steps 6000 to 8000: relative change %.2e (< 1e-9)",
          m1 / m0 - 1);
  }

  // Fixed-flux scalar wall at the bottom, value 0 at the top, interface
  // along the bottom wall: C = (q / D)(H - y).
  {
    constexpr double Dc = 0.2, q = 1e-3;
    auto sim = lattiflow::make_refined_solver(config(d, Precision::Double, NX, NY, 0.8));
    lattiflow::Boundary hot{BoundaryType::Wall};
    hot.scalar_bc[0] = lattiflow::ScalarBC::Flux;
    hot.scalar_value[0] = q;
    const CellId b = sim->add_boundary(hot), t = sim->add_boundary(wall_at(0.0));
    sim->build(
        [=](std::size_t n, const double*, const double* y, const double*, CellId* ids) {
          for (std::size_t k = 0; k < n; ++k) ids[k] = y[k] < 1.0 ? b : y[k] > NY - 1.0 ? t : 0;
        },
        lower);
    sim->add_scalar(Dc);
    sim->run(int(6 * H * H / Dc));
    double e = 0;
    for (int M = 0; M < sim->num_levels(); ++M) {
      const int nx = NX << M, ny = NY << M, s = 1 << M;
      const auto c = sim->scalar(M, 0);
      const auto lev = sim->level_map(M);
      for (int x = 0; x < nx; x += 5)
        for (int y = s; y < ny - s; ++y)
          if (lev[x * ny + y] == M)
            e = worst(e, std::abs(c[x * ny + y] - q / Dc * (H - ((y + 0.5) / s - 1.0))));
    }
    std::printf("Fixed-flux scalar wall, interface along the wall (%d levels)\n", sim->num_levels());
    check(e / (q * H / Dc) < 1e-4, "max |C - exact| / (q H / D) %.2e (< 1e-4)", e / (q * H / Dc));
  }
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::vector<Device> devices{Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);
  for (auto d : devices)
    for (auto p : precisions()) matches_regular_solver(d, p);
  const Device fast = devices.back();
  couette(fast);
  block_sizes(fast);
  poiseuille(fast);
  mass(fast);
  for (auto d : devices) scalar_matches_regular(d);
  scalar_conduction(fast);
  scalar_diffusion(fast);
  heated_cavity(fast);
  collision_models(devices);
  views_and_probes();
  boundary_types(fast);
  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

// Setting the state and the parameters of the block-refined solver with the
// calls of the regular one: set_fields, populations / set_populations, set_tau,
// set_scalar_diffusivity and the Brinkman field (docs/algorithms/refined_step.md).
//
//  1. No refinement: every call gives the result of the regular solver.
//  2. Two levels, Taylor-Green vortex from set_fields: the vorticity against the
//     exact one, inside each level and next to an interface, on two grids.
//  3. Two levels, decaying shear wave: the measured viscosity before and after
//     set_tau.
//  4. Two levels: populations are read back as set, and the run goes on from them.
//  5. Brinkman field across and inside a refined box: the exact start-up under a
//     uniform drag, and a porous patch against a regular grid of the fine cells.
//  6. Checkpoint and restart with these calls.
//  7. Errors.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"

#include "worst.hpp"

namespace {

using lattiflow::Collision, lattiflow::Config, lattiflow::Device, lattiflow::Lattice;
using Vec = std::vector<double>;

const double kPi = std::acos(-1.0);
int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[200];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

Config config(Lattice l, Device d, int nx, int ny, int nz, double tau) {
  Config c;
  c.lattice = l;
  c.device = d;
  c.nx = nx;
  c.ny = ny;
  c.nz = nz;
  c.tau = tau;
  return c;
}

// max |a - b| / max |b|; infinity if the sizes differ
double rel_diff(const Vec& a, const Vec& b) {
  if (a.size() != b.size() || a.empty()) return INFINITY;
  double m = 0, s = 1e-300;
  for (std::size_t k = 0; k < a.size(); ++k) {
    m = worst(m, std::abs(a[k] - b[k]));
    s = worst(s, std::abs(b[k]));
  }
  return m / s;
}

// ---------------------------------------------------------------------------
// The same calls on both solvers (densities, velocities, a scalar, alpha that
// vary from cell to cell), with a body force, buoyancy and a scalar source.
void matches_regular(Lattice l, Device d, Collision model, bool with_source) {
  const bool is3d = l != Lattice::D2Q9;
  std::printf("No refinement against the regular solver, %s%s%s\n", is3d ? "3D" : "2D",
              model == Collision::TRT ? ", TRT" : "", with_source ? ", scalar source" : "");
  Config cfg = config(l, d, 32, 16, is3d ? 16 : 1, 0.8);
  cfg.collision = model;
  auto reg = lattiflow::make_solver(cfg);
  auto ref = lattiflow::make_refined_solver(cfg);
  ref->build({}, {});
  const int dim = reg->dim();
  const std::size_t n = std::size_t(cfg.nx) * cfg.ny * cfg.nz;
  Vec rho(n), u(dim * n), c(n), alpha(n);
  for (std::size_t k = 0; k < n; ++k) {
    const double a = 0.7 * double(k % 97), b = 0.3 * double(k % 41);
    rho[k] = 1.0 + 0.01 * std::sin(a);
    for (int q = 0; q < dim; ++q) u[q * n + k] = 0.03 * std::cos(a + q) * std::sin(b);
    c[k] = 0.5 + 0.2 * std::cos(b);
    alpha[k] = k % 3 ? 0.0 : 0.3 * (1.0 + std::sin(b));
  }
  const auto setup = [&](auto& s) {
    s.add_scalar(0.05);
    s.set_gravity(0.0, -1e-3, 0.0);
    s.set_buoyancy(0, 0.1, 0.4);
    s.set_body_force(1e-5, 2e-5, 0.0);
  };
  setup(*reg), setup(*ref);
  if (with_source) {
    reg->set_scalar_source(0, {1e-4, {0.01, 0.0, 0.0}, c});
    ref->set_scalar_source(0, lattiflow::ScalarSource{1e-4, {0.01, 0.0, 0.0}, c});
  }
  const auto diff = [&] {
    double most = 0;
    for (double d : {rel_diff(ref->density(0), reg->density()),
                     rel_diff(ref->velocity(0), reg->velocity()),
                     rel_diff(ref->scalar(0, 0), reg->scalar(0)),
                     rel_diff(ref->populations(), reg->populations()),
                     rel_diff(ref->populations(0), reg->populations(0))})
      most = worst(most, d);
    return most;
  };
  reg->set_fields(rho, u), ref->set_fields(rho, u);
  reg->set_scalar(c, 0), ref->set_scalar(lattiflow::level0_cells(c, {cfg.nx, cfg.ny, cfg.nz}), 0);
  check(diff() < 1e-13, "set_fields, set_scalar: difference %.1e", diff());
  reg->run(20), ref->run(20);
  check(diff() < 1e-12, "20 steps: %.1e", diff());

  const Vec f = reg->populations(), h = reg->populations(0);
  reg->run(5), ref->run(5);
  reg->set_populations(f), ref->set_populations(f);
  reg->set_populations(h, 0), ref->set_populations(h, 0);
  check(diff() < 1e-12, "set_populations: %.1e", diff());
  reg->run(10), ref->run(10);
  check(diff() < 1e-12, "10 steps from the populations: %.1e", diff());

  reg->set_tau(0.65), ref->set_tau(0.65);
  reg->set_scalar_diffusivity(0, 0.02), ref->set_scalar_diffusivity(0, 0.02);
  check(ref->tau(0) == 0.65 && ref->scalar_diffusivity(0) == 0.02, "set_tau: tau = %.2f",
        ref->tau(0));
  reg->run(10), ref->run(10);
  check(diff() < 1e-12, "10 steps with the new tau and diffusivity: %.1e", diff());

  if (with_source) return;  // the Brinkman step of the regular solver has no scalar sources
  reg->set_brinkman(alpha), ref->set_brinkman(alpha);
  check(rel_diff(ref->brinkman(0), reg->brinkman()) < 1e-15, "brinkman(): %.1e",
        rel_diff(ref->brinkman(0), reg->brinkman()));
  reg->run(20), ref->run(20);
  check(diff() < 1e-12, "20 steps with a Brinkman field: %.1e", diff());
}

// ---------------------------------------------------------------------------
// Two levels on an n x n periodic square, the middle half refined.
std::unique_ptr<lattiflow::RefinedSolver> two_levels(Device d, int n, double tau) {
  auto s = lattiflow::make_refined_solver(config(Lattice::D2Q9, d, n, n, 1, tau));
  lattiflow::Refinement r;
  r.boxes.push_back({{n * 0.25, n * 0.25, 0.0}, {n * 0.75, n * 0.75, 1.0}, 1});
  s->build({}, r);
  return s;
}
const lattiflow::ScalarFn kOne = [](std::size_t n, const double*, const double*, const double*,
                                    double* v) { std::fill(v, v + n, 1.0); };

// Largest error of the vorticity over the cells of one level, relative to the
// largest vorticity, within N / 32 of the interface (the same strip on every grid)
// and outside it.
void vorticity_error(const lattiflow::RefinedSolver& s, int L, double k, double w0, double& inside,
                     double& edge) {
  const int n = s.config().nx << L;
  const int m = n / 32;
  const double h = 1.0 / (1 << L);
  const Vec w = s.derived("vorticity", L).values;
  const auto level = s.level_map(L);
  inside = edge = 0.0;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      if (level[std::size_t(i) * n + j] != L) continue;
      bool near = false;
      for (int a = -m; a <= m; ++a)
        for (int b = -m; b <= m; ++b)
          near |= level[std::size_t((i + a + n) % n) * n + (j + b + n) % n] != L;
      const double x = (i + 0.5) * h, y = (j + 0.5) * h;
      const double e = std::abs(w[std::size_t(i) * n + j] / w0 - std::sin(k * x) * std::sin(k * y));
      (near ? edge : inside) = worst(near ? edge : inside, e);
    }
}

void taylor_green(Device d) {
  std::printf("Taylor-Green vortex on two levels: vorticity error (relative)\n");
  double start[2][4], later[2][4];
  for (int g = 0; g < 2; ++g) {
    const int n = 64 << g, steps = 50 << (2 * g);
    const double k = 2.0 * kPi / n, U = 0.04 / (1 << g), tau = 0.8;
    auto s = two_levels(d, n, tau);
    // p = rho U^2 / 4 (cos 2kx + cos 2ky), rho = 1 + 3 p
    const auto density = [&](std::size_t m, const double* x, const double* y, const double*,
                             double* r) {
      for (std::size_t q = 0; q < m; ++q)
        r[q] = 1.0 + 0.75 * U * U * (std::cos(2 * k * x[q]) + std::cos(2 * k * y[q]));
    };
    s->set_fields(density, [&](std::size_t m, const double* x, const double* y, const double*,
                               double* u) {
      for (std::size_t q = 0; q < m; ++q) {
        u[3 * q] = U * std::sin(k * x[q]) * std::cos(k * y[q]);
        u[3 * q + 1] = -U * std::cos(k * x[q]) * std::sin(k * y[q]);
        u[3 * q + 2] = 0.0;
      }
    });
    // w = dv/dx - du/dy = 2 k U sin(kx) sin(ky), decaying as exp(-2 nu k^2 t)
    for (int L = 0; L < 2; ++L) vorticity_error(*s, L, k, 2 * k * U, start[g][2 * L], start[g][2 * L + 1]);
    s->run(steps);
    const double w = 2 * k * U * std::exp(-2.0 * (tau - 0.5) / 3.0 * k * k * steps);
    for (int L = 0; L < 2; ++L) vorticity_error(*s, L, k, w, later[g][2 * L], later[g][2 * L + 1]);
  }
  const char* where[4] = {"level 0 inside", "level 0 edge", "level 1 inside", "level 1 edge"};
  for (int t = 0; t < 2; ++t)
    for (int q = 0; q < 4; ++q) {
      const auto& e = t ? later : start;
      const double order = std::log2(e[0][q] / e[1][q]);
      std::printf("  %-8s %-15s N=64 %.3e  N=128 %.3e  order %.2f\n", t ? "after" : "initial",
                  where[q], e[0][q], e[1][q], order);
      // second order inside; next to an interface at least first order
      check(order > (q % 2 ? 0.9 : 1.8), "order %.2f", order);
      check(e[0][q] < (t ? 0.02 : 0.01), "error at N=64: %.2e", e[0][q]);
    }
}

// ---------------------------------------------------------------------------
// u_x = U sin(2 pi y / N) decays as exp(-nu k^2 t): nu from the sine amplitude.
double amplitude(const lattiflow::RefinedSolver& s) {
  const int n = s.config().nx << 1;
  const Vec u = s.velocity(1);
  double a = 0;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) a += u[std::size_t(i) * n + j] * std::sin(2 * kPi * (j + 0.5) / n);
  return 2.0 * a / (double(n) * n);
}

void shear_wave(Device d) {
  std::printf("Decaying shear wave on two levels\n");
  const int n = 64;
  const double k = 2 * kPi / n;
  auto s = two_levels(d, n, 0.8);
  s->set_fields(kOne, [&](std::size_t m, const double*, const double* y, const double*, double* u) {
    for (std::size_t q = 0; q < m; ++q) {
      u[3 * q] = 0.02 * std::sin(k * y[q]);
      u[3 * q + 1] = u[3 * q + 2] = 0.0;
    }
  });
  for (double tau : {0.8, 0.95, 0.6}) {
    s->set_tau(tau);
    s->run(50);  // past the transient of the change
    const double a0 = amplitude(*s);
    s->run(200);
    const double nu = std::log(a0 / amplitude(*s)) / (k * k * 200), exact = (tau - 0.5) / 3.0;
    std::printf("  tau %.2f: viscosity measured %.6f, set %.6f\n", tau, nu, exact);
    check(std::abs(nu / exact - 1) < 0.01, "relative error %.2e", nu / exact - 1);
  }
  check(std::abs(s->tau(1) - 0.7) < 1e-14, "tau of level 1 after set_tau(0.6): %.3f", s->tau(1));
}

// ---------------------------------------------------------------------------
void round_trip(Device d) {
  std::printf("Populations on two levels\n");
  const int n = 64;
  const double k = 2 * kPi / n;
  const auto start = [&](lattiflow::RefinedSolver& s) {
    s.add_scalar(0.05);
    s.set_body_force(1e-5, 0.0, 0.0);
    s.set_fields(kOne, [&](std::size_t m, const double* x, const double* y, const double*,
                           double* u) {
      for (std::size_t q = 0; q < m; ++q) {
        u[3 * q] = 0.03 * std::sin(k * y[q]);
        u[3 * q + 1] = 0.02 * std::sin(k * x[q]);
        u[3 * q + 2] = 0.0;
      }
    });
    s.set_scalar([&](std::size_t m, const double* x, const double*, const double*,
                     double* c) { for (std::size_t q = 0; q < m; ++q) c[q] = std::cos(k * x[q]); }, 0);
  };
  auto a = two_levels(d, n, 0.8), b = two_levels(d, n, 0.8);
  start(*a), start(*b);
  a->run(100);
  const Vec f = a->populations(), h = a->populations(0);
  b->set_populations(f), b->set_populations(h, 0);
  check(rel_diff(b->populations(), f) == 0.0 && rel_diff(b->populations(0), h) == 0.0,
        "read back as set: %.1e", std::max(rel_diff(b->populations(), f), rel_diff(b->populations(0), h)));
  for (int L = 0; L < 2; ++L) {
    check(rel_diff(b->velocity(L), a->velocity(L)) < 1e-13, "velocity: %.1e",
          rel_diff(b->velocity(L), a->velocity(L)));
    check(rel_diff(b->scalar(L, 0), a->scalar(L, 0)) < 1e-13, "scalar: %.1e",
          rel_diff(b->scalar(L, 0), a->scalar(L, 0)));
  }
  a->run(100), b->run(100);
  const double du = rel_diff(b->velocity(1), a->velocity(1)), dc = rel_diff(b->scalar(1, 0), a->scalar(1, 0));
  check(du < 1e-3, "100 more steps from the populations: velocity %.1e", du);
  check(dc < 1e-3, "100 more steps from the populations: scalar %.1e", dc);

  // With the records of the interfaces the restart is exact.
  const Vec f1 = a->populations(), h1 = a->populations(0);
  const Vec r0 = a->interface_records(0), r1 = a->interface_records(1);
  check(r0.size() == a->interface_cells(0).size() * 11 && !r0.empty() && !r1.empty(),
        "interface records of level 0: %.0f", double(r0.size()));
  b->set_populations(f1), b->set_populations(h1, 0);
  b->set_interface_records(0, r0), b->set_interface_records(1, r1);
  a->run(7), b->run(7);
  const double df = worst(rel_diff(b->populations(), a->populations()),
                          rel_diff(b->populations(0), a->populations(0)));
  check(df < 1e-13, "7 more steps from populations and records: %.1e", df);

  // arrays on the level-0 grid: the value of the level-0 cell in every fine cell
  const std::size_t m = std::size_t(n) * n;
  Vec rho(m), u(2 * m);
  for (std::size_t q = 0; q < m; ++q) {
    rho[q] = 1.0 + 1e-3 * double(q % 7);
    u[q] = 1e-3 * double(q % 11), u[m + q] = -1e-3 * double(q % 5);
  }
  a->set_body_force(0.0, 0.0, 0.0);
  a->set_fields(rho, u);
  check(a->time_step() == 0, "time step after set_fields: %.0f", double(a->time_step()));
  check(rel_diff(a->density(0), rho) < 1e-14 && rel_diff(a->velocity(0), u) < 1e-14,
        "set_fields(arrays) read back on level 0: %.1e",
        std::max(rel_diff(a->density(0), rho), rel_diff(a->velocity(0), u)));
}

// ---------------------------------------------------------------------------
void brinkman(Device d) {
  std::printf("Brinkman field on two levels\n");
  // A uniform drag on fluid at rest: du/dt = g - alpha u in every cell.
  const double g = 1e-5, al = 0.01;
  auto s = two_levels(d, 64, 0.8);
  s->set_body_force(g, 0.0, 0.0);
  s->set_brinkman([&](std::size_t m, const double*, const double*, const double*,
                      double* a) { std::fill(a, a + m, al); });
  s->set_uniform(1.0, 0.0, 0.0);
  s->run(150);
  const double exact = g / al * (1.0 - std::exp(-al * 150));
  double e = 0;
  for (int L = 0; L < 2; ++L) {
    const Vec u = s->velocity(L);
    for (std::size_t k = 0; k < u.size() / 2; ++k) e = worst(e, std::abs(u[k] / exact - 1));
  }
  check(e < 1e-3, "start-up under a uniform drag, largest relative error %.1e", e);

  // A porous patch (smooth alpha) in the refined box, periodic flow driven by a
  // body force, against a regular grid of fine cells in fine steps. The drag of
  // the patch, sum alpha rho u, and the velocity.
  const int n = 64, steps = 4000;
  const auto patch = [](double x, double y) {
    return 0.05 * std::exp(-((x - 32) * (x - 32) + (y - 32) * (y - 32)) / (2 * 5.0 * 5.0));
  };
  const auto patch_fn = [&](std::size_t m, const double* x, const double* y, const double*, double* a) {
    for (std::size_t q = 0; q < m; ++q) a[q] = patch(x[q], y[q]);
  };
  auto ref = two_levels(d, n, 0.8);
  ref->set_body_force(g, 0.0, 0.0);
  ref->set_brinkman(patch_fn);
  ref->set_uniform(1.0, 0.0, 0.0);
  ref->run(steps);
  auto reg = lattiflow::make_solver(config(Lattice::D2Q9, d, 2 * n, 2 * n, 1, ref->tau(1)));
  Vec fine(std::size_t(4) * n * n);
  for (int i = 0; i < 2 * n; ++i)
    for (int j = 0; j < 2 * n; ++j)
      fine[std::size_t(i) * 2 * n + j] = 0.5 * patch(0.5 * (i + 0.5), 0.5 * (j + 0.5));
  reg->set_body_force(0.5 * g, 0.0, 0.0);
  reg->set_uniform(1.0, 0.0, 0.0);
  reg->set_brinkman(fine);
  reg->run(2 * steps);
  const Vec alpha = ref->brinkman(1), u = ref->velocity(1), v = reg->velocity(),
            r = ref->density(1), q = reg->density();
  double drag = 0, drag_reg = 0;
  for (std::size_t k = 0; k < fine.size(); ++k) {
    drag += 0.25 * alpha[k] * r[k] * u[k];
    drag_reg += 0.5 * fine[k] * q[k] * v[k];  // force per fine step and cell -> level-0 units
  }
  check(std::abs(drag / drag_reg - 1) < 2e-3, "drag of the patch against the fine regular grid: %.1e",
        drag / drag_reg - 1);
  // the velocity on the level-0 grid (velocity(1) repeats the coarse values)
  Vec mean(std::size_t(2) * n * n, 0.0);
  for (int a = 0; a < 2; ++a)
    for (int i = 0; i < 2 * n; ++i)
      for (int j = 0; j < 2 * n; ++j)
        mean[(std::size_t(a) * n + i / 2) * n + j / 2] +=
            0.25 * v[(std::size_t(a) * 2 * n + i) * 2 * n + j];
  check(rel_diff(ref->velocity(0), mean) < 1e-2, "velocity: %.1e", rel_diff(ref->velocity(0), mean));
  // all zeros removes it: nothing is left of the drag
  ref->set_brinkman(Vec(std::size_t(n) * n, 0.0));
  ref->set_uniform(1.0, 0.0, 0.0);
  ref->run(10);
  check(std::abs(ref->velocity(0)[0] / (10 * g) - 1) < 1e-10, "removed: u / (g t) - 1 = %.1e",
        ref->velocity(0)[0] / (10 * g) - 1);
}

// ---------------------------------------------------------------------------
void checkpoint(Device d) {
  std::printf("Checkpoint and restart\n");
  const std::string path = "refined_state_test.lfc";
  const double k = 2 * kPi / 64;
  const auto make = [&] {
    auto s = two_levels(d, 64, 0.8);
    s->set_body_force(1e-5, 0.0, 0.0);
    s->set_tau(0.7);
    s->set_brinkman([](std::size_t m, const double* x, const double*, const double*, double* a) {
      for (std::size_t q = 0; q < m; ++q) a[q] = x[q] > 20 && x[q] < 40 ? 0.02 : 0.0;
    });
    return s;
  };
  auto a = make(), b = make();
  a->set_fields(kOne, [&](std::size_t m, const double*, const double* y, const double*, double* u) {
    for (std::size_t q = 0; q < m; ++q) {
      u[3 * q] = 0.03 * std::sin(k * y[q]);
      u[3 * q + 1] = u[3 * q + 2] = 0.0;
    }
  });
  a->run(30);
  a->save_checkpoint(path);
  b->load_checkpoint(path);
  check(rel_diff(b->velocity(1), a->velocity(1)) == 0.0, "loaded: %.1e",
        rel_diff(b->velocity(1), a->velocity(1)));
  a->run(30), b->run(30);
  check(rel_diff(b->populations(), a->populations()) == 0.0, "30 steps after the restart: %.1e",
        rel_diff(b->populations(), a->populations()));
  std::filesystem::remove(path);
}

// ---------------------------------------------------------------------------
template <class Fn>
bool throws(Fn&& fn, const char* text) {
  try {
    fn();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(text) != std::string::npos) return true;
    std::printf("  message: %s\n", e.what());
  }
  return false;
}

void errors(Device d) {
  std::printf("Errors\n");
  auto s = lattiflow::make_refined_solver(config(Lattice::D2Q9, d, 32, 32, 1, 0.8));
  const Vec one(1024, 1.0);
  check(throws([&] { s->set_fields(kOne, {}); }, "build"), "set_fields before build() (%.0f)", 1);
  s->build({}, {});
  check(throws([&] { s->set_fields(one, one); }, "expected dim*nx*ny*nz"), "size of u (%.0f)", 1);
  check(throws([&] { s->set_fields(Vec(3), one); }, "expected nx*ny*nz"), "size of rho (%.0f)", 1);
  check(throws([&] { s->set_populations(one); }, "expected nx*ny*nz*9"), "populations (%.0f)", 1);
  check(throws([&] { s->populations(0); }, "add_scalar"), "no scalar (%.0f)", 1);
  check(throws([&] { s->set_tau(0.5); }, "tau must be > 0.5"), "tau (%.0f)", 1);
  check(throws([&] { s->set_scalar_diffusivity(0, 0.0); }, "must be > 0"), "diffusivity (%.0f)", 1);
  check(throws([&] { s->set_brinkman(Vec(3)); }, "expected nx*ny*nz"), "size of alpha (%.0f)", 1);
  check(throws([&] { s->set_brinkman(Vec(1024, -1.0)); }, "finite and >= 0"), "alpha < 0 (%.0f)", 1);
  s->set_brinkman(one);
  check(throws([&] { s->set_sponge(lattiflow::RefinedSponge{}); }, "Brinkman"),
        "sponge with a Brinkman field (%.0f)", 1);
  s->add_porous({0.5, 1.0});
  check(throws([&] { s->run(1); }, "porous zones"), "Brinkman field with porous zones (%.0f)", 1);
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::vector<Device> devices = {Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);
  for (Device d : devices) {
    matches_regular(Lattice::D2Q9, d, Collision::BGK, false);
    matches_regular(Lattice::D2Q9, d, Collision::TRT, false);
    matches_regular(Lattice::D2Q9, d, Collision::BGK, true);
    matches_regular(Lattice::D3Q19, d, Collision::BGK, false);
    taylor_green(d);
    shear_wave(d);
    round_trip(d);
    brinkman(d);
    checkpoint(d);
    errors(d);
  }
  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

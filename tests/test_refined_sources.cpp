// Validation of scalar source terms (set_scalar_source) and sponge layers
// (set_sponge) on the block-refined solver, docs/source-sponge-guide.md §5.
//
//  1. No refinement: the refined solver reproduces the regular solver with
//     the same sources and sponge (rate, velocity term, per-cell field;
//     sponge with a target velocity, a scalar target value and a target
//     profile; buoyancy; a source changed during the run) to round-off.
//  2. Two levels, uniform state (the per-level scaling of the rates):
//     a. a body force balanced by a sponge, and a source balanced by the
//        sponge of the scalar: steady, and uniform across the interface, to
//        round-off;
//     b. a uniform source: C = C0 + Q t per level-0 step on both levels
//        (round-off away from the interface);
//     c. a uniform sponge: a difference to the target shrinks per level-0
//        step by (1 - r/2) / (1 + r/2) on level 0 and by
//        ((1 - r/4) / (1 + r/4))^2 on level 1 (round-off away from the
//        interface).
//  3. Two levels, fields: a localized source and a sponge layer that both
//     cross the level interfaces, in a channel; against the regular solver on
//     the coarse and on the fine grid.
//  4. Checkpoint: a restart with the terms set again continues bit for bit.
//  5. A zero rate and a zero source count as nothing set; errors.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"

namespace {

using lattiflow::Boundary, lattiflow::BoundaryType, lattiflow::CellId, lattiflow::Collision,
    lattiflow::Device, lattiflow::Lattice, lattiflow::Precision, lattiflow::RefinedScalarSource,
    lattiflow::RefinedSponge, lattiflow::ScalarSource, lattiflow::Sponge;

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[200];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

lattiflow::Config config(Lattice l, Precision p, Device d, int nx, int ny, int nz, double tau,
                         Collision collision = Collision::BGK) {
  lattiflow::Config c;
  c.collision = collision;
  c.lattice = l;
  c.precision = p;
  c.device = d;
  c.nx = nx;
  c.ny = ny;
  c.nz = nz;
  c.tau = tau;
  return c;
}

lattiflow::Refinement boxes(std::vector<lattiflow::RefineBox> b) {
  lattiflow::Refinement r;
  r.boxes = std::move(b);
  return r;
}

double max_diff(const std::vector<double>& a, const std::vector<double>& b) {
  double m = 0;
  for (std::size_t k = 0; k < a.size(); ++k) m = std::max(m, std::abs(a[k] - b[k]));
  return m;
}
double max_abs(const std::vector<double>& a) {
  double m = 0;
  for (double v : a) m = std::max(m, std::abs(v));
  return m;
}

// ---------------------------------------------------------------------------
// 1. Without refinement the two solvers agree
// ---------------------------------------------------------------------------
void matches_regular(Lattice l, Precision p, Device d, Collision collision = Collision::BGK) {
  const bool is3d = l != Lattice::D2Q9;
  const int nx = is3d ? 32 : 64, ny = is3d ? 16 : 48, nz = is3d ? 16 : 1;
  const int steps = is3d ? 200 : 500;
  const std::size_t n = std::size_t(nx) * ny * nz;
  const lattiflow::Config cfg = config(l, p, d, nx, ny, nz, 0.8, collision);

  // per-cell inputs (nx, ny, nz), C order
  std::vector<double> q(n), profile(n), uprofile((is3d ? 3 : 2) * n, 0.0), force(uprofile);
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z) {
        const std::size_t k = (std::size_t(x) * ny + y) * nz + z;
        const double r2 = (x - 20.0) * (x - 20.0) + (y - ny / 2.0) * (y - ny / 2.0);
        q[k] = 2e-4 * std::exp(-r2 / 18.0);
        profile[k] = 0.1 + 0.01 * y;
        uprofile[k] = 0.03 * y / ny;  // u_x target; the other components 0
        for (std::size_t a = 0; a < force.size() / n; ++a)  // set_body_force_field
          force[a * n + k] = 2e-6 * std::sin(2 * M_PI * (x + 2.0 * y + 3.0 * z + a) / 16);
      }
  Sponge sponge;
  sponge.rate = lattiflow::sponge_ramp({nx, ny, nz}, {0, 12, 0, 0, 0, 0}, 0.05);
  sponge.velocity_field = uprofile;
  sponge.scalars = {0.2};
  sponge.scalar_fields = {{}, profile};
  ScalarSource s0, s1, s0b;
  s0.rate = 1e-5;
  s0.velocity = {0.05, -0.02, 0.0};
  s0.field = q;
  s1.rate = -2e-5;
  s0b.rate = 3e-5;  // replaces s0 half way

  const auto walls = [ny](double y) { return y < 1.0 ? 1 : y > ny - 1.0 ? 2 : 0; };
  Boundary hot{BoundaryType::Wall}, cold{BoundaryType::Wall};
  hot.scalar_bc[0] = lattiflow::ScalarBC::Value;
  hot.scalar_value[0] = 1.0;

  auto ref = lattiflow::make_refined_solver(cfg);
  ref->add_boundary(hot);
  ref->add_boundary(cold);
  ref->add_scalar(0.05);
  ref->add_scalar(0.02);
  ref->build(
      [&](std::size_t m, const double*, const double* y, const double*, CellId* ids) {
        for (std::size_t k = 0; k < m; ++k) ids[k] = CellId(walls(y[k]));
      },
      {});
  auto reg = lattiflow::make_solver(cfg);
  reg->add_boundary(hot);
  reg->add_boundary(cold);
  reg->add_scalar(0.05);
  reg->add_scalar(0.02);
  std::vector<CellId> ids(n, lattiflow::kFluid);
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z) ids[(std::size_t(x) * ny + y) * nz + z] = CellId(walls(y + 0.5));
  reg->set_geometry(ids);

  const auto setup = [&](auto& sim) {
    sim.set_body_force(2e-6, 0.0, 0.0);
    sim.set_body_force_field(force);
    sim.set_sponge(sponge);
    sim.set_scalar_source(0, s0);
    sim.set_uniform(1.0, 0.03, 0.0, 0.0);
    sim.set_scalar_uniform(0.3, 0);
    sim.set_scalar_uniform(0.4, 1);
    sim.set_scalar_source(1, s1);  // after the initial value
    sim.run(steps / 2);
    sim.set_scalar_source(0, s0b);
    sim.run(steps - steps / 2);
  };
  setup(*ref);
  setup(*reg);

  const auto ur = ref->velocity(0), ug = reg->velocity();
  const double du = max_diff(ur, ug) / max_abs(ug);
  const double dr = max_diff(ref->density(0), reg->density());
  const double d0 = max_diff(ref->scalar(0, 0), reg->scalar(0));
  const double d1 = max_diff(ref->scalar(0, 1), reg->scalar(1));
  const double dt = std::abs(ref->total_scalar(0) - reg->total_scalar(0)) / double(n);
  std::printf("No refinement vs regular solver, sources and sponge (%s %s %s on %s)\n",
              lattiflow::to_string(l).c_str(), lattiflow::to_string(collision).c_str(),
              lattiflow::to_string(p).c_str(), lattiflow::to_string(d).c_str());
  // the standard of test_refined.cpp (matches_regular_solver, scalar_matches_regular)
  const double tol = p == Precision::Single ? 1e-5 : 1e-12;
  check(du < tol, "max |u_refined - u_regular| / u_max = %.2e", du);
  check(dr < tol, "max |rho_refined - rho_regular| = %.2e", dr);
  check(d0 < tol, "scalar 0 (rate + velocity term + field, then changed; sponge value): %.2e", d0);
  check(d1 < tol, "scalar 1 (rate, sponge profile): max difference %.2e", d1);
  check(dt < tol, "total_scalar(0) / cells: difference %.2e", dt);
}

// ---------------------------------------------------------------------------
// 2. Two levels, uniform state
// ---------------------------------------------------------------------------
// A periodic box, its left half on level 1: 64 x 32 (x 32 in 3D).
struct Box {
  static constexpr int NX = 64, NY = 32;
  std::unique_ptr<lattiflow::RefinedSolver> sim;
  int nz;
  Box(Lattice l, Device d, Collision collision = Collision::BGK) : nz(l == Lattice::D2Q9 ? 1 : 32) {
    sim = lattiflow::make_refined_solver(config(l, Precision::Double, d, NX, NY, nz, 0.8, collision));
    sim->add_scalar(0.05);
    sim->add_scalar(0.02);
    sim->build({}, boxes({{{0, 0, 0}, {32, double(NY), double(nz)}, 1}}));
  }
  // max |field - value| over the cells of each level; far: only the cells
  // more than `far` level-0 cells from the interfaces at x = 0 (= 64) and 32.
  // what: 0 .. 2 velocity component, 3 + s scalar s.
  double error(int what, const std::function<double(int level)>& value, double far = 0.0) const {
    double e = 0;
    for (int M = 0; M < sim->num_levels(); ++M) {
      const int nx = NX << M, ny = NY << M, n3 = nz == 1 ? 1 : nz << M;
      const std::size_t N = std::size_t(nx) * ny * n3;
      const auto f = what < 3 ? sim->velocity(M) : sim->scalar(M, what - 3);
      const auto lev = sim->level_map(M);
      const std::size_t off = what < 3 ? what * N : 0;
      for (int x = 0; x < nx; ++x) {
        const double xc = (x + 0.5) / (1 << M);
        if (std::min({std::abs(xc), std::abs(xc - 32.0), std::abs(xc - 64.0)}) <= far) continue;
        for (std::size_t k = std::size_t(x) * ny * n3; k < std::size_t(x + 1) * ny * n3; ++k)
          if (lev[k] == M) e = std::max(e, std::abs(f[off + k] - value(M)));
      }
    }
    return e;
  }
};

// a. A body force balanced by the sponge, sources balanced by the sponge of
// the scalars: the uniform steady state u = ut + F / (sig rho),
// C = Ct + Q / sig. It stays uniform across the interface only if force,
// rate and source are scaled alike per level.
// force = false: no body force, u = ut. Then the scalars start exactly in
// their steady state. With a force they start with a flux that is off by the
// half sponge force (set_scalar takes rho u from the populations minus half
// the uniform force only, on both solvers), which leaves a small transient at
// the interface that the sponge removes.
void balance(Lattice l, Device d, bool force, Collision collision = Collision::BGK) {
  const bool is3d = l != Lattice::D2Q9;
  Box b(l, d, collision);
  const double sig = 0.02, f = force ? 1.0 : 0.0;
  const double F[3] = {1e-5 * f, -5e-6 * f, is3d ? 2e-6 * f : 0.0};
  const double ut[3] = {0.01, 0.005, is3d ? -0.004 : 0.0};
  double u[3];
  for (int a = 0; a < 3; ++a) u[a] = ut[a] + F[a] / sig;
  const double g[3] = {0.02, 0.01, 0.0}, Q0 = 1e-4, Q1 = g[0] * u[0] + g[1] * u[1];
  const double C0 = 0.3 + Q0 / sig, C1 = -0.1 + Q1 / sig;
  const std::size_t n = std::size_t(Box::NX) * Box::NY * b.nz;
  Sponge sp;  // the arrays of Solver on the level-0 grid
  sp.rate.assign(n, sig);
  sp.velocity = {ut[0], ut[1], ut[2]};
  sp.scalars = {0.3, -0.1};
  ScalarSource s0, s1;
  s0.rate = Q0;
  s1.velocity = {g[0], g[1], g[2]};
  b.sim->set_body_force(F[0], F[1], F[2]);
  b.sim->set_sponge(sp);
  b.sim->set_scalar_source(0, s0);
  b.sim->set_scalar_source(1, s1);
  b.sim->set_uniform(1.0, u[0], u[1], u[2]);
  b.sim->set_scalar_uniform(C0, 0);
  b.sim->set_scalar_uniform(C1, 1);
  const int steps = is3d ? 40 : 200;
  b.sim->run(steps);
  double eu = 0;
  for (int a = 0; a < (is3d ? 3 : 2); ++a)
    eu = std::max(eu, b.error(a, [&](int) { return u[a]; }) / std::abs(u[0]));
  const double e0 = b.error(3, [&](int) { return C0; }) / C0;
  const double e1 = b.error(4, [&](int) { return C1; }) / std::abs(C1);
  std::printf("Two levels, %ssources balanced by the sponge (%s %s on %s, %d levels)\n",
              force ? "force and " : "", lattiflow::to_string(l).c_str(), lattiflow::to_string(collision).c_str(),
              lattiflow::to_string(d).c_str(), b.sim->num_levels());
  check(eu < 1e-12, "velocity stays u = ut + F / sig on both levels: max error %.2e", eu);
  const double ts = !force ? 1e-12 : is3d ? 1e-6 : 1e-8;  // measured with a force: 2e-9 (2D), 1.3e-7 (3D)
  check(e0 < ts, "scalar with a constant source stays Ct + Q / sig: max error %.2e", e0);
  check(e1 < ts, "scalar with a velocity source stays Ct + g.u / sig: max error %.2e", e1);
}

// b. A uniform source in a uniform flow: C = C0 + Q t per level-0 step on both
// levels. Away from the interface the growth is exact. At the interface the
// records of the level coupling start one step ahead (as for a body force
// that starts with the run), which leaves a small bounded offset; the rate
// between two later times is the test there.
void growth(Device d) {
  Box b(Lattice::D2Q9, d);
  const double ux = 0.02, uy = -0.01, Q0 = 1e-3, g[2] = {0.5, 0.25}, c0 = 0.5;
  const double Q1 = g[0] * ux + g[1] * uy;
  RefinedScalarSource s0, s1;
  s0.rate = Q0;
  s1.velocity = {g[0], g[1], 0.0};
  b.sim->set_uniform(1.0, ux, uy, 0.0);
  b.sim->set_scalar_source(0, s0);
  b.sim->set_scalar_source(1, s1);
  b.sim->set_scalar_uniform(c0, 0);
  b.sim->set_scalar_uniform(c0, 1);
  std::printf("Two levels, uniform source (%s)\n", lattiflow::to_string(d).c_str());
  const int n = 8;
  b.sim->run(n);
  const double f0 = b.error(3, [&](int) { return c0 + Q0 * n; }, 12.0) / (Q0 * n);
  const double f1 = b.error(4, [&](int) { return c0 + Q1 * n; }, 12.0) / (Q1 * n);
  check(f0 < 1e-12, "constant source, 8 steps, away from the interface: error %.2e of Q t", f0);
  check(f1 < 1e-12, "velocity source, 8 steps, away from the interface: error %.2e of Q t", f1);
  const double a0 = b.error(3, [&](int) { return c0 + Q0 * n; }) / Q0;
  check(a0 < 0.2, "every cell, 8 steps: max offset %.3f Q (the start of the coupling)", a0);
  // The rate between two later times, cell by cell on both levels.
  b.sim->run(200 - n);
  std::vector<std::vector<double>> c1;
  for (int M = 0; M < 2; ++M) c1.push_back(b.sim->scalar(M, 0));
  b.sim->run(200);
  double er = 0;
  for (int M = 0; M < 2; ++M) {
    const auto c2 = b.sim->scalar(M, 0);
    const auto lev = b.sim->level_map(M);
    for (std::size_t k = 0; k < c2.size(); ++k)
      if (lev[k] == M) er = std::max(er, std::abs((c2[k] - c1[M][k]) / (200 * Q0) - 1.0));
  }
  check(er < 1e-4, "growth between t = 200 and 400 in every cell: rate error %.2e", er);
}

// c. A uniform sponge on a uniform offset from the target: per level-0 step
// the offset shrinks by (1 - r/2) / (1 + r/2) on level 0 and by
// ((1 - r/4) / (1 + r/4))^2 on level 1 (two steps at rate r/2): both are
// exp(-r) to second order, and they differ by r^3 / 16 per step. The level
// coupling interpolates linearly in time, so the levels cannot stay equal
// to round-off; away from the interface each follows its own factor exactly.
void decay(Device d) {
  Box b(Lattice::D2Q9, d);
  const double r = 0.05, ut[2] = {0.01, -0.005}, u0[2] = {0.03, 0.01}, ct = 0.2, c0 = 1.0;
  RefinedSponge sp;
  sp.rate = [r](std::size_t n, const double*, const double*, const double*, double* v) {
    std::fill(v, v + n, r);
  };
  sp.velocity = {ut[0], ut[1], 0.0};
  sp.scalars = {ct};
  b.sim->set_sponge(sp);
  b.sim->set_uniform(1.0, u0[0], u0[1], 0.0);
  b.sim->set_scalar_uniform(c0, 0);
  const int n = 8;
  b.sim->run(n);
  const double coarse = std::pow((1 - r / 2) / (1 + r / 2), n);
  const double fine = std::pow((1 - r / 4) / (1 + r / 4), 2 * n);
  const auto factor = [&](int M) { return M == 0 ? coarse : fine; };
  std::printf("Two levels, uniform sponge, rate %.2f (%s)\n", r, lattiflow::to_string(d).c_str());
  double eu = 0;
  for (int a = 0; a < 2; ++a)
    eu = std::max(eu, b.error(a, [&](int M) { return ut[a] + (u0[a] - ut[a]) * factor(M); }, 12.0) /
                          std::abs(u0[a] - ut[a]));
  const double ec =
      b.error(3, [&](int M) { return ct + (c0 - ct) * factor(M); }, 12.0) / (c0 - ct);
  check(eu < 1e-12, "velocity, 8 steps, away from the interface, each level's factor: %.2e", eu);
  check(ec < 1e-12, "scalar, 8 steps, away from the interface, each level's factor: %.2e", ec);
  std::printf("       factors after 8 steps: level 0 %.12f, level 1 %.12f, exp(-r t) %.12f\n",
              coarse, fine, std::exp(-r * n));
  // every cell against exp(-r t), over a longer time
  const int more = 40;
  b.sim->run(more - n);
  const double ex = std::exp(-r * more);
  double au = 0;
  for (int a = 0; a < 2; ++a)
    au = std::max(au, b.error(a, [&](int) { return ut[a] + (u0[a] - ut[a]) * ex; }) /
                          (std::abs(u0[a] - ut[a]) * ex));
  const double ac = b.error(3, [&](int) { return ct + (c0 - ct) * ex; }) / ((c0 - ct) * ex);
  // level 0 alone: 1 - f0^40 / e^-2 = 4.2e-4 (rate error r^2 / 12). Measured:
  // 5.4e-3 (velocity), 1.5e-3 (scalar). The start of the coupling at the
  // interface sends out a sound wave (density above: 3e-5), whose velocity the
  // sponge damps at half its rate, so it stands out against exp(-r t) later.
  double dr = 0;
  for (double v : b.sim->density(0)) dr = std::max(dr, std::abs(v - 1.0));
  std::printf("       density at t = 40: max |rho - 1| = %.2e\n", dr);
  check(au < 1e-2, "velocity offset at t = 40, every cell, against exp(-r t): %.2e", au);
  check(ac < 3e-3, "scalar offset at t = 40, every cell, against exp(-r t): %.2e", ac);
}

// ---------------------------------------------------------------------------
// 3. Two levels, fields that cross the interfaces
// ---------------------------------------------------------------------------
// Channel 128 x 32 (walls in the bottom and top rows), periodic in x, driven
// by a body force. A sponge layer of 32 cells in front of x = 128 holds the
// flow back and takes the scalar out; a Gaussian source of the scalar sits at
// (88, 16). The box [64, 112) x [0, 16) is refined: the source lies on its
// upper edge, the layer starts inside it and leaves through its right edge.
namespace layer {
constexpr int NX = 128, NY = 32;
constexpr double tau = 0.8, F = 2e-5, D = 0.05, smax = 0.05, width = 32.0, q0 = 1e-4;
double rate(double x) {
  const double dist = NX - x;
  return dist < width ? smax * (1 - dist / width) * (1 - dist / width) : 0.0;
}
double source(double x, double y, double ys) {
  return q0 * std::exp(-((x - 88.0) * (x - 88.0) + (y - ys) * (y - ys)) / 32.0);
}

// The regular solver on the grid of level M (acoustic scaling: tau - 1/2 and
// the diffusivity times 2^M, force, rates and source times 2^-M, 2^M steps).
std::unique_ptr<lattiflow::Solver> regular(Device d, int M, int steps, double ys, bool control = false) {
  const int s = 1 << M, nx = NX * s, ny = NY * s;
  auto sim = lattiflow::make_solver(
      config(Lattice::D2Q9, Precision::Double, d, nx, ny, 1, s * (tau - 0.5) + 0.5));
  const CellId wall = sim->add_boundary({BoundaryType::Wall});
  std::vector<CellId> ids(std::size_t(nx) * ny, lattiflow::kFluid);
  Sponge sp;
  ScalarSource src;
  sp.rate.resize(ids.size());
  src.field.resize(ids.size());
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y) {
      const double xc = (x + 0.5) / s, yc = (y + 0.5) / s;
      if (yc < 1.0 || yc > NY - 1.0) ids[x * ny + y] = wall;
      sp.rate[x * ny + y] = rate(xc) / s;
      src.field[x * ny + y] = source(xc, yc, ys) / s;
    }
  if (!control) sp.scalars = {0.0};
  sim->set_geometry(ids);
  sim->set_body_force(F / s, 0.0);
  sim->add_scalar(D * s);
  sim->set_sponge(sp);
  if (control) {  // no source: the same Gaussian as the initial value
    std::vector<double> c0(src.field);
    for (double& v : c0) v *= 500.0 * s;
    sim->set_scalar(c0, 0);
  } else {
    sim->set_scalar_source(0, src);
  }
  sim->run(steps * s);
  return sim;
}

std::unique_ptr<lattiflow::RefinedSolver> refined(Device d, bool refine, double ys, bool control = false) {
  auto sim = lattiflow::make_refined_solver(config(Lattice::D2Q9, Precision::Double, d, NX, NY, 1, tau));
  const CellId wall = sim->add_boundary({BoundaryType::Wall});
  sim->add_scalar(D);
  sim->build(
      [=](std::size_t n, const double*, const double* y, const double*, CellId* ids) {
        for (std::size_t k = 0; k < n; ++k) ids[k] = y[k] < 1.0 || y[k] > NY - 1.0 ? wall : 0;
      },
      refine ? boxes({{{64, 0, 0}, {112, 16, 0}, 1}}) : lattiflow::Refinement{});
  sim->set_body_force(F, 0.0);
  RefinedSponge sp;
  sp.rate = [](std::size_t n, const double* x, const double*, const double*, double* v) {
    for (std::size_t k = 0; k < n; ++k) v[k] = rate(x[k]);
  };
  if (!control) sp.scalars = {0.0};
  RefinedScalarSource src;
  src.field = [ys](std::size_t n, const double* x, const double* y, const double*, double* v) {
    for (std::size_t k = 0; k < n; ++k) v[k] = source(x[k], y[k], ys);
  };
  sim->set_sponge(sp);
  if (control)  // no source: the same Gaussian as the initial value
    sim->set_scalar(
        [ys](std::size_t n, const double* x, const double* y, const double*, double* v) {
          for (std::size_t k = 0; k < n; ++k) v[k] = 500.0 * source(x[k], y[k], ys);
        },
        0);
  else
    sim->set_scalar_source(0, src);
  return sim;
}

// 2 x 2 averages of a fine field (2 NX, 2 NY) on the level-0 grid.
std::vector<double> restrict2(const std::vector<double>& f) {
  std::vector<double> c(std::size_t(NX) * NY);
  for (int x = 0; x < NX; ++x)
    for (int y = 0; y < NY; ++y)
      c[x * NY + y] = 0.25 * (f[(2 * x) * 2 * NY + 2 * y] + f[(2 * x) * 2 * NY + 2 * y + 1] +
                              f[(2 * x + 1) * 2 * NY + 2 * y] + f[(2 * x + 1) * 2 * NY + 2 * y + 1]);
  return c;
}
// max |a - b| over the fluid cells of the level-0 grid (inside the box only, or everywhere)
double diff(const std::vector<double>& a, const std::vector<double>& b, bool box) {
  double e = 0;
  for (int x = box ? 64 : 0; x < (box ? 112 : NX); ++x)
    for (int y = 1; y < (box ? 16 : NY - 1); ++y)
      e = std::max(e, std::abs(a[x * NY + y] - b[x * NY + y]));
  return e;
}
}  // namespace layer

void fields(Device d, double ys) {
  using namespace layer;
  const int steps = 3000;
  auto ref = refined(d, true, ys);
  ref->run(steps);
  const auto coarse = regular(d, 0, steps, ys), fine = regular(d, 1, steps, ys);
  // u_x and C on the level-0 grid (finer data averaged)
  const auto slice = [](const std::vector<double>& v) {  // component x comes first
    return std::vector<double>(v.begin(), v.begin() + v.size() / 2);
  };
  const auto ur = slice(ref->velocity(0)), uc = slice(coarse->velocity());
  const auto uf = restrict2(slice(fine->velocity()));
  const auto cr = ref->scalar(0, 0), cc = coarse->scalar(0), cf = restrict2(fine->scalar(0));
  const double um = max_abs(uf), cm = max_abs(cf);
  std::printf("Two levels, sponge layer across the interfaces, source at y = %g (%s, %d levels, "
              "%d blocks; u_max = %.4f, C_max = %.4f)\n",
              ys, lattiflow::to_string(d).c_str(), ref->num_levels(), int(ref->blocks().size()), um, cm);
  const double urf = diff(ur, uf, false) / um, urc = diff(ur, uc, false) / um;
  const double ucf = diff(uc, uf, false) / um;
  const double crf = diff(cr, cf, false) / cm, crc = diff(cr, cc, false) / cm;
  const double ccf = diff(cc, cf, false) / cm;
  std::printf("       u: refined - fine %.2e, refined - coarse %.2e, coarse - fine %.2e (of u_max)\n",
              urf, urc, ucf);
  std::printf("       C: refined - fine %.2e, refined - coarse %.2e, coarse - fine %.2e (of C_max)\n",
              crf, crc, ccf);
  const double bu = diff(ur, uf, true) / um, buc = diff(uc, uf, true) / um;
  const double bc = diff(cr, cf, true) / cm, bcc = diff(cc, cf, true) / cm;
  std::printf("       inside the refined box: u refined - fine %.2e (coarse - fine %.2e), "
              "C refined - fine %.2e (coarse - fine %.2e)\n", bu, buc, bc, bcc);
  // Control: the same Gaussian as the initial value of the scalar, no source
  // and no sponge on the scalar. It shows what the level coupling of a
  // diffusing scalar gives by itself.
  auto cref = refined(d, true, ys, true);
  cref->run(steps);
  const auto ccoarse = regular(d, 0, steps, ys, true), cfine = regular(d, 1, steps, ys, true);
  const auto kf = restrict2(cfine->scalar(0));
  const double km = max_abs(kf);
  const double krf = diff(cref->scalar(0, 0), kf, false) / km, kcf = diff(ccoarse->scalar(0), kf, false) / km;
  std::printf("       control without source (C_max = %.4f): refined - fine %.2e, coarse - fine %.2e\n",
              km, krf, kcf);
  // Measured (source at y = 8 / 16): u 9.0e-3 of u_max everywhere, the value of
  // the coarse grid outside the box, and 2.3e-3 inside it (coarse: 4.4e-3);
  // C 3.4e-3 / 7.2e-3 of C_max, the same as the control (3.4e-3 / 7.2e-3): the
  // error of C is that of the level coupling of a diffusing scalar, which
  // carries C and its flux but not the second moments of its populations.
  check(urf < 1.5e-2, "u_x, refined against the fine regular grid: %.2e of u_max", urf);
  check(bu < buc, "u_x inside the refined box is closer to the fine grid than the coarse grid is (%.2f)",
        bu / buc);
  check(crf < 1e-2, "C, refined against the fine regular grid: %.2e of C_max", crf);
  check(crf < 1.5 * krf, "C error with the source and the sponge / C error of the control: %.2f",
        crf / krf);
  // one level, functions as input: the regular solver with the arrays
  auto one = refined(d, false, ys);
  one->run(steps);
  const double o = std::max(max_diff(slice(one->velocity(0)), uc) / um, max_diff(one->scalar(0, 0), cc));
  check(o < 1e-12, "one level, functions of position == regular solver with arrays: %.2e", o);
}

// ---------------------------------------------------------------------------
// 4. Checkpoint
// ---------------------------------------------------------------------------
void checkpoint(Device d) {
  const std::string path = "test_refined_sources.chk";
  auto a = layer::refined(d, true, 16.0);
  a->run(100);
  a->save_checkpoint(path);
  a->run(100);
  auto b = layer::refined(d, true, 16.0);  // the same script, sponge and source included
  b->load_checkpoint(path);
  b->run(100);
  std::remove(path.c_str());
  const double du = max_diff(a->velocity(1), b->velocity(1));
  const double dc = max_diff(a->scalar(1, 0), b->scalar(1, 0));
  std::printf("Checkpoint with a sponge and a source set again (%s)\n",
              lattiflow::to_string(d).c_str());
  check(du == 0.0 && dc == 0.0 && b->time_step() == 200,
        "restart continues bit for bit (max difference %g)", std::max(du, dc));
}

// ---------------------------------------------------------------------------
// 5. Nothing set; errors
// ---------------------------------------------------------------------------
template <class Fn>
bool throws(Fn&& fn, const char* text) {
  try {
    fn();
  } catch (const std::exception& e) {
    return std::string(e.what()).find(text) != std::string::npos;
  }
  return false;
}

void zeros_and_errors() {
  std::printf("Zeros count as nothing set; errors\n");
  const auto make = [](bool zeros) {
    Box b(Lattice::D2Q9, Device::CPU);
    b.sim->set_body_force(1e-6, 0.0);
    if (zeros) {
      Sponge sp;
      sp.rate.assign(std::size_t(Box::NX) * Box::NY, 0.0);
      sp.scalars = {0.5};
      b.sim->set_sponge(sp);
      ScalarSource src;
      src.field.assign(std::size_t(Box::NX) * Box::NY, 0.0);
      b.sim->set_scalar_source(0, src);
    }
    b.sim->set_scalar([](std::size_t n, const double* x, const double*, const double*, double* v) {
      for (std::size_t k = 0; k < n; ++k) v[k] = std::sin(x[k] * 0.09817477042468103);
    });
    b.sim->run(50);
    return std::move(b.sim);
  };
  const auto plain = make(false), zero = make(true);
  const double dz = std::max(max_diff(plain->velocity(1), zero->velocity(1)),
                             max_diff(plain->scalar(1, 0), zero->scalar(1, 0)));
  check(dz == 0.0, "zero rate and zero source: identical to nothing set (%g)", dz);

  Box b(Lattice::D2Q9, Device::CPU);
  const std::size_t n = std::size_t(Box::NX) * Box::NY;
  const auto with_rate = [&](double r) {
    Sponge sp;
    sp.rate.assign(n, r);
    return sp;
  };
  check(throws([&] { b.sim->set_sponge(with_rate(2.0)); }, "below 2"), "rate 2 is refused (%.0f)", 1);
  check(throws([&] { b.sim->set_sponge(with_rate(-0.1)); }, "below 2"), "negative rate (%.0f)", 1);
  check(throws([&] {
          Sponge sp;
          sp.rate.assign(n + 1, 0.1);
          b.sim->set_sponge(sp);
        }, "values"), "rate array of the wrong size (%.0f)", 1);
  check(throws([&] {
          Sponge sp = with_rate(0.1);
          sp.scalars = {0.0, 0.0, 0.0};
          b.sim->set_sponge(sp);
        }, "scalar targets"), "more scalar targets than scalars (%.0f)", 1);
  check(throws([&] { b.sim->set_scalar_source(5, ScalarSource{}); }, "out of range"),
        "source of a scalar that does not exist (%.0f)", 1);
  auto unbuilt = lattiflow::make_refined_solver(
      config(Lattice::D2Q9, Precision::Double, Device::CPU, 32, 32, 1, 0.8));
  unbuilt->add_scalar(0.05);
  check(throws([&] { unbuilt->set_sponge(RefinedSponge{}); }, "build"), "set_sponge before build() (%.0f)", 1);
  check(throws([&] { unbuilt->set_scalar_source(0, ScalarSource{1e-3}); }, "build"),
        "set_scalar_source before build() (%.0f)", 1);

  // sponge with an immersed body
  auto ib = lattiflow::make_refined_solver(
      config(Lattice::D2Q9, Precision::Double, Device::CPU, 64, 64, 1, 0.8));
  lattiflow::Polygon poly;
  for (int k = 0; k < 16; ++k)
    poly.points.push_back({32 + 4 * std::cos(k * 0.39269908169872414),
                           32 + 4 * std::sin(k * 0.39269908169872414)});
  lattiflow::GeometryOptions ibm;
  ibm.method = lattiflow::WallMethod::IBM;
  ib->add_geometry(poly, ibm);
  ib->build({}, {});
  Sponge sp;
  sp.rate.assign(64 * 64, 0.01);
  ib->set_sponge(sp);
  check(throws([&] { ib->run(1); }, "immersed"), "sponge with an immersed (IBM) body (%.0f)", 1);
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::vector<Device> devices{Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);

  for (auto d : devices) {
    for (auto p : {Precision::Double, Precision::Single}) matches_regular(Lattice::D2Q9, p, d);
    matches_regular(Lattice::D2Q9, Precision::Double, d, Collision::TRT);
    matches_regular(Lattice::D2Q9, Precision::Double, d, Collision::MRT);
    matches_regular(Lattice::D3Q19, Precision::Double, d);
    matches_regular(Lattice::D3Q27, Precision::Double, d);
    balance(Lattice::D2Q9, d, false);
    balance(Lattice::D3Q19, d, false);
    balance(Lattice::D2Q9, d, true);
    balance(Lattice::D2Q9, d, true, Collision::TRT);
    balance(Lattice::D3Q19, d, true);
    balance(Lattice::D3Q27, d, true);
    growth(d);
    decay(d);
    fields(d, 8.0);   // the source inside the refined box
    fields(d, 16.0);  // the source on the box's upper edge
    checkpoint(d);
  }
  zeros_and_errors();

  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

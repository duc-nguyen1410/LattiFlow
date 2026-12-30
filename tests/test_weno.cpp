// Validation of the finite-volume scalar with WENO5-Z (ScalarScheme::Weno5).
//
//  1. Order: a smooth wave carried once across the box by a uniform flow;
//     the error must fall by at least 2^4 per grid doubling (fifth order in
//     space; the time error is kept small by a slow flow).
//  2. Conservation: total of C to round-off, periodic and with zero-flux walls
//     (2D and 3D, double and single precision).
//  3. A uniform C stays uniform (uniform flow; channel flow between walls).
//  4. Steady conduction from a wall with a fixed value, a fixed flux or a Robin
//     condition to one with a fixed value: linear profile.
//  5. Case A of runs/weno (blob with a sharp edge, uniform flow (1, 0.5),
//     kappa = 1/70000, t = 2, N = 128): L2 error within 10% of the prototype's
//     0.0150, no value outside [0, 1] beyond 1e-6.
//  6. A lattice scalar is unchanged by a finite-volume scalar beside it.
//  7. What is not supported raises.
//  8. The mass flux of the links (link_flux.hpp): rho(t + 1) - rho(t) = - div J to
//     round-off in every cell without a boundary through which mass passes, also
//     beside walls at rest or moving along themselves, free and partial slip walls
//     and in their corners; at a velocity inlet the rest is the mass that comes in.
//  9. The state between two runs (fv_state, fv_last_window) restarts a run bit for
//     bit, and with a fixed window (set_fv_window) a run of whole windows can be split.
// 10. Limited face values: one stage of a cell beside a wall with a fixed value or a Robin condition,
//     in a stream that leaves the wall, stays within the bounds of the values around it; beside
//     one with a given flux it can leave them to the side of the flux only.
// 11. Bounds of a scheme that does not keep them (set_scalar_bounds): a square of 1 in 0, carried along
//     the diagonal, stays in [0, 1], and its total is kept.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/detail/cell/link_flux.hpp"
#include "lattiflow/detail/cell/weno_scalar.hpp"
#include "lattiflow/geometry.hpp"
#include "lattiflow/lattiflow.hpp"
#include "precisions.hpp"
#include "worst.hpp"

namespace {

using lattiflow::Boundary, lattiflow::BoundaryType, lattiflow::CellId, lattiflow::Device,
    lattiflow::Lattice, lattiflow::Precision, lattiflow::ScalarBC, lattiflow::ScalarScheme;

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[240];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

std::unique_ptr<lattiflow::Solver> make(Lattice l, Precision p, Device d, int nx, int ny, int nz,
                                        double tau = 0.8) {
  lattiflow::Config cfg;
  cfg.lattice = l;
  cfg.precision = p;
  cfg.device = d;
  cfg.nx = nx;
  cfg.ny = ny;
  cfg.nz = nz;
  cfg.tau = tau;
  return lattiflow::make_solver(cfg);
}

std::string where(Precision p, Device d) {
  return lattiflow::to_string(p) + " on " + lattiflow::to_string(d);
}

// Walls on the two faces of `axis` (whole planes of boundary cells).
void walls(lattiflow::Solver& s, int axis, const Boundary& lo, const Boundary& hi) {
  const auto [nx, ny, nz] = s.shape();
  const int n[3] = {nx, ny, nz};
  const CellId a = s.add_boundary(lo), b = s.add_boundary(hi);
  std::vector<CellId> ids(std::size_t(nx) * ny * nz, lattiflow::kFluid);
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z) {
        const int p[3] = {x, y, z};
        if (p[axis] == 0) ids[(std::size_t(x) * ny + y) * nz + z] = a;
        if (p[axis] == n[axis] - 1) ids[(std::size_t(x) * ny + y) * nz + z] = b;
      }
  s.set_geometry(ids);
}

// Fluid cells of a solver (C order).
std::vector<bool> fluid(const lattiflow::Solver& s) {
  const std::vector<CellId> g = s.geometry();
  std::vector<bool> f(g.size());
  for (std::size_t i = 0; i < g.size(); ++i) f[i] = g[i] == lattiflow::kFluid;
  return f;
}

// ---------------------------------------------------------------------------
// 1. Order on a smooth wave, C = sin(2 pi (x + y) / N), flow (u, u/2), D = 1e-9,
//    carried over (N, N/2) cells (to -C)
// ---------------------------------------------------------------------------
double wave_error(Device d, int N) {
  // slow: the window is m = 16 steps at every N, so the RK3 error (third
  // order at a fixed CFL number, here 0.05) stays below the WENO error
  constexpr double u = 0.002;
  auto s = make(Lattice::D2Q9, Precision::Double, d, N, N, 1);
  s->set_uniform(1.0, u, 0.5 * u);
  s->add_scalar(1e-9, ScalarScheme::Weno5);
  const double k = 2.0 * M_PI / N;
  std::vector<double> c(std::size_t(N) * N);
  for (int x = 0; x < N; ++x)
    for (int y = 0; y < N; ++y) c[std::size_t(x) * N + y] = std::sin(k * (x + y));
  s->set_scalar(c);
  const int steps = int(std::lround(N / u));  // shift (N, N/2): exact solution -sin
  s->run(steps);
  const std::vector<double> r = s->scalar();
  const double decay = std::exp(-1e-9 * 2.0 * k * k * steps);  // diffusion, |k|^2 = 2 k^2
  double e2 = 0;
  for (int x = 0; x < N; ++x)
    for (int y = 0; y < N; ++y) {
      const double ex = decay * std::sin(k * (x - u * steps + y - 0.5 * u * steps));
      e2 += (r[std::size_t(x) * N + y] - ex) * (r[std::size_t(x) * N + y] - ex);
    }
  return std::sqrt(e2 / (double(N) * N));
}

void order(Device d) {
  std::printf("order on a smooth wave, %s\n", where(Precision::Double, d).c_str());
  const double e32 = wave_error(d, 32), e64 = wave_error(d, 64), e128 = wave_error(d, 128);
  std::printf("  L2 error N = 32 / 64 / 128: %.3e / %.3e / %.3e\n", e32, e64, e128);
  check(e32 / e64 > 16.0, "error ratio 32 -> 64 = %.1f > 16", e32 / e64);
  check(e64 / e128 > 16.0, "error ratio 64 -> 128 = %.1f > 16", e64 / e128);
}

// ---------------------------------------------------------------------------
// 2. Conservation: decaying vortices carrying a blob, periodic or between
//    zero-flux walls along the last axis
// ---------------------------------------------------------------------------
void conservation(Lattice l, Precision p, Device d, bool with_walls) {
  const bool is3d = l != Lattice::D2Q9;
  const int N = is3d ? 24 : 64, nz = is3d ? N + (with_walls ? 2 : 0) : 1;
  const int ny = is3d ? N : N + (with_walls ? 2 : 0);
  auto s = make(l, p, d, N, ny, nz, 0.6);
  if (with_walls) walls(*s, is3d ? 2 : 1, Boundary{}, Boundary{});
  const int n = s->num_cells(), dim = is3d ? 3 : 2;
  const double U = 0.05, k = 2.0 * M_PI / N;
  std::vector<double> rho(n, 1.0), u(std::size_t(dim) * n, 0.0), c(n, 0.0);
  for (int x = 0; x < N; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z) {
        const std::size_t i = (std::size_t(x) * ny + y) * nz + z;
        u[i] = U * std::sin(k * x) * std::cos(k * y);
        u[n + i] = -U * std::cos(k * x) * std::sin(k * y);
        if (is3d) u[2 * std::size_t(n) + i] = 0.5 * U * std::sin(k * z) * std::cos(k * x);
        const double r = std::hypot(x - 0.5 * N, (is3d ? z : y) - 0.3 * N);
        c[i] = 0.5 * (1.0 - std::tanh((r - 0.15 * N) / 1.5));
      }
  s->set_fields(rho, u);
  s->add_scalar(1e-4, ScalarScheme::Weno5);
  s->set_scalar(c);
  const auto mass = [&] {
    const auto r = s->density();
    const auto id = s->geometry();
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += id[i] == lattiflow::kFluid ? double(r[i]) : 0.0;
    return sum;
  };
  const double m0 = s->total_scalar(), mass0 = mass();
  s->run(is3d ? 400 : 1500);
  // In single precision the mass of the flow itself drifts by round-off (1e-5 to 2e-5
  // here) and the total follows it, so the total per mass of fluid is checked.
  const bool dbl = p == Precision::Double;
  const double drift = std::abs(s->total_scalar() / m0 / (dbl ? 1.0 : mass() / mass0) - 1.0);
  const double tol = dbl ? 1e-12 : 1e-5;
  char what[200];
  std::snprintf(what, sizeof what, "%s %s, %s: total%s drift %%.2e < %g", lattiflow::to_string(l).c_str(),
                with_walls ? "zero-flux walls" : "periodic", where(p, d).c_str(), dbl ? "" : " per mass", tol);
  check(drift < tol, what, drift);
}

// ---------------------------------------------------------------------------
// 3. Uniform C stays uniform: uniform flow (3D, periodic) and channel flow
//    driven by a body force between zero-flux walls (2D)
// ---------------------------------------------------------------------------
void stays_uniform(Device d) {
  auto a = make(Lattice::D3Q19, Precision::Double, d, 16, 16, 16);
  a->set_uniform(1.0, 0.04, -0.02, 0.03);
  a->add_scalar(1e-3, ScalarScheme::Weno5);
  a->set_scalar_uniform(0.7);
  a->run(300);
  double dev = 0;
  for (double v : a->scalar()) dev = worst(dev, std::abs(v - 0.7));
  check(dev < 1e-13, "uniform flow (3D): max |C - C0| = %.2e < 1e-13", dev);

  auto b = make(Lattice::D2Q9, Precision::Double, d, 32, 34, 1);
  walls(*b, 1, Boundary{}, Boundary{});
  b->set_body_force(1e-5, 0.0);
  b->set_uniform(1.0, 0.0, 0.0);
  b->add_scalar(1e-3, ScalarScheme::Weno5);
  b->set_scalar_uniform(1.0);
  b->run(3000);
  const std::vector<bool> f = fluid(*b);
  const std::vector<double> c = b->scalar();
  dev = 0;
  for (std::size_t i = 0; i < c.size(); ++i)
    if (f[i]) dev = worst(dev, std::abs(c[i] - 1.0));
  const double ux = b->velocity()[std::size_t(16) * 34 + 17];
  std::printf("  channel: centre velocity %.3e\n", ux);
  check(dev < 1e-13, "channel flow between walls (2D): max |C - 1| = %.2e < 1e-13", dev);
}

// ---------------------------------------------------------------------------
// 4. Steady conduction from C = 1 (y = 0) to C = 0 (top): the flux is q = D / H, and a
//    Robin wall with the coefficient h needs C_inf = 1 + q / h
// ---------------------------------------------------------------------------
void conduction(Device d) {
  constexpr int H = 16;
  constexpr double D = 0.05, q = D / H, h = 0.1;
  struct Hot {
    ScalarBC rule;
    double value;
    const char* name;
  };
  for (const Hot& w : {Hot{ScalarBC::Value, 1.0, "a fixed value"}, Hot{ScalarBC::Flux, q, "a fixed flux"},
                       Hot{ScalarBC::Robin, 1.0 + q / h, "a Robin condition"}}) {
    auto s = make(Lattice::D2Q9, Precision::Double, d, 4, H + 2, 1);
    Boundary hot, cold;
    hot.scalar_bc[0] = w.rule;
    hot.scalar_value[0] = w.value;
    hot.scalar_transfer[0] = h;
    cold.scalar_bc[0] = ScalarBC::Value;
    walls(*s, 1, hot, cold);
    s->add_scalar(D, ScalarScheme::Weno5);
    s->run(60000);
    const std::vector<double> c = s->scalar();
    double err = 0;
    for (int x = 0; x < 4; ++x)
      for (int y = 1; y <= H; ++y)
        err = worst(err, std::abs(c[std::size_t(x) * (H + 2) + y] - (1.0 - (y - 0.5) / H)));
    char what[160];
    std::snprintf(what, sizeof what, "conduction from %s: max error of the linear profile %%.2e < 1e-10", w.name);
    check(err < 1e-10, what, err);
  }
}

// ---------------------------------------------------------------------------
// 5. Case A (runs/weno/ref_cases.py): blob, uniform flow (1, 0.5) in a unit box,
//    kappa = 1/70000, t = 2; lattice velocity 0.05, N = 128
// ---------------------------------------------------------------------------
double blob(double x, double y) {
  const double r = std::hypot(x - 0.5, y - 0.3);
  return 0.5 * (1.0 - std::tanh((r - 0.15) / 0.015));
}

void case_a(Device d) {
  constexpr int N = 128;
  constexpr double kappa = 1.0 / 70000, ulb = 0.05, nu = 0.01, T = 2.0;
  const double dt = ulb / N;  // dx = 1 / N
  auto s = make(Lattice::D2Q9, Precision::Double, d, N, N, 1, 0.5 + 3.0 * nu * dt * N * N);
  s->set_uniform(1.0, ulb, 0.5 * ulb);
  s->add_scalar(kappa * dt * N * N, ScalarScheme::Weno5);
  std::vector<double> c(std::size_t(N) * N);
  for (int x = 0; x < N; ++x)
    for (int y = 0; y < N; ++y) c[std::size_t(x) * N + y] = blob((x + 0.5) / N, (y + 0.5) / N);
  s->set_scalar(c);
  const int steps = int(std::lround(T / dt));
  s->run(steps);
  const std::vector<double> r = s->scalar();
  // exact: the blob is back in place (shift (2, 1)), smoothed by the heat kernel
  // of variance 2 kappa T per axis (trapezoid rule over +-7 sigma)
  const double sig = std::sqrt(2.0 * kappa * T), h = sig / 3.0;
  const int K = 21;
  double e2 = 0, r2 = 0, lo = 1e300, hi = -1e300;
  for (int x = 0; x < N; ++x)
    for (int y = 0; y < N; ++y) {
      const double px = (x + 0.5) / N, py = (y + 0.5) / N;
      double ex = 0, wsum = 0;
      for (int a = -K; a <= K; ++a)
        for (int b = -K; b <= K; ++b) {
          const double w = std::exp(-0.5 * (a * a + b * b) * h * h / (sig * sig));
          ex += w * blob(px - a * h, py - b * h);
          wsum += w;
        }
      ex /= wsum;
      const double v = r[std::size_t(x) * N + y];
      e2 += (v - ex) * (v - ex);
      r2 += ex * ex;
      lo = std::min(lo, v);
      hi = std::max(hi, v);
    }
  const double L2 = std::sqrt(e2 / r2);
  std::printf("  case A, N = %d, %d steps: L2 = %.4f (prototype 0.0150), min %.3e, max - 1 = %.3e\n",
              N, steps, L2, lo, hi - 1.0);
  check(std::abs(L2 / 0.0150 - 1.0) < 0.1, "case A: L2 error %.4f within 10%% of 0.0150", L2);
  check(lo > -1e-6, "case A: min %.2e > -1e-6", lo);
  check(hi < 1.0 + 1e-6, "case A: max - 1 = %.2e < 1e-6", hi - 1.0);
}

// ---------------------------------------------------------------------------
// 6. A lattice scalar beside a finite-volume one: bit for bit as alone
// ---------------------------------------------------------------------------
void lattice_unchanged(Device d) {
  const auto run = [&](bool with_fv) {
    auto s = make(Lattice::D2Q9, Precision::Double, d, 32, 34, 1);
    Boundary w;
    w.scalar_bc[0] = ScalarBC::Value;
    w.scalar_value[0] = 1.0;
    walls(*s, 1, w, Boundary{});
    s->set_uniform(1.0, 0.03, 0.0);
    s->add_scalar(0.02);
    if (with_fv) {
      s->add_scalar(1e-4, ScalarScheme::Weno5);
      s->set_scalar_uniform(0.5, 1);
    }
    s->run(500);
    return s->scalar(0);
  };
  check(run(false) == run(true) ? 1.0 : 0.0, "lattice scalar unchanged by a weno5 scalar beside it (%g)",
        run(false) == run(true) ? 1.0 : 0.0);
}

// ---------------------------------------------------------------------------
// 7. What is not supported raises
// ---------------------------------------------------------------------------
bool raises(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::exception& e) {
    std::printf("    (%s)\n", e.what());
    return true;
  }
  return false;
}

void unsupported(Device d) {
  {
    auto s = make(Lattice::D2Q9, Precision::Double, d, 16, 16, 1);
    check(raises([&] { s->add_scalar(0.2, ScalarScheme::Weno5); }), "diffusivity > 1/8 raises (%g)", 1);
  }
  {
    auto s = make(Lattice::D2Q9, Precision::Double, d, 16, 16, 1);
    s->add_scalar(1e-3, ScalarScheme::Weno5);
    check(raises([&] { s->populations(0); }), "populations of a weno5 scalar raise (%g)", 1);
    check(raises([&] { s->save_checkpoint("weno_test.lfc"); }), "checkpoint raises (%g)", 1);
  }
}

// ---------------------------------------------------------------------------
// 9. The state between two runs (fv_state) and the fixed window (set_fv_window)
// ---------------------------------------------------------------------------
void state_and_window(Device d) {
  const int N = 24;
  auto s = make(Lattice::D2Q9, Precision::Double, d, N, N, 1);
  const int n = s->num_cells();
  const double k = 2.0 * M_PI / N;
  std::vector<double> rho(n, 1.0), u(2 * std::size_t(n), 0.0), c(n, 0.0);
  for (int x = 0; x < N; ++x)
    for (int y = 0; y < N; ++y) {
      const std::size_t i = std::size_t(x) * N + y;
      u[i] = 0.02 * std::sin(k * x) * std::cos(k * y);
      u[n + i] = -0.02 * std::cos(k * x) * std::sin(k * y);
      c[i] = std::sin(k * x) + 0.5 * std::cos(2 * k * y);
    }
  s->set_fields(rho, u);
  s->add_scalar(0.01, ScalarScheme::Weno5);
  s->set_buoyancy(0, 1.0);
  s->set_gravity(0.0, -1e-3);
  s->set_scalar(c);
  const bool ok = s->scalar_scheme(0) == ScalarScheme::Weno5 && s->fv_window() == 0 &&
                  s->fv_last_window() == 1 && s->fv_adaptive_window() == 12;  // 1 / (8 D) = 12.5
  check(ok, "scheme, no fixed window, and the window that the flow allows (%g)", ok);
  auto st = s->fv_state(0);
  const bool twice = std::equal(st.begin(), st.begin() + n, c.begin()) &&
                     std::equal(st.begin() + n, st.end(), c.begin());
  check(twice, "fv_state after set_scalar: the values twice (%g)", twice);

  s->set_fv_window(3);
  s->run(8);  // windows of 3, 3 and 2 steps
  check(s->fv_last_window() == 2, "run(8) with windows of 3 steps: the last one has %g steps",
        s->fv_last_window());
  const auto f = s->populations(-1);
  st = s->fv_state(0);
  s->run(11);
  const auto first = s->scalar(0);
  s->set_populations(f, -1);
  s->set_fv_state(st, 0);
  s->set_fv_last_window(2);
  s->run(11);
  check(s->scalar(0) == first, "restart from populations, fv_state and fv_last_window: bit for bit (%g)",
        s->scalar(0) == first);
  s->set_populations(f, -1);
  s->set_fv_state(st, 0);
  s->set_fv_last_window(2);
  s->run(6);  // whole windows: the run can be split
  s->run(5);
  check(s->scalar(0) == first, "run(6) and run(5) = run(11) with windows of 3 steps (%g)",
        s->scalar(0) == first);

  s->set_fv_window(13);
  check(raises([&] { s->run(1); }), "a fixed window above 1 / (4 dim D) raises at run (%g)", 1);
  check(raises([&] { s->set_fv_window(-1); }), "a negative window raises (%g)", 1);
  check(raises([&] { s->set_fv_state(c, 0); }), "set_fv_state with one value per cell raises (%g)", 1);
  auto l = make(Lattice::D2Q9, Precision::Double, d, 8, 8, 1);
  l->add_scalar(0.01);
  check(raises([&] { l->fv_state(0); }), "fv_state of a lattice scalar raises (%g)", 1);
  check(raises([&] { l->fv_adaptive_window(); }), "fv_adaptive_window without a weno5 scalar raises (%g)",
        1);
}

// ---------------------------------------------------------------------------
// 11. Bounds of schemes that do not keep them (set_scalar_bounds)
// ---------------------------------------------------------------------------
void bounds(Lattice l, Precision p, Device d) {
  const int N = l == Lattice::D2Q9 ? 32 : 16, nz = l == Lattice::D2Q9 ? 1 : N;
  auto s = make(l, p, d, N, N, nz);
  s->set_uniform(1.0, 0.1, 0.1, nz > 1 ? 0.1 : 0.0);
  std::vector<double> c;
  const auto in = [&](int x) { return x >= N / 4 && x < N / 2; };
  for (int x = 0; x < N; ++x)
    for (int y = 0; y < N; ++y)
      for (int z = 0; z < nz; ++z) c.push_back(in(x) && in(y) && (nz == 1 || in(z)));
  const ScalarScheme schemes[3] = {ScalarScheme::Weno5, ScalarScheme::Centered2, ScalarScheme::Centered2};
  for (int i = 0; i < 3; ++i) {
    s->add_scalar(1e-6, schemes[i]);
    s->set_scalar(c, i);
  }
  s->set_scalar_bounds(0, 0.0, 1.0);
  s->set_scalar_bounds(1, 0.0, 1.0);
  const double total = s->total_scalar(0);
  s->run(200);
  const double eps = p == Precision::Double ? 0x1p-52 : 0x1p-23;
  const std::string at = lattiflow::to_string(l) + ", " + where(p, d);
  for (int i = 0; i < 3; ++i) {
    const auto v = s->scalar(i);
    const auto [lo, hi] = std::minmax_element(v.begin(), v.end());
    const double out = std::max(-double(*lo), double(*hi) - 1.0);
    const std::string name = at + ": " + lattiflow::detail::fv_name(schemes[i]);
    if (i == 2) {
      check(out > 0.01, (name + " without bounds leaves [0, 1] by %.2f").c_str(), out);
      continue;
    }
    check(out < 20 * eps, (name + " with bounds: outside [0, 1] by %.1f eps < 20").c_str(), out / eps);
    const double drift = std::abs(s->total_scalar(i) / total - 1.0);
    check(drift < 1000 * eps, (name + " with bounds: total drift %.1e").c_str(), drift);
  }
  check(raises([&] { s->set_scalar_bounds(0, 1.0, 1.0); }), "equal bounds raise (%g)", 1);
  const int lattice = s->add_scalar(1e-3);
  check(raises([&] { s->set_scalar_bounds(lattice, 0.0, 1.0); }), "bounds of a lattice scalar raise (%g)", 1);
}

// ---- 8. the mass flux of the links --------------------------------------
enum class Setting { Periodic, Block, FreeSlip, PartialSlip, SlipCorner, SlipWall, Lid, Cavity, Channel, Circle, Forced };
const char* name(Setting s) {
  const char* n[] = {"periodic", "blocks with corners", "free slip", "partial slip", "slip duct",
                     "slip meets wall", "moving walls", "cavity", "inlet and outlet", "interpolated circle", "force and sponge"};
  return n[int(s)];
}

template <class S>
void links(Lattice l, Device d, Setting setting) {
  constexpr int D = S::dim;
  const int n[3] = {14, 12, D == 3 ? 10 : 1};
  const double tau = 0.7;
  const auto s = make(l, Precision::Double, d, n[0], n[1], n[2], tau);
  const auto at = [&](int x, int y, int z) {
    return (std::size_t((x + n[0]) % n[0]) * n[1] + (y + n[1]) % n[1]) * n[2] + (z + n[2]) % n[2];
  };
  const std::size_t cells = std::size_t(n[0]) * n[1] * n[2];
  std::vector<double> rho(cells), u(D * cells);
  for (int x = 0; x < n[0]; ++x)
    for (int y = 0; y < n[1]; ++y)
      for (int z = 0; z < n[2]; ++z) {
        const double a = 2 * M_PI * x / n[0], b = 2 * M_PI * y / n[1], c = 2 * M_PI * z / n[2];
        rho[at(x, y, z)] = 1 + 0.01 * std::cos(a + 2 * b + c);
        u[at(x, y, z)] = 0.05 * std::sin(b + c) + 0.02;
        u[cells + at(x, y, z)] = 0.04 * std::cos(a - c);
        if (D == 3) u[2 * cells + at(x, y, z)] = 0.03 * std::sin(a + b);
      }
  std::vector<Boundary> given(1);  // by cell id
  std::vector<CellId> ids(cells, lattiflow::kFluid);
  const auto add = [&](BoundaryType type, std::array<double, 3> v = {0.0, 0.0, 0.0}) {
    Boundary b;
    b.type = type;
    b.velocity = v;
    if (type == BoundaryType::PartialSlip) b.slip_length = 0.7;
    given.push_back(b);
    return s->add_boundary(b);
  };
  const auto plane = [&](int axis, int where, CellId id) {
    for (int x = 0; x < n[0]; ++x)
      for (int y = 0; y < n[1]; ++y)
        for (int z = 0; z < n[2]; ++z)
          if ((axis == 0 ? x : axis == 1 ? y : z) == where) ids[at(x, y, z)] = id;
  };
  const double in = 0.05;
  if (setting == Setting::Block) {
    const CellId w = add(BoundaryType::Wall);
    for (int z = 0; z < n[2]; ++z) {
      if (D == 3 && (z < 3 || z > 6)) continue;
      for (int x = 4; x < 8; ++x)
        for (int y = 3; y < 7; ++y) ids[at(x, y, z)] = w;
      ids[at(11, 5, z)] = w;
      ids[at(10, 9, D == 3 && z == 6 ? 7 : z)] = w;
    }
  } else if (setting == Setting::FreeSlip || setting == Setting::PartialSlip) {
    plane(1, 0, add(setting == Setting::FreeSlip ? BoundaryType::FreeSlip : BoundaryType::PartialSlip));
  } else if (setting == Setting::SlipCorner) {
    const CellId w = add(BoundaryType::FreeSlip);
    plane(1, 0, w);
    plane(D == 3 ? 2 : 0, 0, w);
  } else if (setting == Setting::SlipWall) {
    plane(0, 0, add(BoundaryType::Wall));
    plane(1, 0, add(BoundaryType::FreeSlip));
  } else if (setting == Setting::Cavity) {
    plane(1, 0, add(BoundaryType::Wall, {0.05, 0.0, 0.0}));
    plane(0, 0, add(BoundaryType::Wall));
  } else if (setting == Setting::Lid) {
    plane(1, 0, add(BoundaryType::Wall, {0.05, 0.0, D == 3 ? 0.02 : 0.0}));
  } else if (setting == Setting::Channel) {
    plane(0, 0, add(BoundaryType::Velocity, {in, 0.0, 0.0}));
    plane(0, n[0] - 1, add(BoundaryType::Outflow));
  } else if (setting == Setting::Forced) {
    s->set_body_force(1e-4, -2e-4, 0.0);
    lattiflow::Sponge sp;
    sp.rate.assign(cells, 0.05);
    s->set_sponge(sp);
  }
  s->set_fields(rho, u);
  if (given.size() > 1) s->set_geometry(ids);
  if (setting == Setting::Circle) {
    given.push_back({});
    s->add_geometry(lattiflow::circle_polygon({6.3, 5.6}, 2.4));
  }
  s->run(20);
  const std::vector<CellId> g = s->geometry();
  std::vector<lattiflow::detail::BcEntry<double>> entries;
  for (const Boundary& b : given) entries.push_back(lattiflow::detail::make_bc_entry<double>(b, D));
  const auto table = [&](CellId id) -> const lattiflow::detail::BcEntry<double>& { return entries[id]; };
  const std::vector<double> f = s->populations();
  s->run(1);
  const std::vector<double> f1 = s->populations();
  const auto J = [&](int a, int x, int y, int z) {
    return lattiflow::detail::link_flux<S, double, true>(
        a, [&](const int(&o)[3]) { return g[at(x + o[0], y + o[1], z + o[2])]; },
        [&](const int(&o)[3], int i) { return f[at(x + o[0], y + o[1], z + o[2]) * S::Q + i]; }, table,
        3 * (tau - 0.5) / 3, 1.0);
  };
  double inner = 0, open = 0, largest = 0;
  for (int x = 0; x < n[0]; ++x)
    for (int y = 0; y < n[1]; ++y)
      for (int z = 0; z < n[2]; ++z) {
        if (g[at(x, y, z)] != lattiflow::kFluid) continue;
        double rest = 0;
        for (int i = 0; i < S::Q; ++i) rest += f1[at(x, y, z) * S::Q + i] - f[at(x, y, z) * S::Q + i];
        for (int a = 0; a < D; ++a) {
          rest += J(a, x + (a == 0), y + (a == 1), z + (a == 2)) - J(a, x, y, z);
          largest = std::max(largest, std::abs(J(a, x, y, z)));
        }
        const bool near = lattiflow::detail::fv_near_boundary<S>(
            [&](const int(&o)[3]) { return g[at(x + o[0], y + o[1], z + o[2])]; });
        if (setting == Setting::Channel && x == 1)
          open = worst(open, std::abs(rest - in));
        else if (!near || (setting != Setting::Channel && setting != Setting::Circle))
          inner = worst(inner, std::abs(rest));
      }
  std::printf("  %s, %s: largest J %.2e\n", lattiflow::to_string(l).c_str(), name(setting), largest);
  check(inner < 1e-14, "mass change + div J: %.1e", inner);
  if (setting == Setting::Channel) check(open < 1e-14, "the rest at the inlet - rho_w u_w: %.1e", open);
}

// ---- 10. one stage beside a wall -------------------------------------------
// Random values in [0, 1]; the cell loses as much as the window rules allow at most:
// (1 + kFvSlope) (mass that leaves it) + 4 D = 1.
void stage_at_a_wall(ScalarBC rule, bool in = true) {
  using namespace lattiflow::detail;
  const bool flux = rule == ScalarBC::Flux;
  std::printf("one stage of limited face values beside a wall with a %s\n",
              flux ? (in ? "flux into the fluid" : "flux out of the fluid")
                   : (rule == ScalarBC::Robin ? "Robin condition" : "fixed value"));
  std::mt19937 gen(1);
  std::uniform_real_distribution<double> random(0.0, 1.0);
  for (auto scheme : {ScalarScheme::Muscl, ScalarScheme::MusclMinmod, ScalarScheme::Upwind1}) {
    double most = 0;
    for (int k = 0; k < 200000; ++k) {
      FvAxis<double, MusclFaces::reach> x;
      for (double& v : x.v) v = k % 3 ? random(gen) : std::round(random(gen));
      const double part = random(gen), out = part / (1.0 + kFvSlope), D = (1.0 - part) / 4.0;
      const bool below = k % 2;  // the side of the wall
      (below ? x.lo : x.hi) = 1;
      FvWall<double>& w = below ? x.wlo : x.whi;
      w.value = rule == ScalarBC::Value;
      w.given = w.slope = !w.value;
      w.c = std::round(random(gen));
      if (rule == ScalarBC::Robin) w.h = std::pow(10.0, 8.0 * random(gen) - 4.0);
      if (flux) w.q = in ? random(gen) : -random(gen);
      (below ? x.jhi : x.jlo) = below ? out : -out;
      const double c = x.v[MusclFaces::reach];
      double lower, upper;
      fv_cell_fluxes(MusclFaces{scheme}, x, D, lower, upper);
      const double next = (c - (upper - lower)) / (1.0 - out);
      most = worst(worst(most, flux && !in ? 0.0 : -next), flux && in ? 0.0 : next - 1.0);
    }
    check(most < 1e-12, (fv_name(scheme) + ": outside [0, 1] by %.1e").c_str(), most);
  }
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::vector<Device> devices{Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);

  for (ScalarBC rule : {ScalarBC::Value, ScalarBC::Robin, ScalarBC::Flux}) stage_at_a_wall(rule);
  stage_at_a_wall(ScalarBC::Flux, false);
  for (auto d : devices) {
    std::printf("== %s ==\n", lattiflow::to_string(d).c_str());
    order(d);
    for (auto p : precisions())
      for (bool w : {false, true}) {
        conservation(Lattice::D2Q9, p, d, w);
        conservation(Lattice::D3Q19, p, d, w);
      }
    stays_uniform(d);
    conduction(d);
    case_a(d);
    lattice_unchanged(d);
    unsupported(d);
    state_and_window(d);
    for (auto p : precisions())
      for (auto l : {Lattice::D2Q9, Lattice::D3Q19}) bounds(l, p, d);
    for (int k = 0; k <= int(Setting::Forced); ++k) {
      const auto k_ = Setting(k);
      links<lattiflow::detail::D2Q9>(Lattice::D2Q9, d, k_);
      if (k_ == Setting::Circle) continue;
      links<lattiflow::detail::D3Q19>(Lattice::D3Q19, d, k_);
      links<lattiflow::detail::D3Q27>(Lattice::D3Q27, d, k_);
    }
  }
  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

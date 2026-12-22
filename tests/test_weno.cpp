// Validation of the finite-volume scalar with WENO5-Z (ScalarScheme::Weno5).
//
//  1. Order: a smooth wave carried once across the box by a uniform flow;
//     the error must fall by at least 2^4 per grid doubling (fifth order in
//     space; the time error is kept small by a slow flow).
//  2. Conservation: total of C to round-off, periodic and with zero-flux walls
//     (2D and 3D, double and single precision).
//  3. A uniform C stays uniform (uniform flow; channel flow between walls).
//  4. Fixed-value walls: steady conduction, linear profile.
//  5. Case A of runs/weno (blob with a sharp edge, uniform flow (1, 0.5),
//     kappa = 1/70000, t = 2, N = 128): L2 error within 10% of the prototype's
//     0.0150, no value outside [0, 1] beyond 1e-6.
//  6. A lattice scalar is unchanged by a finite-volume scalar beside it.
//  7. What is not supported raises.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "precisions.hpp"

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
  const double m0 = s->total_scalar();
  s->run(is3d ? 400 : 1500);
  const double drift = std::abs(s->total_scalar() / m0 - 1.0);
  const double tol = p == Precision::Double ? 1e-12 : 1e-5;
  char what[200];
  std::snprintf(what, sizeof what, "%s %s, %s: total drift %%.2e < %g", lattiflow::to_string(l).c_str(),
                with_walls ? "zero-flux walls" : "periodic", where(p, d).c_str(), tol);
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
  for (double v : a->scalar()) dev = std::max(dev, std::abs(v - 0.7));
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
    if (f[i]) dev = std::max(dev, std::abs(c[i] - 1.0));
  const double ux = b->velocity()[std::size_t(16) * 34 + 17];
  std::printf("  channel: centre velocity %.3e\n", ux);
  check(dev < 1e-13, "channel flow between walls (2D): max |C - 1| = %.2e < 1e-13", dev);
}

// ---------------------------------------------------------------------------
// 4. Steady conduction between walls at C = 1 (y = 0) and C = 0 (top)
// ---------------------------------------------------------------------------
void conduction(Device d) {
  constexpr int H = 16;
  auto s = make(Lattice::D2Q9, Precision::Double, d, 4, H + 2, 1);
  Boundary hot, cold;
  hot.scalar_bc[0] = cold.scalar_bc[0] = ScalarBC::Value;
  hot.scalar_value[0] = 1.0;
  cold.scalar_value[0] = 0.0;
  walls(*s, 1, hot, cold);
  s->add_scalar(0.05, ScalarScheme::Weno5);
  s->run(40000);
  const std::vector<double> c = s->scalar();
  double err = 0;
  for (int x = 0; x < 4; ++x)
    for (int y = 1; y <= H; ++y)
      err = std::max(err, std::abs(c[std::size_t(x) * (H + 2) + y] - (1.0 - (y - 0.5) / H)));
  check(err < 1e-10, "conduction between value walls: max error of the linear profile %.2e < 1e-10",
        err);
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
    std::vector<double> rate(std::size_t(s->num_cells()), 0.1);
    lattiflow::Sponge sp;
    sp.rate = rate;
    s->set_sponge(sp);
    check(raises([&] { s->run(1); }), "sponge raises at run (%g)", 1);
  }
  {
    auto s = make(Lattice::D2Q9, Precision::Double, d, 16, 16, 1);
    Boundary in;
    in.type = BoundaryType::Velocity;
    in.velocity = {0.02, 0.0, 0.0};
    Boundary out;
    out.type = BoundaryType::Pressure;
    walls(*s, 0, in, out);
    s->add_scalar(1e-3, ScalarScheme::Weno5);
    check(raises([&] { s->run(1); }), "inlet and outlet raise at run (%g)", 1);
  }
  {
    auto s = make(Lattice::D2Q9, Precision::Double, d, 16, 16, 1);
    const CellId w = s->add_boundary(Boundary{});
    std::vector<CellId> ids(std::size_t(s->num_cells()), lattiflow::kFluid);
    ids[std::size_t(8) * 16 + 8] = w;  // a body of one cell
    s->set_geometry(ids);
    s->add_scalar(1e-3, ScalarScheme::Weno5);
    check(raises([&] { s->run(1); }), "a body raises at run (%g)", 1);
  }
  {
    auto s = make(Lattice::D2Q9, Precision::Double, d, 16, 16, 1);
    Boundary f;
    f.scalar_bc[0] = ScalarBC::Flux;
    walls(*s, 1, f, Boundary{});
    s->add_scalar(1e-3, ScalarScheme::Weno5);
    check(raises([&] { s->run(1); }), "a flux boundary raises at run (%g)", 1);
  }
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::vector<Device> devices{Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);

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
  }
  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

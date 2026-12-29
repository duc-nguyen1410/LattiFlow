// HRR collision (hrr.hpp) on refined grids.
//
//  1. Without refinement: the same fields as Solver to round-off, with walls, a
//     body force and a buoyant scalar (D2Q9, D3Q19, D3Q27).
//  2. Taylor-Green vortex with a refined box inside: second order, error as BGK's.
//  3. Poiseuille flow with level edges across and along the channel: second order.
//  4. Double shear layer at low viscosity through level edges: BGK ends in NaN,
//     HRR stays bounded and loses energy at every reading.
//  5. A buoyant scalar on two levels: a run repeated gives the same numbers, and C + 1 with
//     the reference 1 the same flow to round-off.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"

#include "worst.hpp"

namespace {

using lattiflow::Collision, lattiflow::Device, lattiflow::Lattice, lattiflow::to_string;

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[200];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

lattiflow::Config config(Lattice l, Device d, int nx, int ny, int nz, double tau, Collision c) {
  lattiflow::Config cfg;
  cfg.lattice = l;
  cfg.device = d;
  cfg.nx = nx;
  cfg.ny = ny;
  cfg.nz = nz;
  cfg.tau = tau;
  cfg.collision = c;
  return cfg;
}

double max_diff(const std::vector<double>& a, const std::vector<double>& b) {
  double m = a.size() == b.size() ? 0.0 : 1e300;
  for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i)
    m = worst(m, std::abs(a[i] - b[i]));
  return m;
}

void ones(std::size_t n, const double*, const double*, const double*, double* rho) {
  for (std::size_t i = 0; i < n; ++i) rho[i] = 1.0;
}

// ---- 1. no refinement = Solver -------------------------------------------------
void equals_solver(Lattice l, Device d) {
  const int nx = 32, ny = 32, nz = l == Lattice::D2Q9 ? 1 : 16;
  auto cfg = config(l, d, nx, ny, nz, 0.52, Collision::HRR);
  cfg.hrr_sigma = 0.9;
  const auto blob = [=](double x, double y) {
    return std::exp(-((x - 16) * (x - 16) + (y - 12) * (y - 12)) / 20);
  };
  auto a = lattiflow::make_solver(cfg);
  auto b = lattiflow::make_refined_solver(cfg);
  a->add_scalar(0.01);
  b->add_scalar(0.01);
  const auto wall = a->add_boundary({});
  b->add_boundary({});
  std::vector<lattiflow::CellId> ids(std::size_t(nx) * ny * nz, 0);
  std::vector<double> c(ids.size());
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z) {
        const std::size_t i = (std::size_t(x) * ny + y) * nz + z;
        if (y == 0 || y == ny - 1) ids[i] = wall;
        c[i] = blob(x + 0.5, y + 0.5);
      }
  a->set_geometry(ids);
  b->build(
      [=](std::size_t n, const double*, const double* y, const double*, lattiflow::CellId* id) {
        for (std::size_t i = 0; i < n; ++i) id[i] = y[i] < 1 || y[i] > ny - 1 ? wall : 0;
      },
      {});
  a->set_uniform(1.0, 0, 0, 0);
  b->set_uniform(1.0, 0, 0, 0);
  a->set_scalar(c);
  b->set_scalar([=](std::size_t n, const double* x, const double* y, const double*, double* v) {
    for (std::size_t i = 0; i < n; ++i) v[i] = blob(x[i], y[i]);
  });
  a->set_gravity(0, -1e-3, 0);
  b->set_gravity(0, -1e-3, 0);
  a->set_buoyancy(0, 1.0);
  b->set_buoyancy(0, 1.0);
  a->set_body_force(1e-5, 0, 0);
  b->set_body_force(1e-5, 0, 0);
  a->run(200);
  b->run(200);
  const auto u = a->velocity();
  double umax = 0;
  for (double v : u) umax = worst(umax, std::abs(v));
  std::printf("HRR without refinement vs Solver, buoyant scalar, %s (%s)\n", to_string(l).c_str(),
              to_string(d).c_str());
  check(max_diff(u, b->velocity(0)) / umax < 1e-11, "max |u - u_solver| / u_max = %.2e",
        max_diff(u, b->velocity(0)) / umax);
  check(max_diff(a->scalar(), b->scalar(0, 0)) < 1e-11, "max |C - C_solver| = %.2e",
        max_diff(a->scalar(), b->scalar(0, 0)));
}

// ---- 2. Taylor-Green through a level edge ----------------------------------------
// Relative L2 error of u on the level-0 grid after one viscous time N^2 / (8 pi^2 nu).
double taylor_green(Lattice l, Device d, Collision k, int n) {
  const bool flat = l == Lattice::D2Q9;
  const int nz = flat ? 1 : 32;
  auto cfg = config(l, d, n, n, nz, 0.8, k);
  auto s = lattiflow::make_refined_solver(cfg);
  lattiflow::Refinement r;
  r.boxes = {{{n / 2.0, n / 2.0, 0}, {double(n), double(n), flat ? 0.0 : 16.0}, 1}};
  s->build({}, r);
  const double nu = (cfg.tau - 0.5) / 3, w = 2 * M_PI / n, U = 0.04 * 32 / n;
  s->set_fields(
      [=](std::size_t m, const double* x, const double* y, const double*, double* rho) {
        for (std::size_t i = 0; i < m; ++i)
          rho[i] = 1 - 0.75 * U * U * (std::cos(2 * w * x[i]) + std::cos(2 * w * y[i]));
      },
      [=](std::size_t m, const double* x, const double* y, const double*, double* u) {
        for (std::size_t i = 0; i < m; ++i) {
          u[3 * i] = -U * std::cos(w * x[i]) * std::sin(w * y[i]);
          u[3 * i + 1] = U * std::sin(w * x[i]) * std::cos(w * y[i]);
          u[3 * i + 2] = 0;
        }
      });
  const int steps = int(std::lround(1 / (2 * nu * w * w)));
  s->run(steps);
  const auto u = s->velocity(0);
  const double decay = std::exp(-2 * nu * w * w * steps);
  double e = 0, ref = 0;
  const std::size_t cells = std::size_t(n) * n * nz;
  for (int x = 0; x < n; ++x)
    for (int y = 0; y < n; ++y)
      for (int z = 0; z < nz; ++z) {
        const std::size_t i = (std::size_t(x) * n + y) * nz + z;
        const double ex = -U * decay * std::cos(w * (x + 0.5)) * std::sin(w * (y + 0.5));
        const double ey = U * decay * std::sin(w * (x + 0.5)) * std::cos(w * (y + 0.5));
        e += std::pow(u[i] - ex, 2) + std::pow(u[cells + i] - ey, 2);
        ref += ex * ex + ey * ey;
      }
  return std::sqrt(e / ref);
}

void taylor_green(Lattice l, Device d) {
  const double b0 = taylor_green(l, d, Collision::BGK, 32);
  const double b1 = taylor_green(l, d, Collision::BGK, 64);
  const double h0 = taylor_green(l, d, Collision::HRR, 32);
  const double h1 = taylor_green(l, d, Collision::HRR, 64);
  std::printf("Taylor-Green with a refined box, %s (%s): error HRR %.2e %.2e, BGK %.2e %.2e\n",
              to_string(l).c_str(), to_string(d).c_str(), h0, h1, b0, b1);
  check(std::log2(h0 / h1) > 1.8, "HRR: order %.2f", std::log2(h0 / h1));
  check(h1 < 2 * b1, "HRR error / BGK error = %.2f", h1 / b1);
}

// ---- 3. Poiseuille ------------------------------------------------------------------
// Relative max error of u_x on the level-0 grid; level 1 in the lower half
// (one edge, along the flow) or in a box on the lower wall with edges along and
// across the flow. Wall surfaces at y = 1 and y = n - 1 (n cells with the walls).
double poiseuille(Device d, Collision k, int n, bool box) {
  auto s = lattiflow::make_refined_solver(config(Lattice::D2Q9, d, n, n, 1, 0.8, k));
  const auto wall = s->add_boundary({});
  lattiflow::Refinement r;
  if (box) r.boxes = {{{n / 2.0, 0, 0}, {double(n), n / 2.0, 0}, 1}};
  else r.boxes = {{{0, 0, 0}, {double(n), n / 2.0, 0}, 1}};
  s->build(
      [=](std::size_t m, const double*, const double* y, const double*, lattiflow::CellId* id) {
        for (std::size_t i = 0; i < m; ++i) id[i] = y[i] < 1 || y[i] > n - 1 ? wall : 0;
      },
      r);
  const double nu = 0.1, h = n - 2, U = 0.02 * 32 / n, F = 8 * nu * U / (h * h);
  const auto profile = [=](double y) { return F / (2 * nu) * (y - 1) * (n - 1 - y); };
  s->set_fields(ones, [=](std::size_t m, const double*, const double* y, const double*, double* u) {
    for (std::size_t i = 0; i < m; ++i) {
      u[3 * i] = y[i] < 1 || y[i] > n - 1 ? 0 : profile(y[i]);
      u[3 * i + 1] = u[3 * i + 2] = 0;
    }
  });
  s->set_body_force(F, 0, 0);
  s->run(2 * n * n);
  const auto u = s->velocity(0);
  double e = 0;
  for (int x = 0; x < n; ++x)
    for (int y = 1; y < n - 1; ++y)
      if (const double v = std::abs(u[std::size_t(x) * n + y] - profile(y + 0.5)) / U; !(v <= e))
        e = v;
  return e;
}

void poiseuille(Device d) {
  for (const bool box : {false, true}) {
    const double b = poiseuille(d, Collision::BGK, 64, box);
    const double h0 = poiseuille(d, Collision::HRR, 32, box);
    const double h1 = poiseuille(d, Collision::HRR, 64, box);
    std::printf("Poiseuille, %s refined (%s): error HRR %.2e %.2e, BGK %.2e (N = 64)\n",
                box ? "box on the wall" : "lower half", to_string(d).c_str(), h0, h1, b);
    check(std::log2(h0 / h1) > 1.7, "HRR: order %.2f", std::log2(h0 / h1));
    check(h1 < 2 * b, "HRR error / BGK error = %.2f", h1 / b);
  }
}

// ---- 4. double shear layer at low viscosity ---------------------------------------------
// Mean kinetic energy on the level-0 grid, divided by its first value, at 4 times.
std::vector<double> double_shear(Lattice l, Device d, Collision k) {
  constexpr int n = 128;
  constexpr double U = 0.1, Re = 1e5;
  const int nz = l == Lattice::D2Q9 ? 1 : 16;
  auto s = lattiflow::make_refined_solver(config(l, d, n, n, nz, 0.5 + 3 * U * n / Re, k));
  lattiflow::Refinement r;
  r.boxes = {{{32, 16, 0}, {96, 80, nz == 1 ? 0.0 : 16.0}, 1}};
  s->build({}, r);
  s->set_fields(ones, [=](std::size_t m, const double* x, const double* y, const double*,
                          double* u) {
    for (std::size_t i = 0; i < m; ++i) {
      const double X = x[i] / n, Y = y[i] / n;
      u[3 * i] = U * std::tanh(80 * (Y < 0.5 ? Y - 0.25 : 0.75 - Y));
      u[3 * i + 1] = 0.05 * U * std::sin(2 * M_PI * (X + 0.25));
      u[3 * i + 2] = 0;
    }
  });
  const auto energy = [&] {
    double e = 0;
    for (double v : s->velocity(0)) e += v * v;
    return e;
  };
  const double e0 = energy();
  std::vector<double> e;
  for (int c = 0; c < 4; ++c) {
    s->run(n / 2 * 10);  // L / (2 U)
    e.push_back(energy() / e0);
  }
  return e;
}

void double_shear(Lattice l, Device d) {
  const auto b = double_shear(l, d, Collision::BGK), h = double_shear(l, d, Collision::HRR);
  std::printf("Double shear layer, Re = 1e5, level-0 128 cells, %s (%s)\n", to_string(l).c_str(),
              to_string(d).c_str());
  std::printf("  E / E0 at t U / L = 0.5, 1, 1.5, 2: BGK %.3f %.3f %.3f %.3f, HRR %.3f %.3f %.3f %.3f\n",
              b[0], b[1], b[2], b[3], h[0], h[1], h[2], h[3]);
  check(!std::isfinite(b[3]), "BGK is unstable here (E / E0 = %g)", b[3]);
  check(h[0] < 1 && h[1] < h[0] && h[2] < h[1] && h[3] < h[2] && h[3] > 0.5,
        "HRR: energy decays (E / E0 = %.3f at the end)", h[3]);
}

// ---- 5. buoyant scalar: repeatable, reference value ----------------------------------------
void buoyant_repeat(Device d) {
  const auto run = [=](double shift) {
    auto s = lattiflow::make_refined_solver(config(Lattice::D2Q9, d, 64, 64, 1, 0.51,
                                                   Collision::HRR));
    s->add_scalar(0.005);
    lattiflow::Refinement r;
    r.boxes = {{{16, 16, 0}, {48, 48, 0}, 1}};
    s->build({}, r);
    s->set_uniform(1.0, 0, 0, 0);
    s->set_scalar([=](std::size_t n, const double* x, const double* y, const double*, double* v) {
      for (std::size_t i = 0; i < n; ++i)
        v[i] = shift + std::exp(-(std::pow(x[i] - 30, 2) + std::pow(y[i] - 18, 2)) / 30);
    });
    s->set_gravity(0, -1e-3, 0);
    s->set_buoyancy(0, 1.0, shift);
    s->run(400);
    return s->velocity(1);
  };
  const auto a = run(0);
  double umax = 0;
  for (double v : a) umax = worst(umax, std::abs(v));
  std::printf("HRR with a buoyant scalar on two levels (%s), u_max = %.3f\n", to_string(d).c_str(),
              umax);
  check(std::isfinite(umax) && umax > 1e-3 && max_diff(a, run(0)) == 0.0,
        "a repeated run differs by %g", max_diff(a, run(0)));
  const double shifted = max_diff(a, run(1));
  check(shifted < 1e-10, "C + 1 with the reference 1: the velocity differs by %.1e", shifted);
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  const Device d = lattiflow::gpu_available() ? Device::GPU : Device::CPU;
  for (Lattice l : {Lattice::D2Q9, Lattice::D3Q19, Lattice::D3Q27}) equals_solver(l, d);
  for (Lattice l : {Lattice::D2Q9, Lattice::D3Q19, Lattice::D3Q27}) taylor_green(l, d);
  poiseuille(d);
  double_shear(Lattice::D2Q9, d);
  double_shear(Lattice::D3Q19, d);
  buoyant_repeat(d);
  if (failures) std::printf("%d check(s) FAILED\n", failures);
  else std::printf("All checks passed\n");
  return failures ? 1 : 0;
}

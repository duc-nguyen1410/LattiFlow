// Validation of scalar source terms (set_scalar_source) and sponge layers
// (set_sponge), docs/source-sponge-guide.md.
//
//  1. Constant source and velocity source in a uniform flow: C = C0 + Q t exactly.
//  2. Uniform source between two walls at C = 0: the steady parabola
//     (second order in space).
//  3. A sine source switched on at t = 0: the amplitude follows
//     q0 / (D k^2) (1 - exp(-D k^2 t)) (second order under diffusive scaling).
//  4. Internal waves: a background gradient through the velocity source and
//     buoyancy; a standing wave oscillates at omega = N kx / |k| and decays at
//     nu k^2 (Pr = 1).
//  5. Sponge: a uniform velocity and scalar offset decay by the factor
//     (1 - sigma/2) / (1 + sigma/2) per step, rate sigma (1 + sigma^2 / 12);
//     with a body force and in a porous zone.
//  6. Sponge with target profiles: a shear u = S y and a linear scalar profile.
//  7. A sound pulse is absorbed by sponges in front of the walls.
//  8. Bookkeeping: the total scalar grows by the sum of the source.
//  9. Nothing set, or zeros set: bit-identical populations.
// 10. Errors: bad rates and sizes, unsupported combinations.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/lattiflow.hpp"

#include "worst.hpp"

namespace {

using lattiflow::Boundary, lattiflow::BoundaryType, lattiflow::CellId, lattiflow::Device,
    lattiflow::Lattice, lattiflow::Precision, lattiflow::ScalarBC, lattiflow::ScalarSource,
    lattiflow::Sponge;

const double kPi = std::acos(-1.0);

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[200];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

std::string name(Lattice l, Precision p, Device d) {
  return lattiflow::to_string(l) + " " + lattiflow::to_string(p) + " on " + lattiflow::to_string(d);
}

std::unique_ptr<lattiflow::Solver> make(Lattice l, Precision p, Device d, int nx, int ny, int nz,
                                        double tau = 0.8,
                                        lattiflow::Collision collision = lattiflow::Collision::BGK) {
  lattiflow::Config cfg;
  cfg.collision = collision;
  cfg.lattice = l;
  cfg.precision = p;
  cfg.device = d;
  cfg.nx = nx;
  cfg.ny = ny;
  cfg.nz = nz;
  cfg.tau = tau;
  return lattiflow::make_solver(cfg);
}

double max_abs_diff(const std::vector<double>& a, double b) {
  double m = 0;
  for (double v : a) m = worst(m, std::abs(v - b));
  return m;
}

// ---------------------------------------------------------------------------
// 1. Constant source and velocity source in a uniform flow
// ---------------------------------------------------------------------------
void uniform_sources(Lattice l, Precision p, Device d) {
  const bool is3d = l != Lattice::D2Q9;
  const int nx = 8, ny = 6, nz = is3d ? 4 : 1, steps = 200;
  const double ux = 0.02, uy = -0.01, rate = 1e-3, gx = 0.5, gy = 0.25, c0 = 0.5;
  const double tol = p == Precision::Double ? 1e-12 : 2e-4;
  std::printf("Constant and velocity source in a uniform flow (%s)\n", name(l, p, d).c_str());
  double first = 0;
  for (int order = 0; order < 2; ++order) {  // source set before / after the initial value
    auto sim = make(l, p, d, nx, ny, nz);
    sim->set_uniform(1.0, ux, uy, 0.0);
    sim->add_scalar(0.05);
    sim->add_scalar(0.02);
    ScalarSource a, b;
    a.rate = rate;
    b.velocity = {gx, gy, 0.0};
    if (order == 0) {
      sim->set_scalar_source(0, a);
      sim->set_scalar_source(1, b);
    }
    sim->set_scalar_uniform(c0, 0);
    sim->set_scalar_uniform(c0, 1);
    if (order == 1) {
      sim->set_scalar_source(0, a);
      sim->set_scalar_source(1, b);
    }
    const double e0 = max_abs_diff(sim->scalar(0), c0);
    sim->run(steps);
    const double ea = max_abs_diff(sim->scalar(0), c0 + rate * steps);
    const double eb = max_abs_diff(sim->scalar(1), c0 + (gx * ux + gy * uy) * steps);
    const double cells = double(nx) * ny * nz;
    const double et = std::abs(sim->total_scalar(0) / cells - (c0 + rate * steps));
    if (order == 0) {
      check(e0 < tol, "value before the first step: max error %.2e", e0);
      check(ea < tol, "constant source, C = C0 + rate t: max error %.2e", ea);
      check(eb < tol, "velocity source, C = C0 + (g.u) t: max error %.2e", eb);
      check(et < tol, "total_scalar / cells: error %.2e", et);
      first = sim->scalar(1)[0];
    } else {
      check(ea < tol, "source set after the initial value: max error %.2e", ea);
      check(std::abs(sim->scalar(1)[0] - first) < tol, "same value in both orders: difference %.2e",
            std::abs(sim->scalar(1)[0] - first));
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Uniform source between two walls held at C = 0 (per-cell field source)
// ---------------------------------------------------------------------------
double parabola_error(Lattice l, Precision p, Device d, int N) {
  const bool is3d = l != Lattice::D2Q9;
  const int nx = 4, ny = N + 2, nz = is3d ? 4 : 1;
  const double D = 1.0 / 6.0, cmax = 1.0, q0 = 8.0 * D * cmax / (double(N) * N);
  auto sim = make(l, p, d, nx, ny, nz);
  Boundary wall;
  wall.scalar_bc[0] = ScalarBC::Value;
  const CellId w = sim->add_boundary(wall);
  std::vector<CellId> ids(std::size_t(nx) * ny * nz, 0);
  std::vector<double> q(ids.size(), q0);
  const auto at = [&](int x, int y, int z) { return (std::size_t(x) * ny + y) * nz + z; };
  for (int x = 0; x < nx; ++x)
    for (int z = 0; z < nz; ++z) ids[at(x, 0, z)] = ids[at(x, ny - 1, z)] = w;
  sim->set_geometry(ids);
  sim->add_scalar(D);
  ScalarSource src;
  src.field = q;
  sim->set_scalar_source(0, src);
  sim->run(int(25.0 * N * N / (kPi * kPi * D)));
  const auto c = sim->scalar();
  double err = 0;
  for (int y = 1; y <= N; ++y) {  // walls half-way: at y = 1/2 and N + 1/2
    const double exact = q0 / (2 * D) * (y - 0.5) * (N + 0.5 - y);
    err = worst(err, std::abs(c[at(1, y, 0)] - exact));
  }
  return err / cmax;
}

void parabola(Lattice l, Precision p, Device d) {
  std::printf("Uniform source between two walls at C = 0 (%s)\n", name(l, p, d).c_str());
  const double e8 = parabola_error(l, p, d, 8), e16 = parabola_error(l, p, d, 16);
  // the error is that of the half-way wall of the scalar, larger on D3Q7 at this diffusivity
  if (l == Lattice::D2Q9)
    check(e16 < 1.5e-3, "N = 16: max error / C_max %.3e (< 1.5e-3)", e16);
  else
    check(e16 < 7.5e-3, "N = 16: max error / C_max %.3e (< 7.5e-3)", e16);
  check(e8 / e16 > 3.6 && e8 / e16 < 4.4, "error ratio N = 8 / N = 16: %.2f (second order: 4)",
        e8 / e16);
}

// ---------------------------------------------------------------------------
// 3. Sine source switched on at t = 0, diffusive scaling
// ---------------------------------------------------------------------------
double sine_error(Device d, int N) {
  const double D = 0.05, k = 2 * kPi / N, q0 = 1e-3 * 256.0 / (double(N) * N);
  const int steps = N * N / 4;
  auto sim = make(Lattice::D2Q9, Precision::Double, d, N, 4, 1);
  sim->add_scalar(D);
  ScalarSource src;
  src.field.resize(std::size_t(N) * 4);
  for (int x = 0; x < N; ++x)
    for (int y = 0; y < 4; ++y) src.field[std::size_t(x) * 4 + y] = q0 * std::sin(k * x);
  sim->set_scalar_source(0, src);
  sim->run(steps);
  const auto c = sim->scalar();
  double a = 0;
  for (int x = 0; x < N; ++x) a += c[std::size_t(x) * 4] * std::sin(k * x) * 2.0 / N;
  const double exact = q0 / (D * k * k) * (1 - std::exp(-D * k * k * steps));
  return std::abs(a - exact) / exact;
}

void sine_source(Device d) {
  std::printf("Sine source switched on at t = 0, D k^2 t = 0.49 (D2Q9 double on %s)\n",
              lattiflow::to_string(d).c_str());
  const double e16 = sine_error(d, 16), e32 = sine_error(d, 32), e64 = sine_error(d, 64);
  check(e32 < 4e-3, "N = 32: relative error of the amplitude %.3e (< 4e-3)", e32);
  check(e16 / e32 > 3.6 && e16 / e32 < 4.4, "error ratio N = 16 / 32: %.2f (second order: 4)",
        e16 / e32);
  check(e32 / e64 > 3.6 && e32 / e64 < 4.4, "error ratio N = 32 / 64: %.2f (second order: 4)",
        e32 / e64);
}

// ---------------------------------------------------------------------------
// 4. Internal waves in a periodic box
// ---------------------------------------------------------------------------
// Perturbation form: T = Gamma y + T', dT'/dt + u.grad T' = kappa lap T' - Gamma v,
// buoyancy g alpha T' upward. N^2 = g alpha Gamma. A standing wave with
// kx = ky = 2 pi / n: v(t) = -v0 exp(-nu k^2 t) cos(omega t) for nu = kappa.
void wave_errors(Device d, int n, double& e_omega, double& e_gamma) {
  const double nbv = 0.01 * 1024.0 / (double(n) * n), nu = 0.02, k1 = 2 * kPi / n;
  const double omega = nbv / std::sqrt(2.0), gamma = nu * 2 * k1 * k1, v0 = 3.2e-3 / n;
  const int steps = int(2.6 * 2 * kPi / omega);
  auto sim = make(Lattice::D2Q9, Precision::Double, d, n, n, 1, 3 * nu + 0.5);
  std::vector<double> rho(std::size_t(n) * n, 1.0), u(2 * rho.size());
  for (int x = 0; x < n; ++x)
    for (int y = 0; y < n; ++y) {
      u[std::size_t(x) * n + y] = v0 * std::sin(k1 * x) * std::cos(k1 * y);
      u[rho.size() + std::size_t(x) * n + y] = -v0 * std::cos(k1 * x) * std::sin(k1 * y);
    }
  sim->set_fields(rho, u);
  sim->add_scalar(nu);
  sim->set_gravity(0.0, -nbv);
  sim->set_buoyancy(0, 1.0, 0.0);
  ScalarSource src;
  src.velocity = {0.0, -nbv, 0.0};
  sim->set_scalar_source(0, src);
  const std::vector<double> series = sim->run_probes(steps, {{0, n / 4, 0}});
  const auto v = [&](int step) { return series[std::size_t(step - 1) * 4 + 2]; };
  // zero crossings of v by linear interpolation
  std::vector<double> zeros;
  for (int s = 1; s < steps; ++s)
    if (v(s) * v(s + 1) < 0) zeros.push_back(s + v(s) / (v(s) - v(s + 1)));
  if (zeros.size() < 2) {
    e_omega = NAN;  // no oscillation
    return;
  }
  const double w = kPi * (zeros.size() - 1) / (zeros.back() - zeros.front());
  e_omega = std::abs(w - omega) / omega;
  // decay between two times one period apart, near the extrema
  const int t1 = int(std::lround(2 * kPi / w)), t2 = 2 * t1;
  const double g = std::log((v(t1) / std::cos(w * t1)) / (v(t2) / std::cos(w * t2))) / (t2 - t1);
  e_gamma = std::abs(g - gamma) / gamma;
}

void internal_waves(Device d) {
  std::printf("Internal waves, omega = N kx / |k|, damping nu k^2 (D2Q9 double on %s)\n",
              lattiflow::to_string(d).c_str());
  double ew[3], eg[3];
  const int n[3] = {16, 32, 64};
  for (int k = 0; k < 3; ++k) {
    wave_errors(d, n[k], ew[k], eg[k]);
    std::printf("  n = %2d: frequency error %.3e, damping error %.3e\n", n[k], ew[k], eg[k]);
  }
  check(ew[1] < 8e-3, "n = 32: relative error of the frequency %.3e (< 8e-3)", ew[1]);
  check(ew[2] < 2e-3, "n = 64: relative error of the frequency %.3e (< 2e-3)", ew[2]);
  check(ew[0] / ew[1] > 3.0 && ew[1] / ew[2] > 3.0,
        "frequency error ratio n = 32 / 64: %.2f (second order: 4)", ew[1] / ew[2]);
  check(eg[2] < 1e-2, "n = 64: relative error of the damping rate %.3e (< 1e-2)", eg[2]);
}

// ---------------------------------------------------------------------------
// 5. Sponge: uniform decay
// ---------------------------------------------------------------------------
void sponge_decay(Lattice l, Precision p, Device d,
                  lattiflow::Collision collision = lattiflow::Collision::BGK) {
  const bool is3d = l != Lattice::D2Q9;
  const int nx = 8, ny = 6, nz = is3d ? 4 : 1, steps = 100;
  const std::size_t cells = std::size_t(nx) * ny * nz;
  const double sigma = 0.05, r = (1 - sigma / 2) / (1 + sigma / 2);
  const double u0 = 0.05, v0 = 0.02, ut = 0.01, c0 = 1.0, ct = 0.25;
  const double tol = p == Precision::Double ? 1e-12 : 5e-5;
  std::printf("Sponge, uniform decay with sigma = %.2f (%s, %s)\n", sigma, name(l, p, d).c_str(),
              lattiflow::to_string(collision).c_str());
  Sponge sp;
  sp.rate.assign(cells, sigma);
  sp.velocity = {ut, 0.0, 0.0};
  sp.scalars.assign(1, ct);
  for (int order = 0; order < 2; ++order) {  // sponge set before / after the initial state
    auto sim = make(l, p, d, nx, ny, nz, 0.8, collision);
    sim->add_scalar(0.05);
    if (order == 0) sim->set_sponge(sp);
    sim->set_uniform(1.0, u0, v0, 0.0);
    sim->set_scalar_uniform(c0);
    if (order == 1) sim->set_sponge(sp);
    const double start = std::abs(sim->velocity()[0] - u0) + std::abs(sim->scalar()[0] - c0);
    sim->run(steps);
    const auto u = sim->velocity();
    const auto c = sim->scalar();
    const double f = std::pow(r, steps);
    double eu = 0, ec = 0;
    for (std::size_t k = 0; k < cells; ++k) {
      eu = worst(eu, std::abs(u[k] - (ut + (u0 - ut) * f)));
      eu = worst(eu, std::abs(u[cells + k] - v0 * f));
      ec = worst(ec, std::abs(c[k] - (ct + (c0 - ct) * f)));
    }
    if (order == 0) {
      check(start < tol, "state before the first step: error %.2e", start);
      check(eu < tol, "velocity against (u0 - ut) r^n: max error %.2e", eu);
      check(ec < tol, "scalar against (C0 - Ct) r^n: max error %.2e", ec);
      if (p == Precision::Double) {
        const double rate_u = -std::log((u[0] - ut) / (u0 - ut)) / steps;
        const double rate_c = -std::log((c[0] - ct) / (c0 - ct)) / steps;
        check(std::abs(rate_u / sigma - 1) < 2.2e-4, "measured rate of u / sigma - 1 = %.3e "
              "(sigma^2 / 12 = 2.08e-4)", rate_u / sigma - 1);
        check(std::abs(rate_c / sigma - 1) < 2.2e-4, "measured rate of C / sigma - 1 = %.3e",
              rate_c / sigma - 1);
      }
    } else {
      // set after the state: the flow feels it half a step later (as a body force does)
      check(eu < sigma * u0, "sponge set after the state: velocity error %.2e", eu);
      check(ec < tol, "sponge set after the state: scalar error %.2e", ec);
    }
  }
  if (p != Precision::Double || collision != lattiflow::Collision::BGK) return;
  {  // with a body force: steady state u = ut + F / (sigma rho)
    auto sim = make(l, p, d, nx, ny, nz);
    sim->add_scalar(0.05);
    sim->set_sponge(sp);
    sim->set_body_force(1e-4, -2e-4, 0.0);
    sim->run(800);
    const auto u = sim->velocity();
    const double e = std::abs(u[0] - (ut + 1e-4 / sigma)) + std::abs(u[cells] + 2e-4 / sigma);
    check(e < 1e-12, "with a body force, steady u = ut + F / sigma: error %.2e", e);
  }
  {  // inside a porous zone (Darcy): the drag coefficients add
    const double tau = 0.8, nu = (tau - 0.5) / 3, eps = 0.7, K = 2.0;
    auto sim = make(l, p, d, nx, ny, nz, tau);
    lattiflow::PorousZone zone;
    zone.porosity = eps;
    zone.permeability = K;
    zone.forchheimer = 0.0;
    const CellId id = sim->add_porous(zone);
    sim->set_geometry(std::vector<CellId>(cells, id));
    Sponge s0 = sp;
    s0.velocity = {0.0, 0.0, 0.0};
    s0.scalars.clear();
    sim->set_sponge(s0);
    sim->set_uniform(1.0, u0, v0, 0.0);
    sim->run(10);
    const double u10 = sim->velocity()[0];
    sim->run(40);
    const double a = eps * nu / K + sigma, f = std::pow((1 - a / 2) / (1 + a / 2), 40);
    const double e = std::abs(sim->velocity()[0] / u10 - f) / f;
    check(e < 1e-11, "in a porous zone, decay by ((1 - a/2) / (1 + a/2))^n, a = eps nu / K + "
          "sigma: relative error %.2e", e);
    s0.velocity = {ut, 0.0, 0.0};
    sim->set_sponge(s0);
    sim->run(1500);
    const double e2 = std::abs(sim->velocity()[0] - sigma * ut / a);
    check(e2 < 1e-12, "in a porous zone, steady u = sigma ut / a: error %.2e", e2);
  }
}

// ---------------------------------------------------------------------------
// 6. Sponge with target profiles: shear u = S y and a linear scalar profile
// ---------------------------------------------------------------------------
void sponge_profiles(Lattice l, Precision p, Device d) {
  // Start: target + A sin(pi (y - 1/2) / N), zero at the walls. The difference to
  // the target keeps its shape and decays at the rate of the sponge plus that
  // of diffusion, r^n exp(-nu k^2 n) (k = pi / N), in every cell.
  const bool is3d = l != Lattice::D2Q9;
  const int nx = 8, N = 32, ny = N + 2, nz = is3d ? 4 : 1, steps = 40;
  const int dim = is3d ? 3 : 2;
  const std::size_t cells = std::size_t(nx) * ny * nz;
  const double sigma = 0.05, r = (1 - sigma / 2) / (1 + sigma / 2), S = 0.05 / N, G = 1.0 / N;
  const double nu = 0.1, D = 0.1, k = kPi / N, Au = 0.02, Ac = 0.5;
  std::printf("Sponge with target profiles u = S y, C = G y (%s)\n", name(l, p, d).c_str());
  auto sim = make(l, p, d, nx, ny, nz, 3 * nu + 0.5);
  Boundary bottom, top;  // walls half-way, at y = 1/2 and N + 1/2: the target holds there
  bottom.scalar_bc[0] = top.scalar_bc[0] = ScalarBC::Value;
  top.velocity = {S * N, 0.0, 0.0};
  top.scalar_value[0] = G * N;
  const CellId wb = sim->add_boundary(bottom), wt = sim->add_boundary(top);
  std::vector<CellId> ids(cells, 0);
  const auto at = [&](int x, int y, int z) { return (std::size_t(x) * ny + y) * nz + z; };
  Sponge sp;
  sp.rate.assign(cells, sigma);
  sp.velocity_field.assign(dim * cells, 0.0);
  sp.scalar_fields.resize(1);
  sp.scalar_fields[0].assign(cells, 0.0);
  std::vector<double> rho(cells, 1.0), u0(dim * cells, 0.0), c0(cells, 0.0);
  for (int x = 0; x < nx; ++x)
    for (int z = 0; z < nz; ++z) {
      ids[at(x, 0, z)] = wb;
      ids[at(x, ny - 1, z)] = wt;
      for (int y = 1; y <= N; ++y) {
        const double shape = std::sin(k * (y - 0.5));
        sp.velocity_field[at(x, y, z)] = S * (y - 0.5);
        sp.scalar_fields[0][at(x, y, z)] = G * (y - 0.5);
        u0[at(x, y, z)] = S * (y - 0.5) + Au * shape;
        c0[at(x, y, z)] = G * (y - 0.5) + Ac * shape;
      }
    }
  sim->set_geometry(ids);
  sim->add_scalar(D);
  sim->set_sponge(sp);
  sim->set_fields(rho, u0);
  sim->set_scalar(c0, 0);
  sim->run(steps);
  auto u = sim->velocity();
  auto c = sim->scalar();
  const double fu = std::pow(r, steps) * std::exp(-nu * k * k * steps);
  const double fc = std::pow(r, steps) * std::exp(-D * k * k * steps);
  double eu = 0, ec = 0;
  for (int y = 1; y <= N; ++y) {
    const double shape = std::sin(k * (y - 0.5));
    eu = worst(eu, std::abs(u[at(3, y, 0)] - S * (y - 0.5) - Au * shape * fu) / (Au * fu));
    ec = worst(ec, std::abs(c[at(3, y, 0)] - G * (y - 0.5) - Ac * shape * fc) / (Ac * fc));
  }
  check(eu < 2e-3, "u - u_target against r^n exp(-nu k^2 n) per cell: max error / amplitude %.2e", eu);
  check(ec < 2e-3, "C - C_target against r^n exp(-D k^2 n) per cell: max error / amplitude %.2e", ec);
  if (p == Precision::Double) {
    const int y = N / 2;
    const double shape = std::sin(k * (y - 0.5));
    const double rate_u = -std::log((u[at(3, y, 0)] - S * (y - 0.5)) / (Au * shape)) / steps;
    const double rate_c = -std::log((c[at(3, y, 0)] - G * (y - 0.5)) / (Ac * shape)) / steps;
    std::printf("  measured rate of u %.6f, of C %.6f; sigma = %.2f, with diffusion %.6f\n", rate_u,
                rate_c, sigma, -std::log(r) + nu * k * k);
    check(std::abs((rate_u - nu * k * k) / sigma - 1) < 3e-4,
          "(measured rate of u - nu k^2) / sigma - 1 = %.3e", (rate_u - nu * k * k) / sigma - 1);
    check(std::abs((rate_c - D * k * k) / sigma - 1) < 3e-4,
          "(measured rate of C - D k^2) / sigma - 1 = %.3e", (rate_c - D * k * k) / sigma - 1);
  }
  sim->run(700);
  u = sim->velocity();
  c = sim->scalar();
  eu = ec = 0;
  for (int y = 1; y <= N; ++y) {
    eu = worst(eu, std::abs(u[at(3, y, 0)] - S * (y - 0.5)) / (S * N));
    eu = worst(eu, std::abs(u[cells + at(3, y, 0)]) / (S * N));
    ec = worst(ec, std::abs(c[at(3, y, 0)] - G * (y - 0.5)) / (G * N));
  }
  const double tol2 = p == Precision::Double ? 1e-10 : 2e-5;
  check(eu < tol2, "final state: max |u - S y| / U %.2e (every fluid cell)", eu);
  check(ec < tol2, "final state: max |C - G y| / dC %.2e (every fluid cell)", ec);
}

// ---------------------------------------------------------------------------
// 7. A sound wave packet between two walls, with and without sponges
// ---------------------------------------------------------------------------
// Returns the largest |u_x| / (c_s A) in the middle while the reflected halves
// pass (the wave), and in rho_amp the largest |rho - 1| / A there. The sponge
// acts on the velocity: it stops the wave; the mass the wave carried stays in
// the layer as a small density excess that spreads slowly.
double pulse_return(Lattice l, Precision p, Device d, bool sponge, double& rho_amp) {
  const bool is3d = l != Lattice::D2Q9;
  const int nx = 400, ny = 4, nz = is3d ? 4 : 1;
  const std::size_t cells = std::size_t(nx) * ny * nz;
  const double A = 1e-3;
  auto sim = make(l, p, d, nx, ny, nz, 0.52);
  const CellId w = sim->add_boundary({});
  std::vector<CellId> ids(cells, 0);
  std::vector<double> rho(cells), u((is3d ? 3 : 2) * cells, 0.0);
  for (int x = 0; x < nx; ++x)
    for (int r = 0; r < ny * nz; ++r) {
      if (x == 0 || x == nx - 1) ids[std::size_t(x) * ny * nz + r] = w;
      // a wave packet (wavelength 16 cells) without net mass
      rho[std::size_t(x) * ny * nz + r] = 1 + A * std::exp(-(x - 199.5) * (x - 199.5) / 800.0) *
                                                  std::cos(2 * kPi * (x - 199.5) / 16.0);
    }
  sim->set_geometry(ids);
  if (sponge) {
    Sponge sp;
    sp.rate = lattiflow::sponge_ramp({nx, ny, nz}, {80, 80, 0, 0, 0, 0}, 0.08);
    sim->set_sponge(sp);
  }
  sim->set_fields(rho, u);
  // the two halves of the pulse return to the centre after 399 cells at c_s: 691 steps
  sim->run(600);
  double amp = 0;
  rho_amp = 0;
  for (int k = 0; k < 16; ++k) {
    sim->run(8);
    const auto r = sim->density();
    const auto v = sim->velocity();
    for (int x = 150; x < 250; ++x) {
      rho_amp = worst(rho_amp, std::abs(r[std::size_t(x) * ny * nz] - 1) / A);
      amp = worst(amp, std::abs(v[std::size_t(x) * ny * nz]));
    }
  }
  return amp / (A / std::sqrt(3.0));
}

void absorption(Lattice l, Precision p, Device d) {
  std::printf("Sound wave packet between two walls, sponges of 80 cells (%s)\n", name(l, p, d).c_str());
  double rho0, rho1;
  const double without = pulse_return(l, p, d, false, rho0), with = pulse_return(l, p, d, true, rho1);
  check(without > 0.3, "without sponge: returning velocity amplitude / (c_s A) %.3f (> 0.3)", without);
  check(with / without < 0.05, "with sponge: returning / without %.4f (< 0.05)", with / without);
  std::printf("  density excess in the middle / A: %.3f without, %.4f with sponge\n", rho0, rho1);
}

// ---------------------------------------------------------------------------
// 8. Bookkeeping: total scalar with a field source, insulated walls and flow
// ---------------------------------------------------------------------------
void bookkeeping(Lattice l, Device d) {
  const bool is3d = l != Lattice::D2Q9;
  const int nx = 24, ny = 14, nz = is3d ? 4 : 1, steps = 500;
  const std::size_t cells = std::size_t(nx) * ny * nz;
  auto sim = make(l, Precision::Double, d, nx, ny, nz);
  const CellId w = sim->add_boundary({});
  std::vector<CellId> ids(cells, 0);
  ScalarSource src;
  src.field.assign(cells, 0.0);
  double sum = 0;
  const auto at = [&](int x, int y, int z) { return (std::size_t(x) * ny + y) * nz + z; };
  for (int x = 0; x < nx; ++x)
    for (int z = 0; z < nz; ++z) {
      ids[at(x, 0, z)] = ids[at(x, ny - 1, z)] = w;
      for (int y = 0; y < ny; ++y) {
        src.field[at(x, y, z)] = 1e-3 * std::exp(-((x - 8.0) * (x - 8.0) + (y - 4.0) * (y - 4.0)) / 9.0);
        if (y > 0 && y < ny - 1) sum += src.field[at(x, y, z)];  // wall cells do not count
      }
    }
  sim->set_geometry(ids);
  sim->set_body_force(1e-5, 0.0, 0.0);
  sim->add_scalar(0.02);
  sim->set_scalar_source(0, src);
  sim->set_scalar_uniform(0.3);
  const double s0 = sim->total_scalar();
  sim->run(steps);
  const double gain = sim->total_scalar() - s0;
  std::printf("Bookkeeping with a field source, insulated walls and flow (%s on %s)\n",
              lattiflow::to_string(l).c_str(), lattiflow::to_string(d).c_str());
  check(std::abs(gain / (steps * sum) - 1) < 1e-11, "gain / (steps * sum of the source) - 1 = %.2e",
        gain / (steps * sum) - 1);
}

// ---------------------------------------------------------------------------
// 9. Nothing set, or zeros set: the same bits
// ---------------------------------------------------------------------------
void identical(Lattice l, Precision p, Device d) {
  const bool is3d = l != Lattice::D2Q9;
  const int nx = 16, ny = 12, nz = is3d ? 6 : 1;
  const std::size_t cells = std::size_t(nx) * ny * nz;
  std::vector<double> pops[3], hpops[3], vel[3], sc[3];
  for (int mode = 0; mode < 3; ++mode) {
    auto sim = make(l, p, d, nx, ny, nz, 0.6);
    Boundary hot;
    hot.scalar_bc[0] = ScalarBC::Value;
    hot.scalar_value[0] = 1.0;
    const CellId w = sim->add_boundary(hot);
    std::vector<CellId> ids(cells, 0);
    std::vector<double> c(cells);
    for (std::size_t k = 0; k < cells; ++k) {
      if ((k / nz) % ny == 0) ids[k] = w;
      c[k] = 0.25 + 0.5 * ((k * 7919) % 101) / 101.0;
    }
    sim->set_geometry(ids);
    sim->add_scalar(0.03);
    sim->set_gravity(0.0, -1e-4, 0.0);
    sim->set_buoyancy(0, 1.0, 0.5);
    sim->set_body_force(1e-6, 0.0, 0.0);
    if (mode == 2) {  // set, then taken away again
      ScalarSource src;
      src.rate = 1e-3;
      src.field.assign(cells, 1e-4);
      sim->set_scalar_source(0, src);
      Sponge sp;
      sp.rate.assign(cells, 0.1);
      sp.scalars.assign(1, 0.5);
      sim->set_sponge(sp);
    }
    if (mode >= 1) {
      ScalarSource zero;
      zero.field.assign(cells, 0.0);
      sim->set_scalar_source(0, zero);
      Sponge none;
      none.rate.assign(cells, 0.0);
      none.scalars.assign(1, 0.5);
      sim->set_sponge(none);
    }
    sim->set_scalar(c);
    sim->run(50);
    pops[mode] = sim->populations(-1);
    hpops[mode] = sim->populations(0);
    vel[mode] = sim->velocity();
    sc[mode] = sim->scalar();
  }
  std::printf("Nothing set against zeros set (%s)\n", name(l, p, d).c_str());
  const bool same1 = pops[0] == pops[1] && hpops[0] == hpops[1] && vel[0] == vel[1] && sc[0] == sc[1];
  const bool same2 = pops[0] == pops[2] && hpops[0] == hpops[2] && vel[0] == vel[2] && sc[0] == sc[2];
  check(same1, "zero source and zero sponge: bit-identical (%.0f)", double(same1));
  check(same2, "source and sponge set, then set to zero: bit-identical (%.0f)", double(same2));
}

// ---------------------------------------------------------------------------
// 10. Errors
// ---------------------------------------------------------------------------
template <class Fn>
bool throws(const Fn& fn, const char* needle) {
  try {
    fn();
  } catch (const std::exception& e) {
    return std::string(e.what()).find(needle) != std::string::npos;
  }
  return false;
}

void errors() {
  std::printf("Errors\n");
  auto sim = make(Lattice::D2Q9, Precision::Double, Device::CPU, 8, 6, 1);
  check(throws([&] { sim->set_scalar_source(0, {}); }, "add_scalar"),
        "set_scalar_source without a scalar (%.0f)", 1);
  sim->add_scalar(0.05);
  ScalarSource bad;
  bad.field.assign(5, 0.0);
  check(throws([&] { sim->set_scalar_source(0, bad); }, "nx*ny*nz"), "source field of the wrong size (%.0f)", 1);
  Sponge sp;
  sp.rate.assign(48, 2.0);
  check(throws([&] { sim->set_sponge(sp); }, "below 2"), "sponge rate 2 (%.0f)", 1);
  sp.rate.assign(48, -0.1);
  check(throws([&] { sim->set_sponge(sp); }, "below 2"), "negative sponge rate (%.0f)", 1);
  sp.rate.assign(47, 0.1);
  check(throws([&] { sim->set_sponge(sp); }, "nx*ny*nz"), "sponge rate of the wrong size (%.0f)", 1);
  sp.rate.assign(48, 0.1);
  sp.scalars.assign(2, 0.0);
  check(throws([&] { sim->set_sponge(sp); }, "scalar"), "more sponge targets than scalars (%.0f)", 1);
  sp.scalars.clear();
  sp.velocity_field.assign(7, 0.0);
  check(throws([&] { sim->set_sponge(sp); }, "dim*nx*ny*nz"), "target velocity field of the wrong size (%.0f)", 1);
  sp.velocity_field.clear();
  sim->set_sponge(sp);
  // the adjoint's Brinkman step does not know the sponge
  check(throws([&] {
          sim->set_brinkman(std::vector<double>(48, 0.0));
          sim->run(1);
        }, "sponge"), "sponge with set_brinkman() (%.0f)", 1);
  auto two = make(Lattice::D2Q9, Precision::Double, Device::CPU, 8, 6, 1);
  two->set_sponge(sp);
  two->add_phase_field({});
  check(throws([&] { two->run(1); }, "sponge"), "sponge with a phase field (%.0f)", 1);
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::vector<Device> devices{Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);

  for (auto d : devices) {
    for (auto l : {Lattice::D2Q9, Lattice::D3Q19, Lattice::D3Q27})
      for (auto p : {Precision::Double, Precision::Single}) {
        uniform_sources(l, p, d);
        sponge_decay(l, p, d);
        identical(l, p, d);
      }
    for (auto l : {Lattice::D2Q9, Lattice::D3Q19}) {
      parabola(l, Precision::Double, d);
      for (auto p : {Precision::Double, Precision::Single}) sponge_profiles(l, p, d);
      bookkeeping(l, d);
    }
    for (auto c : {lattiflow::Collision::TRT, lattiflow::Collision::MRT, lattiflow::Collision::HRR})
      sponge_decay(Lattice::D2Q9, Precision::Double, d, c);
    sponge_decay(Lattice::D3Q19, Precision::Double, d, lattiflow::Collision::TRT);
    sine_source(d);
    internal_waves(d);
    absorption(Lattice::D2Q9, Precision::Double, d);
    absorption(Lattice::D3Q19, Precision::Single, d);
  }
  errors();

  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

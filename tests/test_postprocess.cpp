// Validation of the post-processing operators (docs/algorithms/derivatives.md,
// reductions.md):
//
//  1. Exactness on polynomials in a walled box: grad of linear and quadratic
//     fields, div / curl of a linear vector field, laplacian of a quadratic
//     (central and one-sided stencils are exact there); 0 on wall cells.
//  2. Periodic Taylor-Green field: curl and div converge at second order
//     (N = 32, 64).
//  3. Poiseuille flow (TRT, walls): du/dy from grad against the analytic
//     profile (one-sided stencils at the walls), wall shear stress, and the
//     strain rate from the moments against finite differences and the exact
//     value (tau = 1, where post-collision populations carry no stress).
//     MRT: the moments strain rate in an acoustic wave (large trace) vs FD.
//  4. Decaying Taylor-Green run: div u ~ 0; dissipation 2 nu <S:S> = -dE/dt.
//  5. Liutex and vortex criteria on analytic fields: solid-body rotation
//     (R = omega), pure shear (R = 0, omega != 0), Lamb-Oseen vortex
//     (R = 2 min(u_t / r, du_t / dr)), 3D Taylor-Green (R <= |omega|, r || omega
//     in the cores); Q, lambda2, Omega, Omega_R, Delta and R agree on where
//     the vortex is.
//  6. Reductions: exact integrals and norms of polynomial / trigonometric
//     fields, extrema with location, plane averages, surface integrals.
//  7. Nusselt number: conduction (all forms = 1) and 2D Rayleigh-Benard at
//     Ra = 1e4, Pr = 0.71, aspect ratio 2 (Clever & Busse 1974: Nu = 2.661).
//  8. Time averages equal snapshot statistics; averaging leaves the run
//     bit-identical.
//  9. CPU = GPU (when a GPU is compiled in), single precision.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "lattiflow/lattiflow.hpp"

#include "worst.hpp"

namespace {

using lattiflow::Boundary, lattiflow::BoundaryType, lattiflow::CellId, lattiflow::Device,
    lattiflow::Lattice, lattiflow::Precision;

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[200];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

std::unique_ptr<lattiflow::Solver> make(Lattice l, int nx, int ny, int nz, double tau = 0.8,
                                        Device d = Device::CPU,
                                        Precision p = Precision::Double) {
  lattiflow::Config cfg;
  cfg.lattice = l;
  cfg.device = d;
  cfg.precision = p;
  cfg.nx = nx;
  cfg.ny = ny;
  cfg.nz = nz;
  cfg.tau = tau;
  return lattiflow::make_solver(cfg);
}

// Values in host memory as a FieldRef (components c = 0: a scalar field).
lattiflow::FieldRef host_field(std::vector<double>& v, int c, const lattiflow::Solver& s) {
  const auto [nx, ny, nz] = s.shape();
  lattiflow::DeviceArray a;
  a.data = v.data();
  a.bits = 64;
  if (c > 0) {
    a.shape = {c, nx, ny, nz};
    a.strides = {std::int64_t(nx) * ny * nz, std::int64_t(ny) * nz, nz, 1};
  } else {
    a.shape = {nx, ny, nz};
    a.strides = {std::int64_t(ny) * nz, nz, 1};
  }
  return lattiflow::FieldRef(a);
}

// Walls on every face of the x and y axes (and z in 3D if walls_z).
void box_walls(lattiflow::Solver& s, bool walls_z) {
  const auto [nx, ny, nz] = s.shape();
  const CellId w = s.add_boundary({BoundaryType::Wall});
  std::vector<CellId> ids(s.num_cells(), lattiflow::kFluid);
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z)
        if (x == 0 || y == 0 || x == nx - 1 || y == ny - 1 ||
            (walls_z && (z == 0 || z == nz - 1)))
          ids[(std::size_t(x) * ny + y) * nz + z] = w;
  s.set_geometry(ids);
}

// Fill a field (c components) from f(c, x, y, z).
std::vector<double> sample(const lattiflow::Solver& s, int c,
                           const std::function<double(int, double, double, double)>& f) {
  const auto [nx, ny, nz] = s.shape();
  const std::size_t n = s.num_cells();
  std::vector<double> v(std::size_t(std::max(c, 1)) * n);
  for (int k = 0; k < std::max(c, 1); ++k)
    for (int x = 0; x < nx; ++x)
      for (int y = 0; y < ny; ++y)
        for (int z = 0; z < nz; ++z) v[k * n + (std::size_t(x) * ny + y) * nz + z] = f(k, x, y, z);
  return v;
}

// max |a - exact| over the fluid cells (component-major arrays of `comps`).
double max_err(const lattiflow::Solver& s, const std::vector<double>& a, int comps,
               const std::function<double(int, double, double, double)>& exact,
               bool solid_zero_check = false, double* solid_max = nullptr) {
  const auto [nx, ny, nz] = s.shape();
  const auto ids = s.geometry();
  const std::size_t n = s.num_cells();
  double e = 0, sz = 0;
  for (int k = 0; k < comps; ++k)
    for (int x = 0; x < nx; ++x)
      for (int y = 0; y < ny; ++y)
        for (int z = 0; z < nz; ++z) {
          const std::size_t i = (std::size_t(x) * ny + y) * nz + z;
          const double v = a[k * n + i];
          if (ids[i] != lattiflow::kFluid) {
            sz = worst(sz, std::abs(v));
            continue;
          }
          e = worst(e, std::abs(v - exact(k, x, y, z)));
        }
  if (solid_zero_check && solid_max) *solid_max = sz;
  return e;
}

// ---------------------------------------------------------------------------
// 1. Polynomials
// ---------------------------------------------------------------------------
void polynomials(Lattice l) {
  const bool d3 = l != Lattice::D2Q9;
  auto s = make(l, 10, 9, d3 ? 8 : 1);
  box_walls(*s, d3);
  const int dim = s->dim();
  std::printf("Polynomials, %s\n", lattiflow::to_string(l).c_str());
  // linear scalar and its gradient
  auto lin = sample(*s, 0, [](int, double x, double y, double z) { return 1 + 2 * x - 3 * y + 0.5 * z; });
  const double gl[3] = {2, -3, 0.5};
  const auto g = s->grad(host_field(lin, 0, *s), 0.5);  // dx = 0.5: derivatives double
  double solid = 0;
  check(max_err(*s, g.values, dim, [&](int k, double, double, double) { return gl[k] / 0.5; }, true,
                &solid) < 1e-12,
        "grad(linear) exact (dx = 0.5), max err %.1e", max_err(*s, g.values, dim, [&](int k, double, double, double) { return gl[k] / 0.5; }));
  check(solid == 0.0, "wall cells are 0 (max |value| %.1e)", solid);
  // quadratic: grad and laplacian exact (one-sided 3- and 4-point stencils)
  auto quad = sample(*s, 0, [](int, double x, double y, double z) {
    return 0.3 * x * x - 0.2 * y * y + 0.1 * x * y + 0.25 * z * z - 0.4 * y * z;
  });
  const auto gq = s->grad(host_field(quad, 0, *s));
  const double eg = max_err(*s, gq.values, dim, [&](int k, double x, double y, double z) {
    return k == 0 ? 0.6 * x + 0.1 * y : (k == 1 ? -0.4 * y + 0.1 * x - 0.4 * z : 0.5 * z - 0.4 * y);
  });
  check(eg < 1e-12, "grad(quadratic) exact, max err %.1e", eg);
  const auto lq = s->laplacian(host_field(quad, 0, *s));
  const double lap = 0.6 - 0.4 + (d3 ? 0.5 : 0.0);
  const double el = max_err(*s, lq.values, 1, [&](int, double, double, double) { return lap; });
  check(el < 1e-11, "laplacian(quadratic) exact, max err %.1e", el);
  // linear vector field u = M x: div = tr M, curl from M
  const double M[3][3] = {{0.1, -0.7, 0.2}, {0.4, 0.3, -0.5}, {0.6, 0.1, -0.2}};
  auto u = sample(*s, dim, [&](int k, double x, double y, double z) {
    return M[k][0] * x + M[k][1] * y + (dim == 3 ? M[k][2] * z : 0.0);
  });
  const auto dv = s->div(host_field(u, dim, *s));
  const double tr = M[0][0] + M[1][1] + (dim == 3 ? M[2][2] : 0.0);
  check(max_err(*s, dv.values, 1, [&](int, double, double, double) { return tr; }) < 1e-12,
        "div(linear) exact, max err %.1e",
        max_err(*s, dv.values, 1, [&](int, double, double, double) { return tr; }));
  const auto cu = s->curl(host_field(u, dim, *s));
  const double w[3] = {M[2][1] - M[1][2], M[0][2] - M[2][0], M[1][0] - M[0][1]};
  const double ec = max_err(*s, cu.values, dim == 3 ? 3 : 1, [&](int k, double, double, double) {
    return dim == 3 ? w[k] : w[2];
  });
  check(ec < 1e-12, "curl(linear) exact, max err %.1e", ec);
  const auto gt = s->grad(host_field(u, dim, *s));
  check(gt.shape.size() == 5 && gt.shape[0] == dim && gt.shape[1] == dim,
        "grad(vector) has shape (dim, dim, nx, ny, nz): rank %.0f", double(gt.shape.size()));
}

// ---------------------------------------------------------------------------
// 2. Periodic Taylor-Green field: second-order convergence
// ---------------------------------------------------------------------------
void taylor_green_convergence() {
  std::printf("Periodic Taylor-Green field, curl and div convergence\n");
  double ecurl[2], ediv[2];
  const int Ns[2] = {32, 64};
  for (int r = 0; r < 2; ++r) {
    const int N = Ns[r];
    auto s = make(Lattice::D2Q9, N, N, 1);
    const double L = 1.0, dx = L / N, k = 2 * M_PI;
    // positions x = i dx; u = (-cos kx sin ky, sin kx cos ky), omega = 2k cos kx cos ky
    auto u = sample(*s, 2, [&](int c, double x, double y, double) {
      x *= dx;
      y *= dx;
      return c == 0 ? -std::cos(k * x) * std::sin(k * y) : std::sin(k * x) * std::cos(k * y);
    });
    const auto w = s->curl(host_field(u, 2, *s), dx);
    ecurl[r] = max_err(*s, w.values, 1, [&](int, double x, double y, double) {
      return 2 * k * std::cos(k * x * dx) * std::cos(k * y * dx);
    });
    // a compressible field: v = (sin kx cos ky, sin ky), div = k cos kx cos ky + k cos ky
    auto v = sample(*s, 2, [&](int c, double x, double y, double) {
      x *= dx;
      y *= dx;
      return c == 0 ? std::sin(k * x) * std::cos(k * y) : std::sin(k * y);
    });
    const auto d = s->div(host_field(v, 2, *s), dx);
    ediv[r] = max_err(*s, d.values, 1, [&](int, double x, double y, double) {
      return k * std::cos(k * x * dx) * std::cos(k * y * dx) + k * std::cos(k * y * dx);
    });
    std::printf("  N = %d: max err curl %.3e, div %.3e\n", N, ecurl[r], ediv[r]);
  }
  const double oc = std::log2(ecurl[0] / ecurl[1]), od = std::log2(ediv[0] / ediv[1]);
  check(std::abs(oc - 2) < 0.1, "curl convergence order %.3f (2 +- 0.1)", oc);
  check(std::abs(od - 2) < 0.1, "div convergence order %.3f (2 +- 0.1)", od);
}

// ---------------------------------------------------------------------------
// 3. Poiseuille flow: walls, one-sided stencils, wall shear, moments
// ---------------------------------------------------------------------------
void poiseuille(Device dev, Precision p) {
  const int H = 20, nx = 4, ny = H + 2;
  const double tau = 1.0, F = 1e-6;
  lattiflow::Config cfg;
  cfg.lattice = Lattice::D2Q9;
  cfg.device = dev;
  cfg.precision = p;
  cfg.nx = nx;
  cfg.ny = ny;
  cfg.tau = tau;
  cfg.collision = lattiflow::Collision::TRT;  // Lambda = 3/16: walls exactly half-way
  auto s = lattiflow::make_solver(cfg);
  const double nu = s->viscosity();
  const CellId w = s->add_boundary({BoundaryType::Wall});
  std::vector<CellId> ids(s->num_cells(), lattiflow::kFluid);
  for (int x = 0; x < nx; ++x) ids[std::size_t(x) * ny] = ids[std::size_t(x) * ny + ny - 1] = w;
  s->set_geometry(ids);
  s->set_body_force(F, 0.0);
  // start from the exact profile (wall at y = 0.5): u = F / (2 nu) y'(H - y'), y' = y - 0.5
  const auto exact_u = [&](double y) {
    const double yp = y - 0.5;
    return F / (2 * nu) * yp * (H - yp);
  };
  std::vector<double> rho(s->num_cells(), 1.0), u(2 * s->num_cells(), 0.0);
  for (int x = 0; x < nx; ++x)
    for (int y = 1; y <= H; ++y) u[std::size_t(x) * ny + y] = exact_u(y);
  s->set_fields(rho, u);
  s->run(4000);
  std::printf("Poiseuille, TRT tau = 1, H = %d, %s on %s\n", H, lattiflow::to_string(p).c_str(),
              lattiflow::to_string(dev).c_str());
  const double umax = exact_u(0.5 + H / 2.0), gmax = F * H / (2 * nu);
  const auto g = s->grad("velocity");  // (2, 2, nx, ny, 1), [0][1] = du/dy
  const std::size_t n = s->num_cells();
  double e = 0, ewall = 0;
  for (int x = 0; x < nx; ++x)
    for (int y = 1; y <= H; ++y) {
      const double dudy = F / nu * (H / 2.0 - (y - 0.5));
      const double err = std::abs(g.values[1 * n + std::size_t(x) * ny + y] - dudy) / gmax;
      e = worst(e, err);
      if (y == 1 || y == H) ewall = worst(ewall, err);
    }
  const double tol = p == Precision::Single ? 1e-2 : 1e-6;
  std::printf("  u_max %.3e, max |du/dy| %.3e\n", umax, gmax);
  check(e < tol, "du/dy vs analytic, max rel err %.2e", e);
  check(ewall < tol, "  ... at the wall cells (one-sided) %.2e", ewall);
  // wall shear stress rho nu du_t/dn (n into the fluid) = F H / 2 on both walls
  const auto tw = s->derived("wall_shear_stress");
  const auto rhof = s->density();
  double etw = 0;
  for (int x = 0; x < nx; ++x) {
    const double lo = tw.values[std::size_t(x) * ny + 1], hi = tw.values[std::size_t(x) * ny + H];
    const double r1 = rhof[std::size_t(x) * ny + 1];
    etw = std::max({etw, std::abs(lo / r1 - F * H / 2) / (F * H / 2),
                    std::abs(hi / r1 - F * H / 2) / (F * H / 2)});
  }
  check(etw < (p == Precision::Single ? 1e-2 : 1e-5), "wall shear stress vs F H / 2, rel err %.2e", etw);
  // strain rate: moments vs finite differences vs exact S_xy = (du/dy) / 2
  const auto sm = s->strain_rate("moments"), sf = s->strain_rate("fd");
  double em = 0, emf = 0;
  for (int x = 0; x < nx; ++x)
    for (int y = 1; y <= H; ++y) {
      const std::size_t i = std::size_t(x) * ny + y;
      const double exact = 0.5 * F / nu * (H / 2.0 - (y - 0.5));
      em = worst(em, std::abs(sm.values[1 * n + i] - exact) / (0.5 * gmax));
      emf = worst(emf, std::abs(sm.values[1 * n + i] - sf.values[1 * n + i]) / (0.5 * gmax));
    }
  std::printf("  strain rate S_xy: moments vs exact %.2e, moments vs FD %.2e\n", em, emf);
  check(em < (p == Precision::Single ? 2e-2 : 1e-4), "moments S_xy vs exact, rel err %.2e", em);
  check(emf < (p == Precision::Single ? 2e-2 : 1e-4), "moments S_xy vs FD, rel err %.2e", emf);
}

// 3b. MRT strain rate from the moments in a compressive flow: a long acoustic
// standing wave u_x = U sin(2 pi x / nx) has a large trace S_xx = du/dx. MRT
// relaxes the trace of the stress at s_e, not 1/tau; the moments must use it.
void mrt_strain_trace(Lattice l) {
  const bool d3 = l != Lattice::D2Q9;
  const int nx = 256, ny = 4, nz = d3 ? 4 : 1, D = d3 ? 3 : 2;
  lattiflow::Config cfg;
  cfg.lattice = l;
  cfg.nx = nx;
  cfg.ny = ny;
  cfg.nz = nz;
  cfg.tau = 1.0;
  cfg.collision = lattiflow::Collision::MRT;
  auto s = lattiflow::make_solver(cfg);
  const std::size_t n = s->num_cells();
  const double U = 1e-3;
  std::vector<double> rho(n, 1.0), u(D * n, 0.0);
  for (std::size_t c = 0; c < n; ++c) u[c] = U * std::sin(2 * M_PI * double(c / (ny * nz)) / nx);
  s->set_fields(rho, u);
  s->run(10);  // the non-equilibrium stress settles within a few tau
  const auto sm = s->strain_rate("moments"), sf = s->strain_rate("fd");
  double smax = 0, e = 0;
  for (std::size_t c = 0; c < n; ++c) smax = worst(smax, std::abs(sf.values[c]));  // S_xx
  for (int k = 0; k < D * D; ++k)
    for (std::size_t c = 0; c < n; ++c)
      e = worst(e, std::abs(sm.values[k * n + c] - sf.values[k * n + c]));
  std::printf("  %s MRT, tau 1: max |S_xx| %.2e, max |S_moments - S_FD| / max |S_xx| = %.2e\n",
              d3 ? "D3Q19" : "D2Q9", smax, e / smax);
  check(e / smax < 2e-2, "MRT strain rate (moments) vs FD with a trace, rel err %.2e", e / smax);
}

// ---------------------------------------------------------------------------
// 4. Decaying Taylor-Green run: div u and dissipation
// ---------------------------------------------------------------------------
std::unique_ptr<lattiflow::Solver> tg_run(Lattice l, Device d, Precision p, int N, double U) {
  const bool d3 = l != Lattice::D2Q9;
  auto s = make(l, N, N, d3 ? 4 : 1, 0.8, d, p);
  const double k = 2 * M_PI / N;
  auto u = sample(*s, s->dim(), [&](int c, double x, double y, double) {
    return c == 0 ? -U * std::cos(k * x) * std::sin(k * y) : (c == 1 ? U * std::sin(k * x) * std::cos(k * y) : 0.0);
  });
  auto rho = sample(*s, 0, [&](int, double x, double y, double) {
    return 1.0 - 0.75 * U * U * (std::cos(2 * k * x) + std::cos(2 * k * y));
  });
  s->set_fields(rho, u);
  s->run(200);
  return s;
}

void taylor_green_run() {
  std::printf("Decaying Taylor-Green run (D2Q9, N = 64)\n");
  const int N = 64;
  const double U = 0.02, k = 2 * M_PI / N;
  auto s = tg_run(Lattice::D2Q9, Device::CPU, Precision::Double, N, U);
  auto dv = s->div("velocity").values;
  const double divmax = s->reduce("norm_inf", host_field(dv, 0, *s))[0];
  // weakly compressible: div u = -(1/rho) drho/dt = O(Ma^2) k U
  check(divmax / (k * U) < 5e-3, "max |div u| / (k U) = %.2e (< 5e-3)", divmax / (k * U));
  // eps = 2 nu <S:S> integrated vs -dE/dt (central difference over 20 steps)
  const int dt = 20;
  const double E0 = s->kinetic_energy();
  const double eps_fd0 = s->reduce("integrate", "dissipation")[0];
  s->run(dt);
  const double eps_fd1 = s->reduce("integrate", "dissipation")[0];
  const double E1 = s->kinetic_energy();
  const double dEdt = -(E1 - E0) / dt, eps = 0.5 * (eps_fd0 + eps_fd1);
  const double err = std::abs(eps / dEdt - 1);
  std::printf("  -dE/dt = %.6e, 2 nu <S:S> (FD) = %.6e\n", dEdt, eps);
  check(err < 1e-2, "|eps_FD / (-dE/dt) - 1| = %.2e (< 1e-2)", err);
  // the same with the strain rate from the moments
  lattiflow::PostOptions pm;
  pm.method = "moments";
  const auto dm = s->derived("dissipation", {}, pm);
  double em = 0;
  for (double v : dm.values) em += v;
  const double errm = std::abs(em / (s->reduce("integrate", "dissipation")[0]) - 1);
  std::printf("  2 nu <S:S>: moments / FD - 1 = %.2e\n", errm);
  check(errm < 1e-2, "|eps_moments / eps_FD - 1| = %.2e (< 1e-2)", errm);
  // enstrophy: in a periodic box eps = 2 nu * enstrophy (enstrophy = (1/2) int |omega|^2)
  const double ens = s->enstrophy();
  const double erre = std::abs(2 * s->viscosity() * ens / eps_fd1 - 1);
  check(erre < 1e-2, "|2 nu enstrophy / eps - 1| = %.2e (< 1e-2)", erre);
}

// ---------------------------------------------------------------------------
// 5. Liutex and vortex criteria
// ---------------------------------------------------------------------------
void liutex(Lattice l) {
  const bool d3 = l != Lattice::D2Q9;
  std::printf("Liutex and vortex criteria, %s\n", lattiflow::to_string(l).c_str());
  const int N = 48;
  auto s = make(l, N, N, d3 ? 4 : 1);
  box_walls(*s, false);  // z periodic in 3D
  const int dim = s->dim();
  const double c = (N - 1) / 2.0;
  const int wc = d3 ? 3 : 1;
  const auto vortex = [&](const std::function<double(double)>& ut) {
    return sample(*s, dim, [&, ut](int k, double x, double y, double) {
      const double X = x - c, Y = y - c, r = std::hypot(X, Y);
      const double a = r > 0 ? ut(r) / r : 0.0;
      return k == 0 ? -a * Y : (k == 1 ? a * X : 0.0);
    });
  };
  // solid-body rotation: R = omega = 2 Omega
  const double Om = 0.01;
  auto rot = vortex([&](double r) { return Om * r; });
  const auto Rm = s->derived("liutex_magnitude", host_field(rot, dim, *s));
  // R = w.r - sqrt((w.r)^2 - 4 lci^2) with (w.r)^2 = 4 lci^2: round-off ~ sqrt(eps) |omega|
  const double eb = max_err(*s, Rm.values, 1, [&](int, double, double, double) { return 2 * Om; });
  check(eb < 1e-6 * 2 * Om, "solid-body rotation: max |R - omega| / omega = %.1e", eb / (2 * Om));
  if (d3) {
    const auto Rv = s->derived("liutex", host_field(rot, dim, *s));
    const double ev =
        max_err(*s, Rv.values, 3, [&](int k, double, double, double) { return k == 2 ? 2 * Om : 0.0; });
    check(ev < 1e-6 * 2 * Om, "  Liutex vector = (0, 0, omega), max rel err %.1e", ev / (2 * Om));
  }
  // pure shear u = (g y, 0): R = 0, omega = -g
  const double gs = 0.01;
  auto shear = sample(*s, dim, [&](int k, double, double y, double) { return k == 0 ? gs * y : 0.0; });
  const auto Rs = s->derived("liutex_magnitude", host_field(shear, dim, *s));
  const auto ws = s->derived("vorticity", host_field(shear, dim, *s));
  const double wz = ws.values[(wc - 1) * s->num_cells() + (std::size_t(N / 2) * N + N / 2) * s->shape()[2]];
  check(max_err(*s, Rs.values, 1, [](int, double, double, double) { return 0.0; }) == 0.0 &&
            std::abs(wz + gs) < 1e-12,
        "pure shear: R = 0 everywhere while omega_z = %.4f", wz);
  // Lamb-Oseen vortex u_t = G / (2 pi r) (1 - exp(-r^2 / rc^2)):
  // R = 2 max(0, min(u_t / r, du_t / dr))
  const double rc = 6.0, G = 0.5;
  const auto ut = [&](double r) { return G / (2 * M_PI * r) * (1 - std::exp(-r * r / (rc * rc))); };
  const auto dut = [&](double r) {
    return -ut(r) / r + G / (2 * M_PI) * 2 * r / (rc * rc) * std::exp(-r * r / (rc * rc)) / r;
  };
  auto lo = vortex(ut);
  const auto Rl = s->derived("liutex_magnitude", host_field(lo, dim, *s));
  double rmax = 0;
  for (double v : Rl.values) rmax = worst(rmax, v);
  const auto exactR = [&](int, double x, double y, double) {
    const double r = std::hypot(x - c, y - c);
    if (r < 1e-9) return G / (M_PI * rc * rc);  // 2 * rotation rate at the centre
    return 2 * std::max(0.0, std::min(ut(r) / r, dut(r)));
  };
  const double el = max_err(*s, Rl.values, 1, exactR) / rmax;
  std::printf("  Lamb-Oseen (rc = %.0f cells): R_max = %.4e (exact %.4e)\n", rc, rmax,
              G / (M_PI * rc * rc));
  check(el < 2e-2, "  max |R - 2 min(u_t/r, du_t/dr)| / R_max = %.2e (< 2e-2)", el);
  // all criteria agree on the vortex core (where |Q| is not tiny)
  const auto Q = s->derived("q_criterion", host_field(lo, dim, *s));
  const auto Om_ = s->derived("omega_criterion", host_field(lo, dim, *s));
  const auto OR = s->derived("liutex_omega", host_field(lo, dim, *s));
  const auto D = s->derived("delta_criterion", host_field(lo, dim, *s));
  lattiflow::FieldData L2;
  if (d3) L2 = s->derived("lambda2", host_field(lo, dim, *s));
  const auto ids = s->geometry();
  double qmax = 0;
  for (double v : Q.values) qmax = worst(qmax, v);
  int disagree = 0, cells = 0, core = 0;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] != lattiflow::kFluid || std::abs(Q.values[i]) < 0.05 * qmax) continue;
    ++cells;
    const bool v = Q.values[i] > 0;
    core += v;
    bool ok = (Rl.values[i] > 0) == v && (D.values[i] > 0) == v && (Om_.values[i] > 0.52) == v &&
              (OR.values[i] > 0.52) == v;
    if (d3) ok = ok && ((L2.values[i] < 0) == v);
    disagree += !ok;
  }
  std::printf("  %d cells with |Q| > 0.05 Q_max, %d in the core\n", cells, core);
  check(disagree == 0 && core > 0,
        d3 ? "  Q > 0, lambda2 < 0, Omega > 0.52, Omega_R > 0.52, Delta > 0, R > 0 agree: %.0f mismatches"
           : "  Q > 0, Omega > 0.52, Omega_R > 0.52, Delta > 0, R > 0 agree: %.0f mismatches",
        double(disagree));
}

void liutex_taylor_green_3d() {
  std::printf("Liutex of the 3D Taylor-Green field (D3Q19, 32^3, periodic)\n");
  const int N = 32;
  auto s = make(Lattice::D3Q19, N, N, N);
  const double k = 2 * M_PI / N;
  auto u = sample(*s, 3, [&](int c, double x, double y, double z) {
    x *= k, y *= k, z *= k;
    return c == 0 ? std::sin(x) * std::cos(y) * std::cos(z)
                  : (c == 1 ? -std::cos(x) * std::sin(y) * std::cos(z) : 0.0);
  });
  const auto R = s->derived("liutex", host_field(u, 3, *s));
  const auto Rm = s->derived("liutex_magnitude", host_field(u, 3, *s));
  const auto w = s->derived("vorticity", host_field(u, 3, *s));
  const std::size_t n = s->num_cells();
  double over = 0, worst_core = 1, neg = 0;
  int core = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const double wm = std::sqrt(w.values[i] * w.values[i] + w.values[n + i] * w.values[n + i] +
                                w.values[2 * n + i] * w.values[2 * n + i]);
    over = worst(over, Rm.values[i] - wm);
    if (Rm.values[i] <= 0) continue;
    double dot = 0;
    for (int c = 0; c < 3; ++c) dot += R.values[c * n + i] * w.values[c * n + i];
    neg = std::min(neg, dot);
  }
  // vortex core lines x = y = N/4 (and N/4 + N/2): rigid rotation about z, R = omega
  for (int cx : {N / 4, 3 * N / 4})
    for (int cy : {N / 4, 3 * N / 4})
      for (int z = 0; z < N; ++z) {
        const std::size_t i = (std::size_t(cx) * N + cy) * N + z;
        const double wm = std::abs(w.values[2 * n + i]);
        if (wm < 1e-3 * k) continue;  // the planes cos z = 0 carry no vorticity
        ++core;
        worst_core = std::min(worst_core, R.values[2 * n + i] * w.values[2 * n + i] / (Rm.values[i] * wm));
        worst_core = std::min(worst_core, 1 - std::abs(Rm.values[i] / wm - 1));
      }
  check(over <= 1e-12, "R <= |omega| everywhere: max(R - |omega|) = %.1e", over);
  check(neg >= 0, "Liutex . omega >= 0 (min %.1e)", neg);
  check(core > 0 && worst_core > 1 - 1e-6, "on the core lines r || omega and R = |omega|: min cos %.8f",
        worst_core);
}

// ---------------------------------------------------------------------------
// 6. Reductions
// ---------------------------------------------------------------------------
void reductions() {
  std::printf("Reductions (D3Q19, 16 x 12 x 8)\n");
  auto s = make(Lattice::D3Q19, 16, 12, 8);
  const auto [nx, ny, nz] = s->shape();
  // polynomial: f = 1 + x + 2 y z on the full periodic box
  auto f = sample(*s, 0, [](int, double x, double y, double z) { return 1 + x + 2 * y * z; });
  double exact = 0, sq = 0;
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z) {
        const double v = 1 + x + 2.0 * y * z;
        exact += v;
        sq += v * v;
      }
  lattiflow::ReduceOptions o;
  o.dx = 0.5;
  const double dv = 0.125;
  check(std::abs(s->reduce("integrate", host_field(f, 0, *s), o)[0] - exact * dv) < 1e-9,
        "integrate(polynomial) exact (dx = 0.5): %.6f", s->reduce("integrate", host_field(f, 0, *s), o)[0]);
  check(std::abs(s->reduce("norm2", host_field(f, 0, *s), o)[0] - std::sqrt(sq * dv)) < 1e-9,
        "norm2 exact: %.6f", s->reduce("norm2", host_field(f, 0, *s), o)[0]);
  const auto mx = s->reduce("max", host_field(f, 0, *s));
  check(mx[0] == 1 + 15 + 2 * 11 * 7 && mx[1] == 15 && mx[2] == 11 && mx[3] == 7,
        "max and its cell (15, 11, 7): %.0f", mx[0]);
  // trigonometric: sin(2 pi x / nx) over whole periods: integral 0, L2^2 = V / 2
  auto t = sample(*s, 0, [&](int, double x, double, double) { return std::sin(2 * M_PI * x / nx); });
  const double V = double(nx) * ny * nz;
  check(std::abs(s->reduce("integrate", host_field(t, 0, *s))[0]) < 1e-12,
        "integrate(sin) = %.1e", s->reduce("integrate", host_field(t, 0, *s))[0]);
  check(std::abs(s->reduce("rms", host_field(t, 0, *s))[0] - std::sqrt(0.5)) < 1e-14,
        "rms(sin) - 1/sqrt(2) = %.1e", s->reduce("rms", host_field(t, 0, *s))[0] - std::sqrt(0.5));
  check(std::abs(s->reduce("norm1", host_field(t, 0, *s))[0] -
                 V * 2 / nx * (1 / std::tan(M_PI / nx))) < 1e-9,
        "norm1(sin) exact (discrete sum): %.6f", s->reduce("norm1", host_field(t, 0, *s))[0]);
  // plane average and surface integral of f along z, in a box region
  o = {};
  o.axis = 2;
  const auto pa = s->reduce("plane_average", host_field(f, 0, *s), o);
  double e = 0;
  for (int z = 0; z < nz; ++z) e = worst(e, std::abs(pa[z] - (1 + 7.5 + 2 * 5.5 * z)));
  check(e < 1e-12, "plane_average along z exact, max err %.1e", e);
  o.index = 3;
  const double si = s->reduce("surface_integral", host_field(f, 0, *s), o)[0];
  check(std::abs(si - nx * ny * (1 + 7.5 + 2 * 5.5 * 3)) < 1e-9, "surface_integral plane z = 3: %.3f", si);
  lattiflow::ReduceOptions b;
  b.lo = {2, 3, 1};
  b.hi = {5, 4, 3};
  double eb = 0;
  for (int x = 2; x < 5; ++x)
    for (int z = 1; z < 3; ++z) eb += 1 + x + 2.0 * 3 * z;
  check(std::abs(s->reduce("integrate", host_field(f, 0, *s), b)[0] - eb) < 1e-12,
        "integrate over a box region: %.3f", s->reduce("integrate", host_field(f, 0, *s), b)[0]);
}

// ---------------------------------------------------------------------------
// 7. Nusselt number
// ---------------------------------------------------------------------------
std::unique_ptr<lattiflow::Solver> rb_cell(double Ra, int H, Device d, Precision p) {
  constexpr double Pr = 0.71, U = 0.1;  // free-fall velocity sqrt(g beta dT H)
  const int nx = 2 * H, ny = H + 2;
  const double nu = U * H * std::sqrt(Pr / Ra), kappa = nu / Pr;
  auto s = make(Lattice::D2Q9, nx, ny, 1, 3 * nu + 0.5, d, p);
  Boundary hot{BoundaryType::Wall}, cold{BoundaryType::Wall};
  hot.scalar_bc[0] = cold.scalar_bc[0] = lattiflow::ScalarBC::Value;
  hot.scalar_value[0] = 1.0;
  cold.scalar_value[0] = 0.0;
  const CellId wb = s->add_boundary(hot), wt = s->add_boundary(cold);
  std::vector<CellId> ids(s->num_cells(), lattiflow::kFluid);
  for (int x = 0; x < nx; ++x) {
    ids[std::size_t(x) * ny] = wb;
    ids[std::size_t(x) * ny + ny - 1] = wt;
  }
  s->set_geometry(ids);
  s->add_scalar(kappa);
  s->set_buoyancy(0, 1.0, 0.5);
  s->set_gravity(0.0, -U * U / H);
  auto c = sample(*s, 0, [&](int, double x, double y, double) {
    const double z = std::clamp((y - 0.5) / H, 0.0, 1.0);
    return 1 - z + 0.05 * std::cos(2 * M_PI * x / nx) * std::sin(M_PI * z);
  });
  s->set_scalar(c);
  return s;
}

void nusselt_conduction() {
  std::printf("Nusselt number, conduction (Ra = 1000 < Ra_c)\n");
  auto s = rb_cell(1000, 16, Device::CPU, Precision::Double);
  s->run(30000);
  const auto nu = s->nusselt();
  std::printf("  wall %.8f (low %.8f, high %.8f), volume %.8f, eps_u %.8f, eps_T %.8f\n", nu.wall,
              nu.wall_low, nu.wall_high, nu.volume, nu.dissipation_u, nu.dissipation_t);
  const double e = std::max({std::abs(nu.wall - 1), std::abs(nu.volume - 1),
                             std::abs(nu.dissipation_u - 1), std::abs(nu.dissipation_t - 1)});
  // limited by the LBM conduction state (spurious currents of order 1e-7 under
  // gravity), not by the operators
  check(e < 3e-4, "all Nu forms = 1, max |Nu - 1| = %.2e (< 3e-4)", e);
  check(std::abs(nu.rayleigh - 1000) < 1e-6 && nu.height == 16 && nu.delta == 1,
        "Ra, H, delta from the setup: Ra = %.4f", nu.rayleigh);
  // the plane average of the conduction profile is linear: T = 1 - (y - 0.5) / H
  const auto pa = s->reduce("plane_average", "scalar");
  double ep = 0;
  for (int y = 1; y <= 16; ++y) ep = worst(ep, std::abs(pa[y] - (1 - (y - 0.5) / 16)));
  check(ep < 1e-5 && std::isnan(pa[0]), "plane average = linear profile, max err %.2e", ep);
}

void nusselt_rayleigh_benard(Device d) {
  const int H = 32;
  std::printf("Rayleigh-Benard Ra = 1e4, Pr = 0.71, 2D, aspect 2, H = %d (%s)\n", H,
              lattiflow::to_string(d).c_str());
  auto s = rb_cell(1e4, H, d, Precision::Double);
  double prev = 0;
  lattiflow::Nusselt nu;
  while (s->time_step() < 200000) {
    s->run(2000);
    nu = s->nusselt();
    if (std::abs(nu.volume - prev) < 1e-7) break;
    prev = nu.volume;
  }
  std::printf("  %lld steps: Nu wall %.5f (low %.5f, high %.5f), volume %.5f, eps_u %.5f, eps_T %.5f\n",
              s->time_step(), nu.wall, nu.wall_low, nu.wall_high, nu.volume, nu.dissipation_u,
              nu.dissipation_t);
  const double forms[4] = {nu.wall, nu.volume, nu.dissipation_u, nu.dissipation_t};
  const double lo = *std::min_element(forms, forms + 4), hi = *std::max_element(forms, forms + 4);
  check((hi - lo) / nu.volume < 1e-2, "the four Nu forms agree: spread %.2e (< 1e-2)", (hi - lo) / nu.volume);
  check(std::abs(nu.volume / 2.661 - 1) < 2e-2, "|Nu / 2.661 - 1| = %.2e (< 2e-2, Clever & Busse 1974)",
        std::abs(nu.volume / 2.661 - 1));
  const double bf = s->buoyancy_flux();
  const double epsu = s->reduce("mean", "dissipation")[0];
  check(std::abs(bf / epsu - 1) < 2e-2, "buoyancy flux = <eps_u>: |ratio - 1| = %.2e", std::abs(bf / epsu - 1));
}

// ---------------------------------------------------------------------------
// 8. Time averages
// ---------------------------------------------------------------------------
void time_averages() {
  std::printf("Time averages (D2Q9 Taylor-Green, 32^2)\n");
  const int N = 32;
  auto a = tg_run(Lattice::D2Q9, Device::CPU, Precision::Double, N, 0.02);
  auto b = tg_run(Lattice::D2Q9, Device::CPU, Precision::Double, N, 0.02);
  a->start_averaging({"velocity", "density"}, 2, true);
  const std::size_t n = a->num_cells();
  std::vector<double> m(2 * n, 0), uu(4 * n, 0), r1(n, 0);
  const int samples = 10;
  for (int k = 0; k < samples; ++k) {
    a->run(1);
    a->run(1);  // sampled after every 2 steps, counted across run() calls
    b->run(2);
    const auto u = b->velocity();
    const auto rho = b->density();
    for (std::size_t i = 0; i < n; ++i) {
      for (int c = 0; c < 2; ++c) m[c * n + i] += u[c * n + i] / samples;
      for (int c = 0; c < 2; ++c)
        for (int e = 0; e < 2; ++e) uu[(c * 2 + e) * n + i] += u[c * n + i] * u[e * n + i] / samples;
      r1[i] += rho[i] / samples;
    }
  }
  const auto pa = a->populations(), pb = b->populations();
  check(pa == pb, "averaging leaves the run bit-identical (populations equal: %.0f)", double(pa == pb));
  check(a->averaging_samples() == samples, "samples counted: %.0f", double(a->averaging_samples()));
  const auto mu = a->time_average("velocity");
  const auto rs = a->reynolds_stress();
  const auto mr = a->time_average("density");
  double em = 0, er = 0, ed = 0;
  for (std::size_t i = 0; i < n; ++i) {
    for (int c = 0; c < 2; ++c) em = worst(em, std::abs(mu.values[c * n + i] - m[c * n + i]));
    for (int c = 0; c < 2; ++c)
      for (int e = 0; e < 2; ++e)
        er = worst(er, std::abs(rs.values[(c * 2 + e) * n + i] -
                                   (uu[(c * 2 + e) * n + i] - m[c * n + i] * m[e * n + i])));
    ed = worst(ed, std::abs(mr.values[i] - r1[i]));
  }
  check(em < 1e-15 && ed < 1e-14, "time average = mean of snapshots, max err %.1e", std::max(em, ed));
  check(er < 1e-15, "Reynolds stress = snapshot covariance, max err %.1e", er);
  const auto vort = a->derived("curl", "avg:velocity");  // derivatives of the mean flow
  const auto vort_m = a->derived("curl", host_field(m, 2, *a));
  double ev = vort.values.size() == n ? 0.0 : INFINITY;
  for (std::size_t i = 0; i < std::min(n, vort.values.size()); ++i)
    ev = worst(ev, std::abs(vort.values[i] - vort_m.values[i]));
  check(ev < 1e-14, "curl of the mean velocity = curl of the mean of the snapshots, max err %.1e", ev);
  a->stop_averaging();
  a->run(4);
  check(a->averaging_samples() == samples, "stop_averaging pauses: %.0f samples", double(a->averaging_samples()));
}

// ---------------------------------------------------------------------------
// 9. CPU = GPU and single precision
// ---------------------------------------------------------------------------
void cpu_gpu() {
  const char* names[] = {"vorticity", "q_criterion", "liutex", "lambda2", "strain_rate", "dissipation"};
  for (Precision p : {Precision::Double, Precision::Single}) {
    std::printf("CPU vs GPU, D3Q19 Taylor-Green, %s\n", lattiflow::to_string(p).c_str());
    auto c = tg_run(Lattice::D3Q19, Device::CPU, p, 32, 0.02);
    auto g = tg_run(Lattice::D3Q19, Device::GPU, p, 32, 0.02);
    for (const char* q : names) {
      const auto a = c->derived(q), b = g->derived(q);
      double d = 0, s = 1e-300;
      for (std::size_t i = 0; i < a.values.size(); ++i) {
        d = worst(d, std::abs(a.values[i] - b.values[i]));
        s = worst(s, std::abs(a.values[i]));
      }
      char fmt[96];
      std::snprintf(fmt, sizeof fmt, "%s: max |CPU - GPU| / max %%.1e", q);
      // Liutex: sqrt((w.r)^2 - 4 lci^2) amplifies round-off to ~sqrt(eps)
      const bool lx = std::string(q) == "liutex";
      check(d / s < (p == Precision::Single ? (lx ? 1e-2 : 1e-4) : (lx ? 1e-6 : 1e-10)), fmt, d / s);
    }
    const double ec = c->kinetic_energy(), eg = g->kinetic_energy();
    check(std::abs(ec / eg - 1) < (p == Precision::Single ? 1e-5 : 1e-12),
          "kinetic energy CPU / GPU - 1 = %.1e", ec / eg - 1);
    const auto da = g->device_derived("q_criterion");
    check(da.gpu && da.bits == (p == Precision::Single ? 32 : 64),
          "device_derived on the GPU in the solver's precision (%.0f bits)", double(da.bits));
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  lattiflow::ScopeGuard kokkos(argc, argv);
  polynomials(Lattice::D2Q9);
  polynomials(Lattice::D3Q19);
  taylor_green_convergence();
  poiseuille(Device::CPU, Precision::Double);
  poiseuille(Device::CPU, Precision::Single);
  mrt_strain_trace(Lattice::D2Q9);
  mrt_strain_trace(Lattice::D3Q19);
  taylor_green_run();
  liutex(Lattice::D2Q9);
  liutex(Lattice::D3Q19);
  liutex_taylor_green_3d();
  reductions();
  nusselt_conduction();
  nusselt_rayleigh_benard(lattiflow::gpu_available() ? Device::GPU : Device::CPU);
  time_averages();
  if (lattiflow::gpu_available()) {
    poiseuille(Device::GPU, Precision::Double);
    cpu_gpu();
  }
  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

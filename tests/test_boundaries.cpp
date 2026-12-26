// Validation of walls, moving walls, inlets/outlets and body forcing.
//
//  1. Poiseuille flow: force-driven channel between two no-slip walls,
//     against the exact parabola  u(y) = F / (2 nu) (y - y0)(y1 - y).
//     Every flow lattice, precision and device.
//  2. Lid-driven cavity at Re = 100 against Ghia, Ghia & Shin (1982),
//     u along the vertical centreline.
//  3. Channel with a velocity inlet and a pressure outlet: mass flux is the
//     same at every cross-section and the outflow is the developed parabola.
//  4. Convective outflow (BoundaryType::Outflow): the same channel, and an
//     acoustic pulse leaving the domain reflects far less than at a pressure
//     outlet. Every flow lattice.
//  5. Moving wall with the local density: Couette flow in a fluid whose
//     density varies across the gap (body force), against the exact profile.
//  6. Free slip (symmetry): a half channel with a free-slip top equals the
//     full channel, and a channel between two free-slip walls stays a plug.
//  7. Partial slip: force-driven channel against the exact Navier-slip
//     Poiseuille profile for several slip lengths (BGK and TRT).
//  8. Velocity inlet with a parabolic cell profile and a pressure outlet:
//     flux at every section, developed profile.
//  9. Time-varying inlet amplitude: the flux follows a(t).
// 10. Zero-gradient outlet: a uniform inlet into a free-slip channel leaves
//     through it exactly (steady, no streamwise pressure gradient).
// 11. Pressure inlet: Poiseuille flow driven by two pressure faces.
// 12. Scalar fixed flux and Robin walls: exact steady 1D profiles.
// 13. Wake of a square cylinder at tau = 0.503: the extrapolated pressure
//     outlet stays stable (the anti-bounce-back one does not, known issue 23).
// 14. Stress on a free-slip face: the linear shear flow is exact up to the face.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"
#include "precisions.hpp"

#include "worst.hpp"

namespace {

using lattiflow::Boundary, lattiflow::BoundaryType, lattiflow::CellId, lattiflow::Device, lattiflow::Lattice,
    lattiflow::Precision;

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[200];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

struct Grid {
  int nx, ny, nz;
  std::size_t at(int x, int y, int z) const { return (std::size_t(x) * ny + y) * nz + z; }
  std::size_t size() const { return std::size_t(nx) * ny * nz; }
};

// ---------------------------------------------------------------------------
// 1. Poiseuille
// ---------------------------------------------------------------------------
void poiseuille(Lattice lattice, Precision precision, Device device) {
  constexpr int H = 32;  // fluid rows y = 1..H, walls at y = 0 and y = H + 1
  constexpr double tau = 0.8, Umax = 0.01;
  lattiflow::Config cfg;
  cfg.lattice = lattice;
  cfg.precision = precision;
  cfg.device = device;
  cfg.nx = 4;
  cfg.ny = H + 2;
  cfg.nz = 4;
  cfg.tau = tau;
  auto sim = lattiflow::make_solver(cfg);
  const auto [nx, ny, nz] = sim->shape();
  const Grid gd{nx, ny, nz};

  const CellId wall = sim->add_boundary({BoundaryType::Wall});
  std::vector<CellId> ids(gd.size(), lattiflow::kFluid);
  for (int x = 0; x < nx; ++x)
    for (int z = 0; z < nz; ++z) ids[gd.at(x, 0, z)] = ids[gd.at(x, ny - 1, z)] = wall;
  sim->set_geometry(ids);

  const double nu = sim->viscosity();
  const double F = 8.0 * nu * Umax / (H * H);  // walls half-way: y0 = 0.5, y1 = H + 0.5
  sim->set_body_force(F, 0.0, 0.0);
  const double mass0 = sim->total_mass();
  sim->run(25000);  // ~24 e-foldings of the slowest viscous mode

  const auto u = sim->velocity();
  double err2 = 0, ref2 = 0;
  for (int x = 0; x < nx; ++x)
    for (int y = 1; y <= H; ++y)
      for (int z = 0; z < nz; ++z) {
        const double exact = F / (2.0 * nu) * (y - 0.5) * (H + 0.5 - y);
        const double d = u[gd.at(x, y, z)] - exact;
        err2 += d * d;
        ref2 += exact * exact;
      }
  const bool sp = precision == Precision::Single;
  std::printf("Poiseuille %s %s on %s\n", lattiflow::to_string(lattice).c_str(),
              lattiflow::to_string(precision).c_str(), lattiflow::to_string(device).c_str());
  check(std::sqrt(err2 / ref2) < 5e-3, "velocity L2 error %.2e (< 5e-3)", std::sqrt(err2 / ref2));
  const double drift = std::abs(sim->total_mass() - mass0) / mass0;
  // Round-off of f ~ w_i (methods §3). All cells are in nearly the same state,
  // so rounding errors add up instead of cancelling: double drifts by about
  // 0.3 eps per step (1.7e-12 after 25000 steps); single measured up to 1.7e-4.
  check(drift < (sp ? 1e-3 : 1e-11), sp ? "mass drift %.2e (< 1e-3)" : "mass drift %.2e (< 1e-11)",
        drift);
}

// ---------------------------------------------------------------------------
// 1b. Couette flow: moving top wall over a fixed bottom wall, linear profile
// ---------------------------------------------------------------------------
void couette(Device device) {
  constexpr int H = 32;
  constexpr double U = 0.05;
  lattiflow::Config cfg;
  cfg.lattice = Lattice::D2Q9;
  cfg.device = device;
  cfg.nx = 4;
  cfg.ny = H + 2;
  cfg.tau = 0.8;
  auto sim = lattiflow::make_solver(cfg);
  const Grid gd{cfg.nx, cfg.ny, 1};
  const CellId wall = sim->add_boundary({BoundaryType::Wall});
  const CellId top = sim->add_boundary({BoundaryType::Wall, {U, 0.0, 0.0}});
  std::vector<CellId> ids(gd.size(), lattiflow::kFluid);
  for (int x = 0; x < cfg.nx; ++x) {
    ids[gd.at(x, 0, 0)] = wall;
    ids[gd.at(x, H + 1, 0)] = top;
  }
  sim->set_geometry(ids);
  sim->run(25000);
  const auto u = sim->velocity();
  double max_err = 0;
  for (int y = 1; y <= H; ++y)
    max_err = worst(max_err, std::abs(u[gd.at(0, y, 0)] - U * (y - 0.5) / H) / U);
  std::printf("Couette D2Q9 double on %s\n", lattiflow::to_string(device).c_str());
  check(max_err < 1e-3, "max |u - u_exact| / U %.2e (< 1e-3)", max_err);
}

// ---------------------------------------------------------------------------
// 2. Lid-driven cavity, Re = 100
// ---------------------------------------------------------------------------
void cavity() {
  constexpr int N = 128;  // fluid cells 1..N in x and y
  constexpr double U = 0.1, Re = 100.0;
  lattiflow::Config cfg;
  cfg.lattice = Lattice::D2Q9;
  cfg.nx = cfg.ny = N + 2;
  cfg.tau = 0.5 + 3.0 * U * N / Re;
  auto sim = lattiflow::make_solver(cfg);
  const Grid gd{cfg.nx, cfg.ny, 1};

  const CellId wall = sim->add_boundary({BoundaryType::Wall});
  const CellId lid = sim->add_boundary({BoundaryType::Wall, {U, 0.0, 0.0}});
  // Lid over the fluid columns only; both top corners are stationary wall.
  // (Mixed corners make the moving-wall terms add net mass every step.)
  std::vector<CellId> ids(gd.size(), lattiflow::kFluid);
  for (int i = 1; i <= N; ++i) ids[gd.at(i, N + 1, 0)] = lid;
  for (int i = 0; i < N + 2; ++i)
    ids[gd.at(0, i, 0)] = ids[gd.at(N + 1, i, 0)] = ids[gd.at(i, 0, 0)] = wall;
  ids[gd.at(0, N + 1, 0)] = ids[gd.at(N + 1, N + 1, 0)] = wall;
  sim->set_geometry(ids);
  const double mass0 = sim->total_mass();
  sim->run(64000);  // 50 lid passes

  // Ghia et al. (1982), Table I, Re = 100: u / U on the vertical centreline.
  const double ghia[][2] = {{0.9766, 0.84123},  {0.9688, 0.78871},  {0.9609, 0.73722},
                            {0.9531, 0.68717},  {0.8516, 0.23151},  {0.7344, 0.00332},
                            {0.6172, -0.13641}, {0.5000, -0.20581}, {0.4531, -0.21090},
                            {0.2813, -0.15662}, {0.1719, -0.10150}, {0.1016, -0.06434},
                            {0.0703, -0.04775}, {0.0625, -0.04192}, {0.0547, -0.03717}};
  const auto u = sim->velocity();
  // Centreline x = 0.5 lies between cells N/2 and N/2 + 1.
  auto u_center = [&](int y) { return 0.5 * (u[gd.at(N / 2, y, 0)] + u[gd.at(N / 2 + 1, y, 0)]) / U; };
  double max_err = 0;
  for (const auto& p : ghia) {
    const double yc = p[0] * N + 0.5;  // cell coordinate of the sample point
    const int y0 = std::clamp(int(std::floor(yc)), 1, N - 1);
    const double t = yc - y0;
    const double ul = (1 - t) * u_center(y0) + t * u_center(y0 + 1);
    max_err = worst(max_err, std::abs(ul - p[1]));
    if (std::getenv("LATTIFLOW_VERBOSE"))
      std::printf("    y %.4f  ghia %+.5f  lattiflow %+.5f\n", p[0], p[1], ul);
  }
  std::printf("Lid-driven cavity Re=100, %dx%d, D2Q9 on %s (%s)\n", N, N,
              lattiflow::to_string(sim->config().device).c_str(), sim->backend().c_str());
  check(max_err < 0.02, "max |u - u_Ghia| / U on centreline %.3f (< 0.02)", max_err);
  const double drift = std::abs(sim->total_mass() - mass0) / mass0;
  check(drift < 1e-10, "mass drift %.2e (< 1e-10)", drift);
}

// ---------------------------------------------------------------------------
// 3. Inlet / outlet channel
// ---------------------------------------------------------------------------
void channel(BoundaryType out_type) {
  constexpr int L = 160, H = 32;  // fluid x = 1..L-2, y = 1..H
  constexpr double U = 0.02, tau = 0.8;
  lattiflow::Config cfg;
  cfg.lattice = Lattice::D2Q9;
  cfg.nx = L;
  cfg.ny = H + 2;
  cfg.tau = tau;
  auto sim = lattiflow::make_solver(cfg);
  const Grid gd{cfg.nx, cfg.ny, 1};

  const CellId wall = sim->add_boundary({BoundaryType::Wall});
  const CellId inlet = sim->add_boundary({BoundaryType::Velocity, {U, 0.0, 0.0}});
  Boundary out_b;
  out_b.type = out_type;
  out_b.density = 1.0;
  const CellId outlet = sim->add_boundary(out_b);
  std::vector<CellId> ids(gd.size(), lattiflow::kFluid);
  for (int x = 0; x < L; ++x) ids[gd.at(x, 0, 0)] = ids[gd.at(x, H + 1, 0)] = wall;
  for (int y = 1; y <= H; ++y) {
    ids[gd.at(0, y, 0)] = inlet;
    ids[gd.at(L - 1, y, 0)] = outlet;
  }
  sim->set_geometry(ids);
  sim->run(60000);

  const auto rho = sim->density();
  const auto u = sim->velocity();
  auto flux = [&](int x) {
    double q = 0;
    for (int y = 1; y <= H; ++y) q += rho[gd.at(x, y, 0)] * u[gd.at(x, y, 0)];
    return q;
  };
  double qmin = 1e300, qmax = -1e300;
  for (int x = 1; x <= L - 2; ++x) {
    qmin = std::min(qmin, flux(x));
    qmax = worst(qmax, flux(x));
  }
  const double q_in = U * H;
  // Fully developed: centreline velocity 1.5 x mean.
  const int xc = L - 20;
  const double uc = 0.5 * (u[gd.at(xc, H / 2, 0)] + u[gd.at(xc, H / 2 + 1, 0)]);
  const double umean = flux(xc) / H;
  std::printf("Inlet/outlet channel %dx%d (%s outlet), D2Q9 on %s\n", L, H,
              out_type == BoundaryType::Outflow    ? "convective"
              : out_type == BoundaryType::Pressure ? "pressure"
                                                   : "extrapolated pressure",
              lattiflow::to_string(sim->config().device).c_str());
  check((qmax - qmin) / q_in < 1e-3, "flux variation along channel %.2e (< 1e-3)",
        (qmax - qmin) / q_in);
  check(std::abs(flux(1) - q_in) / q_in < 2e-2, "flux vs inlet U*H %.2e (< 2e-2)",
        std::abs(flux(1) - q_in) / q_in);
  check(std::abs(uc / umean - 1.5) < 2e-2, "outflow u_max/u_mean - 1.5 = %.2e (< 2e-2)",
        uc / umean - 1.5);
  if (out_type == BoundaryType::Outflow) {  // no density imposed: it must stay near 1
    double r = 0;
    for (int y = 1; y <= H; ++y) r += rho[gd.at(L - 2, y, 0)] / H;
    check(std::abs(r - 1) < 1e-3, "mean density next to the outflow - 1 = %.2e (< 1e-3)", r - 1);
  }
}

// ---------------------------------------------------------------------------
// 4. Acoustic pulse leaving through the outlet: reflected amplitude / incident
// ---------------------------------------------------------------------------
// Quasi-1D channel (periodic across) with a mean flow U from a velocity inlet
// at x = 0 to the outlet at x = nx - 1. A density bump at x0 splits into two
// halves of amplitude eps / 2; the right-going one leaves through the outlet,
// and what comes back is measured before the left-going half returns.
double pulse_reflection(Lattice lattice, BoundaryType out_type) {
  constexpr int nx = 600, x0 = 400;
  constexpr double U = 0.05, eps = 1e-3, sigma = 8.0;
  lattiflow::Config cfg;
  cfg.lattice = lattice;
  cfg.precision = Precision::Double;
  cfg.nx = nx;
  cfg.ny = 2;
  cfg.nz = 2;
  cfg.tau = 0.6;
  auto sim = lattiflow::make_solver(cfg);
  const auto [sx, ny, nz] = sim->shape();
  const Grid gd{sx, ny, nz};
  const int dim = lattice == Lattice::D2Q9 ? 2 : 3;
  const CellId inlet = sim->add_boundary({BoundaryType::Velocity, {U, 0.0, 0.0}});
  Boundary out_b;
  out_b.type = out_type;
  const CellId outlet = sim->add_boundary(out_b);
  std::vector<CellId> ids(gd.size(), lattiflow::kFluid);
  std::vector<double> rho(gd.size()), u(dim * gd.size(), 0.0);
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z) {
        const std::size_t k = gd.at(x, y, z);
        if (x == 0) ids[k] = inlet;
        if (x == nx - 1) ids[k] = outlet;
        rho[k] = 1.0 + eps * std::exp(-std::pow((x - x0) / sigma, 2));
        u[k] = U;  // component 0
      }
  sim->set_geometry(ids);
  sim->set_fields(rho, u);
  sim->run(650);  // the reflected wave is near x = 420, the other half near x = 60
  const auto r = sim->density();
  double amp = 0;
  for (int x = 300; x <= 560; ++x) amp = worst(amp, std::abs(r[gd.at(x, 0, 0)] - 1.0));
  return amp / (0.5 * eps);
}

void outflow_pulse() {
  for (auto lattice : {Lattice::D2Q9, Lattice::D3Q19, Lattice::D3Q27}) {
    const double rp = pulse_reflection(lattice, BoundaryType::Pressure);
    const double rc = pulse_reflection(lattice, BoundaryType::Outflow);
    const double re = pulse_reflection(lattice, BoundaryType::PressureExtrapolated);
    std::printf("Acoustic pulse at the outlet, %s: reflected / incident amplitude "
                "pressure %.3f, convective outflow %.3f, extrapolated pressure %.3f\n",
                lattiflow::to_string(lattice).c_str(), rp, rc, re);
    check(rp > 0.5, "pressure outlet reflects the pulse: %.3f (> 0.5)", rp);
    check(rc < 0.4 * rp, "convective outflow / pressure reflection %.3f (< 0.4)", rc / rp);
  }
}

// ---------------------------------------------------------------------------
// 5. Moving wall in a fluid of varying density
// ---------------------------------------------------------------------------
// Couette flow (moving top wall U, fixed bottom wall) with a body force
// F_y < 0: hydrostatic density rho(y) = a + b y, about +-3 % across the gap.
// The shear stress rho nu du/dy is uniform, so du/dy ~ 1 / rho(y):
//   u(y) = U int_{y0}^{y} dy' / rho / int_{y0}^{y1} dy' / rho
// with the walls at y0 = 1/2 and y1 = H + 1/2. With the plate density fixed at
// 1 (the old moving-wall term) the fluid next to the lid moves about 3 % too
// fast; with the local density the profile is exact to the lattice error.
void couette_stratified(Device device) {
  constexpr int H = 32;
  constexpr double U = 0.05, Fy = -6.25e-4;
  lattiflow::Config cfg;
  cfg.lattice = Lattice::D2Q9;
  cfg.device = device;
  cfg.nx = 4;
  cfg.ny = H + 2;
  cfg.tau = 0.8;
  auto sim = lattiflow::make_solver(cfg);
  const Grid gd{cfg.nx, cfg.ny, 1};
  const CellId wall = sim->add_boundary({BoundaryType::Wall});
  const CellId top = sim->add_boundary({BoundaryType::Wall, {U, 0.0, 0.0}});
  std::vector<CellId> ids(gd.size(), lattiflow::kFluid);
  for (int x = 0; x < cfg.nx; ++x) {
    ids[gd.at(x, 0, 0)] = wall;
    ids[gd.at(x, H + 1, 0)] = top;
  }
  sim->set_geometry(ids);
  sim->set_body_force(0.0, Fy);
  sim->run(25000);
  const auto u = sim->velocity();
  const auto rho = sim->density();
  // least-squares line rho = a + b y over the fluid rows
  double sy = 0, sr = 0, syy = 0, syr = 0;
  for (int y = 1; y <= H; ++y) {
    const double r = rho[gd.at(0, y, 0)];
    sy += y, sr += r, syy += double(y) * y, syr += y * r;
  }
  const double b = (H * syr - sy * sr) / (H * syy - sy * sy), a = (sr - b * sy) / H;
  const auto F = [&](double y) { return std::log(a + b * y) / b; };  // int dy / rho
  const double y0 = 0.5, y1 = H + 0.5;
  double max_err = 0;
  for (int y = 1; y <= H; ++y)
    max_err = std::max(max_err,
                       std::abs(u[gd.at(0, y, 0)] - U * (F(y) - F(y0)) / (F(y1) - F(y0))) / U);
  std::printf("Couette with density %.3f .. %.3f across the gap, D2Q9 on %s\n", a + b * y0,
              a + b * y1, lattiflow::to_string(device).c_str());
  check(max_err < 2e-3, "max |u - u_exact| / U %.2e (< 2e-3)", max_err);
}


// ---------------------------------------------------------------------------
// Wave H helpers: channel periodic in x (and z), boundary rows y = 0, ny - 1
// ---------------------------------------------------------------------------
lattiflow::Config slab_config(Lattice lattice, Precision precision, Device device, int nx, int ny,
                              double tau) {
  lattiflow::Config cfg;
  cfg.lattice = lattice;
  cfg.precision = precision;
  cfg.device = device;
  cfg.nx = nx;
  cfg.ny = ny;
  cfg.nz = lattice == Lattice::D2Q9 ? 1 : 4;
  cfg.tau = tau;
  return cfg;
}

void mark_rows(lattiflow::Solver& sim, CellId bottom, CellId top) {
  const auto [nx, ny, nz] = sim.shape();
  const Grid gd{nx, ny, nz};
  std::vector<CellId> ids(gd.size(), lattiflow::kFluid);
  for (int x = 0; x < nx; ++x)
    for (int z = 0; z < nz; ++z) ids[gd.at(x, 0, z)] = bottom, ids[gd.at(x, ny - 1, z)] = top;
  sim.set_geometry(ids);
}

const char* names(Lattice l, Precision p, Device d) {
  static char s[64];
  std::snprintf(s, sizeof s, "%s %s on %s", lattiflow::to_string(l).c_str(),
                lattiflow::to_string(p).c_str(), lattiflow::to_string(d).c_str());
  return s;
}

// ---------------------------------------------------------------------------
// 6. Free slip
// ---------------------------------------------------------------------------
void free_slip(Lattice lattice, Precision precision, Device device) {
  constexpr int H = 16;  // half channel: fluid y = 1..H, symmetry plane at H + 1/2
  constexpr double tau = 0.8, Umax = 0.01;
  const bool sp = precision == Precision::Single;
  std::printf("Free slip, %s\n", names(lattice, precision, device));
  auto half = lattiflow::make_solver(slab_config(lattice, precision, device, 4, H + 2, tau));
  auto full = lattiflow::make_solver(slab_config(lattice, precision, device, 4, 2 * H + 2, tau));
  mark_rows(*half, half->add_boundary({BoundaryType::Wall}),
            half->add_boundary({BoundaryType::FreeSlip}));
  const CellId w = full->add_boundary({BoundaryType::Wall});
  mark_rows(*full, w, w);
  const double nu = half->viscosity(), F = 8.0 * nu * Umax / (4.0 * H * H);
  half->set_body_force(F, 0.0, 0.0);
  full->set_body_force(F, 0.0, 0.0);
  half->run(25000);
  full->run(25000);
  const auto [nx, ny, nz] = half->shape();
  const Grid gh{nx, ny, nz}, gf{nx, 2 * H + 2, nz};
  const auto uh = half->velocity(), uf = full->velocity();
  double d = 0, e = 0;
  for (int x = 0; x < nx; ++x)
    for (int y = 1; y <= H; ++y)
      for (int z = 0; z < nz; ++z) {
        d = worst(d, std::abs(uh[gh.at(x, y, z)] - uf[gf.at(x, y, z)]) / Umax);
        e = worst(e, std::abs(uh[gh.at(x, y, z)] -
                                 F / (2 * nu) * (y - 0.5) * (2 * H + 0.5 - y)) / Umax);
      }
  // single: the two runs round differently (measured 2-4e-4)
  check(d < (sp ? 1e-3 : 1e-12), "half channel vs full channel: max |du| / u_max %.2e", d);
  check(e < 5e-3, "half channel vs exact parabola: max error / u_max %.2e (< 5e-3)", e);

  // two free-slip walls: no shear anywhere, the force accelerates a plug
  auto plug = lattiflow::make_solver(slab_config(lattice, precision, device, 4, H + 2, tau));
  const CellId fs = plug->add_boundary({BoundaryType::FreeSlip});
  mark_rows(*plug, fs, fs);
  plug->set_body_force(1e-6, 0.0, 0.0);
  plug->run(2000);
  const auto u = plug->velocity();
  double lo = 1e9, hi = -1e9;
  for (int y = 1; y <= H; ++y) lo = std::min(lo, u[gh.at(1, y, 0)]), hi = worst(hi, u[gh.at(1, y, 0)]);
  check((hi - lo) / hi < (sp ? 1e-3 : 1e-10), "plug between free-slip walls: (max - min) / max %.2e",
        (hi - lo) / hi);
  // F t to 1/(2 t) in double; single accumulates round-off of F = 1e-6 (measured < 7e-3)
  check(std::abs(hi / (1e-6 * 2000) - 1) < (sp ? 1e-2 : 1e-3), "plug velocity / (F t) - 1 = %.2e",
        hi / (1e-6 * 2000) - 1);
}

// ---------------------------------------------------------------------------
// 7. Partial slip: u_wall = l_s du/dn; exact
//    u(y) = F / (2 nu) [(y - y0)(y1 - y) + H l_s],  walls half-way (y0, y1)
// ---------------------------------------------------------------------------
void partial_slip(Lattice lattice, lattiflow::Collision collision, Device device) {
  constexpr int H = 32;
  constexpr double tau = 0.8, Umax = 0.01;
  std::printf("Partial slip, %s %s\n", names(lattice, Precision::Double, device),
              lattiflow::to_string(collision).c_str());
  for (double ls : {0.0, 1.0, 4.0, 16.0}) {
    auto cfg = slab_config(lattice, Precision::Double, device, 4, H + 2, tau);
    cfg.collision = collision;
    auto sim = lattiflow::make_solver(cfg);
    Boundary b{BoundaryType::PartialSlip};
    b.slip_length = ls;
    const CellId id = sim->add_boundary(b);
    mark_rows(*sim, id, id);
    const auto [nx, ny, nz] = sim->shape();
    const Grid gd{nx, ny, nz};
    const double nu = sim->viscosity(), F = 8.0 * nu * Umax / (H * H);
    const auto exact = [&](int y) { return F / (2 * nu) * ((y - 0.5) * (H + 0.5 - y) + H * ls); };
    // start from the exact profile: only the discretisation error develops
    std::vector<double> rho(gd.size(), 1.0), u(3 * gd.size(), 0.0);
    for (int x = 0; x < nx; ++x)
      for (int y = 1; y <= H; ++y)
        for (int z = 0; z < nz; ++z) u[gd.at(x, y, z)] = exact(y);
    u.resize(sim->dim() * gd.size());
    sim->set_fields(rho, u);
    sim->set_body_force(F, 0.0, 0.0);
    sim->run(20000);
    const auto v = sim->velocity();
    double e = 0;
    for (int y = 1; y <= H; ++y) e = worst(e, std::abs(v[gd.at(1, y, 0)] - exact(y)));
    e /= exact(H / 2);
    // TRT (Lambda = 3/16): the slip relation is exact (measured <= 6e-7, the
    // rest of the start-up transient); BGK: the numerical slip of bounce-back
    const double tol = collision == lattiflow::Collision::TRT ? 1e-5 : 1e-3;
    char what[120];
    std::snprintf(what, sizeof what, "l_s = %4.1f: max |u - u_exact| / u_centre %%.2e (< %.0e)", ls,
                  tol);
    check(e < tol, what, e);
  }
}

// ---------------------------------------------------------------------------
// 8-9. Velocity inlet with a parabolic cell profile, pressure outlet; then a
//      time-varying amplitude
// ---------------------------------------------------------------------------
struct Duct {
  std::unique_ptr<lattiflow::Solver> sim;
  Grid gd{};
  CellId inlet = 0;
  Boundary in{BoundaryType::Velocity};
  std::vector<double> profile;  // inlet u_x(y)
  Duct(Lattice lattice, Device device, int nx, int H, double Umax) {
    sim = lattiflow::make_solver(slab_config(lattice, Precision::Double, device, nx, H + 2, 0.8));
    const auto [n0, ny, nz] = sim->shape();
    gd = {n0, ny, nz};
    const CellId wall = sim->add_boundary({BoundaryType::Wall});
    inlet = sim->add_boundary(in);
    const CellId outlet = sim->add_boundary({BoundaryType::Pressure});
    std::vector<CellId> ids(gd.size(), lattiflow::kFluid);
    std::vector<double> u(sim->dim() * gd.size(), 0.0);
    profile.assign(ny, 0.0);
    for (int y = 1; y <= H; ++y) profile[y] = 4 * Umax * (y - 0.5) * (H + 0.5 - y) / (H * H);
    for (int x = 0; x < nx; ++x)
      for (int y = 0; y < ny; ++y)
        for (int z = 0; z < nz; ++z) {
          const auto c = gd.at(x, y, z);
          ids[c] = y == 0 || y == ny - 1 ? wall : x == 0 ? inlet : x == nx - 1 ? outlet : 0;
          if (x == 0) u[c] = profile[y];
        }
    sim->set_geometry(ids);
    sim->set_boundary_profile(inlet, u);
  }
  double flux(int x) const {  // mass flux rho u_x per z-layer
    const auto u = sim->velocity();
    const auto rho = sim->density();
    double q = 0;
    for (int y = 1; y < gd.ny - 1; ++y)
      for (int z = 0; z < gd.nz; ++z) q += rho[gd.at(x, y, z)] * u[gd.at(x, y, z)];
    return q / gd.nz;
  }
  double q_in() const {
    double q = 0;
    for (double p : profile) q += p;
    return q;
  }
};

void profile_inlet(Lattice lattice, Device device) {
  constexpr int nx = 64, H = 16;
  constexpr double Umax = 0.04;
  std::printf("Parabolic inlet profile + pressure outlet, %s\n", names(lattice, Precision::Double, device));
  Duct d(lattice, device, nx, H, Umax);
  d.sim->run(20000);
  double qerr = 0;
  for (int x = 1; x < nx - 1; ++x) qerr = worst(qerr, std::abs(d.flux(x) / d.flux(1) - 1));
  check(qerr < 1e-9, "mass flux at every section / at x = 1 - 1: max %.2e (< 1e-9)", qerr);
  // a little below sum(profile): the two corner links carry no inflow
  check(std::abs(d.flux(1) / d.q_in() - 1) < 1e-2, "mass flux / inlet profile flux - 1 = %.2e (< 1e-2)",
        d.flux(1) / d.q_in() - 1);
  // developed profile mid-channel (the pressure outlet bends the last cells)
  const auto u = d.sim->velocity();
  double mean = 0, e = 0;
  for (int y = 1; y <= H; ++y) mean += u[d.gd.at(nx / 2, y, 0)] / H;
  for (int y = 1; y <= H; ++y)
    e = worst(e, std::abs(u[d.gd.at(nx / 2, y, 0)] / mean - d.profile[y] / (d.q_in() / H)));
  check(e < 1e-2, "shape at x = nx/2 vs parabola: max |u/mean - exact| %.2e (< 1e-2)", e);
}

void varying_inlet(Device device) {
  constexpr int nx = 48, H = 16, T = 2000;
  constexpr double Umax = 0.04;
  std::printf("Time-varying inlet amplitude a(t) = 1 + 0.5 sin(2 pi t / %d), pressure outlet, D2Q9 on %s\n", T,
              lattiflow::to_string(device).c_str());
  Duct d(Lattice::D2Q9, device, nx, H, Umax);
  // flux / a(t) next to the inlet must stay constant (its value is the
  // steady flux of the profile, a little below sum(profile) because of the
  // corner links). Further downstream the flux lags a(t) by the sound transit
  // time and the fluid's compressibility, so only the inlet is checked.
  double lo1 = 1e9, hi1 = 0;
  for (int t = 0; t < 2 * T; ++t) {
    const double a = 1 + 0.5 * std::sin(2 * M_PI * t / T);
    d.in.amplitude = a;
    d.sim->update_boundary(d.inlet, d.in);  // the profile stays
    d.sim->run(1);
    if (t >= T && t % 50 == 0) {
      const double r1 = d.flux(1) / a;
      lo1 = std::min(lo1, r1), hi1 = worst(hi1, r1);
    }
  }
  check((hi1 - lo1) / hi1 < 1e-2, "flux next to the inlet / a(t): (max - min) / max %.2e (< 1e-2)",
        (hi1 - lo1) / hi1);
  check(std::abs(hi1 / d.q_in() - 1) < 3e-2, "flux / (a(t) sum of the profile) - 1 = %.2e (< 3e-2)",
        hi1 / d.q_in() - 1);
}

// ---------------------------------------------------------------------------
// 10. Zero-gradient outlet. It copies every population, so it imposes zero
//     normal gradients of velocity and density alike; it suits outflows
//     without a streamwise pressure gradient. A uniform inlet into a channel
//     with free-slip walls is one: the outlet passes the inflow exactly and
//     the density stays steady. (With no-slip walls the viscous pressure drop
//     makes mass pile up at a constant rate: docs/boundaries/boundary-guide.md,
//     section 5, measured by boundary_check.py.)
// ---------------------------------------------------------------------------
void zero_gradient_outlet(Lattice lattice, Device device) {
  constexpr int nx = 64, H = 16;
  constexpr double U = 0.04;
  std::printf("Uniform inlet + free-slip walls + zero-gradient outlet, %s\n",
              names(lattice, Precision::Double, device));
  auto sim = lattiflow::make_solver(slab_config(lattice, Precision::Double, device, nx, H + 2, 0.8));
  const auto [n0, ny, nz] = sim->shape();
  const Grid gd{n0, ny, nz};
  const CellId side = sim->add_boundary({BoundaryType::FreeSlip});
  const CellId in = sim->add_boundary({BoundaryType::Velocity, {U, 0.0, 0.0}});
  const CellId out = sim->add_boundary({BoundaryType::ZeroGradient});
  std::vector<CellId> ids(gd.size(), lattiflow::kFluid);
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z)
        ids[gd.at(x, y, z)] = y == 0 || y == ny - 1 ? side : x == 0 ? in : x == nx - 1 ? out : 0;
  sim->set_geometry(ids);
  const auto mean_density = [&] {
    const auto rho = sim->density();
    double m = 0;
    for (int x = 1; x < nx - 1; ++x)
      for (int y = 1; y <= H; ++y)
        for (int z = 0; z < nz; ++z) m += rho[gd.at(x, y, z)];
    return m / ((nx - 2) * H * nz);
  };
  sim->run(6000);
  const double m0 = mean_density();
  sim->run(2000);
  const double m1 = mean_density();
  const auto u = sim->velocity();
  const auto rho = sim->density();
  std::vector<double> q(nx, 0.0);  // mass flux per z-layer
  for (int x = 1; x < nx - 1; ++x)
    for (int y = 1; y <= H; ++y)
      for (int z = 0; z < nz; ++z) q[x] += rho[gd.at(x, y, z)] * u[gd.at(x, y, z)] / nz;
  double qerr = 0;
  for (int x = 1; x < nx - 1; ++x) qerr = worst(qerr, std::abs(q[x] / q[1] - 1));
  check(qerr < 1e-9, "mass flux at every section / at x = 1 - 1: max %.2e (< 1e-9)", qerr);
  // the inlet's two corner links (from the free-slip corner cells) bounce
  // back without the inlet velocity: inflow U (H - 1/3) per layer
  const double qin = U * (H - 1.0 / 3.0);
  check(std::abs(q[1] / qin - 1) < 1e-9, "mass flux / (U (H - 1/3)) - 1 = %.2e (< 1e-9)", q[1] / qin - 1);
  check(std::abs(m1 / m0 - 1) < 1e-9, "mean density, steps 6000 to 8000: relative change %.2e (< 1e-9)",
        m1 / m0 - 1);
}

// ---------------------------------------------------------------------------
// 11. Pressure inlet: two pressure faces drive Poiseuille flow
// ---------------------------------------------------------------------------
void pressure_inlet(Device device, BoundaryType type) {
  constexpr int nx = 64, H = 16;
  const bool extrapolated = type == BoundaryType::PressureExtrapolated;
  std::printf("%s inlet and outlet, D2Q9 on %s\n", extrapolated ? "Extrapolated pressure" : "Pressure",
              lattiflow::to_string(device).c_str());
  auto sim = lattiflow::make_solver(slab_config(Lattice::D2Q9, Precision::Double, device, nx, H + 2, 0.8));
  const Grid gd{nx, H + 2, 1};
  const CellId wall = sim->add_boundary({BoundaryType::Wall});
  const CellId in = sim->add_boundary({type, {}, 1.003});
  const CellId out = sim->add_boundary({type, {}, 1.0});
  std::vector<CellId> ids(gd.size(), lattiflow::kFluid);
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < H + 2; ++y)
      ids[gd.at(x, y, 0)] = y == 0 || y == H + 1 ? wall : x == 0 ? in : x == nx - 1 ? out : 0;
  sim->set_geometry(ids);
  sim->run(30000);
  const auto u = sim->velocity();
  const auto rho = sim->density();
  const double nu = sim->viscosity();
  double q0 = 0, qerr = 0;
  for (int x = 1; x < nx - 1; ++x) {
    double q = 0;
    for (int y = 1; y <= H; ++y) q += rho[gd.at(x, y, 0)] * u[gd.at(x, y, 0)];
    if (x == 1) q0 = q;
    qerr = worst(qerr, std::abs(q / q0 - 1));
  }
  check(q0 > 0 && qerr < 1e-3, "mass flux at every section / at x = 1 - 1: max %.2e (< 1e-3)", qerr);
  // Hagen-Poiseuille with the measured mid-channel pressure gradient
  const int xa = nx / 4, xb = 3 * nx / 4, xm = nx / 2;
  const double G = -(rho[gd.at(xb, H / 2, 0)] - rho[gd.at(xa, H / 2, 0)]) / 3.0 / (xb - xa);
  double e = 0, umax = 0;
  for (int y = 1; y <= H; ++y) {
    const double exact = G / (2 * nu * rho[gd.at(xm, y, 0)]) * (y - 0.5) * (H + 0.5 - y);
    e = worst(e, std::abs(u[gd.at(xm, y, 0)] - exact));
    umax = worst(umax, exact);
  }
  check(e / umax < 2e-2, "mid-channel profile vs Hagen-Poiseuille: max error / u_max %.2e (< 2e-2)",
        e / umax);
  // PressureExtrapolated: the pressure holds at the centres of the boundary
  // cells, nx - 1 apart
  if (extrapolated) {
    const double G0 = 0.003 / 3.0 / (nx - 1);
    check(std::abs(G / G0 - 1) < 1e-2, "pressure gradient / imposed gradient - 1 = %.2e (< 1e-2)",
          G / G0 - 1);
  }
}

// ---------------------------------------------------------------------------
// 12. Scalar walls: fixed flux q at the bottom, value C1 at the top:
//       C(y) = C1 + (q / D)(y1 - y);
//     Robin h (C_inf - C_wall) at the bottom, value C1 at the top:
//       C_wall = (h C_inf + (D/H) C1) / (h + D/H), linear in between
// ---------------------------------------------------------------------------
void scalar_flux_robin(Lattice lattice, Precision precision, Device device) {
  constexpr int H = 32;
  constexpr double D = 0.1, C1 = 1.0;
  const bool sp = precision == Precision::Single;
  std::printf("Scalar fixed flux and Robin walls, %s\n", names(lattice, precision, device));
  struct Case {
    lattiflow::ScalarBC bc;
    double value, h;
  };
  for (const Case c : {Case{lattiflow::ScalarBC::Flux, 2e-3, 0.0},
                       Case{lattiflow::ScalarBC::Robin, 3.0, 0.01},
                       Case{lattiflow::ScalarBC::Robin, 3.0, 1.0}}) {
    auto sim = lattiflow::make_solver(slab_config(lattice, precision, device, 4, H + 2, 0.8));
    Boundary bottom{BoundaryType::Wall}, top{BoundaryType::Wall};
    bottom.scalar_bc[0] = c.bc;
    bottom.scalar_value[0] = c.value;
    bottom.scalar_transfer[0] = c.h;
    top.scalar_bc[0] = lattiflow::ScalarBC::Value;
    top.scalar_value[0] = C1;
    mark_rows(*sim, sim->add_boundary(bottom), sim->add_boundary(top));
    sim->add_scalar(D);
    const auto [nx, ny, nz] = sim->shape();
    const Grid gd{nx, ny, nz};
    const double y0 = 0.5, y1 = H + 0.5;
    const double q = c.bc == lattiflow::ScalarBC::Flux ? c.value
                                                         : c.h * (c.value - C1) / (1 + c.h * H / D);
    const auto exact = [&](int y) { return C1 + q / D * (y1 - y); };
    sim->run(int(10 * H * H / D));
    const auto C = sim->scalar();
    double e = 0;
    for (int y = 1; y <= H; ++y) e = worst(e, std::abs(C[gd.at(1, y, 0)] - exact(y)));
    const double scale = std::abs(q) * (y1 - y0) / D;
    char what[140];
    if (c.bc == lattiflow::ScalarBC::Flux)
      std::snprintf(what, sizeof what, "fixed flux q = %g: max |C - exact| / (q H / D) %%.2e", c.value);
    else
      std::snprintf(what, sizeof what, "Robin h = %g, C_inf = %g: max |C - exact| / (C_wall - C1) %%.2e",
                    c.h, c.value);
    // double: both conditions are exact for a linear profile; the slowest
    // diffusive mode has decayed below 1e-10 after 10 H^2 / D steps. Single:
    // rounding of the small per-step increments adds up over the diffusion
    // time (measured 1.1e-3 for D3Q19 / D3Q7 after 6 H^2 / D steps).
    check(e / scale < (sp ? 2e-3 : 1e-9), what, e / scale);
  }
}

// ---------------------------------------------------------------------------
// 13. Pressure outlets at tau close to 1/2: wake of a square cylinder (edge 8
//     cells, U = 0.05, Re = 400, tau = 0.503), outlet 12 edges behind it
// ---------------------------------------------------------------------------
void outlet_low_tau(Device device, BoundaryType type) {
  constexpr int D = 8, nx = 20 * D, ny = 16 * D;
  constexpr double U = 0.05;
  auto sim = lattiflow::make_solver(slab_config(Lattice::D2Q9, Precision::Double, device, nx, ny, 0.503));
  const Grid gd{nx, ny, 1};
  const CellId body = sim->add_boundary({BoundaryType::Wall});
  const CellId in = sim->add_boundary({BoundaryType::Velocity, {U, 0.0, 0.0}});
  const CellId out = sim->add_boundary({type});
  std::vector<CellId> ids(gd.size(), lattiflow::kFluid);
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y) {
      const bool square = x >= 7 * D && x < 8 * D && y >= ny / 2 - D / 2 + 1 && y < ny / 2 + D / 2 + 1;
      ids[gd.at(x, y, 0)] = square ? body : x == 0 ? in : x == nx - 1 ? out : 0;
    }
  sim->set_geometry(ids);
  sim->set_uniform(1.0, U, 0.0);
  sim->run(int(50 * D / U));
  // largest speed, and the cell-to-cell oscillation of rho along the outlet
  const auto u = sim->velocity(), rho = sim->density();
  double umax = 0, osc = 0;
  for (std::size_t k = 0; k < u.size(); ++k)
    if (!(std::abs(u[k]) <= umax) && !std::isnan(umax)) umax = std::abs(u[k]);
  for (int y = 1; y < ny - 1; ++y)
    osc = worst(osc, std::abs(rho[gd.at(nx - 2, y - 1, 0)] - 2 * rho[gd.at(nx - 2, y, 0)] +
                                 rho[gd.at(nx - 2, y + 1, 0)]));
  std::printf("Square cylinder at tau = 0.503, %s outlet, %s: max |u_a| / U %.2f, oscillation of rho %.1e\n",
              type == BoundaryType::Pressure ? "Pressure" : "PressureExtrapolated",
              lattiflow::to_string(device).c_str(), umax / U, osc);
  if (type == BoundaryType::Pressure) return;  // unstable here: for comparison only
  check(umax < 2.5 * U, "max |u_a| / U after 50 D / U = %.2f (< 2.5)", umax / U);
  check(osc < 1e-3, "cell-to-cell oscillation of rho next to the outlet %.1e (< 1e-3)", osc);
}

// ---------------------------------------------------------------------------
// 14. Stress on a free-slip face (y+), no-slip wall below: u = s y / nu, exact
//     in every cell, also the one next to the face, whatever the viscosity.
// ---------------------------------------------------------------------------
void surface_stress(Lattice lattice, lattiflow::Collision collision, double nu, Device device) {
  constexpr int H = 8;
  std::printf("Stress on a free-slip face, %s, collision %d, nu %.2f\n",
              names(lattice, Precision::Double, device), int(collision), nu);
  auto cfg = slab_config(lattice, Precision::Double, device, 4, H + 2, 3 * nu + 0.5);
  cfg.collision = collision;
  auto sim = lattiflow::make_solver(cfg);
  const double sx = 1e-3 * nu, sz = lattice == Lattice::D2Q9 ? 0.0 : -4e-4 * nu;
  Boundary top{BoundaryType::FreeSlip};
  top.stress = {sx, 0.0, sz};
  mark_rows(*sim, sim->add_boundary({BoundaryType::Wall}), sim->add_boundary(top));
  sim->run(int(16 * H * H / nu));
  const auto [nx, ny, nz] = sim->shape();
  const Grid gd{nx, ny, nz};
  const auto u = sim->velocity();
  double e = 0;
  for (int x = 0; x < nx; ++x)
    for (int y = 1; y <= H; ++y)
      for (int z = 0; z < nz; ++z) {
        e = worst(e, std::abs(u[gd.at(x, y, z)] - sx / nu * (y - 0.5)) / (1e-3 * H));
        if (sz != 0.0)
          e = worst(e, std::abs(u[2 * gd.size() + gd.at(x, y, z)] - sz / nu * (y - 0.5)) / (1e-3 * H));
      }
  // MRT: an error of order u^2 inside the shear flow itself, the same with a moving wall in
  // place of the stress (D2Q9: 3.7e-7 against 4.0e-7 at nu 0.05, 1.4e-6 against 1.8e-6 at 0.2)
  if (collision == lattiflow::Collision::MRT)
    check(e < 2e-6, "max |u - s y / nu| / u_max %.2e (< 2e-6, MRT)", e);
  else
    check(e < 1e-10, "max |u - s y / nu| / u_max %.2e (< 1e-10)", e);
}

template <class Solver>
bool refuses_stress(Solver& sim, BoundaryType type) {
  Boundary b{type};
  b.stress = {1e-4, 0.0, 0.0};
  try {
    sim.add_boundary(b);
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

void stress_needs_free_slip() {
  auto sim = lattiflow::make_solver(slab_config(Lattice::D2Q9, Precision::Double, Device::CPU, 4, 6, 0.8));
  const bool wall = refuses_stress(*sim, BoundaryType::Wall);
  check(wall, "a stress on a no-slip wall is refused: %.0f", wall);
  auto refined = lattiflow::make_refined_solver(
      slab_config(Lattice::D2Q9, Precision::Double, Device::CPU, 16, 16, 0.8));
  const bool face = !refuses_stress(*refined, BoundaryType::FreeSlip);  // test_refined_ocean.py
  check(face, "a refined grid takes a stress on a free-slip face: %.0f", face);
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::vector<Device> devices{Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);

  for (auto lattice : {Lattice::D2Q9, Lattice::D3Q19, Lattice::D3Q27})
    for (auto precision : precisions())
      for (auto device : devices) poiseuille(lattice, precision, device);
  for (auto device : devices) couette(device);
  for (auto device : devices) couette_stratified(device);
  cavity();
  channel(BoundaryType::Pressure);
  channel(BoundaryType::Outflow);
  channel(BoundaryType::PressureExtrapolated);
  outflow_pulse();

  for (auto lattice : {Lattice::D2Q9, Lattice::D3Q19, Lattice::D3Q27})
    for (auto precision : precisions())
      for (auto device : devices) free_slip(lattice, precision, device);
  for (auto lattice : {Lattice::D2Q9, Lattice::D3Q19})
    for (auto collision : {lattiflow::Collision::BGK, lattiflow::Collision::TRT})
      for (auto device : devices) partial_slip(lattice, collision, device);
  for (auto lattice : {Lattice::D2Q9, Lattice::D3Q19})
    for (auto device : devices) profile_inlet(lattice, device);
  for (auto device : devices) varying_inlet(device);
  for (auto lattice : {Lattice::D2Q9, Lattice::D3Q19})
    for (auto device : devices) zero_gradient_outlet(lattice, device);
  for (auto device : devices) {
    pressure_inlet(device, BoundaryType::Pressure);
    pressure_inlet(device, BoundaryType::PressureExtrapolated);
    outlet_low_tau(device, BoundaryType::Pressure);
    outlet_low_tau(device, BoundaryType::PressureExtrapolated);
  }
  for (auto lattice : {Lattice::D2Q9, Lattice::D3Q19})
    for (auto precision : precisions())
      for (auto device : devices) scalar_flux_robin(lattice, precision, device);

  for (auto lattice : {Lattice::D2Q9, Lattice::D3Q19, Lattice::D3Q27})
    for (auto collision : {lattiflow::Collision::BGK, lattiflow::Collision::TRT,
                           lattiflow::Collision::MRT, lattiflow::Collision::HRR})
      for (double nu : {0.05, 0.2})
        for (auto device : devices)
          if (lattice != Lattice::D3Q27 || collision != lattiflow::Collision::MRT)
            surface_stress(lattice, collision, nu, device);
  stress_needs_free_slip();

  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

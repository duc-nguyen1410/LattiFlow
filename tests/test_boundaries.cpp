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
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "lattiflow/lattiflow.hpp"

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
    max_err = std::max(max_err, std::abs(u[gd.at(0, y, 0)] - U * (y - 0.5) / H) / U);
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
    max_err = std::max(max_err, std::abs(ul - p[1]));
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
    qmax = std::max(qmax, flux(x));
  }
  const double q_in = U * H;
  // Fully developed: centreline velocity 1.5 x mean.
  const int xc = L - 20;
  const double uc = 0.5 * (u[gd.at(xc, H / 2, 0)] + u[gd.at(xc, H / 2 + 1, 0)]);
  const double umean = flux(xc) / H;
  std::printf("Inlet/outlet channel %dx%d (%s outlet), D2Q9 on %s\n", L, H,
              out_type == BoundaryType::Outflow ? "convective" : "pressure",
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
  for (int x = 300; x <= 560; ++x) amp = std::max(amp, std::abs(r[gd.at(x, 0, 0)] - 1.0));
  return amp / (0.5 * eps);
}

void outflow_pulse() {
  for (auto lattice : {Lattice::D2Q9, Lattice::D3Q19, Lattice::D3Q27}) {
    const double rp = pulse_reflection(lattice, BoundaryType::Pressure);
    const double rc = pulse_reflection(lattice, BoundaryType::Outflow);
    std::printf("Acoustic pulse at the outlet, %s: reflected / incident amplitude "
                "pressure %.3f, convective outflow %.3f\n",
                lattiflow::to_string(lattice).c_str(), rp, rc);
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

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::vector<Device> devices{Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);

  for (auto lattice : {Lattice::D2Q9, Lattice::D3Q19, Lattice::D3Q27})
    for (auto precision : {Precision::Double, Precision::Single})
      for (auto device : devices) poiseuille(lattice, precision, device);
  for (auto device : devices) couette(device);
  for (auto device : devices) couette_stratified(device);
  cavity();
  channel(BoundaryType::Pressure);
  channel(BoundaryType::Outflow);
  outflow_pulse();

  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

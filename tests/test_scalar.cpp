// Validation of the passive scalar (advection-diffusion on D2Q5 / D3Q7).
//
//  1. Pure diffusion of a sine mode:  C = 1 + A exp(-D k^2 t) sin(kx).
//  2. Advection-diffusion in a uniform flow U: the same mode decays and
//     travels, C = 1 + A exp(-D k^2 t) sin(k (x - U t)).
//  3. Steady conduction between a hot (C = 1) and a cold (C = 0) wall:
//     linear profile.
//  4. Channel with an inlet at C = 1 and an outflow outlet: fills up to 1.
//  5. Conservation: insulated walls + moving fluid keep sum(C) constant.
//  6. Eddy diffusivity: uniform shear with the Smagorinsky model (nu_t is constant); a wave of C
//     across it decays with D + nu_t / Pr_t. More in python/tests/test_eddy_diffusivity.py.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "precisions.hpp"

#include "worst.hpp"

namespace {

using lattiflow::Boundary, lattiflow::BoundaryType, lattiflow::CellId, lattiflow::Device, lattiflow::Lattice,
    lattiflow::Precision, lattiflow::ScalarBC;

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[200];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

std::string name(Lattice l, Precision p, Device d) {
  return lattiflow::to_string(l) + (l == Lattice::D2Q9 ? "+D2Q5 " : "+D3Q7 ") +
         lattiflow::to_string(p) + " on " + lattiflow::to_string(d);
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

// Amplitude and phase of the sin(kx) mode of C - 1 (averaged over y, z).
void mode(const std::vector<double>& c, int nx, int nyz, double k, double& amp, double& phase) {
  double a = 0, b = 0;
  for (int x = 0; x < nx; ++x)
    for (int r = 0; r < nyz; ++r) {
      const double v = c[std::size_t(x) * nyz + r] - 1.0;
      a += v * std::sin(k * x);
      b += v * std::cos(k * x);
    }
  a *= 2.0 / (nx * nyz);
  b *= 2.0 / (nx * nyz);
  amp = std::hypot(a, b);
  phase = std::atan2(-b, a);  // C - 1 = amp sin(kx - phase)
}

// ---------------------------------------------------------------------------
// 1 + 2. Sine mode: diffusion only (U = 0) or advection-diffusion (U > 0)
// ---------------------------------------------------------------------------
void sine_mode(Lattice l, Precision p, Device d, double U) {
  constexpr int N = 64, steps = 1000;
  constexpr double D = 0.05, A = 0.1;
  const bool is3d = l != Lattice::D2Q9;
  auto sim = make(l, p, d, N, 4, is3d ? 4 : 1);
  const auto [nx, ny, nz] = sim->shape();
  const int nyz = ny * nz;
  const double k = 2.0 * M_PI / N;
  sim->set_uniform(1.0, U, 0.0, 0.0);
  sim->add_scalar(D);
  std::vector<double> c0(sim->num_cells());
  for (int x = 0; x < nx; ++x)
    for (int r = 0; r < nyz; ++r) c0[std::size_t(x) * nyz + r] = 1.0 + A * std::sin(k * x);
  sim->set_scalar(c0);
  const double s0 = sim->total_scalar();
  sim->run(steps);

  double amp, phase;
  mode(sim->scalar(), nx, nyz, k, amp, phase);
  const double amp_exact = A * std::exp(-D * k * k * steps);
  double dphase = phase - k * U * steps;
  dphase = std::remainder(dphase, 2 * M_PI);
  const bool sp = p == Precision::Single;
  std::printf("%s %s\n", U == 0 ? "Diffusion" : "Advection-diffusion", name(l, p, d).c_str());
  check(std::abs(amp - amp_exact) / amp_exact < 1e-2, "amplitude error %.2e (< 1e-2)",
        std::abs(amp - amp_exact) / amp_exact);
  if (U != 0) check(std::abs(dphase) < 1e-2, "phase error %.2e rad (< 1e-2)", std::abs(dphase));
  const double drift = std::abs(sim->total_scalar() - s0) / s0;
  // Single: round-off of h ~ w_i C every step (methods §3); measured up to 4.7e-5.
  check(drift < (sp ? 3e-4 : 1e-12), sp ? "scalar drift %.2e (< 3e-4)" : "scalar drift %.2e (< 1e-12)",
        drift);
}

// ---------------------------------------------------------------------------
// 3. Steady conduction between a hot and a cold wall
// ---------------------------------------------------------------------------
void conduction(Lattice l, Device d) {
  constexpr int H = 32;
  constexpr double D = 0.1;
  const bool is3d = l != Lattice::D2Q9;
  auto sim = make(l, Precision::Double, d, 4, H + 2, is3d ? 4 : 1);
  const auto [nx, ny, nz] = sim->shape();
  Boundary hot_b{BoundaryType::Wall}, cold_b{BoundaryType::Wall};
  hot_b.scalar_bc[0] = cold_b.scalar_bc[0] = ScalarBC::Value;
  hot_b.scalar_value[0] = 1.0;
  cold_b.scalar_value[0] = 0.0;
  const CellId hot = sim->add_boundary(hot_b), cold = sim->add_boundary(cold_b);
  std::vector<CellId> ids(sim->num_cells(), lattiflow::kFluid);
  auto at = [&](int x, int y, int z) { return (std::size_t(x) * ny + y) * nz + z; };
  for (int x = 0; x < nx; ++x)
    for (int z = 0; z < nz; ++z) {
      ids[at(x, 0, z)] = hot;
      ids[at(x, H + 1, z)] = cold;
    }
  sim->set_geometry(ids);
  sim->add_scalar(D);
  sim->run(20000);
  const auto c = sim->scalar();
  double err = 0;
  for (int y = 1; y <= H; ++y) err = worst(err, std::abs(c[at(1, y, 0)] - (1.0 - (y - 0.5) / H)));
  std::printf("Conduction between walls %s\n", name(l, Precision::Double, d).c_str());
  check(err < 1e-6, "max |C - linear| %.2e (< 1e-6)", err);
}

// ---------------------------------------------------------------------------
// 4. Inlet / outlet channel fills with the inflow value
// ---------------------------------------------------------------------------
void channel_fill() {
  constexpr int L = 160, H = 32;
  constexpr double U = 0.02;
  auto sim = make(Lattice::D2Q9, Precision::Double, Device::Auto, L, H + 2, 1);
  Boundary in_b{BoundaryType::Velocity, {U, 0.0, 0.0}};
  in_b.scalar_value[0] = 1.0;  // Auto -> Value for an inlet
  Boundary out_b{BoundaryType::Pressure};
  const CellId wall = sim->add_boundary({BoundaryType::Wall});
  const CellId inlet = sim->add_boundary(in_b), outlet = sim->add_boundary(out_b);
  std::vector<CellId> ids(sim->num_cells(), lattiflow::kFluid);
  auto at = [&](int x, int y) { return std::size_t(x) * (H + 2) + y; };
  for (int x = 0; x < L; ++x) ids[at(x, 0)] = ids[at(x, H + 1)] = wall;
  for (int y = 1; y <= H; ++y) {
    ids[at(0, y)] = inlet;
    ids[at(L - 1, y)] = outlet;
  }
  sim->set_geometry(ids);
  // D large enough that diffusion fills the slow near-wall layers well within
  // the run (H^2 / D ~ 10^4 steps); D = 0.02 needs ~10^5 steps.
  sim->add_scalar(0.1);
  sim->run(40000);
  const auto c = sim->scalar();
  // The first-order outflow condition leaves a thin layer (~10 cells) at the
  // outlet where the flow profile is not uniform; check the channel interior
  // tightly and that layer loosely.
  double err_interior = 0, err_all = 0;
  for (int x = 1; x < L - 1; ++x)
    for (int y = 1; y <= H; ++y) {
      const double e = std::abs(c[at(x, y)] - 1.0);
      err_all = worst(err_all, e);
      if (x < L - 12) err_interior = worst(err_interior, e);
    }
  std::printf("Channel filled from the inlet (D2Q9+D2Q5 on %s)\n",
              lattiflow::to_string(sim->config().device).c_str());
  check(err_interior < 3e-3, "max |C - 1| away from the outlet %.2e (< 3e-3)", err_interior);
  check(err_all < 2e-2, "max |C - 1| including the outlet layer %.2e (< 2e-2)", err_all);
}

// ---------------------------------------------------------------------------
// 5. Insulated walls + flow: sum(C) is conserved
// ---------------------------------------------------------------------------
void conservation(Lattice l) {
  constexpr int H = 30;
  const bool is3d = l != Lattice::D2Q9;
  auto sim = make(l, Precision::Double, Device::Auto, 48, H + 2, is3d ? 8 : 1);
  const auto [nx, ny, nz] = sim->shape();
  const CellId wall = sim->add_boundary({BoundaryType::Wall});  // Auto -> zero flux
  std::vector<CellId> ids(sim->num_cells(), lattiflow::kFluid);
  std::vector<double> c(sim->num_cells(), 0.0);
  auto at = [&](int x, int y, int z) { return (std::size_t(x) * ny + y) * nz + z; };
  for (int x = 0; x < nx; ++x)
    for (int z = 0; z < nz; ++z) {
      ids[at(x, 0, z)] = ids[at(x, H + 1, z)] = wall;
      for (int y = 1; y <= H; ++y)  // a blob next to the bottom wall
        c[at(x, y, z)] = std::exp(-((x - 24.0) * (x - 24.0) + (y - 4.0) * (y - 4.0)) / 20.0);
    }
  sim->set_geometry(ids);
  sim->set_body_force(1e-5, 0.0, 0.0);  // shear flow sweeps the blob along the wall
  sim->add_scalar(0.01);
  sim->set_scalar(c);
  const double s0 = sim->total_scalar();
  sim->run(5000);
  const auto cn = sim->scalar();
  const double cmin = *std::min_element(cn.begin(), cn.end());
  std::printf("Conservation with insulated walls and flow (%s+%s on %s)\n",
              lattiflow::to_string(l).c_str(), is3d ? "D3Q7" : "D2Q5",
              lattiflow::to_string(sim->config().device).c_str());
  const double drift = std::abs(sim->total_scalar() - s0) / s0;
  check(drift < 1e-12, "scalar drift %.2e (< 1e-12)", drift);
  check(cmin > -1e-3, "min C %.2e (> -1e-3, no large undershoot)", cmin);
}

// ---------------------------------------------------------------------------
// 6. C - 1 = cos(pi y / H) between insulated walls that slide with -S H / 2 and S H / 2
// ---------------------------------------------------------------------------
void eddy_diffusivity(Lattice l, Precision p, Device d, lattiflow::ScalarScheme scheme) {
  constexpr int H = 30, steps = 500;
  constexpr double S = 0.003125, nu = 0.02, nu_t = 0.01, D = 0.005, prandtl = 0.5;
  lattiflow::Config cfg;
  cfg.lattice = l;
  cfg.precision = p;
  cfg.device = d;
  cfg.nx = 4;
  cfg.ny = H + 2;
  cfg.nz = l == Lattice::D2Q9 ? 1 : 4;
  cfg.tau = 0.5 + 3 * nu;
  cfg.smagorinsky = std::sqrt(nu_t / S);  // nu_t = Cs^2 S
  auto sim = lattiflow::make_solver(cfg);
  const std::size_t cells = sim->num_cells();
  std::vector<CellId> ids(cells, lattiflow::kFluid);
  std::vector<double> u(sim->dim() * cells, 0.0), wave(cells, 0.0);
  const CellId below = sim->add_boundary({BoundaryType::Wall, {-0.5 * S * H, 0.0, 0.0}});
  const CellId above = sim->add_boundary({BoundaryType::Wall, {0.5 * S * H, 0.0, 0.0}});
  for (std::size_t i = 0; i < cells; ++i) {
    const int y = int(i / cfg.nz) % cfg.ny;
    ids[i] = y == 0 ? below : (y == H + 1 ? above : lattiflow::kFluid);
    if (ids[i] != lattiflow::kFluid) continue;
    u[i] = S * (y - 0.5 - 0.5 * H);
    wave[i] = std::cos(M_PI * (y - 0.5) / H);
  }
  sim->set_geometry(ids);
  sim->add_scalar(D, scheme, prandtl);
  sim->set_fields(std::vector<double>(cells, 1.0), u);
  sim->run(4000);  // until the stress is that of the shear
  std::vector<double> c(cells);
  for (std::size_t i = 0; i < cells; ++i) c[i] = 1.0 + wave[i];
  sim->set_scalar(c);
  const auto amplitude = [&] {
    const auto now = sim->scalar();
    double a = 0, b = 0;
    for (std::size_t i = 0; i < cells; ++i) a += (now[i] - 1.0) * wave[i], b += wave[i] * wave[i];
    return a / b;
  };
  sim->run(100);
  const double start = amplitude();
  sim->run(steps);
  const double k = M_PI / H, found = std::log(start / amplitude()) / (k * k * steps);
  std::printf("Eddy diffusivity (%s, %s)\n", name(l, p, d).c_str(),
              scheme == lattiflow::ScalarScheme::Lattice ? "lattice" : "finite volumes");
  const double e = std::abs(found / (D + nu_t / prandtl) - 1.0);
  check(e < 0.01, "D + nu_t / Pr_t: relative error %.2e (< 1e-2)", e);
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::vector<Device> devices{Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);

  for (auto l : {Lattice::D2Q9, Lattice::D3Q19, Lattice::D3Q27})
    for (auto p : precisions())
      for (auto d : devices) sine_mode(l, p, d, 0.0);
  for (auto l : {Lattice::D2Q9, Lattice::D3Q19})
    for (auto p : precisions())
      for (auto d : devices) sine_mode(l, p, d, 0.05);
  for (auto l : {Lattice::D2Q9, Lattice::D3Q19})
    for (auto d : devices) conduction(l, d);
  channel_fill();
  conservation(Lattice::D2Q9);
  conservation(Lattice::D3Q19);
  for (auto l : {Lattice::D2Q9, Lattice::D3Q19})
    for (auto p : precisions())
      for (auto d : devices)
        for (auto scheme : {lattiflow::ScalarScheme::Lattice, lattiflow::ScalarScheme::Weno5,
                            lattiflow::ScalarScheme::Muscl})
          eddy_diffusivity(l, p, d, scheme);

  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

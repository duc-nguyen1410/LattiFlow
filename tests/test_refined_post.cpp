// Validation of the derived fields, reductions and time averages of the
// block-refined solver (docs/algorithms/refined_output.md).
//
//  1. No refinement: every quantity, reduction, Nusselt number and average
//     equals the one of the regular solver.
//  2. Two levels: derivatives of a known field across the level interfaces,
//     the error inside each level and next to an interface, on two grids (the
//     order); reductions on the grids of both levels.
//  3. Averages on two levels: a mean of samples taken by hand; running with
//     averaging on leaves the solution unchanged.
//  4. Errors.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"

#include "worst.hpp"

namespace {

using lattiflow::Boundary, lattiflow::BoundaryType, lattiflow::CellId, lattiflow::Device,
    lattiflow::FieldRef, lattiflow::Lattice, lattiflow::PostOptions, lattiflow::ReduceOptions;

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[200];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

lattiflow::Config config(Lattice l, Device d, int nx, int ny, int nz, double tau) {
  lattiflow::Config c;
  c.lattice = l;
  c.device = d;
  c.nx = nx;
  c.ny = ny;
  c.nz = nz;
  c.tau = tau;
  return c;
}

double max_abs(const std::vector<double>& a) {
  double m = 0;
  for (double v : a) m = worst(m, std::abs(v));
  return m;
}
// max |a - b| / max |b|; infinity if the sizes differ
double rel_diff(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size() || a.empty()) return INFINITY;
  double m = 0;
  for (std::size_t k = 0; k < a.size(); ++k) m = worst(m, std::abs(a[k] - b[k]));
  return m / std::max(max_abs(b), 1e-300);
}

// ---------------------------------------------------------------------------
// 1. Without refinement the two solvers agree
// ---------------------------------------------------------------------------
void matches_regular(Lattice l, Device d) {
  const bool is3d = l != Lattice::D2Q9;
  const int nx = is3d ? 32 : 64, ny = is3d ? 16 : 48, nz = is3d ? 32 : 1;
  const int up = is3d ? nz : ny;  // the walls are normal to the last axis
  const lattiflow::Config cfg = config(l, d, nx, ny, nz, 0.7);
  std::printf("No refinement vs regular solver (%s on %s)\n", lattiflow::to_string(l).c_str(),
              lattiflow::to_string(d).c_str());

  // a heated channel with a block inside
  const auto id = [=](double x, double y, double z) {
    const double h = is3d ? z : y;
    if (h < 1.0) return 1;
    if (h > up - 1.0) return 2;
    return x > 10 && x < 15 && h > 6 && h < 12 && (!is3d || y < 9) ? 2 : 0;
  };
  Boundary hot{BoundaryType::Wall}, cold{BoundaryType::Wall};
  hot.scalar_value[0] = 1.0;
  hot.scalar_bc[0] = cold.scalar_bc[0] = lattiflow::ScalarBC::Value;
  auto ref = lattiflow::make_refined_solver(cfg);
  auto reg = lattiflow::make_solver(cfg);
  std::vector<CellId> ids;
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z) ids.push_back(CellId(id(x + 0.5, y + 0.5, z + 0.5)));
  const auto setup = [&](auto& sim, const auto& create) {
    sim.add_boundary(hot);
    sim.add_boundary(cold);
    sim.add_scalar(0.05);
    sim.set_buoyancy(0, 1.0, 0.5);
    create();
    sim.set_gravity(0.0, is3d ? 0.0 : -1e-4, is3d ? -1e-4 : 0.0);
    sim.set_body_force(5e-6, 2e-6, 0.0);
    sim.set_uniform(1.0, 0.03, 0.01, 0.0);
    sim.set_scalar_uniform(0.3, 0);
    sim.run(100);
    sim.start_averaging({"velocity", "scalar:0", "density", "pressure"}, 3, true);
    sim.run(100);
  };
  setup(*ref, [&] {
    ref->build(
        [&](std::size_t m, const double* x, const double* y, const double* z, CellId* out) {
          for (std::size_t k = 0; k < m; ++k) out[k] = CellId(id(x[k], y[k], z[k]));
        },
        {});
  });
  setup(*reg, [&] { reg->set_geometry(ids); });

  // derived fields
  PostOptions o;
  o.dx = 0.1;
  std::vector<std::pair<std::string, std::string>> fields = {
      {"value", "velocity"},        {"value", "density"},        {"value", "pressure"},
      {"value", "scalar:0"},        {"grad", "scalar:0"},        {"grad", "velocity"},
      {"div", "velocity"},          {"curl", "velocity"},        {"laplacian", "velocity"},
      {"laplacian", "scalar:0"},    {"vorticity", ""},           {"strain_rate", ""},
      {"dissipation", ""},          {"q_criterion", ""},         {"liutex", ""},
      {"liutex_magnitude", ""},     {"omega_criterion", ""},     {"liutex_omega", ""},
      {"delta_criterion", ""},      {"wall_shear_stress", ""},   {"kinetic_energy_density", ""},
      {"enstrophy_density", ""},    {"thermal_dissipation", ""}, {"buoyancy_flux", ""},
      {"value", "avg:velocity"},    {"value", "avg:scalar:0"},   {"value", "avg:pressure"},
      {"value", "rms:velocity"},    {"value", "rms:density"},    {"reynolds_stress", ""},
      {"vorticity", "avg:velocity"}};
  fields.push_back(is3d ? std::pair<std::string, std::string>{"lambda2", ""}
                        : std::pair<std::string, std::string>{"stream_function", ""});
  // a ratio of small differences where the fluid rests: the same velocity for both
  std::vector<double> u = reg->velocity();
  lattiflow::DeviceArray same_u;
  same_u.data = u.data();
  same_u.shape = {cfg.lattice == Lattice::D2Q9 ? 2 : 3, nx, ny, nz};
  same_u.strides = {std::int64_t(nx) * ny * nz, std::int64_t(ny) * nz, nz, 1};
  same_u.bits = 64;
  double largest = 0;
  for (const auto& [q, f] : fields) {
    const FieldRef field = q == "liutex_omega" ? FieldRef(same_u) : FieldRef(f);
    const auto a = ref->derived(q, 0, field, o), b = reg->derived(q, field, o);
    const double e = a.shape == b.shape ? rel_diff(a.values, b.values) : INFINITY;
    if (!(e < 1e-12) || max_abs(b.values) == 0.0)
      check(false, (q + "(" + f + "): relative difference %.2e, or all zero").c_str(), e);
    largest = worst(largest, e);
  }
  check(largest < 1e-12, "derived fields: largest relative difference %.2e", largest);

  // reductions: the whole grid, a box, a mask
  largest = 0;
  double sums = 0;  // integrate and mean
  std::vector<double> mask;
  for (std::size_t k = 0; k < ids.size(); ++k) mask.push_back(k % 3 == 0);
  lattiflow::DeviceArray m;
  m.data = mask.data();
  m.shape = {nx, ny, nz};
  m.strides = {std::int64_t(ny) * nz, nz, 1};
  m.bits = 64;
  for (int region = 0; region < 3; ++region)
    for (const char* op : {"integrate", "mean", "norm1", "norm2", "norm_inf", "rms", "max", "min",
                           "plane_average", "surface_integral"})
      for (const char* f : {"velocity", "scalar:0", "vorticity", "density"}) {
        ReduceOptions r;
        r.dx = 0.1;
        r.axis = 0;
        r.index = 20;
        if (region == 1) {
          r.lo = {4, 2, 0};
          r.hi = {30, 14, -1};
        } else if (region == 2) {
          r.mask = FieldRef(m);
        }
        const auto a = ref->reduce(op, 0, FieldRef(f), r), b = reg->reduce(op, FieldRef(f), r);
        double e = a.size() == b.size() ? 0.0 : INFINITY;
        double scale = 1e-300;  // planes without fluid (NaN) do not count
        for (double v : b)
          if (!std::isnan(v)) scale = std::max(scale, std::abs(v));
        // integrate and mean are sums that may almost cancel (the vorticity): their
        // difference is measured against the sum of |f| over the region, limit 1e-14
        const bool sum = std::string(op) == "integrate" || std::string(op) == "mean";
        if (sum) scale = reg->reduce("norm1", FieldRef(f), r)[0];
        if (std::string(op) == "mean") scale /= reg->reduce("volume", FieldRef(f), r)[0];
        for (std::size_t k = 0; k < std::min(a.size(), b.size()); ++k)  // NaN: a plane without fluid
          if (!(std::isnan(a[k]) && std::isnan(b[k])))
            e = worst(e, std::abs(a[k] - b[k]) / scale);
        if (!(e < (sum ? 1e-14 : 1e-12)))
          check(false, (std::string(op) + "(" + f + "): relative difference %.2e").c_str(), e);
        double& most = sum ? sums : largest;
        most = worst(most, e);
      }
  check(largest < 1e-12, "reductions: largest relative difference %.2e", largest);
  check(sums < 1e-14, "integrate and mean: largest difference / sum of |f| %.2e", sums);

  const auto na = ref->nusselt(0), nb = reg->nusselt();
  const std::vector<double> va = {na.wall,  na.wall_low, na.wall_high, na.volume,
                                  na.delta, na.height,   na.rayleigh,  na.prandtl,
                                  na.dissipation_u, na.dissipation_t};
  const std::vector<double> vb = {nb.wall,  nb.wall_low, nb.wall_high, nb.volume,
                                  nb.delta, nb.height,   nb.rayleigh,  nb.prandtl,
                                  nb.dissipation_u, nb.dissipation_t};
  largest = 0;
  for (std::size_t k = 0; k < va.size(); ++k)
    largest = worst(largest, std::abs(va[k] - vb[k]) / std::max(std::abs(vb[k]), 1e-300));
  check(largest < 1e-12, "nusselt: largest relative difference %.2e", largest);
  const double ec = std::max(
      rel_diff(ref->time_covariance("velocity", "scalar:0", 0).values,
               reg->time_covariance("velocity", "scalar:0").values),
      rel_diff(ref->time_covariance("velocity", "velocity", 0).values,
               reg->time_covariance("velocity", "velocity").values));
  check(ec < 1e-12 && ref->averaging_samples() == 33 && reg->averaging_samples() == 33,
        "time_covariance, 33 samples: relative difference %.2e", ec);
}

// ---------------------------------------------------------------------------
// 2. Derivatives of a known field across the level interfaces
// ---------------------------------------------------------------------------
// C = sin(k x + 0.4) cos(k y) (cos(k z)) in a periodic box of n cells, the
// middle half of x on level 1. inner: cells more than 3 coarse cells from an
// interface, of each level; edge: the others.
struct Errors {
  double coarse = 0, fine = 0, edge = 0;
};
Errors gradient_errors(Lattice l, Device d, int n, const std::string& what) {
  const bool is3d = l != Lattice::D2Q9;
  const double k = 2.0 * M_PI / n;
  auto sim = lattiflow::make_refined_solver(config(l, d, n, n, is3d ? n : 1, 0.8));
  sim->add_scalar(0.05);
  lattiflow::Refinement r;
  r.boxes = {{{n / 2.0, 0, 0}, {double(n), double(n), double(is3d ? n : 1)}, 1}};
  sim->build({}, r);
  const auto f = [=](double x, double y, double z) {
    return std::sin(k * x + 0.4) * std::cos(k * y) * (is3d ? std::cos(k * z) : 1.0);
  };
  sim->set_scalar(
      [&](std::size_t m, const double* x, const double* y, const double* z, double* v) {
        for (std::size_t q = 0; q < m; ++q) v[q] = f(x[q], y[q], z[q]);
      },
      0);
  const auto g = sim->derived(what, 1, FieldRef("scalar:0"));
  const int N = 2 * n, nz = is3d ? N : 1;
  Errors e;
  const std::size_t cells = std::size_t(N) * N * nz;
  const double dim = is3d ? 3 : 2;
  for (int x = 0; x < N; ++x)
    for (int y = 0; y < N; ++y)
      for (int z = 0; z < nz; ++z) {
        const double X = (x + 0.5) / 2, Y = (y + 0.5) / 2, Z = is3d ? (z + 0.5) / 2 : 0.0;
        const std::size_t o = (std::size_t(x) * N + y) * nz + z;
        double err;
        if (what == "laplacian") {
          err = std::abs(g.values[o] + dim * k * k * f(X, Y, Z)) / (dim * k * k);
        } else {
          const double gx = k * std::cos(k * X + 0.4) * std::cos(k * Y) * std::cos(k * Z);
          const double gy = -k * std::sin(k * X + 0.4) * std::sin(k * Y) * std::cos(k * Z);
          err = std::max(std::abs(g.values[o] - gx), std::abs(g.values[cells + o] - gy)) / k;
        }
        const double dist = std::min({std::abs(X - n / 2.0), X, n - X});  // periodic
        double& m = dist < 3 ? e.edge : X > n / 2.0 ? e.fine : e.coarse;
        m = worst(m, err);
      }
  return e;
}

void known_field(Lattice l, Device d) {
  const int n = l == Lattice::D2Q9 ? 64 : 32;
  std::printf("Gradient of a known field on two levels (%s, %d and %d cells per wavelength)\n",
              lattiflow::to_string(l).c_str(), n, 2 * n);
  const Errors a = gradient_errors(l, d, n, "grad"), b = gradient_errors(l, d, 2 * n, "grad");
  std::printf("  max error / k: level 0 %.2e -> %.2e, level 1 %.2e -> %.2e, next to the "
              "interface %.2e -> %.2e\n",
              a.coarse, b.coarse, a.fine, b.fine, a.edge, b.edge);
  const double h = 2.0 * M_PI / n;  // k times the level-0 cell size
  // central differences: (k h)^2 / 6, with the slopes of the resampling below twice that
  check(a.coarse < h * h / 3, "level 0: error / (k h)^2 = %.3f", a.coarse / (h * h));
  check(a.fine < 1.05 * h * h / 24, "level 1: error / (k h/2)^2 = %.3f", a.fine / (h * h / 4));
  check(a.coarse / b.coarse > 3.5, "level 0: second order, error ratio %.2f", a.coarse / b.coarse);
  check(a.fine / b.fine > 3.5, "level 1: second order, error ratio %.2f", a.fine / b.fine);
  check(a.edge / b.edge > 1.8, "next to the interface: at least first order, error ratio %.2f",
        a.edge / b.edge);
  check(a.edge < h / 16 + h * h / 3, "next to the interface: error / (k h) = %.3f", a.edge / h);
}

// Reductions on the grids of both levels, with a constant and the same wave.
void reductions(Device d) {
  std::printf("Reductions on two levels (D2Q9)\n");
  const int n = 64;
  const double k = 2.0 * M_PI / n;
  auto sim = lattiflow::make_refined_solver(config(Lattice::D2Q9, d, n, n, 1, 0.8));
  sim->add_scalar(0.05);
  lattiflow::Refinement r;
  r.boxes = {{{16, 16, 0}, {48, 48, 1}, 1}};
  sim->build({}, r);
  sim->set_scalar(
      [&](std::size_t m, const double* x, const double* y, const double*, double* v) {
        for (std::size_t q = 0; q < m; ++q) v[q] = 2.0 + std::sin(k * x[q]) * std::cos(k * y[q]);
      },
      0);
  double e = 0, total = sim->total_scalar(0);
  for (int level : {0, 1}) {
    const double s = sim->reduce("integrate", level, FieldRef("scalar:0"))[0];
    e = worst(e, std::abs(s - total) / total);
  }
  check(e < 1e-13, "integrate on both grids = total_scalar: relative difference %.2e", e);
  ReduceOptions plane;
  plane.axis = 0;
  plane.index = 20;
  const double flux = sim->reduce("surface_integral", 1, FieldRef("scalar:0"), plane)[0];
  check(std::abs(flux - 2.0 * n) < 1e-10, "surface integral over y in level-0 units: error %.2e",
        flux - 2.0 * n);
}

// ---------------------------------------------------------------------------
// 3. Averages on two levels
// ---------------------------------------------------------------------------
void averages(Device d) {
  std::printf("Averages on two levels (D2Q9)\n");
  const auto make = [&] {
    auto sim = lattiflow::make_refined_solver(config(Lattice::D2Q9, d, 64, 32, 1, 0.6));
    sim->add_boundary(Boundary{BoundaryType::Wall});
    lattiflow::Refinement r;
    r.boxes = {{{16, 8, 0}, {40, 24, 1}, 1}};
    sim->build(
        [](std::size_t m, const double* x, const double* y, const double*, CellId* ids) {
          for (std::size_t q = 0; q < m; ++q)
            ids[q] = std::abs(x[q] - 25) < 3 && std::abs(y[q] - 15) < 3;
        },
        r);
    sim->set_uniform(1.0, 0.05, 0.01, 0.0);
    return sim;
  };
  auto a = make(), b = make();
  a->start_averaging({"velocity"}, 5, true);
  a->run(37);  // phase 2 of 5 is kept between the calls of run()
  a->run(63);
  const int samples = 20;
  for (int level : {0, 1}) {
    if (level == 1) {
      b = make();
    }
    std::vector<double> mean, square;
    for (int s = 0; s < samples; ++s) {
      b->run(5);
      const auto u = b->derived("value", level, FieldRef("velocity")).values;
      mean.resize(u.size());
      for (std::size_t q = 0; q < u.size(); ++q) mean[q] += u[q] / samples;
    }
    const double e = rel_diff(a->derived("value", level, FieldRef("avg:velocity")).values, mean);
    check(e < 1e-12 && a->averaging_samples() == samples,
          "average of 20 samples against a mean taken by hand: %.2e", e);
    const auto w = a->derived("vorticity", level, FieldRef("avg:velocity"));
    check(max_abs(w.values) > 1e-4, "vorticity of the average: max %.2e", max_abs(w.values));
  }
  const double du = rel_diff(a->velocity(1), b->velocity(1));
  check(du == 0.0, "averaging leaves the run unchanged: %g", du);
  const auto rs = a->derived("reynolds_stress", 1);
  check(rs.shape.size() == 5 && max_abs(rs.values) > 0.0, "Reynolds stress: max %.2e",
        max_abs(rs.values));
  a->stop_averaging();
  a->run(10);
  check(a->averaging_samples() == samples, "stopped: no further samples (%.0f)", samples);
  a->reset_averaging();
  check(a->averaging_samples() == 0, "reset (%.0f)", 0);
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
  auto sim = lattiflow::make_refined_solver(config(Lattice::D2Q9, d, 32, 32, 1, 0.8));
  check(throws([&] { sim->derived("vorticity", 0); }, "build"), "derived before build() (%.0f)", 1);
  sim->build({}, {});
  check(throws([&] { sim->derived("vorticity", 99); }, "level"), "level 99 (%.0f)", 1);
  check(throws([&] { sim->derived("no_such", 0); }, "no_such"), "unknown quantity (%.0f)", 1);
  check(throws([&] { sim->derived("value", 0, FieldRef("scalar:0")); }, "add_scalar"),
        "a scalar that does not exist (%.0f)", 1);
  PostOptions moments;
  moments.method = "moments";
  check(throws([&] { sim->derived("strain_rate", 0, {}, moments); }, "moments"),
        "strain rate from the moments (%.0f)", 1);
  check(throws([&] { sim->start_averaging({"vorticity"}); }, "vorticity"),
        "average of a derived field (%.0f)", 1);
  check(throws([&] { sim->derived("value", 0, FieldRef("avg:velocity")); }, "no samples"),
        "average without samples (%.0f)", 1);
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::vector<Device> devices = {Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);
  for (Device d : devices) {
    matches_regular(Lattice::D2Q9, d);
    matches_regular(Lattice::D3Q19, d);
    known_field(Lattice::D2Q9, d);
    known_field(Lattice::D3Q19, d);
    reductions(d);
    averages(d);
    errors(d);
  }
  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

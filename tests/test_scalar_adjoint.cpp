// Discrete adjoint with scalars and buoyancy (docs/algorithms/adjoint.md
// "Scalars and buoyancy", docs/adjoint-guide.md §14).
//
//  1. The coupled step: with alpha = 0 and the uniform diffusivity it is the
//     ordinary step with scalars and buoyancy; a uniform diffusivity field
//     equals add_scalar()'s value.
//  2. Dot-product tests <J v, w> = <v, J^T w> of the coupled step (flow +
//     scalars) for the collision, the streaming with boundaries and the whole
//     step; perturbations of the populations, alpha, the flow boundary values,
//     the per-cell diffusivity and the scalar boundary values separately.
//     D2Q9 + D2Q5 and D3Q19 + D3Q7, BGK and TRT, with and without buoyancy,
//     value, zero-flux and outflow scalar boundaries; CPU and, if compiled in, GPU.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/lattiflow.hpp"

#include "worst.hpp"

namespace {

using lattiflow::BoundaryType, lattiflow::Collision, lattiflow::CellId, lattiflow::Lattice,
    lattiflow::ScalarBC, lattiflow::Device;

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[240];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

std::mt19937_64 rng(12345);
std::vector<double> random(std::size_t n, double lo = -1.0, double hi = 1.0) {
  std::uniform_real_distribution<double> u(lo, hi);
  std::vector<double> v(n);
  for (auto& x : v) x = u(rng);
  return v;
}
double dot(const std::vector<double>& a, const std::vector<double>& b) {
  double s = 0;
  for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}
double max_diff(const std::vector<double>& a, const std::vector<double>& b) {
  double m = 0;
  for (std::size_t i = 0; i < a.size(); ++i) m = worst(m, std::abs(a[i] - b[i]));
  return m;
}
double max_abs(const std::vector<double>& a) {
  double m = 0;
  for (double x : a) m = worst(m, std::abs(x));
  return m;
}

struct Case {
  std::unique_ptr<lattiflow::Solver> sim;
  std::vector<CellId> used;
};

// Heated channel along x: bottom wall (scalar 0 fixed hot, scalar 1 insulated),
// moving top wall (scalar 0 insulated, scalar 1 fixed), velocity inlet (values),
// pressure outlet (outflow). Two scalars, scalar 0 buoyant if `buoyant`.
// design: 0 none, 1 alpha = 0 (coupled step, uniform D), 2 random alpha and D field.
Case channel(Lattice l, Collision c, Device dev, bool buoyant, int design) {
  rng.seed(4242);
  const bool is3d = l == Lattice::D3Q19;
  const int nx = is3d ? 10 : 16, ny = is3d ? 8 : 12, nz = is3d ? 6 : 1;
  lattiflow::Config cfg;
  cfg.lattice = l;
  cfg.nx = nx;
  cfg.ny = ny;
  cfg.nz = nz;
  cfg.tau = 0.8;
  cfg.collision = c;
  cfg.device = dev;
  Case k;
  k.sim = lattiflow::make_solver(cfg);
  auto& s = *k.sim;
  s.add_scalar(0.05);
  s.add_scalar(0.1);
  lattiflow::Boundary bot{BoundaryType::Wall};
  bot.scalar_bc = {ScalarBC::Value, ScalarBC::ZeroFlux};
  bot.scalar_value = {1.0, 0.0};
  const CellId wall = s.add_boundary(bot);
  lattiflow::Boundary lid{BoundaryType::Wall};
  lid.velocity = {0.02, 0.0, is3d ? 0.01 : 0.0};
  lid.scalar_bc = {ScalarBC::ZeroFlux, ScalarBC::Value};
  lid.scalar_value = {0.0, 0.3};
  const CellId top = s.add_boundary(lid);
  lattiflow::Boundary in{BoundaryType::Velocity};
  in.velocity = {0.03, 0.005, 0.0};
  in.density = 0.99;
  in.scalar_value = {0.2, 0.5};  // Auto: Value
  const CellId inlet = s.add_boundary(in);
  lattiflow::Boundary out{BoundaryType::Pressure};
  out.density = 1.002;  // Auto: Outflow
  const CellId outlet = s.add_boundary(out);
  std::vector<CellId> ids(s.num_cells(), 0);
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z) {
        CellId& id = ids[(std::size_t(x) * ny + y) * nz + z];
        if (y == 0) id = wall;
        else if (y == ny - 1) id = top;
        else if (x == 0) id = inlet;
        else if (x == nx - 1) id = outlet;
      }
  s.set_geometry(ids);
  k.used = {wall, top, inlet, outlet};
  s.set_body_force(2e-5, -1e-5, is3d ? 1e-5 : 0.0);
  if (buoyant) {
    s.set_gravity(0.0, -1e-3, is3d ? -5e-4 : 0.0);
    s.set_buoyancy(0, 0.2, 0.4);
  }
  const std::size_t n = s.num_cells();
  const int dim = is3d ? 3 : 2;
  std::vector<double> rho = random(n, 0.98, 1.02), u = random(n * dim, -0.03, 0.03);
  s.set_fields(rho, u);
  s.set_scalar(random(n, 0.0, 1.0), 0);
  s.set_scalar(random(n, 0.0, 1.0), 1);
  const auto a = random(n, 0.0, 1.0), d0 = random(n, 0.02, 0.3), d1 = random(n, 0.02, 0.3);
  if (design == 1) s.set_brinkman(std::vector<double>(n, 0.0));
  if (design == 2) {
    s.set_brinkman(a);
    s.set_diffusivity_field(d0, 0);
    s.set_diffusivity_field(d1, 1);
  }
  s.run(5);
  return k;
}

std::vector<double> state(const lattiflow::Solver& s) {
  auto v = s.velocity();
  for (int k = 0; k < s.num_scalars(); ++k) {
    const auto c = s.scalar(k);
    v.insert(v.end(), c.begin(), c.end());
  }
  return v;
}

// ---------------------------------------------------------------------------
// 1. the coupled forward step
// ---------------------------------------------------------------------------
void coupled_forward(Lattice l, Collision c, Device dev, const char* name) {
  // (a) alpha = 0, uniform D: the ordinary step
  Case a = channel(l, c, dev, true, 0), b = channel(l, c, dev, true, 1);
  a.sim->run(50);
  b.sim->run(50);
  const auto sa = state(*a.sim), sb = state(*b.sim);
  const double e = max_diff(sa, sb) / max_abs(sa);
  char fmt[200];
  std::snprintf(fmt, sizeof fmt, "%s: coupled step (alpha = 0) = ordinary step with buoyancy, rel. diff %%.2e",
                name);
  check(e < 1e-12, fmt, e);
  // (b) a uniform diffusivity field equals add_scalar()'s value
  Case d = channel(l, c, dev, true, 1);
  const std::size_t n = d.sim->num_cells();
  d.sim->set_diffusivity_field(std::vector<double>(n, 0.05), 0);
  d.sim->set_diffusivity_field(std::vector<double>(n, 0.1), 1);
  d.sim->run(50);
  const double e2 = max_diff(state(*d.sim), sb) / max_abs(sb);
  std::snprintf(fmt, sizeof fmt, "%s: uniform diffusivity field = add_scalar() value, rel. diff %%.2e", name);
  check(e2 == 0.0, fmt, e2);
}

// ---------------------------------------------------------------------------
// 2. dot-product tests
// ---------------------------------------------------------------------------
void dot_tests(const char* name, lattiflow::Solver& s, const std::vector<CellId>& used) {
  const std::size_t n = s.num_cells(), q = s.q(), ns = s.num_scalars();
  const std::size_t qs = s.config().lattice == Lattice::D2Q9 ? 5 : 7;
  const std::size_t np = n * (q + ns * qs);
  const auto w = random(np);
  const std::vector<double> zero(np, 0.0);
  for (const char* part : {"collision", "streaming", "step"}) {
    const auto adj = s.adjoint_step(w, part);
    const auto rel = [&](const std::vector<double>& jv, double rhs) {
      const double lhs = dot(jv, w);
      return std::abs(lhs - rhs) / std::max(std::abs(lhs), 1e-300);
    };
    const bool coll = std::string(part) == "collision", strm = std::string(part) == "streaming";
    // populations, flow and scalars
    const auto v = random(np);
    const double e1 = rel(s.tangent_step(v, {}, {}, part), dot(v, adj.populations));
    // Brinkman field and diffusivity (no effect on the streaming)
    const auto da = random(n);
    const auto ja = s.tangent_step(zero, da, {}, part);
    const double e2 = strm ? max_abs(ja) + max_abs(adj.brinkman) : rel(ja, dot(da, adj.brinkman));
    const auto dd = random(n * ns, -0.01, 0.01);
    const auto jd = s.tangent_step(zero, {}, {}, part, dd);
    const double e3 = strm ? max_abs(jd) + max_abs(adj.diffusivity) : rel(jd, dot(dd, adj.diffusivity));
    // boundary values, flow and scalar (no effect on the collision)
    std::vector<double> db(256 * 4, 0.0), dsb(256 * lattiflow::kMaxScalars, 0.0);
    for (CellId id : used) {
      for (int a = 0; a < 4; ++a) db[id * 4 + a] = random(1)[0];
      for (std::size_t k = 0; k < ns; ++k) dsb[id * lattiflow::kMaxScalars + k] = random(1)[0];
    }
    const auto jb = s.tangent_step(zero, {}, db, part);
    const double e4 = coll ? max_abs(jb) + max_abs(adj.boundary) : rel(jb, dot(db, adj.boundary));
    const auto js = s.tangent_step(zero, {}, {}, part, {}, dsb);
    const double e5 =
        coll ? max_abs(js) + max_abs(adj.scalar_boundary) : rel(js, dot(dsb, adj.scalar_boundary));
    const double es[5] = {e1, e2, e3, e4, e5};
    const char* what[5] = {"populations", "alpha", "diffusivity", "boundary", "scalar bc"};
    for (int k = 0; k < 5; ++k) {
      char fmt[200];
      std::snprintf(fmt, sizeof fmt, "%s %-9s: dot test, %-11s %%.2e", name, part, what[k]);
      check(es[k] < 1e-12, fmt, es[k]);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::vector<Device> devices{Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);
  for (Device dev : devices) {
    const char* dn = dev == Device::GPU ? "GPU" : "CPU";
    std::printf("Scalar adjoint (%s): coupled step\n", dn);
    for (Collision c : {Collision::BGK, Collision::TRT}) {
      const char* coll = c == Collision::TRT ? "TRT" : "BGK";
      coupled_forward(Lattice::D2Q9, c, dev, (std::string("D2Q9+D2Q5   ") + coll).c_str());
      coupled_forward(Lattice::D3Q19, c, dev, (std::string("D3Q19+D3Q7  ") + coll).c_str());
    }
    std::printf("Scalar adjoint (%s): dot-product tests\n", dn);
    for (Collision c : {Collision::BGK, Collision::TRT})
      for (bool buoyant : {false, true})
        for (Lattice l : {Lattice::D2Q9, Lattice::D3Q19}) {
          const std::string name = std::string(l == Lattice::D2Q9 ? "D2Q9+D2Q5  " : "D3Q19+D3Q7 ") +
                                   (c == Collision::TRT ? "TRT" : "BGK") + (buoyant ? " buoyant" : " passive");
          Case k = channel(l, c, dev, buoyant, 2);
          dot_tests(name.c_str(), *k.sim, k.used);
        }
  }
  std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "passed", failures, failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}

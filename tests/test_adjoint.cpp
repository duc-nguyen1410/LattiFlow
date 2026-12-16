// Discrete adjoint (docs/algorithms/adjoint.md).
//
//  1. Brinkman step: alpha = 0 reproduces the ordinary step; alpha uniform in a
//     periodic box gives Darcy flow u = F / (rho alpha); set_brinkman(alpha)
//     equals a porous zone with porosity 1, K = nu / alpha, no Forchheimer term.
//  2. Dot-product tests <J v, w> = <v, J^T w> for the collision, the streaming
//     with boundaries, and the whole step; perturbations of the populations,
//     of alpha and of the boundary values separately. D2Q9 and D3Q19, BGK and
//     TRT, walls, a moving wall, a velocity inlet and a pressure outlet, a
//     body force.
//  3. Unsupported features throw.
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

using lattiflow::BoundaryType, lattiflow::Collision, lattiflow::CellId, lattiflow::Lattice;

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

lattiflow::Config config(Lattice l, int nx, int ny, int nz, double tau, Collision c) {
  lattiflow::Config cfg;
  cfg.lattice = l;
  cfg.nx = nx;
  cfg.ny = ny;
  cfg.nz = nz;
  cfg.tau = tau;
  cfg.collision = c;
  return cfg;
}

// Channel along x: walls at y = 0 and ny - 1 (the top one moving), velocity
// inlet at x = 0, pressure outlet at x = nx - 1. Random Brinkman field, body
// force, a perturbed initial state run for a few steps.
struct Case {
  std::unique_ptr<lattiflow::Solver> sim;
  std::vector<CellId> used;
};
// alpha: 0 no Brinkman field, 1 alpha = 0, 2 random alpha in [0, 1).
Case channel(Lattice l, Collision c, bool is3d, int alpha = 2) {
  rng.seed(777);
  const int nx = is3d ? 10 : 16, ny = is3d ? 8 : 12, nz = is3d ? 6 : 1;
  Case k;
  k.sim = lattiflow::make_solver(config(l, nx, ny, nz, 0.8, c));
  auto& s = *k.sim;
  const CellId wall = s.add_boundary({BoundaryType::Wall});
  lattiflow::Boundary lid{BoundaryType::Wall};
  lid.velocity = {0.02, 0.0, is3d ? 0.01 : 0.0};
  lid.density = 1.01;
  const CellId top = s.add_boundary(lid);
  lattiflow::Boundary in{BoundaryType::Velocity};
  in.velocity = {0.03, 0.005, 0.0};
  in.density = 0.99;
  const CellId inlet = s.add_boundary(in);
  lattiflow::Boundary out{BoundaryType::Pressure};
  out.density = 1.002;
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
  const std::size_t n = s.num_cells();
  const int dim = is3d ? 3 : 2;
  std::vector<double> rho = random(n, 0.98, 1.02), u = random(n * dim, -0.03, 0.03);
  s.set_fields(rho, u);
  const auto a = random(n, 0.0, 1.0);
  if (alpha == 1) s.set_brinkman(std::vector<double>(n, 0.0));
  if (alpha == 2) s.set_brinkman(a);
  s.run(5);
  return k;
}

// Relative error of <J v, w> = <v, J^T w>, one perturbation at a time.
void dot_tests(const char* name, lattiflow::Solver& s, const std::vector<CellId>& used) {
  const std::size_t n = s.num_cells(), q = s.q();
  const auto w = random(n * q);
  for (const char* part : {"collision", "streaming", "step"}) {
    const auto adj = s.adjoint_step(w, part);
    const auto rel = [&](const std::vector<double>& jv, double rhs) {
      const double lhs = dot(jv, w);
      return std::abs(lhs - rhs) / std::max(std::abs(lhs), 1e-300);
    };
    // populations
    const auto v = random(n * q);
    const double e1 = rel(s.tangent_step(v, {}, {}, part), dot(v, adj.populations));
    // Brinkman field (no effect on the streaming)
    const auto da = random(n);
    const auto ja = s.tangent_step(std::vector<double>(n * q, 0.0), da, {}, part);
    const double e2 = std::string(part) == "streaming"
                          ? std::sqrt(dot(ja, ja)) + std::sqrt(dot(adj.brinkman, adj.brinkman))
                          : rel(ja, dot(da, adj.brinkman));
    // boundary values (no effect on the collision)
    std::vector<double> db(256 * 4, 0.0);
    for (CellId id : used)
      for (int a = 0; a < 4; ++a) db[id * 4 + a] = random(1)[0];
    const auto jb = s.tangent_step(std::vector<double>(n * q, 0.0), {}, db, part);
    const double e3 = std::string(part) == "collision"
                          ? std::sqrt(dot(jb, jb)) + std::sqrt(dot(adj.boundary, adj.boundary))
                          : rel(jb, dot(db, adj.boundary));
    char fmt[200];
    std::snprintf(fmt, sizeof fmt, "%s %-9s: dot test, populations %%.2e", name, part);
    check(e1 < 1e-12, fmt, e1);
    std::snprintf(fmt, sizeof fmt, "%s %-9s: dot test, alpha       %%.2e", name, part);
    check(e2 < 1e-12, fmt, e2);
    std::snprintf(fmt, sizeof fmt, "%s %-9s: dot test, boundary    %%.2e", name, part);
    check(e3 < 1e-12, fmt, e3);
  }
}

double max_diff(const std::vector<double>& a, const std::vector<double>& b) {
  double m = 0;
  for (std::size_t i = 0; i < a.size(); ++i) m = worst(m, std::abs(a[i] - b[i]));
  return m;
}

// ---------------------------------------------------------------------------
// 1. the Brinkman step
// ---------------------------------------------------------------------------
void brinkman_forward(Lattice l, Collision c, bool is3d) {
  const char* name = is3d ? "D3Q19" : "D2Q9";
  const char* coll = c == Collision::TRT ? "TRT" : "BGK";
  // (a) alpha = 0 is the ordinary step
  {
    Case a = channel(l, c, is3d, 0), b = channel(l, c, is3d, 1);
    a.sim->run(50);
    b.sim->run(50);
    const auto ua = a.sim->velocity(), ub = b.sim->velocity();
    double umax = 0;
    for (double x : ua) umax = worst(umax, std::abs(x));
    const double e = max_diff(ua, ub) / umax;
    char fmt[160];
    std::snprintf(fmt, sizeof fmt, "%s %s: alpha = 0 is the ordinary step, rel. diff %%.2e", name, coll);
    check(e < 1e-12, fmt, e);
  }
  // (b) set_brinkman(alpha) == porous zone (porosity 1, K = nu / alpha, no Forchheimer)
  {
    const int nx = is3d ? 8 : 12, ny = is3d ? 8 : 10, nz = is3d ? 6 : 1;
    const double alpha = 0.05;
    auto run_one = [&](bool brinkman) {
      auto s = lattiflow::make_solver(config(l, nx, ny, nz, 0.8, c));
      const CellId wall = s->add_boundary({BoundaryType::Wall});
      lattiflow::PorousZone z;
      z.porosity = 1.0;
      z.permeability = s->viscosity() / alpha;
      z.forchheimer = 0.0;
      const CellId pz = brinkman ? 0 : s->add_porous(z);
      std::vector<CellId> ids(s->num_cells(), 0);
      std::vector<double> a(s->num_cells(), 0.0);
      for (int x = 0; x < nx; ++x)
        for (int y = 0; y < ny; ++y)
          for (int zz = 0; zz < nz; ++zz) {
            const std::size_t k = (std::size_t(x) * ny + y) * nz + zz;
            if (y == 0 || y == ny - 1) ids[k] = wall;
            else if (x >= nx / 3 && x < 2 * nx / 3 && y < ny / 2) {
              if (brinkman) a[k] = alpha;
              else ids[k] = pz;
            }
          }
      s->set_geometry(ids);
      if (brinkman) s->set_brinkman(a);
      s->set_body_force(1e-5, 0.0, 0.0);
      s->set_uniform(1.0, 0.0, 0.0, 0.0);
      s->run(300);
      return s->velocity();
    };
    const auto ub = run_one(true), up = run_one(false);
    double umax = 0;
    for (double x : up) umax = worst(umax, std::abs(x));
    const double e = max_diff(ub, up) / umax;
    char fmt[160];
    std::snprintf(fmt, sizeof fmt, "%s %s: Brinkman field = porous zone (eps 1, Darcy), rel. diff %%.2e",
                  name, coll);
    check(e < 1e-11, fmt, e);
  }
  // (c) Darcy flow in a periodic box: u = F / (rho alpha)
  {
    const int nx = 4, ny = 4, nz = is3d ? 4 : 1;
    auto s = lattiflow::make_solver(config(l, nx, ny, nz, 0.8, c));
    const double alpha = 0.1, F = 1e-5;
    s->set_brinkman(std::vector<double>(s->num_cells(), alpha));
    s->set_body_force(F, 0.0, 0.0);
    s->set_uniform(1.0, 0.0, 0.0, 0.0);
    s->run(400);
    const auto u = s->velocity();
    const double e = std::abs(u[0] - F / alpha) / (F / alpha);
    char fmt[160];
    std::snprintf(fmt, sizeof fmt, "%s %s: Darcy u = F/(rho alpha), rel. error %%.2e", name, coll);
    check(e < 1e-10, fmt, e);
  }
}

// ---------------------------------------------------------------------------
// 3. unsupported features throw
// ---------------------------------------------------------------------------
void unsupported() {
  auto expect_throw = [](const char* what, auto&& fn) {
    bool threw = false;
    try {
      fn();
    } catch (const std::logic_error&) {
      threw = true;
    }
    check(threw, what, 0.0);
  };
  auto s = lattiflow::make_solver(config(Lattice::D2Q9, 8, 8, 1, 0.8, Collision::MRT));
  expect_throw("MRT is rejected", [&] { s->set_brinkman(std::vector<double>(64, 0.1)); });
  auto p = lattiflow::make_solver(config(Lattice::D2Q9, 8, 8, 1, 0.8, Collision::BGK));
  const CellId z = p->add_porous({});
  p->set_geometry(std::vector<CellId>(64, z));
  expect_throw("porous zones are rejected", [&] { p->set_brinkman(std::vector<double>(64, 0.1)); });
  auto t = lattiflow::make_solver(config(Lattice::D2Q9, 8, 8, 1, 0.8, Collision::BGK));
  lattiflow::Objective o;
  o.scalar_weight.assign(64, 1.0);
  expect_throw("scalar objective terms need scalars", [&] { (void)t->objective(o); });
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::printf("Adjoint: Brinkman step\n");
  for (Collision c : {Collision::BGK, Collision::TRT}) {
    brinkman_forward(Lattice::D2Q9, c, false);
    brinkman_forward(Lattice::D3Q19, c, true);
  }
  std::printf("Adjoint: dot-product tests\n");
  for (Collision c : {Collision::BGK, Collision::TRT}) {
    const char* coll = c == Collision::TRT ? "TRT" : "BGK";
    std::string n2 = std::string("D2Q9  ") + coll, n3 = std::string("D3Q19 ") + coll;
    Case a = channel(Lattice::D2Q9, c, false);
    dot_tests(n2.c_str(), *a.sim, a.used);
    Case b = channel(Lattice::D3Q19, c, true);
    dot_tests(n3.c_str(), *b.sim, b.used);
  }
  std::printf("Adjoint: unsupported features\n");
  unsupported();
  std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "passed", failures, failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}

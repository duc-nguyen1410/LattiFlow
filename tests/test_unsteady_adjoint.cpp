// Unsteady discrete adjoint (docs/algorithms/adjoint.md, docs/adjoint-guide.md §13).
//
//  1. Checkpointing: the number of forward steps is the binomial optimum
//     t (N + 1) - C(K + t, t - 1); J alone equals the sum of Solver::objective()
//     after each run(1).
//  2. N-step dot-product tests <T v, w> = <v, A w>, T = tangent_steps (Dual
//     numbers), A = unsteady_adjoint with final_adjoint = w, for perturbations
//     of the populations, of alpha and of the boundary values; with
//     recomputation (K < N + 1). D2Q9 and D3Q19, BGK and TRT, CPU and GPU;
//     walls, a moving wall, a velocity inlet, a pressure outlet, a body force,
//     a random Brinkman field.
//  3. The checkpointed gradient equals the store-everything gradient, for a
//     time-averaged objective with every term plus final terms.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "lattiflow/lattiflow.hpp"

namespace {

using lattiflow::BoundaryType, lattiflow::Collision, lattiflow::CellId, lattiflow::Device,
    lattiflow::Lattice;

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
double max_abs(const std::vector<double>& a) {
  double m = 0;
  for (double x : a) m = std::max(m, std::abs(x));
  return m;
}
double max_diff(const std::vector<double>& a, const std::vector<double>& b) {
  double m = 0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

// Channel along x: walls at y = 0 and ny - 1 (the top one moving), velocity
// inlet at x = 0, pressure outlet at x = nx - 1, a small wall block (the body)
// inside. Random Brinkman field, body force, a perturbed initial state.
struct Case {
  std::unique_ptr<lattiflow::Solver> sim;
  std::vector<CellId> used;
  CellId body = 0, top = 0;
};
Case channel(Lattice l, Collision c, bool is3d, Device dev) {
  rng.seed(777);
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
  const CellId wall = s.add_boundary({BoundaryType::Wall});
  lattiflow::Boundary lid{BoundaryType::Wall};
  lid.velocity = {0.02, 0.0, is3d ? 0.01 : 0.0};
  lid.density = 1.01;
  k.top = s.add_boundary(lid);
  lattiflow::Boundary in{BoundaryType::Velocity};
  in.velocity = {0.03, 0.005, 0.0};
  in.density = 0.99;
  const CellId inlet = s.add_boundary(in);
  lattiflow::Boundary out{BoundaryType::Pressure};
  out.density = 1.002;
  const CellId outlet = s.add_boundary(out);
  k.body = s.add_boundary({BoundaryType::Wall});
  std::vector<CellId> ids(s.num_cells(), 0);
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z) {
        CellId& id = ids[(std::size_t(x) * ny + y) * nz + z];
        if (y == 0) id = wall;
        else if (y == ny - 1) id = k.top;
        else if (x == 0) id = inlet;
        else if (x == nx - 1) id = outlet;
        else if (x >= 5 && x <= 6 && y >= 4 && y <= 5 && (!is3d || (z >= 2 && z <= 3))) id = k.body;
      }
  s.set_geometry(ids);
  k.used = {wall, k.top, inlet, outlet, k.body};
  s.set_body_force(2e-5, -1e-5, is3d ? 1e-5 : 0.0);
  const std::size_t n = s.num_cells();
  const int dim = is3d ? 3 : 2;
  std::vector<double> rho = random(n, 0.98, 1.02), u = random(n * dim, -0.03, 0.03);
  s.set_fields(rho, u);
  s.set_brinkman(random(n, 0.0, 1.0));
  s.run(5);
  return k;
}

// Every objective term, with random weights.
lattiflow::Objective all_terms(const Case& k) {
  const std::size_t n = k.sim->num_cells();
  const int dim = k.sim->config().lattice == Lattice::D2Q9 ? 2 : 3;
  lattiflow::Objective o;
  o.density_weight = random(n);
  o.momentum_weight = random(n * dim);
  o.velocity_weight = random(n, 0.0, 1.0);
  o.velocity_target = random(n * dim, -0.02, 0.02);
  o.dissipation = 3.0;
  o.force_id = k.body;
  o.force_direction = {1.0, 0.5, 0.25};
  return o;
}

std::string name_of(Lattice l, Collision c, Device d) {
  return std::string(l == Lattice::D2Q9 ? "D2Q9 " : "D3Q19") + (c == Collision::TRT ? " TRT" : " BGK") +
         (d == Device::GPU ? " GPU" : " CPU");
}

// ---------------------------------------------------------------------------
// 1. checkpointing: forward steps; J alone
// ---------------------------------------------------------------------------
long long binom(long long n, long long k) {
  if (k < 0 || k > n) return 0;
  long long r = 1;
  for (long long i = 1; i <= k; ++i) r = r * (n - k + i) / i;
  return r;
}
long long revolve_optimum(int N, int K) {  // t (N + 1) - C(K + t, t - 1)
  if (K >= N + 1) return N;
  if (K == 1) return 1LL * N * (N + 1) / 2;
  long long t = 0;
  while (binom(K + t, t) < N + 1) ++t;
  return t * (N + 1) - binom(K + t, t - 1);
}

void schedule(Device dev) {
  Case k = channel(Lattice::D2Q9, Collision::TRT, false, dev);
  const auto o = all_terms(k);
  int bad = 0;
  long long worst = 0;
  for (int N : {0, 1, 2, 7, 30, 101})
    for (int K : {1, 2, 3, 5, 8, 200}) {
      lattiflow::UnsteadyOptions opt;
      opt.steps = N;
      opt.average_from = 0;
      opt.checkpoints = K;
      const auto r = k.sim->unsteady_adjoint(o, opt);
      const long long want = revolve_optimum(N, K);
      if (r.forward_steps != want || r.checkpoints > std::min(K, N + 1)) ++bad;
      worst = std::max(worst, std::abs(r.forward_steps - want));
    }
  const std::string d = dev == Device::GPU ? "GPU" : "CPU";
  check(bad == 0, (d + ": forward steps = binomial optimum t(N+1) - C(K+t, t-1), 36 (N, K), "
                       "worst difference %.0f")
                      .c_str(),
        double(worst));
  // J alone = sum of objective() after run(1), time average over n = 3 .. 40
  lattiflow::UnsteadyOptions opt;
  opt.steps = 40;
  opt.average_from = 3;
  opt.gradient = false;
  const double J = k.sim->unsteady_adjoint(o, opt).objective;
  double ref = 0;
  for (int n = 0; n <= 40; ++n) {
    if (n >= 3) ref += k.sim->objective(o) / 38.0;
    if (n < 40) k.sim->run(1);
  }
  const double e = std::abs(J - ref) / std::abs(ref);
  check(e < 1e-13, (d + ": J (time average) = mean of objective() after run(1), rel. diff %.2e").c_str(), e);
}

// ---------------------------------------------------------------------------
// 2. N-step dot-product tests
// ---------------------------------------------------------------------------
void dot_tests(Lattice l, Collision c, Device dev) {
  Case k = channel(l, c, l == Lattice::D3Q19, dev);
  auto& s = *k.sim;
  const std::size_t n = s.num_cells(), q = s.q();
  const int N = 12;
  const auto w = random(n * q);
  lattiflow::UnsteadyOptions opt;
  opt.steps = N;
  opt.average_from = N;
  opt.checkpoints = 4;  // recomputation
  opt.final_adjoint = w;
  const auto adj = s.unsteady_adjoint({}, opt);
  const auto rel = [&](const std::vector<double>& tv, double rhs) {
    const double lhs = dot(tv, w);
    return std::abs(lhs - rhs) / std::max(std::abs(lhs), 1e-300);
  };
  const auto v = random(n * q);
  const double e1 = rel(s.tangent_steps(v, N), dot(v, adj.initial));
  const auto da = random(n);
  const double e2 = rel(s.tangent_steps(std::vector<double>(n * q, 0.0), N, da), dot(da, adj.gradient));
  std::vector<double> db(256 * 4, 0.0);
  for (CellId id : k.used)
    for (int a = 0; a < 4; ++a) db[id * 4 + a] = random(1)[0];
  const double e3 =
      rel(s.tangent_steps(std::vector<double>(n * q, 0.0), N, {}, db), dot(db, adj.boundary_gradient));
  const std::string nm = name_of(l, c, dev);
  check(e1 < 1e-12, (nm + ": 12-step dot test, populations %.2e").c_str(), e1);
  check(e2 < 1e-12, (nm + ": 12-step dot test, alpha       %.2e").c_str(), e2);
  check(e3 < 1e-12, (nm + ": 12-step dot test, boundary    %.2e").c_str(), e3);
  // one step: tangent_steps(v, 1) = tangent_step(v)
  const double e4 = max_diff(s.tangent_steps(v, 1), s.tangent_step(v)) / max_abs(s.tangent_step(v));
  check(e4 < 1e-14, (nm + ": tangent_steps(v, 1) = tangent_step(v), rel. diff %.2e").c_str(), e4);
}

// ---------------------------------------------------------------------------
// 3. checkpointed = store-everything gradient
// ---------------------------------------------------------------------------
void checkpointed(Lattice l, Collision c, Device dev) {
  Case k = channel(l, c, l == Lattice::D3Q19, dev);
  const auto o = all_terms(k);
  lattiflow::UnsteadyOptions opt;
  opt.steps = 60;
  opt.average_from = 10;
  opt.final_objective.force_id = k.top;  // the moving wall: local density
  opt.final_objective.force_direction = {0.3, 1.0, 0.2};
  opt.final_objective.dissipation = 0.5;
  opt.final_adjoint = random(k.sim->num_cells() * k.sim->q());
  opt.checkpoints = 61;
  const auto all = k.sim->unsteady_adjoint(o, opt);
  opt.checkpoints = 3;
  const auto few = k.sim->unsteady_adjoint(o, opt);
  const double eJ = std::abs(all.objective - few.objective) / std::abs(all.objective);
  const double ea = max_diff(all.gradient, few.gradient) / max_abs(all.gradient);
  const double eb = max_diff(all.boundary_gradient, few.boundary_gradient) / max_abs(all.boundary_gradient);
  const double ei = max_diff(all.initial, few.initial) / max_abs(all.initial);
  const std::string nm = name_of(l, c, dev);
  char fmt[200];
  std::snprintf(fmt, sizeof fmt, "%s: K = 3 vs 61 stored states (%lld vs %lld steps): J %%.1e, ", nm.c_str(),
                few.forward_steps, all.forward_steps);
  std::string f = std::string(fmt) + "dJ/dalpha %.1e";
  check(eJ == 0 && ea == 0, f.c_str(), ea);
  std::snprintf(fmt, sizeof fmt, "%s: K = 3 vs 61: dJ/d boundary %%.1e (atomics), dJ/df0 ", nm.c_str());
  f = std::string(fmt) + "%.1e";
  check(eb < 1e-13 && ei == 0, f.c_str(), ei);
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::vector<Device> devices{Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);
  for (Device d : devices) {
    std::printf("Unsteady adjoint: checkpointing (%s)\n", d == Device::GPU ? "GPU" : "CPU");
    schedule(d);
    std::printf("Unsteady adjoint: N-step dot-product tests (%s)\n", d == Device::GPU ? "GPU" : "CPU");
    for (Collision c : {Collision::BGK, Collision::TRT})
      for (Lattice l : {Lattice::D2Q9, Lattice::D3Q19}) dot_tests(l, c, d);
    std::printf("Unsteady adjoint: checkpointed vs stored gradient (%s)\n", d == Device::GPU ? "GPU" : "CPU");
    for (Collision c : {Collision::BGK, Collision::TRT})
      for (Lattice l : {Lattice::D2Q9, Lattice::D3Q19}) checkpointed(l, c, d);
  }
  std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "passed", failures, failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}

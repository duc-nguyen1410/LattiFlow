// Shape sensitivities (shape_adjoint.hpp, docs/adjoint-guide.md "Shape
// sensitivities").
//
// Dot-product tests <J v, w> = <v, J^T w> of one step with IBM markers and
// interpolated bounce-back links, separately for the populations, the marker
// positions, the marker weights and the link fractions: D2Q9 and D3Q19, BGK
// and TRT, CPU and GPU. Channel with walls, a velocity inlet, a pressure
// outlet and a body force; a circle / sphere of markers and a small solid
// block whose surrounding links carry random fractions (both Bouzidi branches).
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
void check(bool ok, const std::string& what, double value) {
  std::printf("  [%s] %s: %.3e\n", ok ? " ok " : "FAIL", what.c_str(), value);
  if (!ok) ++failures;
}

std::mt19937_64 rng(4242);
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

struct Case {
  std::unique_ptr<lattiflow::Solver> sim;
  std::vector<CellId> ids;
  int q = 0, markers = 0, links = 0;
};

Case make_case(Lattice l, Collision col, Device dev) {
  rng.seed(99);
  const bool is3d = l != Lattice::D2Q9;
  const int nx = is3d ? 16 : 28, ny = is3d ? 14 : 22, nz = is3d ? 12 : 1;
  lattiflow::Config cfg;
  cfg.lattice = l;
  cfg.nx = nx;
  cfg.ny = ny;
  cfg.nz = nz;
  cfg.tau = 0.8;
  cfg.collision = col;
  cfg.device = dev;
  Case k;
  k.sim = lattiflow::make_solver(cfg);
  auto& s = *k.sim;
  k.q = is3d ? 19 : 9;
  const CellId wall = s.add_boundary({BoundaryType::Wall});
  lattiflow::Boundary in{BoundaryType::Velocity};
  in.velocity = {0.03, 0.004, 0.0};
  const CellId inlet = s.add_boundary(in);
  lattiflow::Boundary out{BoundaryType::Pressure};
  out.density = 1.0;
  const CellId outlet = s.add_boundary(out);
  const CellId block = s.add_boundary({BoundaryType::Wall});
  k.ids.assign(std::size_t(nx) * ny * nz, lattiflow::kFluid);
  const auto at = [&](int x, int y, int z) -> CellId& { return k.ids[(std::size_t(x) * ny + y) * nz + z]; };
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z) {
        if (y == 0 || y == ny - 1) at(x, y, z) = wall;
        if (x == 0 && y > 0 && y < ny - 1) at(x, y, z) = inlet;
        if (x == nx - 1 && y > 0 && y < ny - 1) at(x, y, z) = outlet;
      }
  // solid block (IBB) upstream of the markers
  const int bx0 = is3d ? 3 : 4, by0 = is3d ? 5 : 8, bz0 = is3d ? 5 : 0, bs = is3d ? 2 : 3;
  for (int x = bx0; x < bx0 + bs; ++x)
    for (int y = by0; y < by0 + bs; ++y)
      for (int z = bz0; z < (is3d ? bz0 + bs : 1); ++z) at(x, y, z) = block;
  s.set_geometry(k.ids);
  s.set_body_force(2e-5, -1e-5, is3d ? 1e-5 : 0.0);

  // links into the block from the fluid cells around it, random q (both branches)
  std::vector<int> cells, dirs;
  std::vector<double> qs;
  const int cs[19][3] = {{0, 0, 0},  {1, 0, 0},  {-1, 0, 0}, {0, 1, 0},  {0, -1, 0},  {0, 0, 1},  {0, 0, -1},
                         {1, 1, 0},  {-1, 1, 0}, {1, -1, 0}, {-1, -1, 0}, {1, 0, 1},  {-1, 0, 1}, {1, 0, -1},
                         {-1, 0, -1}, {0, 1, 1}, {0, -1, 1}, {0, 1, -1}, {0, -1, -1}};  // stencils.hpp D3Q19
  const int c2[9][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {-1, 0, 0}, {0, -1, 0},
                        {1, 1, 0}, {-1, 1, 0}, {-1, -1, 0}, {1, -1, 0}};
  std::uniform_real_distribution<double> uq(0.05, 0.95);
  for (int x = 1; x < nx - 1; ++x)
    for (int y = 1; y < ny - 1; ++y)
      for (int z = 0; z < nz; ++z) {
        if (at(x, y, z) != lattiflow::kFluid) continue;
        for (int kk = 1; kk < k.q; ++kk) {
          const int* c = is3d ? cs[kk] : c2[kk];
          const int xn = x + c[0], yn = y + c[1], zn = ((z + c[2]) % nz + nz) % nz;
          if (at(xn, yn, zn) != block) continue;
          double q = uq(rng);
          if (std::fabs(q - 0.5) < 0.05) q += 0.1;
          cells.insert(cells.end(), {x, y, z});
          dirs.push_back(kk);
          qs.push_back(q);
        }
      }
  k.links = int(qs.size());
  s.set_shape_links(cells, dirs, qs);

  // markers: circle (2D) / sphere (3D), slightly perturbed
  std::vector<double> pos, w;
  const double cx = is3d ? 9.3 : 17.2, cy = is3d ? 7.1 : 11.3, cz = is3d ? 6.2 : 0.5, r = is3d ? 2.6 : 4.1;
  if (!is3d) {
    const int n = 36;
    for (int m = 0; m < n; ++m) {
      const double t = 2 * M_PI * (m + 0.5) / n, rr = r * (1 + 0.05 * std::cos(3 * t));
      pos.insert(pos.end(), {cx + rr * std::cos(t), cy + rr * std::sin(t), cz});
      w.push_back(2 * M_PI * r / n * (1 + 0.1 * std::sin(t)));
    }
  } else {
    const int n = 90;
    for (int m = 0; m < n; ++m) {  // Fibonacci sphere
      const double zz = 1 - 2 * (m + 0.5) / n, rho = std::sqrt(1 - zz * zz), t = m * M_PI * (3 - std::sqrt(5.0));
      pos.insert(pos.end(), {cx + r * rho * std::cos(t), cy + r * rho * std::sin(t), cz + r * zz});
      w.push_back(4 * M_PI * r * r / n);
    }
  }
  k.markers = int(w.size());
  s.set_shape_markers(pos, w, {0.0, 0.0, 0.0});
  s.set_uniform(1.0, 0.02, 0.0, 0.0);
  s.run(30);
  // a non-trivial state: perturb the populations of the fluid cells
  auto f = s.populations();
  const auto p = random(f.size(), -1e-3, 1e-3);
  for (std::size_t i = 0; i < f.size(); ++i) f[i] *= 1 + p[i];
  s.set_populations(f);
  return k;
}

std::string name_of(Lattice l, Collision c, Device d) {
  return std::string(l == Lattice::D2Q9 ? "D2Q9" : "D3Q19") + (c == Collision::TRT ? " TRT" : " BGK") +
         (d == Device::GPU ? " GPU" : " CPU");
}

void dot_tests(Lattice l, Collision col, Device dev) {
  Case k = make_case(l, col, dev);
  auto& s = *k.sim;
  const std::string nm = name_of(l, col, dev);
  const std::size_t n = k.ids.size() * k.q;
  auto v = random(n), wv = random(n);
  for (std::size_t c = 0; c < k.ids.size(); ++c)
    if (k.ids[c] != lattiflow::kFluid)
      for (int i = 0; i < k.q; ++i) v[c * k.q + i] = wv[c * k.q + i] = 0.0;
  const auto dp = random(3 * k.markers), dw = random(k.markers), dq = random(k.links);
  std::vector<double> dp3 = dp;
  if (l == Lattice::D2Q9)
    for (int m = 0; m < k.markers; ++m) dp3[3 * m + 2] = 0.0;
  const lattiflow::ShapeStep a = s.shape_adjoint_step(wv);
  const std::vector<double> none;
  const auto rel = [](double x, double y) { return std::fabs(x - y) / std::max(std::fabs(x), 1e-300); };
  {
    const auto t = s.shape_tangent_step(v, none, none, none);
    const double lhs = dot(t, wv), rhs = dot(v, a.populations);
    check(rel(lhs, rhs) < 1e-11, nm + " populations <Jv,w> vs <v,J^T w>", rel(lhs, rhs));
  }
  {
    const auto t = s.shape_tangent_step(std::vector<double>(n, 0.0), dp3, none, none);
    const double lhs = dot(t, wv), rhs = dot(dp3, a.positions);
    check(rel(lhs, rhs) < 1e-11 && std::fabs(lhs) > 0, nm + " marker positions", rel(lhs, rhs));
  }
  {
    const auto t = s.shape_tangent_step(std::vector<double>(n, 0.0), none, dw, none);
    const double lhs = dot(t, wv), rhs = dot(dw, a.weights);
    check(rel(lhs, rhs) < 1e-11 && std::fabs(lhs) > 0, nm + " marker weights", rel(lhs, rhs));
  }
  {
    const auto t = s.shape_tangent_step(std::vector<double>(n, 0.0), none, none, dq);
    const double lhs = dot(t, wv), rhs = dot(dq, a.fractions);
    check(rel(lhs, rhs) < 1e-11 && std::fabs(lhs) > 0, nm + " link fractions (" + std::to_string(k.links) + ")",
          rel(lhs, rhs));
  }
  // the plain adjoint refuses the shape step
  bool threw = false;
  try {
    s.adjoint({}, {});
  } catch (const std::logic_error&) {
    threw = true;
  }
  check(threw, nm + " adjoint() with shape markers throws", 0.0);
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard guard(argc, argv);
  std::vector<Device> devices{Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);
  for (Device d : devices) {
    std::printf("Shape adjoint: dot-product tests (%s)\n", d == Device::GPU ? "GPU" : "CPU");
    for (Lattice l : {Lattice::D2Q9, Lattice::D3Q19})
      for (Collision c : {Collision::BGK, Collision::TRT}) dot_tests(l, c, d);
  }
  std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
  return failures ? 1 : 0;
}

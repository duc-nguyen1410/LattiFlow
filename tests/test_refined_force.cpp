// Force and torque on bounce-back walls of the block-refined solver
// (RefinedSolver::boundary_force, momentum exchange).
//
//  1. No refinement: force and torque on a staircase cylinder, a wall and a
//     moving lid equal the regular solver's (round-off).
//  2. Fluid at rest, two levels, 2D and 3D: the pressure force on a wall is
//     rho / 3 per unit area and its torque follows from the wall's position,
//     whatever level the wall is on and where it crosses a level interface.
//     This checks the factor 2^(-(dim - 1) L) and the torque arm.
//  3. Plane Poiseuille flow driven by a body force, one wall on the fine
//     level and one on the coarse level: at steady state each wall carries
//     half the body force on the fluid.
//  4. Staircase cylinder in a channel with a refinement box around it
//     against the regular solver on a uniform grid of the fine resolution.
//  5. Ids that are no boundary are refused.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"

namespace {

using lattiflow::BoundaryType, lattiflow::CellId, lattiflow::Device, lattiflow::Lattice,
    lattiflow::Precision;

int failures = 0;
void check(bool ok, const char* fmt, double value) {
  char what[200];
  std::snprintf(what, sizeof what, fmt, value);
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

lattiflow::Config config(Lattice lat, Device d, Precision p, int nx, int ny, int nz, double tau) {
  lattiflow::Config cfg;
  cfg.lattice = lat;
  cfg.device = d;
  cfg.precision = p;
  cfg.nx = nx;
  cfg.ny = ny;
  cfg.nz = nz;
  cfg.tau = tau;
  return cfg;
}

lattiflow::Refinement boxes(std::vector<lattiflow::RefineBox> b) {
  lattiflow::Refinement r;
  r.boxes = std::move(b);
  return r;
}

// Channel of height ny (level-0 cells) with walls in the bottom and top rows
// and a staircase cylinder (radius 0: none): the id at a point, level-0 units.
struct Shape {
  int ny;
  CellId bottom, top, cyl;
  double cx, cy, radius;
  CellId operator()(double x, double y) const {
    if (y < 1.0) return bottom;
    if (y > ny - 1.0) return top;
    return std::hypot(x - cx, y - cy) < radius ? cyl : lattiflow::kFluid;
  }
  lattiflow::GeometryFn fn() const {
    const Shape s = *this;
    return [s](std::size_t n, const double* x, const double* y, const double*, CellId* ids) {
      for (std::size_t k = 0; k < n; ++k) ids[k] = s(x[k], y[k]);
    };
  }
  // The same shape on the regular solver with `scale` cells per level-0 cell.
  void set(lattiflow::Solver& sim, int scale) const {
    const int nx = sim.config().nx, n = sim.config().ny;
    std::vector<CellId> ids(std::size_t(nx) * n);
    for (int i = 0; i < nx; ++i)
      for (int j = 0; j < n; ++j) ids[std::size_t(i) * n + j] = (*this)((i + 0.5) / scale, (j + 0.5) / scale);
    sim.set_geometry(ids);
  }
};

// max over the components of |a - b| / |a|, force (0..2) or torque (3..5)
double rel_diff(const std::array<double, 6>& a, const std::array<double, 6>& b, int first) {
  double d = 0, n = 0;
  for (int k = first; k < first + 3; ++k) {
    d = std::max(d, std::abs(a[k] - b[k]));
    n += a[k] * a[k];
  }
  return d / std::sqrt(n);
}

// ---------------------------------------------------------------------------
// 1. No refinement: same as the regular solver
// ---------------------------------------------------------------------------
void matches_regular_solver(Device d, Precision p) {
  constexpr int NX = 64, NY = 32;
  constexpr double G = 2e-5, U = 0.02;
  const auto cfg = config(Lattice::D2Q9, d, p, NX, NY, 1, 0.8);
  Shape s{NY, 0, 0, 0, 20.3, 14.6, 4.2};

  auto reg = lattiflow::make_solver(cfg);
  auto ref = lattiflow::make_refined_solver(cfg);
  for (int k = 0; k < 2; ++k) {  // the same ids on both solvers
    const auto add = [&](const lattiflow::Boundary& b) {
      return k == 0 ? reg->add_boundary(b) : ref->add_boundary(b);
    };
    s.bottom = add({BoundaryType::Wall});
    s.top = add({BoundaryType::Wall, {U, 0.0, 0.0}});
    s.cyl = add({BoundaryType::Wall});
  }
  s.set(*reg, 1);
  ref->build(s.fn(), {});
  reg->set_body_force(G, 0.0);
  ref->set_body_force(G, 0.0);
  reg->run(400);
  ref->run(400);

  std::printf("No refinement vs regular solver, wall forces (%s on %s)\n",
              lattiflow::to_string(p).c_str(), lattiflow::to_string(d).c_str());
  const double tol = p == Precision::Single ? 1e-5 : 1e-12;
  const std::array<double, 3> c = {s.cx, s.cy, 0.0};
  const struct {
    const char* what;
    CellId id;
  } walls[] = {{"cylinder", s.cyl}, {"bottom wall", s.bottom}, {"moving lid", s.top}};
  for (const auto& w : walls) {
    const auto f1 = reg->boundary_force(w.id, c), f2 = ref->boundary_force(w.id, c);
    std::printf("  %s: F = (%.6e, %.6e), T = %.6e\n", w.what, f1[0], f1[1], f1[5]);
    check(rel_diff(f1, f2, 0) < tol, "force: max |F_refined - F_regular| / |F| = %.2e",
          rel_diff(f1, f2, 0));
    check(rel_diff(f1, f2, 3) < tol, "torque: |T_refined - T_regular| / |T| = %.2e",
          rel_diff(f1, f2, 3));
  }
}

// ---------------------------------------------------------------------------
// 2. Fluid at rest: pressure force and its torque on walls of two levels
// ---------------------------------------------------------------------------
void pressure_at_rest(Device d) {
  constexpr int N = 32;  // channel height; walls at y = 1 and y = N - 1
  const struct {
    const char* what;
    Lattice lat;
    int nx, nz;
    lattiflow::Refinement r;
  } cases[] = {
      {"2D, lower half refined (bottom wall on level 1)", Lattice::D2Q9, 32, 1,
       boxes({{{0, 0, 0}, {32, 16, 0}, 1}})},
      {"2D, refined band (both walls cross the interfaces)", Lattice::D2Q9, 32, 1,
       boxes({{{0, 0, 0}, {16, 32, 0}, 1}})},
      {"2D, 3 levels (bottom wall on level 2)", Lattice::D2Q9, 32, 1,
       boxes({{{0, 0, 0}, {32, 16, 0}, 2}})},
      {"3D, lower half refined (bottom wall on level 1)", Lattice::D3Q19, 16, 16,
       boxes({{{0, 0, 0}, {16, 16, 16}, 1}})},
      {"3D, refined column (both walls cross the interfaces)", Lattice::D3Q19, 32, 16,
       boxes({{{0, 0, 0}, {16, 32, 16}, 1}})},
  };
  for (const auto& c : cases) {
    auto sim = lattiflow::make_refined_solver(config(c.lat, d, Precision::Double, c.nx, N, c.nz, 0.8));
    const CellId bottom = sim->add_boundary({BoundaryType::Wall});
    const CellId top = sim->add_boundary({BoundaryType::Wall});
    sim->build(
        [=](std::size_t n, const double*, const double* y, const double*, CellId* ids) {
          for (std::size_t k = 0; k < n; ++k) ids[k] = y[k] < 1.0 ? bottom : y[k] > N - 1.0 ? top : 0;
        },
        c.r);
    sim->run(4);
    // Pressure rho / 3 on the area nx * nz, pushing each wall outwards; its
    // torque about the origin: T = sum r x F with F along y.
    const double area = double(c.nx) * c.nz, p = 1.0 / 3.0;
    double e = 0;
    for (int w = 0; w < 2; ++w) {
      const double fy = (w == 0 ? -p : p) * area;
      const std::array<double, 6> exact = {0, fy, 0, c.nz > 1 ? -fy * c.nz / 2 : 0.0, 0, fy * c.nx / 2};
      const auto f = sim->boundary_force(w == 0 ? bottom : top);
      for (int k = 0; k < 6; ++k) e = std::max(e, std::abs(f[k] - exact[k]) / (p * area));
    }
    std::printf("Pressure on the walls at rest, %s (%d levels)\n", c.what, sim->num_levels());
    check(e < 1e-12, "max |F - exact|, |T - exact| / (p A) = %.2e", e);
  }
}

// ---------------------------------------------------------------------------
// 3. Poiseuille flow: each wall carries half the body force
// ---------------------------------------------------------------------------
void poiseuille(Device d) {
  constexpr int NX = 16, NY = 32;
  constexpr double tau = 1.0, G = 1e-6, nu = (tau - 0.5) / 3, H = NY - 2.0;
  const struct {
    const char* what;
    lattiflow::Refinement r;
    double tol;
  } cases[] = {
      {"uniform level 0", {}, 1e-9},
      {"lower half refined (bottom wall on level 1, top wall on level 0)",
       boxes({{{0, 0, 0}, {NX, 16, 0}, 1}}), 1e-9},
  };
  for (const auto& c : cases) {
    auto sim = lattiflow::make_refined_solver(config(Lattice::D2Q9, d, Precision::Double, NX, NY, 1, tau));
    const CellId bottom = sim->add_boundary({BoundaryType::Wall});
    const CellId top = sim->add_boundary({BoundaryType::Wall});
    sim->build(
        [=](std::size_t n, const double*, const double* y, const double*, CellId* ids) {
          for (std::size_t k = 0; k < n; ++k) ids[k] = y[k] < 1.0 ? bottom : y[k] > NY - 1.0 ? top : 0;
        },
        c.r);
    sim->set_body_force(G, 0.0);
    sim->run(int(4 * H * H / nu));  // transient left: exp(-4 pi^2) ~ 7e-18
    const double half = 0.5 * G * NX * H;  // half the body force on the fluid
    const double fb = sim->boundary_force(bottom)[0], ft = sim->boundary_force(top)[0];
    std::printf("Poiseuille, %s (%d levels)\n", c.what, sim->num_levels());
    check(std::abs(fb / half - 1) < c.tol, "bottom wall: F_x / (G V / 2) - 1 = %.2e", fb / half - 1);
    check(std::abs(ft / half - 1) < c.tol, "top wall: F_x / (G V / 2) - 1 = %.2e", ft / half - 1);
    check(std::abs((fb + ft) / (2 * half) - 1) < c.tol, "both walls: F_x / (G V) - 1 = %.2e",
          (fb + ft) / (2 * half) - 1);
  }
}

// ---------------------------------------------------------------------------
// 4. Cylinder in a channel, refined around the cylinder, vs the uniform fine grid
// ---------------------------------------------------------------------------
void cylinder(Device d) {
  constexpr int NX = 96, NY = 48;   // level-0 cells
  constexpr double tau0 = 0.6;      // fine grid: 2 (tau0 - 1/2) + 1/2 = 0.7
  constexpr double G = 1e-5;        // body force, level-0 units
  constexpr int steps = 3000, every = 500;
  Shape s{NY, 0, 0, 0, 24.0, 22.6, 3.0};  // diameter 12 fine cells, below the centre line

  auto ref = lattiflow::make_refined_solver(config(Lattice::D2Q9, d, Precision::Double, NX, NY, 1, tau0));
  auto uni = lattiflow::make_solver(
      config(Lattice::D2Q9, d, Precision::Double, 2 * NX, 2 * NY, 1, 2 * (tau0 - 0.5) + 0.5));
  for (int k = 0; k < 2; ++k) {
    const auto add = [&](const lattiflow::Boundary& b) {
      return k == 0 ? uni->add_boundary(b) : ref->add_boundary(b);
    };
    s.bottom = add({BoundaryType::Wall});
    s.top = add({BoundaryType::Wall});
    s.cyl = add({BoundaryType::Wall});
  }
  ref->build(s.fn(), boxes({{{16, 16, 0}, {32, 32, 0}, 1}}));
  s.set(*uni, 2);
  ref->set_body_force(G, 0.0);
  uni->set_body_force(G / 2, 0.0);  // fine lattice units

  std::printf("Staircase cylinder in a channel, level 1 around it, vs uniform fine grid "
              "(D = 12 fine cells, %d levels, %d blocks)\n", ref->num_levels(),
              int(ref->blocks().size()));
  const std::array<double, 3> c0 = {s.cx, s.cy, 0.0}, c1 = {2 * s.cx, 2 * s.cy, 0.0};
  double drag = 0, lift = 0, wall = 0;
  for (int t = every; t <= steps; t += every) {
    ref->run(every);
    uni->run(2 * every);
    const auto fr = ref->boundary_force(s.cyl, c0);
    auto fu = uni->boundary_force(s.cyl, c1);
    for (double& v : fu) v /= 2;  // fine -> level-0 units (2D: 2^-L)
    const double wr = ref->boundary_force(s.bottom)[0] + ref->boundary_force(s.top)[0];
    const double wu = (uni->boundary_force(s.bottom)[0] + uni->boundary_force(s.top)[0]) / 2;
    std::printf("  step %4d: drag %.6e (uniform %.6e), lift %.6e (uniform %.6e), walls %.6e "
                "(uniform %.6e)\n", t, fr[0], fu[0], fr[1], fu[1], wr, wu);
    if (t < 1000) continue;  // the start-up
    drag = std::max(drag, std::abs(fr[0] / fu[0] - 1));
    lift = std::max(lift, std::abs(fr[1] - fu[1]) / std::abs(fu[0]));
    wall = std::max(wall, std::abs(wr / wu - 1));
  }
  check(drag < 1.0, "drag: max |F_x / F_x,uniform - 1| = %.2e (steps 1000 to 3000)", drag);
  check(lift < 1.0, "lift: max |F_y - F_y,uniform| / F_x = %.2e", lift);
  check(wall < 1.0, "channel walls (level 0): max |F_x / F_x,uniform - 1| = %.2e", wall);
}

// ---------------------------------------------------------------------------
// 5. Errors
// ---------------------------------------------------------------------------
template <class Fn>
bool throws(Fn&& fn) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return true;
  } catch (const std::logic_error&) {
    return true;
  }
  return false;
}

void errors() {
  auto sim = lattiflow::make_refined_solver(
      config(Lattice::D2Q9, Device::CPU, Precision::Double, 32, 32, 1, 0.8));
  const CellId wall = sim->add_boundary({BoundaryType::Wall});
  const CellId zone = sim->add_porous({0.5, 10.0});
  std::printf("Ids that boundary_force refuses\n");
  check(throws([&] { sim->boundary_force(wall); }), "before build(): %g", 1);
  sim->build({}, {});
  check(!throws([&] { sim->boundary_force(wall); }), "a registered wall without cells: %g", 1);
  check(sim->boundary_force(wall)[0] == 0.0, "  its force is zero: %g", 1);
  check(throws([&] { sim->boundary_force(lattiflow::kFluid); }), "the fluid id: %g", 1);
  check(throws([&] { sim->boundary_force(CellId(wall + 1)); }), "an unregistered id: %g", 1);
  check(throws([&] { sim->boundary_force(zone); }), "a porous zone: %g", 1);
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::vector<Device> devices{Device::CPU};
  if (lattiflow::gpu_available()) devices.push_back(Device::GPU);
  for (auto d : devices)
    for (auto p : {Precision::Double, Precision::Single}) matches_regular_solver(d, p);
  const Device fast = devices.back();
  pressure_at_rest(fast);
  poiseuille(fast);
  cylinder(fast);
  errors();
  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}

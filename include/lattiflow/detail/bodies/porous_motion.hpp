// Porous shapes that move (internal): a porous medium as a body with prescribed
// rigid motion or on springs. No cell id is changed and the kernels of the time
// step stay as they are: the drag goes into the force field that they read for
// immersed bodies (ForcingBase::ib).
//
// The medium fills the part phi(x) of a cell (0 .. 1). phi comes from a grid in the
// frame of the body, made once on the host (the part of a unit cell around each
// grid point that lies inside the shape), and is interpolated at the cell centre
// carried into that frame. So phi changes smoothly while the body moves; marking
// cells by their centre instead makes the force 15 to 25 times noisier.
//
// With u_b(x) = V + W x (x - c) the velocity of the body at the cell and
// w = u - u_b the velocity of the fluid relative to it, the fluid feels
//
//   D = -phi rho eps (nu / K + F_eps |w| / sqrt(K)) w                    (drag)
//   C =  phi (1 - eps) (rho a_b - F_other)                               (porosity)
//   P =  phi (1 - eps) grad p                                 (pressure on the solid)
//
// D is the drag of a zone at rest (porous_flow(), forcing.hpp) on the relative
// velocity. C keeps the two other places where eps enters: the body force acts on
// the fluid in the pores only (eps F_other), and the part 1 - eps of the cell that
// the solid takes moves with the body, so its share of rho u follows the
// acceleration a_b of the body without a force from the fluid. P leaves eps grad p for
// the fluid in the pores, p = rho / 3 the pressure, from the differences of rho to the
// neighbours (porous_surface() does it for a zone at rest, where rho / 3 is eps p). u is
// the velocity averaged over fluid and solid, as in a zone at rest.
//
//   Pi = phi (1 / eps - 1) rho w w                                      (advection)
//
// A zone at rest carries the momentum flux rho u u / eps (its equilibrium), a moving
// one the same in its own frame: Pi is the difference to the rho u u of plain cells.
// It is put into the populations after the collision, omega times the part of the
// equilibrium that belongs to Pi, as the collision of a zone at rest does (mass and
// momentum of the cell stay). As a force, -div Pi, it would be a spike at the edge
// of the shape, and the drag came out 3 to 5 % too high at every resolution.
// eps = 1: no Pi.
//
// As in the collision, u is the velocity at the half step, rho u = j + F / 2 with
// F = F_other + C + P + D, solved for w in closed form like porous_flow().
//
// Every time step, before the stream-collide kernel (PorousMotion::forcing()), per body:
//   1. PorousBodyDensity  rho and j in a box around the body, then
//      PorousBodyMoments  v = (j + (F_other + C + P) / 2) / rho and phi; sums of the
//                         force as a linear function of the body velocity,
//                         D ~ -d (v - W x r - V)
//   2. a body on springs: its new velocity from these sums, with the drag implicit
//      in it (the step of spring.hpp with the drag at the new velocity): explicit
//      coupling is unstable once nu eps / K > 2 m / m_fluid
//   3. PorousBodyApply    D with the velocity of the body during the step, added to
//                         the force field with C and P; sums the force -D - P and the torque
//                         on the medium
// then stream-collide, PorousBodyFlux (eps < 1: Pi into the populations,
// PorousMotion::advect()), and PorousMotion::move() moves the bodies.
// The force on the medium is the drag and the pressure on its solid part, the momentum
// the fluid gave to the solid matrix in the step. It holds the reaction to the inertia of the fluid in
// the pores, so the mass of a body on springs is that of the matrix.
#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/bodies/ibm.hpp"
#include "lattiflow/detail/bodies/ibm_markers.hpp"
#include "lattiflow/detail/cell/moments.hpp"
#include "lattiflow/detail/bodies/spring.hpp"
#include "lattiflow/lattiflow.hpp"

namespace lattiflow::detail {

// What the kernels need of one body.
struct PorousBodyData {
  double c[3];      // centre
  double V[3];      // velocity during the step
  double W[3];      // angular velocity
  double A[3];      // acceleration of the centre
  double Rt[3][3];  // lab -> body frame: xi = Rt (x - c)
  double origin[3]; // body-frame position of point (0, 0, 0) of the coverage grid
  double inv_h;     // 1 / spacing of that grid
  int n[3];         // its size
  double eps, nuk, fe;  // porosity, nu / K, F_eps / sqrt(K)
};

// The part of the cell with centre c + r that the medium fills: linear interpolation
// in the coverage grid, 0 outside it.
template <class CovView>
KOKKOS_INLINE_FUNCTION double porous_coverage(const PorousBodyData& b, const CovView& cov,
                                              const double* r, int dim) {
  int i0[3] = {0, 0, 0};
  double t[3] = {0, 0, 0};
  for (int a = 0; a < dim; ++a) {
    const double xi = b.Rt[a][0] * r[0] + b.Rt[a][1] * r[1] + b.Rt[a][2] * r[2];
    const double s = (xi - b.origin[a]) * b.inv_h;
    if (!(s > -1.0 && s < double(b.n[a]))) return 0.0;
    i0[a] = int(Kokkos::floor(s));
    t[a] = s - i0[a];
  }
  double phi = 0;
  for (int k = 0; k < (dim == 3 ? 2 : 1); ++k)
    for (int j = 0; j < 2; ++j)
      for (int i = 0; i < 2; ++i) {
        const int x = i0[0] + i, y = i0[1] + j, z = i0[2] + k;
        if (x < 0 || x >= b.n[0] || y < 0 || y >= b.n[1] || z < 0 || z >= b.n[2]) continue;
        const double w = (i ? t[0] : 1 - t[0]) * (j ? t[1] : 1 - t[1]) *
                         (dim == 3 ? (k ? t[2] : 1 - t[2]) : 1.0);
        phi += w * double(cov(x + b.n[0] * (y + b.n[1] * z)));
      }
  return phi;
}

[[noreturn]] inline void moving_shape_marked(CellId id) {
  throw std::invalid_argument("lattiflow: id " + std::to_string(int(id)) +
                              " is a porous shape that moves: it has no cells of its own and cannot be "
                              "marked in the geometry");
}

// Cells lo .. lo + size - 1 of one axis (n cells) that hold a body with centre c and radius R and 3 cells
// around it. If they would go around the grid: the n cells about c, each at its image nearest to c.
inline void porous_span(double c, double radius, int n, int& lo, int& size) {
  lo = int(std::floor(c - radius)) - 3;
  size = int(std::ceil(c + radius)) + 4 - lo;
  if (size > n) {
    lo = int(std::floor(c - 0.5 * n));
    size = n;
  }
}

// Cell `idx` of a box: its coordinates before and after the periodic wrap, and r = centre - c.
struct PorousBox {
  int x0, y0, z0, bx, by, bz;  // origin (may be negative) and size
  int nx, ny, nz, dim;
  KOKKOS_INLINE_FUNCTION int cells() const { return bx * by * bz; }
  KOKKOS_INLINE_FUNCTION void cell(int idx, const double* c, int& x, int& y, int& z,
                                   double* r) const {
    const int ux = x0 + idx % bx, uy = y0 + (idx / bx) % by, uz = dim == 3 ? z0 + idx / (bx * by) : 0;
    x = wrap_far(ux, nx);
    y = wrap_far(uy, ny);
    z = dim == 3 ? wrap_far(uz, nz) : 0;
    r[0] = ux + 0.5 - c[0];
    r[1] = uy + 0.5 - c[1];
    r[2] = dim == 3 ? uz + 0.5 - c[2] : 0.0;
  }
  // The neighbour of cell idx in direction (cx, cy, cz). A box ends either 3 cells outside the
  // medium or at itself (all cells of the axis).
  KOKKOS_INLINE_FUNCTION int neighbour(int idx, int cx, int cy, int cz) const {
    return wrap(idx % bx + cx, bx) + bx * (wrap((idx / bx) % by + cy, by) +
                                           by * (dim == 3 ? wrap(idx / (bx * by) + cz, bz) : 0));
  }
};

// P = phi (1 - eps) grad rho / 3. rho_at(i): the density of the neighbour in direction i, 0 in a wall.
template <class S, class RhoAt>
KOKKOS_INLINE_FUNCTION void porous_pressure(const PorousBodyData& b, double phi, double rho,
                                            const RhoAt& rho_at, double* P) {
  P[0] = P[1] = P[2] = 0;
  if (!(b.eps < 1.0)) return;
  for (int i = 1; i < S::Q; ++i) {
    const double n = rho_at(i), k = S::w(i) * ((n > 0.0 ? n : rho) - rho);
    P[0] += k * S::cx(i);
    P[1] += k * S::cy(i);
    P[2] += k * S::cz(i);
  }
  for (int a = 0; a < 3; ++a) P[a] *= phi * (1.0 - b.eps);
}

KOKKOS_INLINE_FUNCTION void cross3(const double* a, const double* b, double* out) {
  out[0] = a[1] * b[2] - a[2] * b[1];
  out[1] = a[2] * b[0] - a[0] * b[2];
  out[2] = a[0] * b[1] - a[1] * b[0];
}

// 1 / (c0 + sqrt(c0^2 + c1 |v|)): w = s v solves w (1 + phi eps (nuk + fe |w|) / 2) = v.
KOKKOS_INLINE_FUNCTION double porous_relative(const PorousBodyData& b, double phi, double speed) {
  const double c0 = 0.5 * (1.0 + 0.5 * phi * b.eps * b.nuk), c1 = 0.5 * phi * b.eps * b.fe;
  return 1.0 / (c0 + Kokkos::sqrt(c0 * c0 + c1 * speed));
}

// 0. No force of the last step in the box.
template <class CView>
struct PorousBodyClear {
  CView ib[3];
  PorousBodyData b;
  PorousBox box;
  KOKKOS_FUNCTION void operator()(const int idx) const {
    int x, y, z;
    double r[3];
    box.cell(idx, b.c, x, y, z, r);
    for (int a = 0; a < 3; ++a) ib[a](x, y, z) = 0;
  }
};

// 1. rho of the cells of the box into buf(idx, 11) (0 in a wall) and j into buf(idx, 1 .. 3).
template <class S, class FView, class FlagView, class BufView>
struct PorousBodyDensity {
  FView f;  // post-collision populations of the previous step
  FlagView flags;
  BufView buf;
  PorousBodyData b;
  PorousBox box;
  KOKKOS_FUNCTION void operator()(const int idx) const {
    int x, y, z;
    double r[3];
    box.cell(idx, b.c, x, y, z, r);
    buf(idx, 11) = 0;
    if (is_boundary(flags(x, y, z))) return;
    double fs[S::Q];  // streamed (pre-collision) populations, as IbmMoments
    for (int i = 0; i < S::Q; ++i) {
      const int xs = wrap(x - S::cx(i), box.nx), ys = wrap(y - S::cy(i), box.ny);
      const int zs = S::dim == 3 ? wrap(z - S::cz(i), box.nz) : 0;
      fs[i] = is_boundary(flags(xs, ys, zs)) ? double(f(x, y, z, S::opp(i)))
                                             : double(f(xs, ys, zs, i));
    }
    density_momentum<S>(fs, buf(idx, 11), buf(idx, 1), buf(idx, 2), buf(idx, 3));
  }
};

// Then rho, v, phi, C and P into buf(idx, 0 .. 10) (rho = 0: no medium in the cell); sums
// d (v - W x r) - P and d over the cells, d = rho phi eps (nuk + fe |w|) s.
template <class S, class ForcingT, class BufView, class CovView>
struct PorousBodyMoments {
  using value_type = double[];
  using size_type = int;
  int value_count = 4;
  ForcingT forcing;  // every other force
  BufView buf;
  CovView cov;
  PorousBodyData b;
  PorousBox box;

  KOKKOS_FUNCTION void init(value_type v) const {
    for (int k = 0; k < 4; ++k) v[k] = 0;
  }
  KOKKOS_FUNCTION void join(value_type dst, const value_type src) const {
    for (int k = 0; k < 4; ++k) dst[k] += src[k];
  }
  KOKKOS_FUNCTION void operator()(const int idx, value_type acc) const {
    int x, y, z;
    double r[3];
    box.cell(idx, b.c, x, y, z, r);
    buf(idx, 0) = 0;
    const double rho = buf(idx, 11);
    if (!(rho == rho)) {  // not a number: the caller stops the run
      acc[3] += rho;
      return;
    }
    if (!(rho > 0.0)) return;  // a wall
    const double phi = porous_coverage(b, cov, r, S::dim);
    if (!(phi > 0.0)) return;
    double F[3], wxr[3], wwr[3], v[3], P[3];
    porous_pressure<S>(b, phi, rho, [&](int i) {
      return buf(box.neighbour(idx, S::cx(i), S::cy(i), S::cz(i)), 11);
    }, P);
    forcing.at(x, y, z, F[0], F[1], F[2]);
    cross3(b.W, r, wxr);
    cross3(b.W, wxr, wwr);
    double speed = 0;
    for (int a = 0; a < 3; ++a) {
      const double corr = phi * (1.0 - b.eps) * (rho * (b.A[a] + wwr[a]) - F[a]);
      v[a] = (buf(idx, 1 + a) + 0.5 * (F[a] + corr + P[a])) / rho;
      buf(idx, 1 + a) = v[a];
      buf(idx, 5 + a) = corr;
      buf(idx, 8 + a) = P[a];
      const double vr = v[a] - wxr[a] - b.V[a];
      speed += vr * vr;
    }
    buf(idx, 0) = rho;
    buf(idx, 4) = phi;
    speed = Kokkos::sqrt(speed);
    const double s = porous_relative(b, phi, speed);
    const double d = rho * phi * b.eps * (b.nuk + b.fe * s * speed) * s;
    for (int a = 0; a < 3; ++a) acc[a] += d * (v[a] - wxr[a]) - P[a];
    acc[3] += d;
  }
};

// After the collision: omega w_i rho phi (1 / eps - 1) (4.5 (c_i . w)^2 - 1.5 w^2) into the
// populations of the cells with the medium; buf(idx, 1 .. 3) = w of the step (PorousBodyApply).
template <class S, class Real, class FView, class BufView>
struct PorousBodyFlux {
  FView f;  // post-collision populations of the step
  BufView buf;
  PorousBodyData b;
  PorousBox box;
  double omega;
  KOKKOS_FUNCTION void operator()(const int idx) const {
    const double rho = buf(idx, 0);
    if (!(rho > 0.0)) return;
    int x, y, z;
    double r[3];
    box.cell(idx, b.c, x, y, z, r);
    const double w[3] = {buf(idx, 1), buf(idx, 2), buf(idx, 3)};
    const double k = omega * rho * buf(idx, 4) * (1.0 / b.eps - 1.0);
    const double ww = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    for (int i = 0; i < S::Q; ++i) {
      const double cw = S::cx(i) * w[0] + S::cy(i) * w[1] + S::cz(i) * w[2];
      f(x, y, z, i) += Real(k * S::w(i) * (4.5 * cw * cw - 1.5 * ww));
    }
  }
};

// 3. The drag with the velocity of the body during the step: added to the force field
// together with C and P; sums the force and the torque about c on the medium and the cells of
// a porous zone at rest that the medium reaches. buf(idx, 1 .. 3) becomes w of the step.
template <int Dim, class Real, class FlagView, class CView, class BufView>
struct PorousBodyApply {
  using value_type = double[];
  using size_type = int;
  int value_count = 7;
  FlagView flags;
  CView ib[3];
  BufView buf;
  PorousBodyData b;
  PorousBox box;

  KOKKOS_FUNCTION void init(value_type v) const {
    for (int k = 0; k < 7; ++k) v[k] = 0;
  }
  KOKKOS_FUNCTION void join(value_type dst, const value_type src) const {
    for (int k = 0; k < 7; ++k) dst[k] += src[k];
  }
  KOKKOS_FUNCTION void operator()(const int idx, value_type acc) const {
    const double rho = buf(idx, 0);
    if (!(rho > 0.0)) return;
    int x, y, z;
    double r[3], wxr[3], w[3], D[3], T[3];
    box.cell(idx, b.c, x, y, z, r);
    cross3(b.W, r, wxr);
    const double phi = buf(idx, 4);
    double speed = 0;
    for (int a = 0; a < 3; ++a) {
      w[a] = buf(idx, 1 + a) - wxr[a] - b.V[a];
      speed += w[a] * w[a];
    }
    speed = Kokkos::sqrt(speed);
    const double s = porous_relative(b, phi, speed);
    const double d = rho * phi * b.eps * (b.nuk + b.fe * s * speed) * s;
    for (int a = 0; a < 3; ++a) {
      D[a] = buf(idx, 8 + a) - d * w[a];
      ib[a](x, y, z) += Real(D[a] + buf(idx, 5 + a));
      buf(idx, 1 + a) = s * w[a];
      acc[a] -= D[a];
    }
    cross3(r, D, T);
    for (int a = 0; a < 3; ++a) acc[3 + a] -= T[a];
    if (flags(x, y, z) >= kFirstPorousId) acc[6] += 1;
  }
};

// The coverage grid of a shape (host): values(i + n0 (j + n1 k)) at the body-frame
// points origin + spacing (i, j, k) relative to `centre` (lattice coordinates).
struct PorousCoverageGrid {
  std::array<int, 3> n{1, 1, 1};
  double spacing = 1;
  std::array<double, 3> origin{};
  std::array<double, 3> centre{};
  std::vector<double> values;
};

// The moving porous bodies of a solver and their step.
template <class S, class Exec, class Real, class FView, class FlagView, class CView, class ForcingT>
class PorousMotion {
 public:
  using DeviceT = typename FView::device_type;
  using CovView = Kokkos::View<double*, DeviceT>;
  using BufView = Kokkos::View<double**, Kokkos::LayoutRight, DeviceT>;

  struct Body {
    CellId id;
    BodyState s;         // centre, velocity (a free axis: the displacement of the step), rotation
    double rot[3][3];    // body frame -> lab
    double eps, inv_k, fe;
    double radius;       // reach of the coverage grid from the centre
    double c0[3], v_last[3];
    double force[6];     // on the medium in the last step, torque about c_force
    double c_force[3];
    bool spring = false;
    SpringBody dyn;
    std::vector<BodyRecord> history;
    PorousCoverageGrid grid;  // values on the device: cov
    CovView cov;
    BufView buf;
    PorousBodyData data;  // of the last forcing()
    PorousBox box;
  };

  bool active() const { return !bodies_.empty(); }
  bool has(CellId id) const {
    return std::any_of(bodies_.begin(), bodies_.end(), [id](const Body& b) { return b.id == id; });
  }
  void clear() { bodies_.clear(); }
  Body& body(CellId id) {
    for (auto& b : bodies_)
      if (b.id == id) return b;
    throw std::invalid_argument("lattiflow: id " + std::to_string(int(id)) + " is not a moving porous shape");
  }
  const Body& body(CellId id) const { return const_cast<PorousMotion*>(this)->body(id); }

  void add(CellId id, const BcEntry<double>& zone, const PorousCoverageGrid& g,
           const GeometryOptions& o) {
    if (g.values.size() != std::size_t(g.n[0]) * g.n[1] * g.n[2] || g.values.empty() || !(g.spacing > 0))
      throw std::invalid_argument("lattiflow: the coverage grid of a porous shape has the wrong size");
    Body b{};
    b.id = id;
    b.grid = g;
    for (int a = 0; a < 3; ++a) {
      b.s.c[a] = b.c0[a] = b.c_force[a] = g.centre[a];
      for (int k = 0; k < 3; ++k) b.rot[a][k] = a == k;
      const double far = std::max(std::abs(g.origin[a]), std::abs(g.origin[a] + g.spacing * (g.n[a] - 1)));
      if (a < S::dim) b.radius += far * far;
    }
    b.radius = std::sqrt(b.radius);
    set_zone(b, zone);
    set_motion(b, o.velocity, o.angular_velocity);
    for (int a = 0; a < 3; ++a) b.v_last[a] = b.s.V[a];
    if (o.spring.mass > 0) {
      if (o.spring.stiffness < 0 || o.spring.damping < 0)
        throw std::invalid_argument("lattiflow::add_geometry: spring stiffness and damping must be >= 0");
      b.spring = true;
      b.dyn.m = o.spring.mass;  // the solid matrix; the pore fluid acts through the drag
      b.dyn.m_fluid = 0;
      b.dyn.k = o.spring.stiffness;
      b.dyn.c = 2 * o.spring.damping * std::sqrt(o.spring.stiffness * o.spring.mass);
      for (int a = 0; a < 3; ++a) {
        b.dyn.free[a] = o.spring.dof[a] && a < S::dim;
        b.dyn.v[a] = b.s.V[a];
      }
    }
    b.cov = CovView("lattiflow::porous_coverage", g.values.size());
    Kokkos::deep_copy(b.cov, Kokkos::View<const double*, Kokkos::HostSpace,
                                          Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g.values.data(),
                                                                                   g.values.size()));
    bodies_.push_back(b);
  }

  static void set_zone(Body& b, const BcEntry<double>& zone) {
    b.eps = zone.porosity;
    b.inv_k = zone.inv_k;
    b.fe = zone.fe;
  }
  static void set_motion(Body& b, std::array<double, 3> v, std::array<double, 3> w) {
    for (int a = 0; a < 3; ++a) {
      b.s.V[a] = (S::dim == 2 && a == 2) ? 0.0 : v[a];
      b.s.W[a] = (S::dim == 2 && a < 2) ? 0.0 : w[a];
    }
    step_rotation(b.s);
  }
  std::array<double, 3> position(CellId id) const {
    const Body& b = body(id);
    return {b.s.c[0], b.s.c[1], b.s.c[2]};
  }
  std::array<double, 3> displacement(CellId id) const {
    const Body& b = body(id);
    return {b.s.c[0] - b.c0[0], b.s.c[1] - b.c0[1], b.s.c[2] - b.c0[2]};
  }
  std::array<double, 3> velocity(CellId id) const {
    const Body& b = body(id);
    return {b.s.V[0], b.s.V[1], b.s.V[2]};
  }
  // The force of the last step and its torque about `centre`.
  std::array<double, 6> force(CellId id, std::array<double, 3> centre) const {
    const Body& b = body(id);
    const double d[3] = {b.c_force[0] - centre[0], b.c_force[1] - centre[1], b.c_force[2] - centre[2]};
    double t[3];
    cross3(d, b.force, t);
    return {b.force[0], b.force[1], b.force[2], b.force[3] + t[0], b.force[4] + t[1], b.force[5] + t[2]};
  }

  // The drag of this step into the force field ib (cleared: nothing of the last step in it).
  void forcing(const FView& f, const FlagView& flags, ForcingT F, const CView* ib,
               bool cleared, double nu, int nx, int ny, int nz) {
    F.ibm = true;
    for (int a = 0; a < 3; ++a) F.ib[a] = ib[a];
    std::vector<PorousBodyData> data;
    std::vector<PorousBox> boxes;
    const int n[3] = {nx, ny, nz};
    for (Body& b : bodies_) {
      PorousBodyData d{};
      int lo[3] = {0, 0, 0}, size[3] = {1, 1, 1};
      for (int a = 0; a < 3; ++a) {
        d.c[a] = b.s.c[a];
        d.V[a] = b.spring && b.dyn.free[a] ? b.dyn.v[a] : b.s.V[a];
        d.W[a] = b.s.W[a];
        d.A[a] = b.spring && b.dyn.free[a] ? b.dyn.a[a] : b.s.V[a] - b.v_last[a];
        b.v_last[a] = b.s.V[a];
        for (int k = 0; k < 3; ++k) d.Rt[a][k] = b.rot[k][a];
        d.origin[a] = b.grid.origin[a];
        d.n[a] = b.grid.n[a];
      }
      d.inv_h = 1.0 / b.grid.spacing;
      d.eps = b.eps;
      d.nuk = nu * b.inv_k;
      d.fe = b.fe;
      for (int a = 0; a < S::dim; ++a) porous_span(b.s.c[a], b.radius, n[a], lo[a], size[a]);
      const PorousBox box{lo[0], lo[1], lo[2], size[0], size[1], size[2], nx, ny, nz, S::dim};
      if (int(b.buf.extent(0)) < box.cells()) b.buf = BufView("lattiflow::porous_moments", box.cells(), 12);
      if (!cleared)
        Kokkos::parallel_for("lattiflow::porous_clear", Kokkos::RangePolicy<Exec>(0, box.cells()),
                             PorousBodyClear<CView>{{ib[0], ib[1], ib[2]}, d, box});
      data.push_back(d);
      boxes.push_back(box);
    }
    for (std::size_t k = 0; k < bodies_.size(); ++k) {
      Body& b = bodies_[k];
      PorousBodyData& d = data[k];
      const Kokkos::RangePolicy<Exec> cells(0, boxes[k].cells());
      double lin[4] = {0, 0, 0, 0};
      Kokkos::parallel_for("lattiflow::porous_density", cells,
                           PorousBodyDensity<S, FView, FlagView, BufView>{f, flags, b.buf, d, boxes[k]});
      Kokkos::parallel_reduce(
          "lattiflow::porous_moments", cells,
          PorousBodyMoments<S, ForcingT, BufView, CovView>{
              4, F, b.buf, b.cov, d, boxes[k]},
          lin);
      if (!std::isfinite(lin[3]))
        throw std::runtime_error(
            "lattiflow::run: the flow in the moving porous shape with id " + std::to_string(int(b.id)) +
            " is not finite any more. With a porosity below about 0.3 the porous model (momentum flux "
            "u u / porosity) becomes unstable at ordinary speeds, for a zone at rest as well: lower the "
            "velocity in lattice units (a finer grid or a smaller time step) or raise the porosity");
      if (b.spring) {
        // The step of spring.hpp (trapezoidal rule for spring and damper) with the drag
        // lin[0..2] - lin[3] v' at the new velocity v': m (v' - v) = F_drag(v') - c (v + v') / 2
        // - k (x + x') / 2. The fluid feels the body at v'. The drag at the mean velocity
        // instead would make v' ring from step to step when lin[3] >> m.
        SpringBody& s = b.dyn;
        const double h = 0.5 * s.c + 0.25 * s.k;
        for (int a = 0; a < 3; ++a) {
          if (!s.free[a]) continue;
          const double vn = ((s.m - h) * s.v[a] + lin[a] - s.k * s.x[a]) / (s.m + h + lin[3]);
          b.s.V[a] = 0.5 * (s.v[a] + vn);  // the displacement of the step
          s.x[a] += b.s.V[a];
          s.a[a] = vn - s.v[a];
          d.V[a] = s.v[a] = vn;
        }
      }
      double sum[7] = {0, 0, 0, 0, 0, 0, 0};
      Kokkos::parallel_reduce(
          "lattiflow::porous_drag", cells,
          PorousBodyApply<S::dim, Real, FlagView, CView, BufView>{7, flags, {ib[0], ib[1], ib[2]},
                                                                  b.buf, d, boxes[k]},
          sum);
      if (sum[6] > 0)
        throw std::logic_error(
            "lattiflow::run: the moving porous shape with id " + std::to_string(int(b.id)) +
            " reached cells of a porous zone at rest, where two drags would act on the fluid; keep "
            "them apart, or make the zone at rest a shape of add_geometry(..., porosity=) and call "
            "set_body_motion(id, (0, 0, 0)) for it");
      b.data = d;
      b.box = boxes[k];
      for (int a = 0; a < 6; ++a) b.force[a] = sum[a];
      for (int a = 0; a < 3; ++a) b.c_force[a] = b.s.c[a];
      if (b.spring) {
        BodyRecord rec;
        for (int a = 0; a < 3; ++a) {
          rec.displacement[a] = b.s.c[a] + b.s.V[a] - b.c0[a];
          rec.velocity[a] = b.dyn.free[a] ? b.dyn.v[a] : b.s.V[a];
          rec.force[a] = sum[a];
        }
        b.history.push_back(rec);
      }
    }
  }

  // After the collision of the step (f: its populations): the momentum flux of the pores.
  // omega: the rate of the stress, 1 / tau.
  void advect(const FView& f, double omega) {
    for (Body& b : bodies_)
      if (b.eps < 1.0)
        Kokkos::parallel_for("lattiflow::porous_flux", Kokkos::RangePolicy<Exec>(0, b.box.cells()),
                             PorousBodyFlux<S, Real, FView, BufView>{f, b.buf, b.data, b.box, omega});
  }

  // Move the bodies over the step just taken.
  void move() {
    for (Body& b : bodies_) {
      double r[3][3];
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          r[i][j] = b.s.R[i][0] * b.rot[0][j] + b.s.R[i][1] * b.rot[1][j] + b.s.R[i][2] * b.rot[2][j];
      for (int i = 0; i < 3; ++i) {
        b.s.c[i] += b.s.V[i];
        for (int j = 0; j < 3; ++j) b.rot[i][j] = r[i][j];
        if (b.spring && b.dyn.free[i]) b.s.V[i] = b.dyn.v[i];
      }
    }
  }

  std::vector<Body>& bodies() { return bodies_; }
  const std::vector<Body>& bodies() const { return bodies_; }

 private:
  std::vector<Body> bodies_;
};

}  // namespace lattiflow::detail

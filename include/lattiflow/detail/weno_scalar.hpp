// Finite-volume scalars with fifth-order WENO-Z reconstruction
// (ScalarScheme::Weno5, docs/algorithms/weno_scalar.md), beside the lattice
// Boltzmann flow. The scalar is one value C per cell; the flow is unchanged.
//
//   d(rho C)/dt + div(J C) = D lap C + Q
//
// J is the mass flux that the links of the lattice carry through the faces
// (link_flux.hpp), so that rho(t + 1) - rho(t) = - div J holds to round-off. What
// is stored and output is C; what is moved between the cells is rho C. A constant
// C therefore stays constant to round-off in any flow, and the kept total is
// sum rho C.
//
// Time: the flow makes a window of m steps, J is summed over them, and one
// SSP-RK3 step of the scalar covers the window (solver_impl.hpp, advance_fv; on a
// refined grid m = 1). Stage: a (rho C)_0 + b (rho C + R(C)), divided by the density
// at the time of the stage, which goes linearly from rho_0 to rho_1 = rho_0 - div J,
//   R = Q - sum_axes (F_{i+1/2} - F_{i-1/2}),
//   F_{i+1/2} = J_{i+1/2} C_f - D (C_{i+1} - C_i),
// C_f the WENO5-Z value at the face from the upwind side (sign of J).
//
// Walls (boundary cells next to the fluid along an axis): the diffusive flux is 0
// (zero flux) or that to the wall value C_w over half a cell, -2 D (C_w - C) (sign
// along the axis). The faces near a wall read ghost values beyond it, mirrored
// about the wall face: C_ghost = C_mirror (zero flux) or 2 C_w - C_mirror (value),
// or C_w where the flow comes in.
// Mass through the boundaries of a cell: E = rho_0 - rho_1 - div J of the faces
// between fluid cells, whatever the rule of the boundary is. fv_divergence() gives
// it to the faces with a normal velocity or a pressure; it carries C_w in and C out
// (fixed value), C both ways (outflow, so that backflow brings no new value in) or
// nothing (zero flux). Without such a face (a body with an interpolated wall, where
// the flow does not keep the mass exactly) it carries the C of the cell.
#pragma once

#include <Kokkos_Core.hpp>

#include <stdexcept>
#include <string>

#include "lattiflow/detail/boundary_table.hpp"
#include "lattiflow/detail/grid.hpp"

namespace lattiflow::detail {

// Periodic wrap for shifts of up to three cells (any grid size).
KOKKOS_FORCEINLINE_FUNCTION int fv_wrap(int v, int n) {
  v %= n;
  return v < 0 ? v + n : v;
}

template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real fv_sq(Real x) {
  return x * x;
}

// WENO5-Z value at the face between c and d, upwind cell c (Borges et al.
// 2008, weights with the square of tau5 / (beta + eps), eps = 1e-20). In single
// precision the ratio is capped at 1e15, so that its square cannot overflow
// next to a flat region (beta = 0); the cap leaves the weights unchanged in
// practice (the capped weight dominates either way).
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real weno5z_face(Real a, Real b, Real c, Real d, Real e) {
  const Real k13 = Real(13.0 / 12.0), q = Real(0.25), eps = Real(1e-20);
  const Real b0 = k13 * fv_sq(a - 2 * b + c) + q * fv_sq(a - 4 * b + 3 * c);
  const Real b1 = k13 * fv_sq(b - 2 * c + d) + q * fv_sq(b - d);
  const Real b2 = k13 * fv_sq(c - 2 * d + e) + q * fv_sq(3 * c - 4 * d + e);
  const Real t = Kokkos::fabs(b0 - b2);
  Real r0 = t / (b0 + eps), r1 = t / (b1 + eps), r2 = t / (b2 + eps);
  if constexpr (sizeof(Real) < 8) {
    const Real cap = Real(1e15);
    r0 = r0 < cap ? r0 : cap;
    r1 = r1 < cap ? r1 : cap;
    r2 = r2 < cap ? r2 : cap;
  }
  const Real w0 = Real(0.1) * (1 + fv_sq(r0)), w1 = Real(0.6) * (1 + fv_sq(r1)),
             w2 = Real(0.3) * (1 + fv_sq(r2));
  return (w0 * (2 * a - 7 * b + 11 * c) + w1 * (-b + 5 * c + 2 * d) + w2 * (2 * c + 5 * d - e)) /
         (6 * (w0 + w1 + w2));
}

// Flux through the face between v[2] and v[3] (six values v[0..5] along the
// axis, ghost values beyond walls): mass flux jf through the face, diffusivity D.
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real weno5_flux(const Real* v, Real jf, Real D) {
  const Real cf = jf > 0 ? weno5z_face(v[0], v[1], v[2], v[3], v[4])
                         : weno5z_face(v[5], v[4], v[3], v[2], v[1]);
  return jf * cf - D * (v[3] - v[2]);
}

// SSP-RK3 is stable down to -2.51 on the negative real axis: rate of a sponge
// layer and diffusion together, both per step of the scalar.
template <int Dim>
inline void fv_check_sponge(double rate, double diffusivity) {
  const double z = rate + 4.0 * Dim * diffusivity;
  if (z > 2.5)
    throw std::logic_error("lattiflow::run: the sponge layer is too strong for a finite-volume "
                           "scalar (ScalarScheme::Weno5): rate + 4 dim diffusivity = " +
                           std::to_string(z) + " per time step, "
                           "at most 2.5. Lower the rate of set_sponge");
}

// What a boundary cell next to the fluid does along one axis.
template <class Real>
struct FvWall {
  // fixed value; fixed value that the flow can carry in; the mass that crosses
  // the face carries C (else nothing, without a fixed value)
  bool value = false, inlet = false, carries = false;
  int mass = 0;       // 0: none crosses it, 1: that of a given velocity, 2: what the flow lets through
  Real c = 0, j = 0;  // the value; rho_w u_w along the axis (mass = 1)
};
// un: velocity of the boundary along the axis.
template <class Real, class Entry>
KOKKOS_FORCEINLINE_FUNCTION FvWall<Real> fv_wall(const Entry& e, int s, Real un) {
  FvWall<Real> w;
  // the fluid crosses these with a velocity of its own
  const bool through = e.type == kBcPressure || e.type == kBcPressureExtrapolated ||
                       e.type == kBcOutflow || e.type == kBcZeroGradient;
  w.value = e.scalar_type[s] == kScValue;
  w.carries = e.scalar_type[s] == kScOutflow;
  w.mass = through ? 2 : (un != Real(0) ? 1 : 0);
  w.inlet = w.value && (un != Real(0) || e.profile || through);
  w.c = e.scalar_value[s];
  w.j = e.rho * un;
  return w;
}

// A cell and its neighbours along one axis. v: values at offsets -3 .. 3 (those
// beyond a wall are filled by fv_divergence); lo, hi: offset of the first wall cell
// on each side (4: none within 3) and what it is; jlo, jhi: mass flux through the
// two faces, 0 at a wall.
template <class Real>
struct FvAxis {
  Real v[7] = {};
  Real jlo = 0, jhi = 0;
  int lo = 4, hi = 4;
  FvWall<Real> wlo, whi;
};

// Fluxes through both faces of the cell along an axis. Every value that a flux
// reads is set also where the fluid is only one cell wide.
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION void fv_cell_fluxes(FvAxis<Real>& x, Real D, Real& flo, Real& fhi) {
  Real(&v)[7] = x.v;
  const FvWall<Real>&wlo = x.wlo, &whi = x.whi;
  for (int k = x.hi; k <= 3; ++k) {
    const Real m = v[3 + 2 * x.hi - 1 - k];
    v[3 + k] = whi.inlet ? whi.c : (whi.value ? 2 * whi.c - m : m);
  }
  for (int k = x.lo; k <= 3; ++k) {
    const Real m = v[3 - (2 * x.lo - 1 - k)];
    v[3 - k] = wlo.inlet ? wlo.c : (wlo.value ? 2 * wlo.c - m : m);
  }
  const auto carried = [&](const FvWall<Real>& w, bool in) {
    return w.value ? (in ? w.c : v[3]) : (w.carries ? v[3] : Real(0));
  };
  if (x.hi > 1)
    fhi = weno5_flux(v + 1, x.jhi, D);
  else
    fhi = x.jhi * carried(whi, x.jhi < 0) - (whi.value ? 2 * D * (whi.c - v[3]) : Real(0));
  if (x.lo > 1)
    flo = weno5_flux(v, x.jlo, D);
  else
    flo = x.jlo * carried(wlo, x.jlo > 0) - (wlo.value ? 2 * D * (v[3] - wlo.c) : Real(0));
}

// Sum of the fluxes out of a cell. E: mass that left it through its boundaries;
// flux[a]: mean mass flux of the cell along axis a, for the sources g . j.
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real fv_divergence(FvAxis<Real> (&x)[3], int dim, Real E, Real D,
                                               Real (&flux)[3]) {
  Real rest = E;  // what no face takes: with the value of the cell
  if (E != Real(0)) {
    int given = 0, free = 0;
    for (int a = 0; a < dim; ++a)
      for (int side = 0; side < 2; ++side) {
        if ((side ? x[a].hi : x[a].lo) != 1) continue;
        const FvWall<Real>& w = side ? x[a].whi : x[a].wlo;
        if (w.mass == 1) {
          ++given;
          rest -= side ? w.j : -w.j;
        }
        if (w.mass == 2) ++free;
      }
    if (given + free > 0) {
      const Real part = rest / Real(free > 0 ? free : given);
      for (int a = 0; a < dim; ++a) {
        if (x[a].lo == 1 && x[a].wlo.mass > 0)
          x[a].jlo = (x[a].wlo.mass == 1 ? x[a].wlo.j : Real(0)) -
                     (x[a].wlo.mass == 2 || free == 0 ? part : Real(0));
        if (x[a].hi == 1 && x[a].whi.mass > 0)
          x[a].jhi = (x[a].whi.mass == 1 ? x[a].whi.j : Real(0)) +
                     (x[a].whi.mass == 2 || free == 0 ? part : Real(0));
      }
      rest = 0;
    }
  }
  Real div = rest * x[0].v[3];
  for (int a = 0; a < dim; ++a) {
    Real flo, fhi;
    fv_cell_fluxes(x[a], D, flo, fhi);
    div += fhi - flo;
    flux[a] = Real(0.5) * (x[a].jlo + x[a].jhi);
  }
  return div;
}

// Weights and times of one SSP-RK3 stage: out = a C_0 + b (C + R), each with its
// density; `at` and `to`: time of C and of the result within the step.
template <class Real>
struct FvRk {
  Real a = 0, b = 1, at = 0, to = 1;
  KOKKOS_FORCEINLINE_FUNCTION Real advance(Real r0, Real r1, Real c0, Real c, Real R) const {
    const Real dr = r1 - r0;
    return (a * r0 * c0 + b * ((r0 + at * dr) * c + R)) / (r0 + to * dr);
  }
};
template <class Real>
inline FvRk<Real> fv_rk(int stage) {
  if (stage == 0) return {Real(0), Real(1), Real(0), Real(1)};
  if (stage == 1) return {Real(0.75), Real(0.25), Real(1), Real(0.5)};
  return {Real(1.0 / 3.0), Real(2.0 / 3.0), Real(0.5), Real(1)};
}

// One stage of finite-volume scalar s on every fluid cell, over a window of dt flow
// steps. Q = rate + g . j + q(x) (set_scalar_source; j: mean flux of the cell).
// Boundary cells copy c.
template <class Real, class CView, class UView, class RView, class FlagView, class TableView,
          class BcView>
struct WenoStage {
  CView c0, c, out;
  UView js;       // (x, y, z, axis): mass through the lower faces in the window
  RView r0, r1;   // density at its start and end
  CView ex;       // mass that left through the boundaries of the cell
  FlagView flags;
  TableView table;
  CView q;  // per-cell source, or empty
  BcView bc_u;    // (x, y, z, a): velocities of the inlets with a profile, or empty
  CView sig, tf;  // sponge layer: rate per step, target field (or empty: target)
  int n[3] = {1, 1, 1};
  int dim = 2;
  int s = 0;
  Real dt = 1, D = 0, rate = 0, target = 0, g[3] = {0, 0, 0};
  FvRk<Real> rk;

  KOKKOS_FUNCTION Real wall_velocity(CellId id, int ax, const int* p0, int o) const {
    const auto& e = table(id);
    if (!e.profile || bc_u.data() == nullptr) return ax == 0 ? e.ux : (ax == 1 ? e.uy : e.uz);
    int p[3] = {p0[0], p0[1], p0[2]};
    p[ax] = fv_wrap(p[ax] + o, n[ax]);
    return e.amp * Real(bc_u(p[0], p[1], p[2], ax));
  }
  KOKKOS_FUNCTION void operator()(const int x, const int y, const int z) const {
    if (is_boundary(flags(x, y, z))) {
      out(x, y, z) = c(x, y, z);
      return;
    }
    const int p0[3] = {x, y, z};
    const Real cc = c(x, y, z);
    FvAxis<Real> axis[3];
    for (int ax = 0; ax < dim; ++ax) {
      FvAxis<Real>& a = axis[ax];
      a.v[3] = cc;
      for (int side = -1; side <= 1; side += 2)
        for (int k = 1; k <= 3; ++k) {
          int p[3] = {x, y, z};
          p[ax] = fv_wrap(p0[ax] + side * k, n[ax]);
          const CellId id = flags(p[0], p[1], p[2]);
          if (is_boundary(id)) {
            (side < 0 ? a.lo : a.hi) = k;
            (side < 0 ? a.wlo : a.whi) =
                fv_wall(table(id), s, dt * wall_velocity(id, ax, p0, side * k));
            break;
          }
          a.v[3 + side * k] = c(p[0], p[1], p[2]);
        }
      int up[3] = {x, y, z};
      up[ax] = fv_wrap(p0[ax] + 1, n[ax]);
      a.jlo = Real(js(x, y, z, ax));
      a.jhi = Real(js(up[0], up[1], up[2], ax));
    }
    Real flux[3] = {0, 0, 0};
    const Real div = fv_divergence(axis, dim, Real(ex(x, y, z)), dt * D, flux);
    Real Q = rate;
    if (q.data() != nullptr) Q += q(x, y, z);
    if (sig.data() != nullptr)
      Q += sig(x, y, z) * ((tf.data() != nullptr ? tf(x, y, z) : target) - cc);
    Q *= dt;
    for (int ax = 0; ax < dim; ++ax) Q += g[ax] * flux[ax];
    out(x, y, z) = rk.advance(Real(r0(x, y, z)), Real(r1(x, y, z)), c0(x, y, z), cc, Q - div);
  }
};

// The scalar set of the flow kernel (scalar.hpp) with the finite-volume
// scalars left out: the kernel does not update them (they have no
// populations), and the buoyancy force of a neighbour (HRR) reads their value
// from fv[s]. Set: ScalarSetBase or ScalarSet.
template <class Set, class Real, class CView>
struct LatticeScalarsOnly : Set {
  CView fv[kMaxScalars];  // value of finite-volume scalar s for the force, or empty

  template <class FlagView, class TableView>
  KOKKOS_FORCEINLINE_FUNCTION void update(int s, int x, int y, int z, int nx, int ny, int nz,
                                          const FlagView& flags, const TableView& table, Real jx,
                                          Real jy, Real jz) const {
    if (fv[s].data() == nullptr) Set::update(s, x, y, z, nx, ny, nz, flags, table, jx, jy, jz);
  }
  template <class FlagView, class TableView>
  KOKKOS_FORCEINLINE_FUNCTION void update_source(int s, int x, int y, int z, int nx, int ny, int nz,
                                                 const FlagView& flags, const TableView& table,
                                                 Real jx, Real jy, Real jz) const {
    if (fv[s].data() == nullptr)
      Set::update_source(s, x, y, z, nx, ny, nz, flags, table, jx, jy, jz);
  }
  KOKKOS_FORCEINLINE_FUNCTION Real value_in(int s, int x, int y, int z) const {
    return fv[s].data() != nullptr ? Real(fv[s](x, y, z)) : Set::value_in(s, x, y, z);
  }
};

}  // namespace lattiflow::detail

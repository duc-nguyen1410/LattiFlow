// Immersed boundary method (internal): multi-direct forcing (Wang et al.
// 2008) with Peskin's 4-point delta function, for bodies with prescribed
// rigid motion. Markers and body motion: ibm_markers.hpp.
//
// Every time step, before the stream-collide kernel (ibm_forcing() in
// solver_impl.hpp), one kernel per step:
//   1. IbmMoments      rho, u0 = (j + F_other / 2) / rho  in a box around each body
//      f = 0, F_m = 0; repeat kIbmIterations times:
//   2. IbmInterpolate  u_m  = sum_x (u0 + f / (2 rho)) delta(x - X_m)
//                      dF_m = 2 rho_m (U_m - u_m)     (U_m: velocity of the body surface)
//   3. IbmSpread       F_m += dF_m,  f(x) += dF_m w_m delta(x - X_m)
// then stream-collide with f added to the body force, and
//   4. IbmMove         move the markers with the body.
// Spring-mounted bodies: spring_coupling.hpp, after the iterations.
// The force on the body is -sum_m F_m w_m (plus the inertia of the fluid
// enclosed by the body). Details: docs/algorithms/ibm.md, docs/methods.md §13.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/cell/grid.hpp"
#include "lattiflow/detail/bodies/ibm_markers.hpp"
#include "lattiflow/detail/cell/moments.hpp"

namespace lattiflow::detail {

inline constexpr int kIbmIterations = 4;

// Peskin (2002) 4-point regularised delta function, support |r| < 2.
KOKKOS_FORCEINLINE_FUNCTION double peskin4(double r) {
  r = r < 0 ? -r : r;
  if (r < 1) return 0.125 * (3 - 2 * r + Kokkos::sqrt(1 + 4 * r - 4 * r * r));
  if (r < 2) return 0.125 * (5 - 2 * r - Kokkos::sqrt(-7 + 12 * r - 4 * r * r));
  return 0;
}

// Periodic index for any v: markers are not wrapped, so a body moving
// through a periodic boundary can be several periods away (wrap() in
// grid.hpp handles one period only).
KOKKOS_FORCEINLINE_FUNCTION int wrap_far(int v, int n) { return (v % n + n) % n; }

// The 4^Dim cells around a marker at X and their delta weights:
// cell (i0[0] + di, i0[1] + dj, i0[2] + dk) (cell centres at index + 1/2,
// not yet wrapped) has weight w[0][di] * w[1][dj] * w[2][dk]; in 2D
// w[2] = {1, 0, 0, 0}, so only dk = 0 counts.
template <int Dim>
struct DeltaStencil {
  int i0[3];
  double w[3][4];

  KOKKOS_FORCEINLINE_FUNCTION explicit DeltaStencil(const double* X) {
    for (int a = 0; a < 3; ++a) {
      i0[a] = int(Kokkos::floor(X[a] - 0.5)) - 1;
      for (int k = 0; k < 4; ++k)
        w[a][k] = a < Dim ? peskin4(X[a] - (i0[a] + k + 0.5)) : (k == 0 ? 1.0 : 0.0);
    }
  }
  static constexpr int nz = Dim == 3 ? 4 : 1;  // dk range
};

// 1. Density and velocity without the IBM force, u0 = (j + F_other / 2) / rho,
// from the post-streaming moments of the cells in a box around a body
// (once per time step). Streaming with plain bounce-back at boundary cells
// (interpolated walls are not needed this close to an IBM body). Boundary
// cells get rho = 0 and are skipped later.
template <class S, class Real, class FView, class FlagView, class ForcingT, class MomView>
struct IbmMoments {
  FView f;  // post-collision populations of the previous step
  FlagView flags;
  ForcingT forcing;  // every force except the IBM field
  MomView mom;       // (x, y, z, 4): rho, u0; with `change` (x, y, z, 7)
  int x0, y0, z0, bx, by;  // box origin (may be negative) and size in x, y
  int nx, ny, nz;
  // Components 4..6: j + F_other - j*, the momentum the cell gains in this step by streaming
  // and the other forces (j*: post-collision, step before). For spring_coupling.hpp.
  bool change = false;

  KOKKOS_FUNCTION void operator()(const int idx) const {
    const int x = ((x0 + idx % bx) % nx + nx) % nx;
    const int y = ((y0 + (idx / bx) % by) % ny + ny) % ny;
    const int z = S::dim == 3 ? ((z0 + idx / (bx * by)) % nz + nz) % nz : 0;
    if (is_boundary(flags(x, y, z))) {
      mom(x, y, z, 0) = 0;
      return;
    }
    double fs[S::Q];  // streamed (pre-collision) populations of this cell
    for (int i = 0; i < S::Q; ++i) {
      const int xs = wrap(x - S::cx(i), nx), ys = wrap(y - S::cy(i), ny);
      const int zs = S::dim == 3 ? wrap(z - S::cz(i), nz) : 0;
      fs[i] = is_boundary(flags(xs, ys, zs)) ? double(f(x, y, z, S::opp(i)))
                                             : double(f(xs, ys, zs, i));
    }
    double rho, jx, jy, jz, fx, fy, fz, ux, uy, uz;
    density_momentum<S>(fs, rho, jx, jy, jz);
    forcing.at(x, y, z, fx, fy, fz);
    velocity(rho, jx, jy, jz, fx, fy, fz, ux, uy, uz);
    mom(x, y, z, 0) = Real(rho);
    mom(x, y, z, 1) = Real(ux);
    mom(x, y, z, 2) = Real(uy);
    mom(x, y, z, 3) = Real(uz);
    if (!change) return;
    for (int i = 0; i < S::Q; ++i) fs[i] = double(f(x, y, z, i));
    double r, px, py, pz;
    density_momentum<S>(fs, r, px, py, pz);
    mom(x, y, z, 4) = Real(jx + fx - px);
    mom(x, y, z, 5) = Real(jy + fy - py);
    mom(x, y, z, 6) = Real(jz + fz - pz);
  }
};

// 2. Interpolate the velocity at each marker, u = u0 + f / (2 rho) with the
// IBM field f built so far, and compute the force correction dF_m.
template <int Dim, class MomView, class CView, class MView, class IView, class BView>
struct IbmInterpolate {
  MomView mom;
  CView fx, fy, fz;
  MView pos;
  IView body;
  BView state;
  MView force, dforce;  // accumulated F_m and this iteration's dF_m
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const int m) const {
    const double X[3] = {pos(m, 0), pos(m, 1), pos(m, 2)};
    const DeltaStencil<Dim> st(X);
    double rho_m = 0, u_m[3] = {0, 0, 0};
    for (int dk = 0; dk < st.nz; ++dk)
      for (int dj = 0; dj < 4; ++dj)
        for (int di = 0; di < 4; ++di) {
          const double d = st.w[0][di] * st.w[1][dj] * st.w[2][dk];
          if (d == 0) continue;
          const int x = wrap_far(st.i0[0] + di, nx), y = wrap_far(st.i0[1] + dj, ny);
          const int z = Dim == 3 ? wrap_far(st.i0[2] + dk, nz) : 0;
          const double rho = mom(x, y, z, 0);
          if (rho == 0) continue;  // boundary cell
          const double h = 0.5 / rho;
          rho_m += d * rho;
          u_m[0] += d * (mom(x, y, z, 1) + h * fx(x, y, z));
          u_m[1] += d * (mom(x, y, z, 2) + h * fy(x, y, z));
          if constexpr (Dim == 3) u_m[2] += d * (mom(x, y, z, 3) + h * fz(x, y, z));
        }
    const BodyState& s = state(body(m));
    const double r[3] = {X[0] - s.c[0], X[1] - s.c[1], X[2] - s.c[2]};
    const double U[3] = {s.V[0] + s.W[1] * r[2] - s.W[2] * r[1],
                         s.V[1] + s.W[2] * r[0] - s.W[0] * r[2],
                         s.V[2] + s.W[0] * r[1] - s.W[1] * r[0]};
    for (int a = 0; a < 3; ++a) {
      const double dF = a < Dim ? 2.0 * rho_m * (U[a] - u_m[a]) : 0.0;
      dforce(m, a) = dF;
      force(m, a) += dF;
    }
  }
};

// 3. Spread dF_m w_m delta(x - X_m) onto the IBM force field.
template <int Dim, class Real, class MView, class WView, class CView>
struct IbmSpread {
  MView pos, dforce;
  WView weight;
  CView fx, fy, fz;
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const int m) const {
    const double X[3] = {pos(m, 0), pos(m, 1), pos(m, 2)};
    const DeltaStencil<Dim> st(X);
    const double w = weight(m);
    const double F[3] = {dforce(m, 0) * w, dforce(m, 1) * w, dforce(m, 2) * w};
    for (int dk = 0; dk < st.nz; ++dk)
      for (int dj = 0; dj < 4; ++dj)
        for (int di = 0; di < 4; ++di) {
          const double d = st.w[0][di] * st.w[1][dj] * st.w[2][dk];
          if (d == 0) continue;
          const int x = wrap_far(st.i0[0] + di, nx), y = wrap_far(st.i0[1] + dj, ny);
          const int z = Dim == 3 ? wrap_far(st.i0[2] + dk, nz) : 0;
          Kokkos::atomic_add(&fx(x, y, z), Real(F[0] * d));
          Kokkos::atomic_add(&fy(x, y, z), Real(F[1] * d));
          if constexpr (Dim == 3) Kokkos::atomic_add(&fz(x, y, z), Real(F[2] * d));
        }
  }
};

// 4. Move the markers over one time step: X <- c + V + R (X - c).
template <class MView, class IView, class BView>
struct IbmMove {
  MView pos;
  IView body;
  BView state;
  KOKKOS_FUNCTION void operator()(const int m) const {
    const BodyState& s = state(body(m));
    const double r[3] = {pos(m, 0) - s.c[0], pos(m, 1) - s.c[1], pos(m, 2) - s.c[2]};
    for (int a = 0; a < 3; ++a)
      pos(m, a) = s.c[a] + s.V[a] + s.R[a][0] * r[0] + s.R[a][1] * r[1] + s.R[a][2] * r[2];
  }
};

// Force of the markers of body b on the body, -sum_m F_m w_m, and its moments (an array
// reduction over the markers; spring-mounted bodies): F_a at a, F_a r_b at 3 + 3 a + b, with
// r from the centre c. The torque of the component a alone is needed too: spring_coupling.hpp.
template <class MView, class WView, class IView>
struct IbmBodyForce {
  using value_type = double[];
  MView force, pos;
  WView weight;
  IView body;
  int b;
  double c[3];
  unsigned value_count = 12;

  KOKKOS_FUNCTION void operator()(const int m, value_type sum) const {
    if (body(m) != b) return;
    for (int a = 0; a < 3; ++a) {
      const double F = -force(m, a) * weight(m);
      sum[a] += F;
      for (int k = 0; k < 3; ++k) sum[3 + 3 * a + k] += F * (pos(m, k) - c[k]);
    }
  }
  KOKKOS_FUNCTION void init(value_type sum) const {
    for (int a = 0; a < 12; ++a) sum[a] = 0;
  }
  KOKKOS_FUNCTION void join(value_type dst, const value_type src) const {
    for (int a = 0; a < 12; ++a) dst[a] += src[a];
  }
};

}  // namespace lattiflow::detail

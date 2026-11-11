// Kokkos implementation of lattiflow::RefinedSolver (see lattiflow/refined.hpp).
// Internal header: only the lattiflow library compiles it.
//
// Storage: every level keeps its blocks in two population arrays
// g(cell, i, block) (LayoutLeft: cells of one block contiguous, x fastest),
// where `cell` runs over the padded block of (B + 2)^dim cells: the B^dim
// interior cells plus a one-cell halo (B = 16, 32 or 64). The cell physics is
// the regular solver's flow_cell(), so both solvers compute exactly the same
// thing on a uniform grid; only the memory access differs (blocks instead of
// a periodic wrap).
//
// One level-0 time step, recursively for level L (time t -> t + dt_L), see
// step_level():
//   1. fill the halo cells of level L that face another level, at time t:
//        coarser neighbour : rebuilt from the coarse cell's moments,
//                            interpolated in time between t_c and t_c + dt_c
//                            (weight w = 0 for the first fine sub-step, 1/2
//                            for the second) and in space (linear)
//        finer neighbour   : rebuilt from the average of the 2^dim fine cells
//      (same-level neighbours are not copied: they are read in place)
//   2. stream + collide the interior of level L, swap the buffers
//   3. store the moments of the cells that feed another level
//   4. advance level L + 1 twice (w = 0, then w = 1/2)
// tau_L = 2^L (tau_0 - 1/2) + 1/2 keeps the viscosity uniform (acoustic
// scaling: same lattice velocity on every level); a body force scales as 2^-L.
// The full algorithm with formulas: docs/methods.md §14.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/detail/solver_impl.hpp"
#include "lattiflow/refined.hpp"

namespace lattiflow::detail {

constexpr int kMaxLevels = 8;

// A block of B^Dim interior cells padded with a one-cell halo. B is a
// template parameter (16, 32 or 64) so all index arithmetic folds to
// constants and shifts.
template <int Dim, int B>
struct BlockShape {
  static_assert(B % 2 == 0, "block edge must be even (a coarse cell maps into one fine block)");
  static constexpr int b = B;      // interior cells per edge
  static constexpr int p = B + 2;  // padded edge
  static constexpr int cells = Dim == 2 ? p * p : p * p * p;  // padded
  static constexpr int interior = Dim == 2 ? B * B : B * B * B;
  // Padded index of block-local cell (x, y, z), each in -1 .. B.
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int index(int x, int y, int z) {
    return Dim == 2 ? (x + 1) + p * (y + 1) : (x + 1) + p * ((y + 1) + p * (z + 1));
  }
  // Padded-index offset of the upstream neighbour x - c.
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int up(int cx, int cy, int cz) {
    return -(cx + p * cy + (Dim == 3 ? p * p * cz : 0));
  }
  KOKKOS_FORCEINLINE_FUNCTION static void coords(int r, int& x, int& y, int& z) {
    x = r % B;
    y = (r / B) % B;
    z = Dim == 3 ? r / (B * B) : 0;
  }
};

enum : int { kHaloCopy = 0, kHaloFromCoarse = 1, kHaloFromFine = 2 };
struct HaloEntry {
  int dst_cell, dst_block, kind;
  int src_cell, src_block;  // source cell while building (host only)
  int sub;                  // kHaloFromCoarse: bit d set = halo cell on the + side in direction d
  int m[8];                 // moment records: the coarse cell (m[0]) or the 2^dim fine cells
};
// Per coarse record, for each face neighbour (-x, +x, -y, +y, -z, +z): kind
// (0 = none, 1 = coarse record, 2 = average of 2^dim fine records) + 8 records.
constexpr int kStencil = 6 * 9;

// Pre-collision moments stored for the cells that feed another level:
//   2D: drho, jx, jy, Sxx, Syy, Sxy, Sxyy, Sxxy
//   3D: drho, jx, jy, jz, Sxx, Syy, Szz, Sxy, Sxz, Syz,
//       Sxyy, Sxzz, Syxx, Syzz, Szxx, Szyy, Sxyz
// with S_ab = sum_i c_ia c_ib g_i and S_abb = sum_i c_ia c_ib^2 g_i. All linear
// in g, so they can be averaged and interpolated. The third-order
// non-equilibrium part matters with a body force: in steady forced flow it is
// -9 tau w_i F_x H_xyy (from the exact steady solution of forced shear flow),
// and it carries momentum across an interface parallel to the flow.
template <int Dim>
inline constexpr int kMoments = Dim == 2 ? 8 : 17;

template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION void raw_moments(const Real* g, Real* m) {
  for (int k = 0; k < kMoments<S::dim>; ++k) m[k] = 0;
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    const Real cx = Real(S::cx(i)), cy = Real(S::cy(i)), cz = Real(S::cz(i));
    m[0] += g[i];
    m[1] += g[i] * cx;
    m[2] += g[i] * cy;
    if constexpr (S::dim == 2) {
      m[3] += g[i] * cx * cx;
      m[4] += g[i] * cy * cy;
      m[5] += g[i] * cx * cy;
      m[6] += g[i] * cx * cy * cy;
      m[7] += g[i] * cx * cx * cy;
    } else {
      m[3] += g[i] * cz;
      m[4] += g[i] * cx * cx;
      m[5] += g[i] * cy * cy;
      m[6] += g[i] * cz * cz;
      m[7] += g[i] * cx * cy;
      m[8] += g[i] * cx * cz;
      m[9] += g[i] * cy * cz;
      m[10] += g[i] * cx * cy * cy;
      m[11] += g[i] * cx * cz * cz;
      m[12] += g[i] * cy * cx * cx;
      m[13] += g[i] * cy * cz * cz;
      m[14] += g[i] * cz * cx * cx;
      m[15] += g[i] * cz * cy * cy;
      m[16] += g[i] * cx * cy * cz;
    }
  }
}

// Third-order Hermite part of the regularised non-equilibrium population,
// relative to the second-order factor w_i / (2 c_s^4) = 4.5 w_i:
//   D2Q9 / D3Q27: w_i / (2 c_s^6) sum a_abb H_abb (+ w_i / c_s^6 a_xyz H_xyz)
//   D3Q19 has no corner velocities: there H_abb and H_acc are not orthogonal,
//   but H_abb +- H_acc are (norms 2/27 and 6/27), giving weights 13.5 and 4.5.
// a_abb = S_abb - c_s^2 j_a (the equilibrium has no H_abb component on these
// lattices up to second order in u), a_xyz = S_xyz.
template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real third_order(const Real* a, Real cx, Real cy, Real cz) {
  constexpr Real cs2 = Real(1.0 / 3.0);
  if constexpr (S::dim == 2) {  // a = {a_xyy, a_xxy}
    return Real(3) * (a[0] * cx * (cy * cy - cs2) + a[1] * cy * (cx * cx - cs2));
  } else {  // a = {a_xyy, a_xzz, a_yxx, a_yzz, a_zxx, a_zyy, a_xyz}
    const Real hx1 = cx * (cy * cy - cs2), hx2 = cx * (cz * cz - cs2);
    const Real hy1 = cy * (cx * cx - cs2), hy2 = cy * (cz * cz - cs2);
    const Real hz1 = cz * (cx * cx - cs2), hz2 = cz * (cy * cy - cs2);
    if constexpr (S::Q == 19) {
      // 13.5 / 4.5 = 3 for H_abb + H_acc, 4.5 / 4.5 = 1 for H_abb - H_acc
      const auto pair = [](Real a1, Real a2, Real h1, Real h2) {
        return Real(3) * (a1 + a2) * (h1 + h2) + (a1 - a2) * (h1 - h2);
      };
      return pair(a[0], a[1], hx1, hx2) + pair(a[2], a[3], hy1, hy2) + pair(a[4], a[5], hz1, hz2);
    } else {
      return Real(3) * (a[0] * hx1 + a[1] * hx2 + a[2] * hy1 + a[3] * hy2 + a[4] * hz1 +
                        a[5] * hz2) +
             Real(6) * a[6] * cx * cy * cz;
    }
  }
}

// Post-collision populations, in the units of a target level, of a cell whose
// pre-collision moments m were taken on a source level:
//   g* = g_eq(rho, u) + (1 - omega_t) * scale * g_neq + Guo source (target force)
// with g_neq regularised from the non-equilibrium stress
//   Pi_neq = S - drho c_s^2 I - rho u u,   g_neq_i = w_i / (2 c_s^4) Q_i : Pi_neq,
// and scale = (tau_t dx_t) / (tau_s dx_s): the non-equilibrium part is
// proportional to tau times the velocity gradient in lattice units
// (Dupuis & Chopard 2003). u includes the source level's half force fs / 2.
template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION void rebuild(const Real* m, const Real* fs, Real omega_t, Real scale,
                                         const Real* ft, Real* out) {
  constexpr Real cs2 = Real(1.0 / 3.0);
  const Real drho = m[0], rho = Real(1) + drho, inv = Real(1) / rho;
  Real ux, uy, uz = 0, pxx, pyy, pzz = 0, pxy, pxz = 0, pyz = 0;
  Real a3[7] = {0, 0, 0, 0, 0, 0, 0};  // third-order Hermite non-equilibrium coefficients
  ux = (m[1] + Real(0.5) * fs[0]) * inv;
  uy = (m[2] + Real(0.5) * fs[1]) * inv;
  if constexpr (S::dim == 2) {
    pxx = m[3] - drho * cs2 - rho * ux * ux;
    pyy = m[4] - drho * cs2 - rho * uy * uy;
    pxy = m[5] - rho * ux * uy;
    // sum_i H_xyy g_eq = 0 on D2Q9, so a_xyy = sum_i (c_x c_y^2 - c_s^2 c_x) g_i
    a3[0] = m[6] - cs2 * m[1];
    a3[1] = m[7] - cs2 * m[2];
  } else {
    uz = (m[3] + Real(0.5) * fs[2]) * inv;
    pxx = m[4] - drho * cs2 - rho * ux * ux;
    pyy = m[5] - drho * cs2 - rho * uy * uy;
    pzz = m[6] - drho * cs2 - rho * uz * uz;
    pxy = m[7] - rho * ux * uy;
    pxz = m[8] - rho * ux * uz;
    pyz = m[9] - rho * uy * uz;
    a3[0] = m[10] - cs2 * m[1];  // xyy
    a3[1] = m[11] - cs2 * m[1];  // xzz
    a3[2] = m[12] - cs2 * m[2];  // yxx
    a3[3] = m[13] - cs2 * m[2];  // yzz
    a3[4] = m[14] - cs2 * m[3];  // zxx
    a3[5] = m[15] - cs2 * m[3];  // zyy
    a3[6] = m[16];               // xyz
  }
  const Real usq = ux * ux + uy * uy + uz * uz;
  const Real uF = ux * ft[0] + uy * ft[1] + uz * ft[2];
  const Real kneq = (Real(1) - omega_t) * scale * Real(4.5);
  const Real ksrc = Real(1) - Real(0.5) * omega_t;
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    const Real cx = Real(S::cx(i)), cy = Real(S::cy(i)), cz = Real(S::cz(i));
    Real qpi = (cx * cx - cs2) * pxx + (cy * cy - cs2) * pyy + (cz * cz - cs2) * pzz +
               Real(2) * (cx * cy * pxy + cx * cz * pxz + cy * cz * pyz);
    qpi += third_order<S, Real>(a3, cx, cy, cz);
    const Real cu = cx * ux + cy * uy + cz * uz;
    const Real cF = cx * ft[0] + cy * ft[1] + cz * ft[2];
    // Pre-collision momentum is rho u - F_t / 2 (Guo), so the non-equilibrium
    // part also has a first-order term 3 w_i c_i . (-F_t / 2).
    out[i] = geq<S, Real>(i, drho, rho, ux, uy, uz, usq) +
             Real(S::w(i)) * (kneq * qpi - (Real(1) - omega_t) * Real(1.5) * cF) +
             ksrc * Real(S::w(i)) * (Real(3) * (cF - uF) + Real(9) * cu * cF);
  }
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// Post-collision population i of the upstream neighbour of interior cell
// (x, y, z) of block b. Inside the block it is read directly; across a block
// face it comes from the neighbouring block on the same level (read in place,
// nbr(direction, b) >= 0) or, where the neighbour is on another level, from
// this block's halo cell, which HaloFill has filled.
template <class S, int B, class G, class NbrView>
KOKKOS_FORCEINLINE_FUNCTION auto read_up(const G& g, const NbrView& nbr, int x, int y, int z,
                                         int b, int i) {
  using Shape = BlockShape<S::dim, B>;
  const int xs = x - S::cx(i), ys = y - S::cy(i), zs = z - S::cz(i);
  const int dx = xs < 0 ? -1 : (xs >= B ? 1 : 0);
  const int dy = ys < 0 ? -1 : (ys >= B ? 1 : 0);
  const int dz = S::dim == 3 ? (zs < 0 ? -1 : (zs >= B ? 1 : 0)) : 0;
  if (dx != 0 || dy != 0 || dz != 0) {
    const int nb = nbr((dx + 1) + 3 * (dy + 1) + 9 * (dz + 1), b);
    if (nb >= 0) return g(Shape::index(xs - dx * B, ys - dy * B, zs - dz * B), i, nb);
  }
  return g(Shape::index(xs, ys, zs), i, b);
}

// Scalar transport lattice paired with a flow lattice.
template <class S>
using ScalarLattice = std::conditional_t<S::dim == 2, D2Q5, D3Q7>;

// Moment record layout: the flow's kMoments<dim> values, then per scalar s
// (up to kMaxScalars): C - C_ref and the flux J = sum_i c_i k_i (dim values).
template <int Dim>
inline constexpr int kScalarMoments = 1 + Dim;
template <int Dim>
inline constexpr int kRecord = kMoments<Dim> + kMaxScalars * kScalarMoments<Dim>;

// Body force on a level: uniform part plus Boussinesq buoyancy from the
// scalars, in level-0 lattice units (times `scale` = 2^-L for level L):
//   F = scale * (f0 + sum_{s < n} b_s C_s),  f0 = F_body - sum_s b_s C0_s.
template <class Real>
struct Buoyancy {
  Real f0[3] = {0, 0, 0};
  int n = 0;
  Real b[kMaxScalars][3] = {};
  Real c_ref[kMaxScalars] = {};  // to get C from the stored C - C_ref
  // Force from a moment record (scalar values inside it).
  template <int Dim>
  KOKKOS_FORCEINLINE_FUNCTION void from_record(const Real* m, Real scale, Real* F) const {
    for (int a = 0; a < 3; ++a) F[a] = f0[a];
    for (int s = 0; s < n; ++s) {
      const Real c = c_ref[s] + m[kMoments<Dim> + s * kScalarMoments<Dim>];
      for (int a = 0; a < 3; ++a) F[a] += b[s][a] * c;
    }
    for (int a = 0; a < 3; ++a) F[a] *= scale;
  }
};

// Pull the pre-collision populations k_i = h_i - w_i C_ref of scalar s at
// interior cell (x, y, z) of block b; returns C - C_ref. Boundary links as in
// the regular solver (ScalarSet): zero flux = bounce-back, value =
// anti-bounce-back, outflow = own value.
template <class SS, int B, class Real, class H, class FlagView, class TableView, class NbrView>
KOKKOS_FORCEINLINE_FUNCTION Real pull_scalar(const H& h, const FlagView& flags,
                                             const TableView& table, const NbrView& nbr, int s,
                                             Real c_ref, int x, int y, int z, int b, Real* k) {
  using Shape = BlockShape<SS::dim, B>;
  const int p = Shape::index(x, y, z);
  Real dc = 0;
  LATTIFLOW_UNROLL
  for (int i = 0; i < SS::Q; ++i) {
    const CellId id = flags(p + Shape::up(SS::cx(i), SS::cy(i), SS::cz(i)), b);
    if (!is_boundary(id)) {  // fluid or porous
      k[i] = read_up<SS, B>(h, nbr, x, y, z, b, i);
    } else {
      const int type = table(id).scalar_type[s];
      if (type == kScOutflow)
        k[i] = h(p, i, b);
      else if (type == kScValue)
        k[i] = -h(p, SS::opp(i), b) + Real(2) * Real(SS::w(i)) * (table(id).scalar_value[s] - c_ref);
      else
        k[i] = h(p, SS::opp(i), b);
    }
    dc += k[i];
  }
  return dc;
}

// The scalars of one level, updated inside the flow kernel (one launch per
// step for every field, like the regular solver).
template <class Real, class FView, class CView>
struct BlockScalars {
  using FViewIn = Kokkos::View<const Real***, Kokkos::LayoutLeft, typename FView::device_type,
                               Kokkos::MemoryTraits<Kokkos::RandomAccess>>;
  int n = 0;
  FViewIn h_in[kMaxScalars];
  FView h_out[kMaxScalars];
  CView c[kMaxScalars];  // (cell, block): C per cell, for buoyancy
  int n_buoyant = 0;
  Real omega[kMaxScalars] = {}, c_ref[kMaxScalars] = {};
  Buoyancy<Real> buoy;   // this level's force: buoy.f0 / b already times 2^-L
};

// Stream + collide the interior cells of every block of one level, flow and
// scalars.
template <class S, class Real, class FView, class FlagView, class TableView, class NbrView,
          class ScalarsT, int B, bool General, bool Scalars>
struct BlockStreamCollide {
  static_assert(General || !Scalars);
  using Shape = BlockShape<S::dim, B>;
  using SS = ScalarLattice<S>;
  using FViewIn = Kokkos::View<const Real***, Kokkos::LayoutLeft, typename FView::device_type,
                               Kokkos::MemoryTraits<Kokkos::RandomAccess>>;
  FViewIn g_in;
  FView g_out;
  FlagView flags;  // halo cells hold the neighbours' ids
  TableView table;
  NbrView nbr;
  ScalarsT sc;
  Real omega, fx, fy, fz;  // uniform force of this level (without buoyancy)
  Real lev;                // 2^-L, scales the porous zones' permeability

  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Shape::interior;
    int x, y, z;
    Shape::coords(idx - b * Shape::interior, x, y, z);
    const int p = Shape::index(x, y, z);
    CellId own = kFluid;
    if constexpr (General) {
      own = flags(p, b);
      if (is_boundary(own)) return;
    }
    Real Fx = fx, Fy = fy, Fz = fz;
    if constexpr (Scalars) {  // buoyancy from the previous step's C
      if (sc.n_buoyant > 0) {
        Fx = sc.buoy.f0[0];
        Fy = sc.buoy.f0[1];
        Fz = sc.buoy.f0[2];
        for (int s = 0; s < sc.n_buoyant; ++s) {
          const Real c = sc.c[s](p, b);
          Fx += sc.buoy.b[s][0] * c;
          Fy += sc.buoy.b[s][1] * c;
          Fz += sc.buoy.b[s][2] * c;
        }
      }
    }
    Real rho, ux, uy, uz;
    flow_cell<S, Real, General>(
        table, [&](int i) { return flags(p + Shape::up(S::cx(i), S::cy(i), S::cz(i)), b); },
        [&](int i) { return Real(read_up<S, B>(g_in, nbr, x, y, z, b, i)); },
        [&](int i) { return Real(g_in(p, i, b)); }, [&](int i, Real v) { g_out(p, i, b) = v; },
        omega, Fx, Fy, Fz, own, lev, rho, ux, uy, uz);
    if constexpr (Scalars) {
      // Advected with the mass flux rho*u (see ScalarSet in solver_impl.hpp).
      const Real jx = rho * ux, jy = rho * uy, jz = rho * uz;
      constexpr Real inv_cs2 = Real(1.0 / SS::cs2);
      for (int s = 0; s < sc.n; ++s) {
        Real k[SS::Q];
        const Real dc = pull_scalar<SS, B, Real>(sc.h_in[s], flags, table, nbr, s, sc.c_ref[s],
                                                 x, y, z, b, k);
        const Real c = sc.c_ref[s] + dc;
        sc.c[s](p, b) = c;  // for buoyancy next step (and when made buoyant later)
        const Real om = sc.omega[s];
        LATTIFLOW_UNROLL
        for (int i = 0; i < SS::Q; ++i) {
          Real cj = Real(SS::cx(i)) * jx + Real(SS::cy(i)) * jy;
          if constexpr (SS::dim == 3) cj += Real(SS::cz(i)) * jz;
          const Real keq = Real(SS::w(i)) * (dc + c * inv_cs2 * cj);
          sc.h_out[s](p, i, b) = k[i] + om * (keq - k[i]);
        }
      }
    }
  }
};

// Store the pre-collision moments of the listed cells, flow and scalars:
// pull from the post-collision values of the previous time (halo included),
// i.e. exactly the state the stream-collide kernel just relaxed.
template <class S, class Real, class FView, class FlagView, class TableView, class MView,
          class CellList, class NbrView, class ScalarsT, int B>
struct StoreMoments {
  using Shape = BlockShape<S::dim, B>;
  using SS = ScalarLattice<S>;
  static constexpr int kP = Shape::p;
  static constexpr int K = kMoments<S::dim>, KS = kScalarMoments<S::dim>;
  FView g;
  FlagView flags;
  TableView table;
  CellList cells;  // (k, 0) = padded cell, (k, 1) = block
  MView out;
  NbrView nbr;
  ScalarsT sc;  // h_in = the scalars' previous-time populations

  KOKKOS_FUNCTION void operator()(const int k) const {
    const int p = cells(k, 0), b = cells(k, 1);
    Real m[K];
    if (is_boundary(flags(p, b))) {  // rest state, never read as fluid
      for (int j = 0; j < K + sc.n * KS; ++j) out(k, j) = 0;
      return;
    }
    // padded index -> interior coordinates
    const int x = p % kP - 1, y = (p / kP) % kP - 1, z = S::dim == 3 ? p / (kP * kP) - 1 : 0;
    Real gp[S::Q];
    pull_cell<S, Real, true>(
        table, [&](int i) { return flags(p + Shape::up(S::cx(i), S::cy(i), S::cz(i)), b); },
        [&](int i) { return Real(read_up<S, B>(g, nbr, x, y, z, b, i)); },
        [&](int i) { return Real(g(p, i, b)); }, gp);
    raw_moments<S, Real>(gp, m);
    for (int j = 0; j < K; ++j) out(k, j) = m[j];
    for (int s = 0; s < sc.n; ++s) {
      Real kk[SS::Q];
      const Real dc =
          pull_scalar<SS, B, Real>(sc.h_in[s], flags, table, nbr, s, sc.c_ref[s], x, y, z, b, kk);
      Real J[3] = {0, 0, 0};
      for (int i = 0; i < SS::Q; ++i) {
        J[0] += kk[i] * Real(SS::cx(i));
        J[1] += kk[i] * Real(SS::cy(i));
        J[2] += kk[i] * Real(SS::cz(i));
      }
      out(k, K + s * KS) = dc;
      for (int a = 0; a < S::dim; ++a) out(k, K + s * KS + 1 + a) = J[a];
    }
  }
};

// Fill the halo cells of one level that face another level (see the header
// comment). A halo cell taken from a coarser level sits a quarter coarse cell
// off the coarse centre in every direction; its moments are interpolated
// linearly with gradients from the coarse cell's face neighbours (central
// differences, one-sided next to walls; a neighbour inside the refined region
// is the average of its fine cells at the current time). Flow and scalar
// populations are then rebuilt from the moments.
template <class S, class Real, class FView, class MView, class HaloView, class StencilView>
struct HaloFill {
  using SS = ScalarLattice<S>;
  static constexpr int K = kMoments<S::dim>, KS = kScalarMoments<S::dim>;
  static constexpr int KR = kRecord<S::dim>;
  HaloView entries;
  FView dst;                     // this level, current time
  MView coarse_old, coarse_new;  // moments of level - 1 at t_c and t_c + dt_c (or empty)
  StencilView stencil;           // interpolation neighbours of the level - 1 records
  MView own;                     // moments of this level at the current time
  MView fine;                    // moments of level + 1 at the current time (or empty)
  Real w;                        // time weight of coarse_new
  Real omega;                    // this level
  Real scale_c, scale_f;         // tau dx ratios: this level / coarser, this level / finer
  Real lev, lev_c, lev_f;        // force scale 2^-L of this, the coarser and the finer level
  Buoyancy<Real> buoy;           // level-0 force model
  int nsc = 0;                   // scalars
  FView hdst[kMaxScalars];      // scalar populations of this level, current time
  Real omega_s[kMaxScalars] = {}, scale_sc[kMaxScalars] = {}, scale_sf[kMaxScalars] = {};
  Real c_ref[kMaxScalars] = {};

  KOKKOS_FORCEINLINE_FUNCTION int nm() const { return K + nsc * KS; }

  KOKKOS_FORCEINLINE_FUNCTION void coarse_at(int r, Real* m) const {
    for (int j = 0; j < nm(); ++j)
      m[j] = (Real(1) - w) * coarse_old(r, j) + w * coarse_new(r, j);
  }
  // Moments of face neighbour n of coarse record r, in coarse-level terms;
  // false if there are none.
  KOKKOS_FORCEINLINE_FUNCTION bool neighbour(int r, int n, Real* m) const {
    const int kind = stencil(r, 9 * n);
    if (kind == 1) {
      coarse_at(stencil(r, 9 * n + 1), m);
    } else if (kind == 2) {
      // Average of the fine cells (this level), converted to the coarse
      // level: j differs by the level's half force, and the non-equilibrium
      // parts scale with tau dx (factor 1 / scale_c).
      constexpr int nf = S::dim == 2 ? 4 : 8;
      for (int j = 0; j < nm(); ++j) {
        Real sum = 0;
        for (int c = 0; c < nf; ++c) sum += own(stencil(r, 9 * n + 1 + c), j);
        m[j] = sum / Real(nf);
      }
      to_coarse(m);
    }
    return kind != 0;
  }

  // Convert raw moments of this level to the coarser level (see neighbour()).
  KOKKOS_FORCEINLINE_FUNCTION void to_coarse(Real* m) const {
    const Real cs2 = Real(1.0 / 3.0);
    Real f[3], fc[3];
    buoy.template from_record<S::dim>(m, lev, f);
    buoy.template from_record<S::dim>(m, lev_c, fc);
    const Real drho = m[0], rho = Real(1) + drho;
    const Real k = Real(1) / scale_c - Real(1);  // S += k * Pi_neq
    const Real ux = (m[1] + Real(0.5) * f[0]) / rho, uy = (m[2] + Real(0.5) * f[1]) / rho;
    Real uz = 0;
    // scalars: J = C rho u + J_neq, J_neq scales like the stress (scalar tau)
    const Real ru[3] = {m[1] + Real(0.5) * f[0], m[2] + Real(0.5) * f[1],
                        S::dim == 3 ? m[3] + Real(0.5) * f[2] : Real(0)};
    for (int s = 0; s < nsc; ++s) {
      const Real c = c_ref[s] + m[K + s * KS];
      const Real ks = Real(1) / scale_sc[s];
      for (int a = 0; a < S::dim; ++a) {
        Real& J = m[K + s * KS + 1 + a];
        J = c * ru[a] + ks * (J - c * ru[a]);
      }
    }
    if constexpr (S::dim == 2) {  // m = drho, jx, jy, Sxx, Syy, Sxy, Sxyy, Sxxy
      m[3] += k * (m[3] - drho * cs2 - rho * ux * ux);
      m[4] += k * (m[4] - drho * cs2 - rho * uy * uy);
      m[5] += k * (m[5] - rho * ux * uy);
      // third order: a = S3 - c_s^2 j is scaled; then rebuilt on the new j below
      const Real axyy = (m[6] - cs2 * m[1]) * (k + Real(1));
      const Real axxy = (m[7] - cs2 * m[2]) * (k + Real(1));
      m[1] += Real(0.5) * (f[0] - fc[0]);
      m[2] += Real(0.5) * (f[1] - fc[1]);
      m[6] = axyy + cs2 * m[1];
      m[7] = axxy + cs2 * m[2];
    } else {  // m = drho, jx, jy, jz, Sxx, Syy, Szz, Sxy, Sxz, Syz, ...
      uz = (m[3] + Real(0.5) * f[2]) / rho;
      m[4] += k * (m[4] - drho * cs2 - rho * ux * ux);
      m[5] += k * (m[5] - drho * cs2 - rho * uy * uy);
      m[6] += k * (m[6] - drho * cs2 - rho * uz * uz);
      m[7] += k * (m[7] - rho * ux * uy);
      m[8] += k * (m[8] - rho * ux * uz);
      m[9] += k * (m[9] - rho * uy * uz);
      // third order: a = S_abb - c_s^2 j_a is scaled, then rebuilt on the new j
      Real a[6];
      for (int c = 0; c < 6; ++c) a[c] = (m[10 + c] - cs2 * m[1 + c / 2]) * (k + Real(1));
      m[16] *= k + Real(1);  // a_xyz = S_xyz
      m[1] += Real(0.5) * (f[0] - fc[0]);
      m[2] += Real(0.5) * (f[1] - fc[1]);
      m[3] += Real(0.5) * (f[2] - fc[2]);
      for (int c = 0; c < 6; ++c) m[10 + c] = a[c] + cs2 * m[1 + c / 2];
    }
  }

  // Post-collision scalar populations of this level from moments m taken on
  // a source level (force fs there), the scalar analogue of rebuild():
  //   k*_i = w_i [ (C - C_ref) + C c_i . (rho u) / c_s^2 ]
  //        + (1 - omega_t) scale w_i c_i . (J - C rho u) / c_s^2
  KOKKOS_FORCEINLINE_FUNCTION void rebuild_scalars(const Real* m, const Real* fs,
                                                   const Real* scale, int dst_cell,
                                                   int dst_block) const {
    constexpr Real inv_cs2 = Real(1.0 / SS::cs2);
    const Real ru[3] = {m[1] + Real(0.5) * fs[0], m[2] + Real(0.5) * fs[1],
                        S::dim == 3 ? m[3] + Real(0.5) * fs[2] : Real(0)};
    for (int s = 0; s < nsc; ++s) {
      const Real dc = m[K + s * KS], c = c_ref[s] + dc;
      Real jn[3] = {0, 0, 0};
      for (int a = 0; a < S::dim; ++a) jn[a] = m[K + s * KS + 1 + a] - c * ru[a];
      const Real kn = (Real(1) - omega_s[s]) * scale[s];
      for (int i = 0; i < SS::Q; ++i) {
        const Real cx = Real(SS::cx(i)), cy = Real(SS::cy(i)), cz = Real(SS::cz(i));
        const Real cru = cx * ru[0] + cy * ru[1] + cz * ru[2];
        const Real cjn = cx * jn[0] + cy * jn[1] + cz * jn[2];
        hdst[s](dst_cell, i, dst_block) =
            Real(SS::w(i)) * (dc + c * inv_cs2 * cru + kn * inv_cs2 * cjn);
      }
    }
  }

  KOKKOS_FUNCTION void operator()(const int k) const {
    const HaloEntry& e = entries(k);
    Real m[KR], out[S::Q], fs[3], ft[3];
    if (e.kind == kHaloFromCoarse) {
      Real mc[KR];
      coarse_at(e.m[0], mc);
      for (int j = 0; j < nm(); ++j) m[j] = mc[j];
      for (int d = 0; d < S::dim; ++d) {
        Real mm[KR], mp[KR];
        const bool hm = neighbour(e.m[0], 2 * d, mm), hp = neighbour(e.m[0], 2 * d + 1, mp);
        const Real off = ((e.sub >> d) & 1) ? Real(0.25) : Real(-0.25);
        for (int j = 0; j < nm(); ++j) {
          const Real grad = hm && hp ? Real(0.5) * (mp[j] - mm[j])
                            : hp     ? mp[j] - mc[j]
                            : hm     ? mc[j] - mm[j]
                                     : Real(0);
          m[j] += off * grad;
        }
      }
      buoy.template from_record<S::dim>(m, lev_c, fs);
      buoy.template from_record<S::dim>(m, lev, ft);
      rebuild<S, Real>(m, fs, omega, scale_c, ft, out);
      rebuild_scalars(m, fs, scale_sc, e.dst_cell, e.dst_block);
    } else {  // average of the 2^dim fine cells
      constexpr int n = S::dim == 2 ? 4 : 8;
      for (int j = 0; j < nm(); ++j) {
        Real sum = 0;
        for (int c = 0; c < n; ++c) sum += fine(e.m[c], j);
        m[j] = sum / Real(n);
      }
      buoy.template from_record<S::dim>(m, lev_f, fs);
      buoy.template from_record<S::dim>(m, lev, ft);
      rebuild<S, Real>(m, fs, omega, scale_f, ft, out);
      rebuild_scalars(m, fs, scale_sf, e.dst_cell, e.dst_block);
    }
    for (int i = 0; i < S::Q; ++i) dst(e.dst_cell, i, e.dst_block) = out[i];
  }
};

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

template <class S, class Exec, class Real, int B>
class RefinedKokkosSolver final : public RefinedSolver {
  static_assert(std::is_same_v<Real, double> || std::is_same_v<Real, float>);

 public:
  static constexpr int D = S::dim;
  static constexpr int kB = B;      // interior cells per block edge
  static constexpr int kP = B + 2;  // padded edge
  using Shape = BlockShape<D, B>;
  using Mem = typename Exec::memory_space;
  using DeviceT = Kokkos::Device<Exec, Mem>;
  using FView = Kokkos::View<Real***, Kokkos::LayoutLeft, DeviceT>;
  using FlagView = Kokkos::View<CellId**, Kokkos::LayoutLeft, DeviceT>;
  using TableView = Kokkos::View<BcEntry<Real>*, DeviceT>;
  using HaloView = Kokkos::View<HaloEntry*, DeviceT>;
  using MView = Kokkos::View<Real**, Kokkos::LayoutLeft, DeviceT>;      // (record, moment)
  using CellList = Kokkos::View<int**, Kokkos::LayoutLeft, DeviceT>;    // (record, cell/block)
  using NbrView = Kokkos::View<int**, Kokkos::LayoutLeft, DeviceT>;     // (direction, block)
  using CView = Kokkos::View<Real**, Kokkos::LayoutLeft, DeviceT>;      // (cell, block)
  using SS = ScalarLattice<S>;
  using ScalarsT = BlockScalars<Real, FView, CView>;
  using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>;
  using Key = std::array<int, 4>;  // level, bx, by, bz

  RefinedKokkosSolver(const Config& cfg, Device resolved_device) : cfg_(cfg) {
    cfg_.device = resolved_device;
    cfg_.precision = std::is_same_v<Real, float> ? Precision::Single : Precision::Double;
    if (D == 2) cfg_.nz = 1;
    for (int n : {cfg_.nx, cfg_.ny, D == 3 ? cfg_.nz : kB})
      if (n < kB || n % kB != 0)
        throw std::invalid_argument("lattiflow: the refined solver needs a level-0 grid size that is a "
                                    "multiple of " + std::to_string(kB) + " in every direction");
    if (!(cfg_.tau > 0.5))
      throw std::invalid_argument("lattiflow: tau must be > 0.5 (got " + std::to_string(cfg_.tau) +
                                  ")");
    nb_ = {cfg_.nx / kB, cfg_.ny / kB, D == 3 ? cfg_.nz / kB : 1};
    table_ = TableView("lattiflow::boundaries", kMaxBoundaryIds);
    table_host_ = Kokkos::create_mirror_view(table_);
  }

  // ---- description -------------------------------------------------------
  const Config& config() const override { return cfg_; }
  int dim() const override { return D; }
  int block_size() const override { return B; }
  std::string backend() const override { return Exec::name(); }
  int num_levels() const override { return int(levels_.size()); }
  double tau(int level) const override {
    return std::ldexp(cfg_.tau - 0.5, level) + 0.5;
  }
  std::vector<BlockInfo> blocks() const override {
    std::vector<BlockInfo> out;
    for (int L = 0; L < num_levels(); ++L)
      for (const auto& c : levels_[L].coords) {
        const double size = std::ldexp(double(kB), -L);
        out.push_back({L, {c[0] * size, c[1] * size, c[2] * size}, size});
      }
    return out;
  }
  long long num_cells() const override {
    long long n = 0;
    for (const auto& l : levels_) n += 1LL * l.nblocks * Shape::interior;
    return n;
  }
  long long num_fluid_cells() const override {
    long long n = 0;
    for (const auto& l : levels_) n += l.fluid;
    return n;
  }
  std::size_t memory_bytes() const override {
    std::size_t blocks = 0;
    for (const auto& l : levels_) blocks += std::size_t(l.nblocks);
    return blocks * Shape::cells *
           (2 * S::Q * sizeof(Real) + 1 + scalars_.size() * (2 * SS::Q + 1) * sizeof(Real));
  }

  // ---- setup ---------------------------------------------------------------
  CellId add_boundary(const Boundary& b) override {
    if (next_id_ >= kFirstPorousId)
      throw std::runtime_error("lattiflow: at most " + std::to_string(kFirstPorousId - 1) +
                               " boundary ids can be registered");
    const CellId id = static_cast<CellId>(next_id_++);
    update_boundary(id, b);
    return id;
  }

  void update_boundary(CellId id, const Boundary& b) override {
    if (id == kFluid || id >= next_id_)
      throw std::invalid_argument("lattiflow::update_boundary: id " + std::to_string(int(id)) +
                                  " was not returned by add_boundary()");
    table_host_(id) = make_bc_entry<Real>(b, D);
    Kokkos::deep_copy(table_, table_host_);
  }

  CellId add_porous(const PorousZone& z) override {
    if (next_porous_ >= kMaxBoundaryIds)
      throw std::runtime_error("lattiflow: at most " + std::to_string(256 - kFirstPorousId) +
                               " porous zones can be registered");
    const CellId id = static_cast<CellId>(next_porous_++);
    update_porous(id, z);
    return id;
  }

  void update_porous(CellId id, const PorousZone& z) override {
    if (id < kFirstPorousId || id >= next_porous_)
      throw std::invalid_argument("lattiflow::update_porous: id " + std::to_string(int(id)) +
                                  " was not returned by add_porous()");
    table_host_(id) = make_porous_entry<Real>(z);
    Kokkos::deep_copy(table_, table_host_);
  }

  void build(const GeometryFn& geometry, const Refinement& refinement) override {
    if (!levels_.empty())
      throw std::logic_error("lattiflow::RefinedSolver::build: the grid is already built (static)");
    for (const auto& r : refinement.boxes)
      if (r.level < 0 || r.level >= kMaxLevels)
        throw std::invalid_argument("lattiflow: refinement level must be 0.." +
                                    std::to_string(kMaxLevels - 1));
    for (const auto& r : refinement.near) {
      if (r.level < 0 || r.level >= kMaxLevels)
        throw std::invalid_argument("lattiflow: refinement level must be 0.." +
                                    std::to_string(kMaxLevels - 1));
      if (r.id == kFluid || r.id >= next_id_)
        throw std::invalid_argument("lattiflow: Refinement::near uses an unregistered boundary id");
    }
    geometry_ = geometry;
    const std::set<Key> leaves = make_leaves(refinement);
    create_levels(leaves);
    set_uniform(1.0, 0.0, 0.0, 0.0);
    for (int s = 0; s < int(scalars_.size()); ++s) {  // scalars added before build()
      alloc_scalar(s);
      set_scalar_uniform(0.0, s);
    }
  }

  void set_uniform(double rho, double ux, double uy, double uz) override {
    require_built("set_uniform");
    if (D == 2) uz = 0.0;
    const double usq = ux * ux + uy * uy + uz * uz;
    for (auto& l : levels_) {
      FView a = l.cur, b = l.old;
      Kokkos::parallel_for(
          "lattiflow::refined_fill", Policy(0, Shape::cells * l.nblocks),
          KOKKOS_LAMBDA(const index_t idx) {
            const int blk = idx / Shape::cells, p = idx - blk * Shape::cells;
            LATTIFLOW_UNROLL
            for (int i = 0; i < S::Q; ++i) {
              const Real v = Real(geq<S, double>(i, rho - 1.0, rho, ux, uy, uz, usq));
              a(p, i, blk) = v;
              b(p, i, blk) = v;
            }
          });
    }
    init_moments();
    time_step_ = 0;
  }

  void set_body_force(double fx, double fy, double fz) override {
    force_ = {fx, fy, D == 3 ? fz : 0.0};
  }

  // ---- scalars and buoyancy ----------------------------------------------------
  int add_scalar(double diffusivity) override {
    if (!(diffusivity > 0.0))
      throw std::invalid_argument("lattiflow::add_scalar: diffusivity must be > 0");
    if (int(scalars_.size()) >= kMaxScalars)
      throw std::runtime_error("lattiflow::add_scalar: at most " + std::to_string(kMaxScalars) +
                               " scalars are supported");
    scalars_.push_back({diffusivity});
    const int s = int(scalars_.size()) - 1;
    if (!levels_.empty()) {
      alloc_scalar(s);
      set_scalar_uniform(0.0, s);
    }
    return s;
  }

  int num_scalars() const override { return int(scalars_.size()); }
  double scalar_diffusivity(int s) const override {
    return info(s, "scalar_diffusivity").diffusivity;
  }

  void set_scalar_uniform(double value, int s) override {
    info(s, "set_scalar_uniform");
    require_built("set_scalar_uniform");
    scalars_[s].c_ref = value;
    for (int L = 0; L < num_levels(); ++L) fill_scalar(L, s, CView(), value);
    init_moments();
  }

  void set_scalar(const ScalarFn& fn, int s) override {
    info(s, "set_scalar");
    require_built("set_scalar");
    if (!fn) throw std::invalid_argument("lattiflow::set_scalar: empty function");
    // Values at every padded cell (halo positions wrapped into the domain).
    std::vector<std::vector<double>> vals(num_levels());
    double sum = 0, vol = 0;
    for (int L = 0; L < num_levels(); ++L) {
      const Level& l = levels_[L];
      const auto n = grid(L);
      const double h = std::ldexp(1.0, -L);
      const std::size_t total = std::size_t(Shape::cells) * l.nblocks;
      std::vector<double> x(total), y(total), z(total, 0.0);
      for (int b = 0; b < l.nblocks; ++b)
        for (int p = 0; p < Shape::cells; ++p) {
          const int c[3] = {p % kP - 1, (p / kP) % kP - 1, D == 3 ? p / (kP * kP) - 1 : 0};
          double* out[3] = {&x[std::size_t(b) * Shape::cells + p],
                            &y[std::size_t(b) * Shape::cells + p],
                            &z[std::size_t(b) * Shape::cells + p]};
          for (int d = 0; d < D; ++d) {
            const int g = (l.coords[b][d] * kB + c[d] + n[d]) % n[d];
            *out[d] = (g + 0.5) * h;
          }
        }
      vals[L].resize(total);
      fn(total, x.data(), y.data(), z.data(), vals[L].data());
      for (int b = 0; b < l.nblocks; ++b)  // volume-weighted mean of the interior
        for (int r = 0; r < Shape::interior; ++r) {
          int xi, yi, zi;
          Shape::coords(r, xi, yi, zi);
          sum += vals[L][std::size_t(b) * Shape::cells + Shape::index(xi, yi, zi)] *
                 std::ldexp(1.0, -D * L);
          vol += std::ldexp(1.0, -D * L);
        }
    }
    scalars_[s].c_ref = sum / vol;
    for (int L = 0; L < num_levels(); ++L) {
      const Level& l = levels_[L];
      Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::HostSpace,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>
          hv(vals[L].data(), Shape::cells, l.nblocks);
      CView dv("lattiflow::scalar_init", Shape::cells, l.nblocks);
      auto mirror = Kokkos::create_mirror_view(dv);
      for (int b = 0; b < l.nblocks; ++b)
        for (int p = 0; p < Shape::cells; ++p) mirror(p, b) = Real(hv(p, b));
      Kokkos::deep_copy(dv, mirror);
      fill_scalar(L, s, dv, 0.0);
    }
    init_moments();
  }

  std::vector<double> scalar(int M, int s) const override {
    info(s, "scalar");
    return sample(M, 2 + s);
  }

  double total_scalar(int s) const override {
    info(s, "total_scalar");
    require_built("total_scalar");
    double total = 0;
    for (int L = 0; L < num_levels(); ++L) {
      const Level& l = levels_[L];
      const FView h = l.sc[s].h;
      const FlagView f = l.flags;
      double m = 0;
      Kokkos::parallel_reduce(
          "lattiflow::refined_total_scalar", Policy(0, Shape::interior * l.nblocks),
          KOKKOS_LAMBDA(const index_t idx, double& acc) {
            const int b = idx / Shape::interior;
            int x, y, z;
            Shape::coords(idx - b * Shape::interior, x, y, z);
            const int p = Shape::index(x, y, z);
            if (is_boundary(f(p, b))) return;
            for (int i = 0; i < SS::Q; ++i) acc += double(h(p, i, b));
          },
          m);
      total += std::ldexp(m + double(l.fluid) * scalars_[s].c_ref, -D * L);
    }
    return total;
  }

  void set_gravity(double gx, double gy, double gz) override {
    gravity_ = {gx, gy, D == 3 ? gz : 0.0};
  }

  void set_buoyancy(int s, double expansion, double reference) override {
    info(s, "set_buoyancy");
    scalars_[s].expansion = expansion;
    scalars_[s].reference = reference;
  }

  // ---- time stepping -----------------------------------------------------
  void run(int steps) override {
    require_built("run");
    if (steps < 0) throw std::invalid_argument("lattiflow::run: steps must be >= 0");
    const bool general = has_boundaries_ || force_[0] != 0.0 || force_[1] != 0.0 ||
                         force_[2] != 0.0;
    Kokkos::fence();
    Kokkos::Timer timer;
    for (int s = 0; s < steps; ++s) {
      if (!scalars_.empty())
        step_level<true, true>(0, Real(0));
      else if (general)
        step_level<true, false>(0, Real(0));
      else
        step_level<false, false>(0, Real(0));
    }
    Kokkos::fence();
    last_seconds_ = timer.seconds();
    double updates = 0;
    for (int L = 0; L < num_levels(); ++L) updates += std::ldexp(double(levels_[L].fluid), L);
    last_mlups_ = (steps > 0 && last_seconds_ > 0) ? updates * steps / last_seconds_ / 1e6 : 0.0;
    time_step_ += steps;
  }

  long long time_step() const override { return time_step_; }

  // ---- results -------------------------------------------------------------
  std::vector<double> density(int level) const override { return sample(level, 0); }
  std::vector<double> velocity(int level) const override { return sample(level, 1); }

  std::vector<int> level_map(int level) const override {
    require_built("level_map");
    const auto n = grid(level);
    std::vector<int> out(std::size_t(n[0]) * n[1] * n[2], -1);
    for (int L = 0; L < num_levels(); ++L)
      for_each_sample(L, level, [&](int, int, std::size_t o, double) { out[o] = L; });
    return out;
  }

  double total_mass() const override {
    require_built("total_mass");
    double total = 0;
    for (int L = 0; L < num_levels(); ++L) {
      const Level& l = levels_[L];
      const FView g = l.cur;
      const FlagView f = l.flags;
      double m = 0;
      Kokkos::parallel_reduce(
          "lattiflow::refined_mass", Policy(0, Shape::interior * l.nblocks),
          KOKKOS_LAMBDA(const index_t idx, double& acc) {
            const int b = idx / Shape::interior;
            int x, y, z;
            Shape::coords(idx - b * Shape::interior, x, y, z);
            const int p = Shape::index(x, y, z);
            if (is_boundary(f(p, b))) return;
            double c = 1.0;
            for (int i = 0; i < S::Q; ++i) c += double(g(p, i, b));
            acc += c;
          },
          m);
      total += std::ldexp(m, -D * L);
    }
    return total;
  }

  double last_run_seconds() const override { return last_seconds_; }
  double last_mlups() const override { return last_mlups_; }

 private:
  struct Level {
    int nblocks = 0;
    std::vector<std::array<int, 3>> coords;  // block coordinates at this level
    FView cur, old;                          // populations at t and (after a step) t - dt
    FlagView flags;
    HaloView halo;  // halo cells fed by another level (same-level ones are read in place)
    NbrView nbr;    // same-level neighbour block per direction (3^dim), or -1
    // Cells whose moments feed the halo of another level, and their moments
    // at the previous and the current time of this level.
    CellList mom_cells;
    MView mom_old, mom_new;
    CellList stencil;  // (record, kStencil): interpolation neighbours, see HaloFill
    long long fluid = 0;  // fluid interior cells
    Real omega = 1;
    struct Scalar {
      FView h, h_old;  // populations k_i = h_i - w_i C_ref (cell, i, block), like cur / old
      CView c;         // C per cell, written every step (buoyancy, output)
    };
    std::vector<Scalar> sc;
  };

  struct ScalarInfo {
    double diffusivity = 0.0;
    double c_ref = 0.0;  // shift of the populations (mean of the initial field)
    double expansion = 0.0, reference = 0.0;
  };

  const ScalarInfo& info(int s, const char* what) const {
    if (scalars_.empty())
      throw std::logic_error(std::string("lattiflow::") + what + ": call add_scalar(diffusivity) first");
    if (s < 0 || s >= int(scalars_.size()))
      throw std::out_of_range(std::string("lattiflow::") + what + ": scalar index " +
                              std::to_string(s) + " out of range (have " +
                              std::to_string(scalars_.size()) + ")");
    return scalars_[s];
  }

  // Scalar relaxation time on a level (same scaling as the flow: tau - 1/2
  // doubles per level).
  double tau_s(int s, int level) const {
    return std::ldexp(scalars_[s].diffusivity / SS::cs2, level) + 0.5;
  }

  // Level-0 force model: body force + buoyancy.
  Buoyancy<Real> buoyancy() const {
    Buoyancy<Real> m;
    double f0[3] = {force_[0], force_[1], force_[2]};
    const bool g = gravity_[0] != 0.0 || gravity_[1] != 0.0 || gravity_[2] != 0.0;
    for (int s = 0; s < int(scalars_.size()); ++s) {
      m.c_ref[s] = Real(scalars_[s].c_ref);
      if (!g || scalars_[s].expansion == 0.0) continue;
      m.n = s + 1;
      for (int a = 0; a < 3; ++a) {
        const double b = -gravity_[a] * scalars_[s].expansion;  // F += b (C - C0)
        m.b[s][a] = Real(b);
        f0[a] -= b * scalars_[s].reference;
      }
    }
    for (int a = 0; a < 3; ++a) m.f0[a] = Real(f0[a]);
    return m;
  }

  // The scalars of level L as the kernels see them; `current` selects the
  // populations at the current time (h) as input, else the previous (h_old).
  ScalarsT scalars_for(int L, bool current) const {
    ScalarsT t;
    const Level& l = levels_[L];
    t.n = int(l.sc.size());
    t.buoy = buoyancy();
    t.n_buoyant = t.buoy.n;
    const Real scale = Real(std::ldexp(1.0, -L));
    for (int a = 0; a < 3; ++a) {
      t.buoy.f0[a] *= scale;
      for (int s = 0; s < kMaxScalars; ++s) t.buoy.b[s][a] *= scale;
    }
    for (int s = 0; s < t.n; ++s) {
      t.h_in[s] = current ? l.sc[s].h : l.sc[s].h_old;
      t.h_out[s] = l.sc[s].h_old;
      t.c[s] = l.sc[s].c;
      t.omega[s] = Real(1.0 / tau_s(s, L));
      t.c_ref[s] = Real(scalars_[s].c_ref);
    }
    return t;
  }

  void alloc_scalar(int s) {
    for (auto& l : levels_) {
      if (int(l.sc.size()) > s) continue;
      const auto alloc = [&](const char* label) {
        return FView(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)),
                     Shape::cells, SS::Q, l.nblocks);
      };
      l.sc.push_back({alloc("lattiflow::refined_h"), alloc("lattiflow::refined_h_old"),
                      CView("lattiflow::refined_c", Shape::cells, l.nblocks)});
    }
  }

  // Interface moments of every level at the current time (after a reset).
  void init_moments() {
    for (int L = 0; L < num_levels(); ++L) {
      store_moments(L, levels_[L].cur, scalars_for(L, true));
      Kokkos::deep_copy(levels_[L].mom_old, levels_[L].mom_new);
    }
    Kokkos::fence();
  }

  void require_built(const char* what) const {
    if (levels_.empty())
      throw std::logic_error(std::string("lattiflow::RefinedSolver::") + what +
                             ": call build() first");
  }

  // Number of cells per direction of the uniform grid of `level`.
  std::array<int, 3> grid(int level) const {
    if (level < 0 || level >= kMaxLevels)
      throw std::invalid_argument("lattiflow: level must be 0.." + std::to_string(kMaxLevels - 1));
    return {cfg_.nx << level, cfg_.ny << level, D == 3 ? cfg_.nz << level : 1};
  }

  // ---- layout ----------------------------------------------------------------
  // Evaluate the geometry at the centres of cubes of `extent` cells (at
  // `level`) whose lower corners are `corners` (cell coordinates at `level`).
  std::vector<CellId> eval_geometry(int level, const std::vector<std::array<int, 3>>& corners,
                                    int extent) const {
    const int ez = D == 3 ? extent : 1;
    const std::size_t per = std::size_t(extent) * extent * ez, n = per * corners.size();
    std::vector<CellId> ids(n, kFluid);
    if (!geometry_ || n == 0) return ids;
    std::vector<double> x(n), y(n), z(n, 0.0);
    const double h = std::ldexp(1.0, -level);
    std::size_t k = 0;
    for (const auto& c : corners)
      for (int cz = 0; cz < ez; ++cz)
        for (int cy = 0; cy < extent; ++cy)
          for (int cx = 0; cx < extent; ++cx, ++k) {
            x[k] = (c[0] + cx + 0.5) * h;
            y[k] = (c[1] + cy + 0.5) * h;
            if (D == 3) z[k] = (c[2] + cz + 0.5) * h;
          }
    geometry_(n, x.data(), y.data(), z.data(), ids.data());
    for (CellId id : ids)
      if ((is_boundary(id) && id >= next_id_) || (id >= kFirstPorousId && id >= next_porous_))
        throw std::invalid_argument("lattiflow: the geometry returned id " + std::to_string(int(id)) +
                                    ", which was not registered with add_boundary()");
    return ids;
  }

  // Leaves of the block octree: refinement boxes and `near` ids, then 2:1
  // balance across faces, edges and corners (periodic wrap).
  std::set<Key> make_leaves(const Refinement& r) const {
    std::set<Key> leaves;
    for (int bz = 0; bz < nb_[2]; ++bz)
      for (int by = 0; by < nb_[1]; ++by)
        for (int bx = 0; bx < nb_[0]; ++bx) leaves.insert({0, bx, by, bz});
    const auto split = [&](const Key& k) {
      leaves.erase(k);
      for (int c = 0; c < (1 << D); ++c)
        leaves.insert({k[0] + 1, 2 * k[1] + (c & 1), 2 * k[2] + ((c >> 1) & 1),
                       D == 3 ? 2 * k[3] + ((c >> 2) & 1) : 0});
    };

    bool changed = true;
    while (changed) {
      changed = false;
      // Refinement requests, level by level (new leaves are handled in the
      // next level's pass).
      for (int L = 0; L + 1 < kMaxLevels; ++L) {
        std::vector<Key> at;
        for (const Key& k : leaves)
          if (k[0] == L) at.push_back(k);
        std::set<Key> todo;
        const double size = std::ldexp(double(kB), -L);
        for (const Key& k : at)
          for (const auto& box : r.boxes) {
            if (box.level <= L) continue;
            bool overlap = true;
            for (int d = 0; d < D; ++d) {
              const double lo = k[d + 1] * size, hi = lo + size;
              overlap = overlap && lo < box.hi[d] && box.lo[d] < hi;
            }
            if (overlap) todo.insert(k);
          }
        std::set<CellId> ids;
        for (const auto& n : r.near)
          if (n.level > L) ids.insert(n.id);
        if (!ids.empty()) {
          // Look at each block with the resolution of its children.
          std::vector<Key> cand;
          std::vector<std::array<int, 3>> corners;
          for (const Key& k : at)
            if (!todo.count(k)) {
              cand.push_back(k);
              corners.push_back({k[1] * 2 * kB, k[2] * 2 * kB, k[3] * 2 * kB});
            }
          const std::vector<CellId> g = eval_geometry(L + 1, corners, 2 * kB);
          const std::size_t per = std::size_t(2 * kB) * (2 * kB) * (D == 3 ? 2 * kB : 1);
          for (std::size_t b = 0; b < cand.size(); ++b)
            for (std::size_t c = 0; c < per; ++c)
              if (ids.count(g[b * per + c])) {  // ids: only those wanted finer than L
                todo.insert(cand[b]);
                break;
              }
        }
        for (const Key& k : todo) split(k);
        changed = changed || !todo.empty();
      }
      // 2:1 balance.
      bool unbalanced = true;
      while (unbalanced) {
        std::set<Key> todo;
        for (const Key& k : leaves) {
          const int L = k[0];
          if (L < 2) continue;
          const std::array<int, 3> n = {nb_[0] << L, nb_[1] << L, nb_[2] << L};
          for (int dz = (D == 3 ? -1 : 0); dz <= (D == 3 ? 1 : 0); ++dz)
            for (int dy = -1; dy <= 1; ++dy)
              for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                const std::array<int, 3> c = {(k[1] + dx + n[0]) % n[0], (k[2] + dy + n[1]) % n[1],
                                              (k[3] + dz + n[2]) % n[2]};
                for (int Lc = L - 1; Lc >= 0; --Lc) {
                  const int s = L - Lc;
                  const Key cover = {Lc, c[0] >> s, c[1] >> s, c[2] >> s};
                  if (leaves.count(cover)) {
                    if (Lc < L - 1) todo.insert(cover);
                    break;
                  }
                }
              }
        }
        for (const Key& k : todo) split(k);
        unbalanced = !todo.empty();
        changed = changed || unbalanced;
      }
    }
    for (const Key& k : leaves)
      if (k[0] >= kMaxLevels)
        throw std::runtime_error("lattiflow: refinement exceeds the maximum level");
    return leaves;
  }

  void create_levels(const std::set<Key>& leaves) {
    int nlev = 0;
    for (const Key& k : leaves) nlev = std::max(nlev, k[0] + 1);
    levels_.assign(nlev, Level{});
    std::map<Key, int> index;
    for (const Key& k : leaves) {
      Level& l = levels_[k[0]];
      index[k] = l.nblocks++;
      l.coords.push_back({k[1], k[2], k[3]});
    }

    std::size_t need = memory_bytes(), avail = free_device_bytes<Exec>();
    if (need > avail)
      throw std::runtime_error("lattiflow: the refined grid needs " +
                               std::to_string(need / 1073741824.0) + " GiB but only " +
                               std::to_string(avail / 1073741824.0) + " GiB is free on " +
                               Exec::name());

    // Geometry of the interior cells, then halo cell ids and halo tables.
    std::vector<std::vector<CellId>> flags(nlev);
    std::vector<std::vector<HaloEntry>> halos(nlev);
    // Moment records per level: (cell, block) -> record index.
    std::vector<std::map<std::pair<int, int>, int>> mom_index(nlev);
    std::vector<std::vector<int>> mom_cells(nlev);  // cell, block, cell, block, ...
    const auto record = [&](int level, int cell, int block) {
      auto [it, added] = mom_index[level].try_emplace({cell, block}, int(mom_index[level].size()));
      if (added) {
        mom_cells[level].push_back(cell);
        mom_cells[level].push_back(block);
      }
      return it->second;
    };
    const auto local = [](const std::array<int, 3>& c) {
      return Shape::index(c[0] % kB, c[1] % kB, D == 3 ? c[2] % kB : 0);
    };
    const auto blk = [](int level, const std::array<int, 3>& c) {
      return Key{level, c[0] / kB, c[1] / kB, D == 3 ? c[2] / kB : 0};
    };
    // Interpolation stencils of coarse records (see HaloFill): for each face
    // neighbour of the coarse cell, its own record or the records of the 2^dim
    // fine cells covering it.
    std::vector<std::map<int, std::array<int, kStencil>>> stencils(nlev);
    const auto make_stencil = [&](int Lc, int rec, const std::array<int, 3>& gc) {
      if (stencils[Lc].count(rec)) return;
      std::array<int, kStencil> s{};
      const auto nc = grid(Lc);
      for (int d = 0; d < D; ++d)
        for (int side = 0; side < 2; ++side) {
          std::array<int, 3> nb = gc;
          nb[d] = (nb[d] + (side ? 1 : -1) + nc[d]) % nc[d];
          int* t = &s[(2 * d + side) * 9];
          if (auto it = index.find(blk(Lc, nb)); it != index.end()) {
            const int cell = local(nb);
            if (flags[Lc][std::size_t(it->second) * Shape::cells + cell] == kFluid) {
              t[0] = 1;
              t[1] = record(Lc, cell, it->second);
            }
          } else if (auto jt = index.find(blk(Lc + 1, {2 * nb[0], 2 * nb[1], 2 * nb[2]}));
                     jt != index.end()) {
            const int c0 = local({2 * nb[0], 2 * nb[1], D == 3 ? 2 * nb[2] : 0});
            bool fluid = true;
            for (int c = 0; c < (1 << D); ++c) {
              const int off = (c & 1) + ((c >> 1) & 1) * kP + ((c >> 2) & 1) * kP * kP;
              fluid = fluid &&
                      flags[Lc + 1][std::size_t(jt->second) * Shape::cells + c0 + off] == kFluid;
              t[1 + c] = record(Lc + 1, c0 + off, jt->second);
            }
            t[0] = fluid ? 2 : 0;
          }
        }
      stencils[Lc][rec] = s;
    };
    for (int L = 0; L < nlev; ++L) {
      Level& l = levels_[L];
      std::vector<std::array<int, 3>> corners;
      for (const auto& c : l.coords) corners.push_back({c[0] * kB, c[1] * kB, c[2] * kB});
      const std::vector<CellId> g = eval_geometry(L, corners, kB);
      flags[L].assign(std::size_t(Shape::cells) * l.nblocks, kFluid);
      std::size_t k = 0;
      for (int b = 0; b < l.nblocks; ++b)
        for (int z = 0; z < (D == 3 ? kB : 1); ++z)
          for (int y = 0; y < kB; ++y)
            for (int x = 0; x < kB; ++x, ++k) {
              flags[L][std::size_t(b) * Shape::cells + Shape::index(x, y, z)] = g[k];
              if (!is_boundary(g[k])) ++l.fluid;
            }
    }
    for (int L = 0; L < nlev; ++L) {
      const Level& l = levels_[L];
      const std::array<int, 3> n = grid(L);
      const int zlo = D == 3 ? -1 : 0, zhi = D == 3 ? kB : 0;
      for (int b = 0; b < l.nblocks; ++b)
        for (int hz = zlo; hz <= zhi; ++hz)
          for (int hy = -1; hy <= kB; ++hy)
            for (int hx = -1; hx <= kB; ++hx) {
              const bool interior =
                  hx >= 0 && hx < kB && hy >= 0 && hy < kB && (D == 2 || (hz >= 0 && hz < kB));
              if (interior) continue;
              std::array<int, 3> g = {l.coords[b][0] * kB + hx, l.coords[b][1] * kB + hy,
                                      D == 3 ? l.coords[b][2] * kB + hz : 0};
              for (int d = 0; d < 3; ++d) g[d] = (g[d] + n[d]) % n[d];
              HaloEntry e{Shape::index(hx, hy, hz), b, kHaloCopy, 0, 0, 0, {0, 0, 0, 0, 0, 0, 0, 0}};
              CellId id;
              if (auto it = index.find(blk(L, g)); it != index.end()) {
                e.src_cell = local(g);
                e.src_block = it->second;
                id = flags[L][std::size_t(e.src_block) * Shape::cells + e.src_cell];
              } else if (auto ic = L > 0 ? index.find(blk(L - 1, {g[0] >> 1, g[1] >> 1, g[2] >> 1}))
                                         : index.end();
                         ic != index.end()) {
                const std::array<int, 3> gc = {g[0] >> 1, g[1] >> 1, g[2] >> 1};
                e.kind = kHaloFromCoarse;
                e.src_cell = local(gc);
                e.src_block = ic->second;
                id = flags[L - 1][std::size_t(e.src_block) * Shape::cells + e.src_cell];
                e.m[0] = record(L - 1, e.src_cell, e.src_block);
                for (int d = 0; d < D; ++d) e.sub |= (g[d] & 1) << d;  // side of the coarse centre
                make_stencil(L - 1, e.m[0], gc);
              } else if (auto jf = index.find(blk(L + 1, {2 * g[0], 2 * g[1], 2 * g[2]}));
                         jf != index.end()) {
                const std::array<int, 3> gf = {2 * g[0], 2 * g[1], D == 3 ? 2 * g[2] : 0};
                e.kind = kHaloFromFine;
                e.src_cell = local(gf);
                e.src_block = jf->second;
                const CellId* f = &flags[L + 1][std::size_t(e.src_block) * Shape::cells];
                id = f[e.src_cell];
                for (int c = 0; c < (1 << D); ++c) {
                  const int off = (c & 1) + ((c >> 1) & 1) * kP + ((c >> 2) & 1) * kP * kP;
                  e.m[c] = record(L + 1, e.src_cell + off, e.src_block);
                  if (f[e.src_cell + off] != id)
                    throw std::runtime_error(
                        "lattiflow: a boundary crosses a refinement interface near level-0 point (" +
                        std::to_string(g[0] >> L) + ", " + std::to_string(g[1] >> L) +
                        "): the fine cells under one coarse cell have different ids. Refine "
                        "around that boundary (Refinement::near) or move the refinement box.");
                }
              } else {
                throw std::logic_error("lattiflow: internal error, unbalanced refinement");
              }
              flags[L][std::size_t(b) * Shape::cells + e.dst_cell] = id;
              if (e.kind != kHaloCopy && id >= kFirstPorousId)
                throw std::runtime_error(
                    "lattiflow: porous zone " + std::to_string(int(id)) +
                    " touches a refinement interface near level-0 point (" +
                    std::to_string(g[0] >> L) + ", " + std::to_string(g[1] >> L) +
                    "); keep each porous zone inside one level (adjust the refinement boxes)");
              if (e.kind != kHaloCopy) halos[L].push_back(e);  // copies are read in place
            }
    }
    // Same-level neighbour blocks (periodic wrap), read in place by the kernels.
    std::vector<std::vector<int>> nbrs(nlev);
    for (int L = 0; L < nlev; ++L) {
      const Level& l = levels_[L];
      const std::array<int, 3> nbl = {nb_[0] << L, nb_[1] << L, nb_[2] << L};
      nbrs[L].assign(std::size_t(27) * l.nblocks, -1);
      for (int b = 0; b < l.nblocks; ++b)
        for (int dz = (D == 3 ? -1 : 0); dz <= (D == 3 ? 1 : 0); ++dz)
          for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
              const Key k{L, (l.coords[b][0] + dx + nbl[0]) % nbl[0],
                          (l.coords[b][1] + dy + nbl[1]) % nbl[1],
                          D == 3 ? (l.coords[b][2] + dz + nbl[2]) % nbl[2] : 0};
              if (auto it = index.find(k); it != index.end())
                nbrs[L][std::size_t(b) * 27 + (dx + 1) + 3 * (dy + 1) + 9 * (dz + 1)] =
                    it->second;
            }
    }

    has_boundaries_ = false;
    for (int L = 0; L < nlev; ++L) {
      Level& l = levels_[L];
      for (CellId id : flags[L]) has_boundaries_ = has_boundaries_ || id != kFluid;
      const auto alloc = [&](const char* label) {
        return FView(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)),
                     Shape::cells, S::Q, l.nblocks);
      };
      try {
        l.cur = alloc("lattiflow::refined_g");
        l.old = alloc("lattiflow::refined_g_old");
      } catch (const std::exception& e) {
        throw std::runtime_error(std::string("lattiflow: could not allocate the refined grid: ") +
                                 e.what());
      }
      l.flags = FlagView("lattiflow::refined_ids", Shape::cells, l.nblocks);
      Kokkos::View<CellId**, Kokkos::LayoutLeft, Kokkos::HostSpace,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>
          hf(flags[L].data(), Shape::cells, l.nblocks);
      Kokkos::deep_copy(l.flags, hf);
      l.nbr = NbrView("lattiflow::neighbours", 27, l.nblocks);
      Kokkos::View<int**, Kokkos::LayoutLeft, Kokkos::HostSpace,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>
          hn(nbrs[L].data(), 27, l.nblocks);
      Kokkos::deep_copy(l.nbr, hn);
      l.halo = HaloView("lattiflow::halo", halos[L].size());
      Kokkos::View<HaloEntry*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hh(
          halos[L].data(), halos[L].size());
      Kokkos::deep_copy(l.halo, hh);
      const int nm = int(mom_cells[L].size() / 2);
      l.mom_cells = CellList("lattiflow::moment_cells", nm, 2);
      auto hc = Kokkos::create_mirror_view(l.mom_cells);
      for (int k = 0; k < nm; ++k) {
        hc(k, 0) = mom_cells[L][2 * k];
        hc(k, 1) = mom_cells[L][2 * k + 1];
      }
      Kokkos::deep_copy(l.mom_cells, hc);
      l.stencil = CellList("lattiflow::stencils", nm, kStencil);  // zero = no neighbour data
      auto hs = Kokkos::create_mirror_view(l.stencil);
      for (const auto& [rec, s] : stencils[L])
        for (int j = 0; j < kStencil; ++j) hs(rec, j) = s[j];
      Kokkos::deep_copy(l.stencil, hs);
      l.mom_old = MView("lattiflow::moments_old", nm, kRecord<D>);
      l.mom_new = MView("lattiflow::moments_new", nm, kRecord<D>);
      l.omega = Real(1.0 / tau(L));
    }
  }

  // Moments of level L's interface cells, pulled from `g` and the scalars'
  // h_in (post-collision at the previous time) into mom_new; the previous
  // mom_new becomes mom_old.
  void store_moments(int L, const FView& g, const ScalarsT& sc) {
    Level& l = levels_[L];
    std::swap(l.mom_old, l.mom_new);
    if (l.mom_cells.extent(0) == 0) return;
    Kokkos::parallel_for(
        "lattiflow::store_moments", Kokkos::RangePolicy<Exec>(0, l.mom_cells.extent(0)),
        StoreMoments<S, Real, FView, FlagView, TableView, MView, CellList, NbrView, ScalarsT, B>{
            g, l.flags, table_, l.mom_cells, l.mom_new, l.nbr, sc});
  }

  // ---- time stepping -----------------------------------------------------
  template <bool General, bool Scalars>
  void step_level(int L, Real w) {
    Level& l = levels_[L];
    const bool coarser = L > 0, finer = L + 1 < num_levels();
    using Fill = HaloFill<S, Real, FView, MView, HaloView, CellList>;
    if (l.halo.extent(0) > 0) {
      Fill fill;
      fill.entries = l.halo;
      fill.dst = l.cur;
      if (coarser) {
        fill.coarse_old = levels_[L - 1].mom_old;
        fill.coarse_new = levels_[L - 1].mom_new;
        fill.stencil = levels_[L - 1].stencil;
      }
      fill.own = l.mom_new;
      if (finer) fill.fine = levels_[L + 1].mom_new;
      fill.w = w;
      fill.omega = l.omega;
      fill.scale_c = Real(coarser ? tau(L) / (2.0 * tau(L - 1)) : 1.0);
      fill.scale_f = Real(finer ? 2.0 * tau(L) / tau(L + 1) : 1.0);
      fill.lev = Real(std::ldexp(1.0, -L));
      fill.lev_c = Real(std::ldexp(1.0, -(L - 1)));
      fill.lev_f = Real(std::ldexp(1.0, -(L + 1)));
      fill.buoy = buoyancy();
      fill.nsc = int(l.sc.size());
      for (int s = 0; s < fill.nsc; ++s) {
        fill.hdst[s] = l.sc[s].h;
        fill.omega_s[s] = Real(1.0 / tau_s(s, L));
        fill.scale_sc[s] = Real(coarser ? tau_s(s, L) / (2.0 * tau_s(s, L - 1)) : 1.0);
        fill.scale_sf[s] = Real(finer ? 2.0 * tau_s(s, L) / tau_s(s, L + 1) : 1.0);
        fill.c_ref[s] = Real(scalars_[s].c_ref);
      }
      Kokkos::parallel_for("lattiflow::halo_fill", Kokkos::RangePolicy<Exec>(0, l.halo.extent(0)),
                           fill);
    }
    const Real scale = Real(std::ldexp(1.0, -L));  // force in level lattice units
    Kokkos::parallel_for(
        "lattiflow::block_stream_collide", Policy(0, Shape::interior * l.nblocks),
        BlockStreamCollide<S, Real, FView, FlagView, TableView, NbrView, ScalarsT, B, General,
                           Scalars>{l.cur, l.old, l.flags, table_, l.nbr, scalars_for(L, true),
                                    l.omega, Real(force_[0]) * scale, Real(force_[1]) * scale,
                                    Real(force_[2]) * scale, scale});
    std::swap(l.cur, l.old);
    for (auto& s : l.sc) std::swap(s.h, s.h_old);
    store_moments(L, l.old, scalars_for(L, false));
    if (finer) {
      step_level<General, Scalars>(L + 1, Real(0));
      step_level<General, Scalars>(L + 1, Real(0.5));
    }
  }

  // ---- output ----------------------------------------------------------------
  // Calls fn(block, interior cell, output index, weight) for every pair of a
  // level-L cell and a cell of the uniform level-M grid it overlaps; weight is
  // the fraction of the output cell it covers.
  template <class Fn>
  void for_each_sample(int L, int M, Fn&& fn) const {
    const auto n = grid(M);
    const Level& l = levels_[L];
    for (int b = 0; b < l.nblocks; ++b)
      for (int r = 0; r < Shape::interior; ++r) {
        int x, y, z;
        Shape::coords(r, x, y, z);
        const std::array<int, 3> g = {l.coords[b][0] * kB + x, l.coords[b][1] * kB + y,
                                      l.coords[b][2] * kB + z};
        if (L >= M) {
          const int s = L - M;
          const std::size_t o =
              (std::size_t(g[0] >> s) * n[1] + (g[1] >> s)) * n[2] + (D == 3 ? g[2] >> s : 0);
          fn(b, r, o, std::ldexp(1.0, -D * s));
        } else {
          const int s = M - L, m = 1 << s;
          for (int k = 0; k < (D == 3 ? m : 1); ++k)
            for (int j = 0; j < m; ++j)
              for (int i = 0; i < m; ++i) {
                const std::size_t o = (std::size_t((g[0] << s) + i) * n[1] + ((g[1] << s) + j)) *
                                          n[2] +
                                      (D == 3 ? (g[2] << s) + k : 0);
                fn(b, r, o, 1.0);
              }
        }
      }
  }

 public:  // (CUDA device lambdas may not live in private member functions)
  using HostValues = Kokkos::View<double***, Kokkos::LayoutRight, Kokkos::HostSpace>;

  // A field resampled on the uniform level-M grid: what = 0 density,
  // 1 velocity (dim components), 2 + s scalar s.
  std::vector<double> sample(int M, int what) const {
    require_built(what == 0 ? "density" : what == 1 ? "velocity" : "scalar");
    const auto n = grid(M);
    const std::size_t N = std::size_t(n[0]) * n[1] * n[2];
    const int nc = what == 1 ? D : 1;
    std::vector<double> out(N * nc, 0.0);
    for (int L = 0; L < num_levels(); ++L) {
      const auto hd = block_values(L, what);
      for_each_sample(L, M, [&](int b, int r, std::size_t o, double wgt) {
        for (int c = 0; c < nc; ++c) out[c * N + o] += wgt * hd(b, r, c);
      });
    }
    return out;
  }

  LevelBox level_box(int L) const override {
    require_built("level_box");
    if (L < 0 || L >= num_levels())
      throw std::out_of_range("lattiflow::level_box: level " + std::to_string(L) + " out of range");
    const Level& l = levels_[L];
    LevelBox box;
    std::array<int, 3> hi{0, 0, 0};
    box.lo = {INT_MAX, INT_MAX, D == 3 ? INT_MAX : 0};
    for (const auto& c : l.coords)
      for (int d = 0; d < D; ++d) {
        box.lo[d] = std::min(box.lo[d], c[d] * kB);
        hi[d] = std::max(hi[d], (c[d] + 1) * kB);
      }
    for (int d = 0; d < 3; ++d) box.n[d] = d < D ? hi[d] - box.lo[d] : 1;
    box.owned.assign(std::size_t(box.n[0]) * box.n[1] * box.n[2], 0);
    for_each_box_cell(L, box, [&](int, int, std::size_t o) { box.owned[o] = 1; });
    return box;
  }

  std::vector<double> level_values(int L, int field) const override {
    if (field >= kScalar) info(field - kScalar, "level_values");
    const LevelBox box = level_box(L);
    const std::size_t N = box.owned.size();
    const int nc = field == kVelocity ? D : 1;
    std::vector<double> out(N * nc, 0.0);
    const auto hd = block_values(L, field);
    for_each_box_cell(L, box, [&](int b, int r, std::size_t o) {
      for (int c = 0; c < nc; ++c) out[c * N + o] = hd(b, r, c);
    });
    return out;
  }

  // Values of the interior cells of every block of level L on the host:
  // (block, cell, component); what = -1 cell id, 0 density, 1 velocity,
  // 2 + s scalar s.
  HostValues block_values(int L, int what) const {
    {
      const Level& l = levels_[L];
      Kokkos::View<double***, Kokkos::LayoutRight, DeviceT> d("lattiflow::refined_sample",
                                                              l.nblocks, Shape::interior, 3);
      const FView g = l.cur;
      const FlagView f = l.flags;
      const TableView t = table_;
      const ScalarsT sc = scalars_for(L, true);  // forces include buoyancy
      const Real scale = Real(std::ldexp(1.0, -L));
      const Real fx = Real(force_[0]) * scale, fy = Real(force_[1]) * scale,
                 fz = Real(force_[2]) * scale;
      const int s = what - 2;
      const double nu = (tau(L) - 0.5) / 3.0, lv = std::ldexp(1.0, -L);
      const FView h = s >= 0 ? l.sc[s].h : FView();
      const double c_ref = s >= 0 ? scalars_[s].c_ref : 0.0;
      Kokkos::parallel_for(
          "lattiflow::refined_sample", Policy(0, Shape::interior * l.nblocks),
          KOKKOS_LAMBDA(const index_t idx) {
            const int b = idx / Shape::interior, r = idx - b * Shape::interior;
            int x, y, z;
            Shape::coords(r, x, y, z);
            const int p = Shape::index(x, y, z);
            const CellId id = f(p, b);
            if (what == -1) {
              d(b, r, 0) = id;
              return;
            }
            if (what >= 2) {  // scalar: boundary cells report their value
              double c = c_ref;
              if (is_boundary(id))
                c = t(id).scalar_value[s];
              else
                for (int i = 0; i < SS::Q; ++i) c += double(h(p, i, b));
              d(b, r, 0) = c;
              return;
            }
            if (is_boundary(id)) {
              const auto e = t(id);
              d(b, r, 0) = what == 0 ? double(e.rho) : double(e.ux);
              d(b, r, 1) = e.uy;
              d(b, r, 2) = e.uz;
              return;
            }
            double drho = 0, jx = 0, jy = 0, jz = 0;
            for (int i = 0; i < S::Q; ++i) {
              const double gi = g(p, i, b);
              drho += gi;
              jx += gi * S::cx(i);
              jy += gi * S::cy(i);
              jz += gi * S::cz(i);
            }
            const double rho = 1.0 + drho;
            if (what == 0) {
              d(b, r, 0) = rho;
              return;
            }
            double F[3] = {fx, fy, fz};
            if (sc.n_buoyant > 0) {
              for (int a = 0; a < 3; ++a) F[a] = sc.buoy.f0[a];
              for (int k = 0; k < sc.n_buoyant; ++k)
                for (int a = 0; a < 3; ++a) F[a] += double(sc.buoy.b[k][a]) * sc.c[k](p, b);
            }
            if (id >= kFirstPorousId) {  // superficial (Darcy) velocity
              const auto e = t(id);
              const double j[3] = {jx, jy, jz};
              double uu[3], Ft[3];
              porous_flow(rho, j, F, double(e.porosity), nu * double(e.inv_k) * lv * lv,
                          double(e.fe) * lv, uu, Ft);
              for (int a = 0; a < 3; ++a) d(b, r, a) = uu[a];
              return;
            }
            d(b, r, 0) = (jx + 0.5 * F[0]) / rho;
            d(b, r, 1) = (jy + 0.5 * F[1]) / rho;
            d(b, r, 2) = (jz + 0.5 * F[2]) / rho;
          });
      return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d);
    }
  }

  // Calls fn(block, interior cell, index in the box) for every cell of level L.
  template <class Fn>
  void for_each_box_cell(int L, const LevelBox& box, Fn&& fn) const {
    const Level& l = levels_[L];
    for (int b = 0; b < l.nblocks; ++b)
      for (int r = 0; r < Shape::interior; ++r) {
        int x, y, z;
        Shape::coords(r, x, y, z);
        const int g[3] = {l.coords[b][0] * kB + x - box.lo[0], l.coords[b][1] * kB + y - box.lo[1],
                          D == 3 ? l.coords[b][2] * kB + z - box.lo[2] : 0};
        fn(b, r, (std::size_t(g[0]) * box.n[1] + g[1]) * box.n[2] + g[2]);
      }
  }

  // Set scalar s of level L to equilibrium with the flow's mass flux, for C
  // given per padded cell (vals) or uniformly; both buffers and the stored C.
  void fill_scalar(int L, int s, const CView& vals, double uniform) {
    const Level& l = levels_[L];
    const FView g = l.cur, h = l.sc[s].h, h2 = l.sc[s].h_old;
    const CView c = l.sc[s].c;
    const bool per_cell = vals.data() != nullptr;
    const double c_ref = scalars_[s].c_ref, scale = std::ldexp(1.0, -L);
    const double fx = force_[0] * scale, fy = force_[1] * scale, fz = force_[2] * scale;
    Kokkos::parallel_for(
        "lattiflow::refined_fill_scalar", Policy(0, Shape::cells * l.nblocks),
        KOKKOS_LAMBDA(const index_t idx) {
          const int b = idx / Shape::cells, p = idx - b * Shape::cells;
          double jx = 0, jy = 0, jz = 0;
          for (int i = 0; i < S::Q; ++i) {
            const double gi = g(p, i, b);
            jx += gi * S::cx(i);
            jy += gi * S::cy(i);
            jz += gi * S::cz(i);
          }
          const double ru[3] = {jx + 0.5 * fx, jy + 0.5 * fy, jz + 0.5 * fz};  // rho u
          const double cv = per_cell ? double(vals(p, b)) : uniform;
          c(p, b) = Real(cv);
          for (int i = 0; i < SS::Q; ++i) {
            const double cu = SS::cx(i) * ru[0] + SS::cy(i) * ru[1] + SS::cz(i) * ru[2];
            const Real v = Real(SS::w(i) * ((cv - c_ref) + cv * cu / SS::cs2));
            h(p, i, b) = v;
            h2(p, i, b) = v;
          }
        });
    Kokkos::fence();
  }

 private:
  Config cfg_;
  std::array<int, 3> nb_{};  // level-0 blocks per direction
  TableView table_;
  typename TableView::host_mirror_type table_host_;
  int next_id_ = 1;
  int next_porous_ = kFirstPorousId;
  GeometryFn geometry_;
  std::vector<Level> levels_;
  bool has_boundaries_ = false;
  std::array<double, 3> force_{0.0, 0.0, 0.0};
  std::array<double, 3> gravity_{0.0, 0.0, 0.0};
  std::vector<ScalarInfo> scalars_;
  long long time_step_ = 0;
  double last_seconds_ = 0.0, last_mlups_ = 0.0;
};

// Factory for one lattice: picks the precision, device and block size.
// Instantiated once per lattice in src/refined_<lattice>.cpp.
template <class Stencil, class Real, int B>
std::unique_ptr<RefinedSolver> make_refined_for(const Config& cfg, Device device) {
  if (device == Device::GPU) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    return std::make_unique<RefinedKokkosSolver<Stencil, Kokkos::DefaultExecutionSpace, Real, B>>(
        cfg, Device::GPU);
#else
    throw std::runtime_error("lattiflow: device=GPU requested but no GPU backend was compiled in");
#endif
  }
  return std::make_unique<RefinedKokkosSolver<Stencil, Kokkos::DefaultHostExecutionSpace, Real, B>>(
      cfg, Device::CPU);
}

template <class Stencil>
std::unique_ptr<RefinedSolver> make_refined(const Config& cfg, Device device, int block_size) {
  const bool single = cfg.precision == Precision::Single;
  switch (block_size) {
    case 16:
      return single ? make_refined_for<Stencil, float, 16>(cfg, device)
                    : make_refined_for<Stencil, double, 16>(cfg, device);
    case 32:
      return single ? make_refined_for<Stencil, float, 32>(cfg, device)
                    : make_refined_for<Stencil, double, 32>(cfg, device);
    case 64:
      return single ? make_refined_for<Stencil, float, 64>(cfg, device)
                    : make_refined_for<Stencil, double, 64>(cfg, device);
  }
  throw std::invalid_argument("lattiflow: block_size must be 16, 32 or 64 (got " +
                              std::to_string(block_size) + ")");
}

}  // namespace lattiflow::detail

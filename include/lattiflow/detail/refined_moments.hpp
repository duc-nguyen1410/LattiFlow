// Moment records: what crosses a level interface of the refined solver
// (docs/algorithms/level_coupling.md).
//
//   raw_moments .. rho, j, second and third moments of one cell's populations
//   kRecord ...... record layout: flow moments + per scalar (C, J)
//   Buoyancy ..... body force of a level from a record (or a cell's C)
//   StoreMoments . kernel: records of the cells that feed another level
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/refined_blocks.hpp"
#include "lattiflow/detail/time_step.hpp"

namespace lattiflow::detail {

// Pre-collision moments stored for the cells that feed another level:
//   2D: rho, jx, jy, Sxx, Syy, Sxy, Sxyy, Sxxy
//   3D: rho, jx, jy, jz, Sxx, Syy, Szz, Sxy, Sxz, Syz,
//       Sxyy, Sxzz, Syxx, Syzz, Szxx, Szyy, Sxyz
// with S_ab = sum_i c_ia c_ib f_i and S_abb = sum_i c_ia c_ib^2 f_i. All linear
// in f, so they can be averaged and interpolated. The third-order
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

// Moment record layout: the flow's kMoments<dim> values, then per scalar s
// (up to kMaxScalars): C and the flux J = sum_i c_i h_i (dim values).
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
  // Force from a moment record (scalar values inside it).
  template <int Dim>
  KOKKOS_FORCEINLINE_FUNCTION void from_record(const Real* m, Real scale, Real* F) const {
    for (int a = 0; a < 3; ++a) F[a] = f0[a];
    for (int s = 0; s < n; ++s) {
      const Real c = m[kMoments<Dim> + s * kScalarMoments<Dim>];
      for (int a = 0; a < 3; ++a) F[a] += b[s][a] * c;
    }
    for (int a = 0; a < 3; ++a) F[a] *= scale;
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
  Real omega = 1, lev = 1;  // this level's 1 / tau and 2^-L (slip walls)
  FView bc_u = {};           // inlet profile velocities, as in BlockStreamCollide
  int only = -1;             // >= 0: write the record of this scalar alone (set_scalar)

  KOKKOS_FUNCTION void operator()(const int k) const {
    const int p = cells(k, 0), b = cells(k, 1);
    // padded index -> interior coordinates
    const int x = p % kP - 1, y = (p / kP) % kP - 1, z = S::dim == 3 ? p / (kP * kP) - 1 : 0;
    if (only >= 0) {
      Real kk[SS::Q], J[3] = {0, 0, 0}, c = 0;
      if (!is_boundary(flags(p, b))) {
        c = pull_scalar<SS, B, Real>(sc.h_in[only], flags, table, nbr, only, x, y, z, b, kk);
        for (int i = 0; i < SS::Q; ++i) {
          J[0] += kk[i] * Real(SS::cx(i));
          J[1] += kk[i] * Real(SS::cy(i));
          J[2] += kk[i] * Real(SS::cz(i));
        }
      }
      out(k, K + only * KS) = c;
      for (int a = 0; a < S::dim; ++a) out(k, K + only * KS + 1 + a) = J[a];
      return;
    }
    Real m[K];
    if (is_boundary(flags(p, b))) {  // rest state (rho = 1, u = 0), never read as fluid
      Real rest[S::Q];
      for (int i = 0; i < S::Q; ++i) rest[i] = Real(S::w(i));
      raw_moments<S, Real>(rest, m);
      for (int j = 0; j < K; ++j) out(k, j) = m[j];
      for (int j = K; j < K + sc.n * KS; ++j) out(k, j) = 0;
      return;
    }
    Real gp[S::Q];
    pull_cell<S, Real, true>(
        table, [&](int i) { return flags(p + Shape::up(S::cx(i), S::cy(i), S::cz(i)), b); },
        [&](int i) { return Real(read_up<S, B>(g, nbr, x, y, z, b, i)); },
        [&](int i) { return Real(g(p, i, b)); }, gp, NoLinks{}, NoGhost{},
        make_bc_extra<Real>(
            [&](int k, int j) { return Real(read_at<S, B>(g, nbr, x, y, z, b, k, j)); },
            [&](int i, Real* u) {
              const int q = p + Shape::up(S::cx(i), S::cy(i), S::cz(i));
              for (int a = 0; a < 3; ++a) u[a] = a < S::dim ? Real(bc_u(q, a, b)) : Real(0);
            },
            Real(1) / omega - Real(0.5), lev));
    raw_moments<S, Real>(gp, m);
    for (int j = 0; j < K; ++j) out(k, j) = m[j];
    for (int s = 0; s < sc.n; ++s) {
      Real kk[SS::Q];
      const Real c = pull_scalar<SS, B, Real>(sc.h_in[s], flags, table, nbr, s, x, y, z, b, kk);
      Real J[3] = {0, 0, 0};
      for (int i = 0; i < SS::Q; ++i) {
        J[0] += kk[i] * Real(SS::cx(i));
        J[1] += kk[i] * Real(SS::cy(i));
        J[2] += kk[i] * Real(SS::cz(i));
      }
      out(k, K + s * KS) = c;
      for (int a = 0; a < S::dim; ++a) out(k, K + s * KS + 1 + a) = J[a];
    }
  }
};

}  // namespace lattiflow::detail

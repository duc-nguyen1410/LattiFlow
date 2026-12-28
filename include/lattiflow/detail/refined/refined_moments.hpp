// Moment records: what crosses a level interface of the refined solver
// (docs/algorithms/level_coupling.md).
//
//   raw_moments .. rho, j, second and third moments of one cell's populations
//   kRecord ...... record layout: flow moments + per scalar (C, J)
//   Buoyancy ..... body force of a level from a record (or a cell's C)
//   BlockSources . sponge layer and scalar source terms of one level
//   StoreMoments . kernel: records of the cells that feed another level
#pragma once

#include <Kokkos_Core.hpp>

#include <type_traits>

#include "lattiflow/detail/refined/refined_blocks.hpp"
#include "lattiflow/detail/refined/refined_links.hpp"
#include "lattiflow/detail/cell/cell_values.hpp"
#include "lattiflow/detail/cell/flow_cell.hpp"
#include "lattiflow/detail/cell/step_cells.hpp"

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
    const int cx = S::cx(i), cy = S::cy(i), cz = S::cz(i);
    m[0] += g[i];
    add_c(m[1], cx, g[i]);
    add_c(m[2], cy, g[i]);
    if constexpr (S::dim == 2) {
      add_c(m[3], cx * cx, g[i]);
      add_c(m[4], cy * cy, g[i]);
      add_c(m[5], cx * cy, g[i]);
      add_c(m[6], cx * cy * cy, g[i]);
      add_c(m[7], cx * cx * cy, g[i]);
    } else {
      add_c(m[3], cz, g[i]);
      add_c(m[4], cx * cx, g[i]);
      add_c(m[5], cy * cy, g[i]);
      add_c(m[6], cz * cz, g[i]);
      add_c(m[7], cx * cy, g[i]);
      add_c(m[8], cx * cz, g[i]);
      add_c(m[9], cy * cz, g[i]);
      add_c(m[10], cx * cy * cy, g[i]);
      add_c(m[11], cx * cz * cz, g[i]);
      add_c(m[12], cy * cx * cx, g[i]);
      add_c(m[13], cy * cz * cz, g[i]);
      add_c(m[14], cz * cx * cx, g[i]);
      add_c(m[15], cz * cy * cy, g[i]);
      add_c(m[16], cx * cy * cz, g[i]);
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

// Sponge layer and scalar source terms of one level (set_sponge,
// set_scalar_source): the regular solver's structs (forcing.hpp, scalar.hpp)
// on per-cell fields of the level, (padded cell, block). Their (x, y, z) is
// (padded cell, block, 0) here. The rates are those of the level: the level-0
// values times 2^-L, like the body force (a level-L step is 2^-L level-0 steps).
template <class CView>
struct BlockField {
  CView v;
  KOKKOS_FORCEINLINE_FUNCTION auto data() const { return v.data(); }
  KOKKOS_FORCEINLINE_FUNCTION decltype(auto) operator()(int p, int b, int) const { return v(p, b); }
};
struct NoReactions {
  static constexpr bool kOn = false;
};
struct NoBlockSources {  // the kernels without a sponge and without sources
  static constexpr bool planes = false;
  static constexpr bool kReact = false;
};
// Planes: the kernels of an ocean surface layer, compiled apart from the others, which stay
// the same code. They have the stress of a free-slip face (stress_term in boundary.hpp) and
// the rotation that differs from plane to plane of z (set_rotation_profile), as ForcingRot
// (forcing.hpp): rot[0] is the rate r of the cell's plane, the largest |component| of Omega on
// this level, rot[1..3] the direction Omega / r. With the rate s of the sponge the cell has
// sig = max(s, r) and the matrix of drag_matrix() with the factors s / sig and Omega / sig;
// the target of the sponge is then the velocity ut' at which the two forces cancel (the solver
// stores it in sponge.utf).
// React: the reactions of the scalars (BlockReactions in refined_formula.hpp), in kernels of their own;
// those have the terms of Planes too.
template <class Real, class CView, bool Planes = false, class React = NoReactions>
struct BlockSources {
  static constexpr bool planes = Planes;
  static constexpr bool kReact = React::kOn;
  Forcing<Real, BlockField<CView>> sponge;        // sponge, sig, ut, utf (the force part unused)
  ScalarSources<Real, BlockField<CView>> scalar;  // rate, g, q, sig, targets
  // The sponge at padded cell p of block b, for flow_cell().
  KOKKOS_FORCEINLINE_FUNCTION SpongeCell<Real> cell(int p, int b) const {
    SpongeCell<Real> c;
    c.sig = sponge.template sigma<Real>(p, b, 0);
    for (int a = 0; a < 6; ++a) c.w[a] = sponge.w[a];
    sponge.target(p, b, 0, c.ut);
    if constexpr (Planes) add_rotation(p, b, c);
    return c;
  }
  CView rot[4];  // empty: no rotation per plane
  // Where HaloFill writes the value of a scalar in the halo cells that face another level, for a force
  // that reads it there (refined_formula.hpp), or empty.
  CView keep[kMaxScalars];
  React react;
  KOKKOS_FORCEINLINE_FUNCTION void add_rotation(int p, int b, SpongeCell<Real>& c) const {
    if (rot[0].data() == nullptr) return;
    const Real s = c.sig, r = rot[0](p, b);
    Real ws = Real(1), wr = Real(1);  // s / sig and r / sig
    if (s > r)
      wr = r / s;
    else if (r > Real(0))
      ws = s / r;
    c.sig = s > r ? s : r;
    c.w[0] = c.w[1] = c.w[2] = ws;
    for (int k = 0; k < 3; ++k) c.w[3 + k] = wr * rot[1 + k](p, b);
  }
  // The same with the rotation per plane in either kind: for the outputs and the initial state.
  KOKKOS_FORCEINLINE_FUNCTION SpongeCell<Real> cell_all(int p, int b) const {
    SpongeCell<Real> c;
    c.sig = sponge.template sigma<Real>(p, b, 0);
    for (int a = 0; a < 6; ++a) c.w[a] = sponge.w[a];
    sponge.target(p, b, 0, c.ut);
    add_rotation(p, b, c);
    return c;
  }
};

// The given force and the buoyancy at the cell x - c_i of a cell in block b, without immersed bodies, for
// the surface of a porous zone (flow_cell.hpp). C comes from the scalar's input populations, which the
// time step does not write.
template <class S, class SS, int B, class ScalarsT, class Src, class NbrView, class T>
KOKKOS_FORCEINLINE_FUNCTION void block_given_force(const ScalarsT& sc, const Src& src, const NbrView& nbr,
                                                   int x, int y, int z, int b, int i, T* F) {
  using Shape = BlockShape<S::dim, B>;
  for (int a = 0; a < 3; ++a) F[a] = T(sc.buoy.f0[a]);
  for (int s = 0; s < sc.n_buoyant; ++s) {
    if (sc.h_in[s].data() == nullptr) continue;  // finite volumes: in the force per cell
    T c = 0;
    for (int k = 0; k < SS::Q; ++k) c += T(read_at<S, B>(sc.h_in[s], nbr, x, y, z, b, i, k));
    for (int a = 0; a < 3; ++a) F[a] += T(sc.buoy.b[s][a]) * c;
  }
  if constexpr (!std::is_same_v<Src, NoBlockSources>)
    src.sponge.add_field(Shape::index(x, y, z) + Shape::up(S::cx(i), S::cy(i), S::cz(i)), b, 0, F[0], F[1],
                         F[2]);
}

// Store the pre-collision moments of the listed cells, flow and scalars:
// pull from the post-collision values of the previous time (halo included),
// i.e. exactly the state the stream-collide kernel just relaxed.
//
// With a sponge or scalar sources (Src = BlockSources) the record is written
// in the form a cell without them has, so that the level coupling reads it
// unchanged: with rho u = j + F/2 the velocity of the cell (F = Fb + sponge
// force, solved as in flow_cell) and C = m + Q/2 its scalar value,
//   momentum : j' = rho u - Fb/2     (Fb: body force + buoyancy of the record)
//   scalar   : C, and the flux J' = J + (Q/2) rho u
// The third moments move with j (S_abb += c_s^2 (j' - j)), which keeps the
// third-order non-equilibrium part a_abb = S_abb - c_s^2 j_a, and the second
// moments lose the part -(u Fs + Fs u) / 2 of the sponge force Fs, which they have with
// ForceTerm::Guo only (second). HaloFill then
// adds the sponge force and the source of the target cell.
template <class S, class Real, class FView, class FlagView, class TableView, class MView,
          class CellList, class NbrView, class ScalarsT, int B, class Src = NoBlockSources>
struct StoreMoments {
  static constexpr bool kSources = !std::is_same_v<Src, NoBlockSources>;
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
  Src src = {};              // this level's sponge and scalar sources
  Real second = 1;           // 0 with ForceTerm::FirstOrder: a force adds nothing to the second moments
  // Wall fractions of interpolated bounce-back, as in BlockStreamCollide.
  BlockLinks<typename FView::device_type> links = {};
  CellValues<Real, typename FView::device_type> jump = {};  // Src::planes: the surfaces of porous zones, or empty

  // Pre-collision populations of the flow at fluid cell p of block b.
  KOKKOS_FORCEINLINE_FUNCTION void pull(int p, int b, int x, int y, int z, Real* gp) const {
    pull(p, b, x, y, z, [&](int i) { return Real(read_up<S, B>(g, nbr, x, y, z, b, i)); }, gp,
         NoGhost{});
  }
  // up(i): f*_i of the upstream neighbour; ghost(i, v): writes the new value of an outflow link.
  template <class Up, class Ghost>
  KOKKOS_FORCEINLINE_FUNCTION void pull(int p, int b, int x, int y, int z, const Up& up, Real* gp,
                                        const Ghost& ghost) const {
    const int row = links.at(p, b);
    Real rate = omega;
    if constexpr (Src::kReact)
      if (src.react.omega.data() != nullptr) rate = src.react.omega(p, b);  // a viscosity per cell
    pull_cell<S, Real, true>(
        table, [&](int i) { return flags(p + Shape::up(S::cx(i), S::cy(i), S::cz(i)), b); }, up,
        [&](int i) { return Real(g(p, i, b)); }, gp,
        make_link_fns(
            [&](int k) { return links.frac(row, k); },
            [&](int k) { return double(read_up<S, B>(g, nbr, x, y, z, b, k)); },
            [&](int k) {
              return !is_boundary(flags(p + Shape::up(S::cx(k), S::cy(k), S::cz(k)), b));
            }),
        ghost,
        make_bc_extra<Real, Src::planes, Src::planes>(
            [&](int k, int j) { return Real(read_at<S, B>(g, nbr, x, y, z, b, k, j)); },
            [&](int i, Real* u) {
              const int q = p + Shape::up(S::cx(i), S::cy(i), S::cz(i));
              for (int a = 0; a < 3; ++a) u[a] = a < S::dim ? Real(bc_u(q, a, b)) : Real(0);
            },
            [&](Real* f) { jump.template add_to<S>(p + index_t(b) * Shape::cells, f); },
            Real(1) / rate - Real(0.5), lev));
  }

  // The record of fluid cell p with a sponge or scalar sources (see above).
  KOKKOS_FORCEINLINE_FUNCTION void store_sources(int k, int p, int b, int x, int y, int z) const {
    constexpr Real cs2 = Real(1.0 / 3.0);
    Real gp[S::Q], m[K];
    pull(p, b, x, y, z, gp);
    raw_moments<S, Real>(gp, m);
    Real cm[kMaxScalars], J[kMaxScalars][3];  // m = sum_i h_i and the flux of every scalar
    for (int s = 0; s < sc.n; ++s) {
      cm[s] = J[s][0] = J[s][1] = J[s][2] = 0;
      if (sc.h_in[s].data() == nullptr) continue;  // finite volumes (refined_weno.hpp)
      Real kk[SS::Q];
      cm[s] = pull_scalar<SS, B, Real>(sc.h_in[s], flags, table, nbr, s, x, y, z, b, kk);
      for (int i = 0; i < SS::Q; ++i) {
        J[s][0] += kk[i] * Real(SS::cx(i));
        J[s][1] += kk[i] * Real(SS::cy(i));
        J[s][2] += kk[i] * Real(SS::cz(i));
      }
    }
    // rho u = j + F/2 with the sponge force (not in porous cells: no interface there)
    const Real j[3] = {m[1], m[2], S::dim == 3 ? m[3] : Real(0)};
    Real F[3];
    for (int a = 0; a < 3; ++a) F[a] = sc.buoy.f0[a];
    for (int s = 0; s < sc.n_buoyant; ++s)
      for (int a = 0; a < 3; ++a) F[a] += sc.buoy.b[s][a] * cm[s];
    const SpongeCell<Real> sp = src.cell(p, b);
    if (sp.sig > Real(0) && flags(p, b) < kFirstPorousId)
      sponge_force(sp.sig, sp.w, sp.ut, m[0], j[0], j[1], j[2], F[0], F[1], F[2]);
    const Real ru[3] = {j[0] + Real(0.5) * F[0], j[1] + Real(0.5) * F[1], j[2] + Real(0.5) * F[2]};
    // scalars: C = m + Q/2, J' = J + (C - m) rho u
    Real Fb[3];
    for (int a = 0; a < 3; ++a) Fb[a] = sc.buoy.f0[a];
    [[maybe_unused]] Real rates[kMaxScalars];
    if constexpr (Src::kReact) src.react.rates(sc.n, src.scalar, p, b, ru[0], ru[1], ru[2], cm, rates);
    for (int s = 0; s < sc.n; ++s) {
      Real c = cm[s], Q;
      if (src.scalar.on[s] && sc.h_in[s].data() != nullptr) {
        if constexpr (Src::kReact)
          src.react.solve(src.scalar, s, p, b, ru[0], ru[1], ru[2], cm[s], rates[s], c, Q);
        else
          src.scalar.solve(s, p, b, 0, ru[0], ru[1], ru[2], cm[s], c, Q);
      }
      if (s < sc.n_buoyant)
        for (int a = 0; a < 3; ++a) Fb[a] += sc.buoy.b[s][a] * c;
      if (only >= 0 && s != only) continue;
      out(k, K + s * KS) = c;
      for (int a = 0; a < S::dim; ++a) out(k, K + s * KS + 1 + a) = J[s][a] + (c - cm[s]) * ru[a];
    }
    if (only >= 0) return;
    // flow: j' = rho u - Fb/2 = j + (F - Fb)/2, S' = S + (u (F - Fb) + (F - Fb) u)/2
    constexpr int D = S::dim;
    const Real h[3] = {Real(0.5) * (F[0] - Fb[0]), Real(0.5) * (F[1] - Fb[1]),
                       Real(0.5) * (F[2] - Fb[2])};
    for (int a = 0, c = 1 + 2 * D; a < D; ++a) {
      m[1 + D + a] += second * (Real(2) * ru[a] * h[a] / m[0]);                                   // Saa
      for (int e = a + 1; e < D; ++e) m[c++] += second * ((ru[a] * h[e] + ru[e] * h[a]) / m[0]);  // Sae
    }
    for (int a = 0; a < S::dim; ++a) {
      const Real d = h[a];
      m[1 + a] += d;
      if constexpr (S::dim == 2) {
        m[6 + a] += cs2 * d;  // Sxyy with jx, Sxxy with jy
      } else {
        m[10 + 2 * a] += cs2 * d;  // Sxyy, Sxzz with jx; Syxx, Syzz with jy; Szxx, Szyy with jz
        m[11 + 2 * a] += cs2 * d;
      }
    }
    for (int i = 0; i < K; ++i) out(k, i) = m[i];
  }

  KOKKOS_FUNCTION void operator()(const int k) const {
    const int p = cells(k, 0), b = cells(k, 1);
    // padded index -> interior coordinates
    const int x = p % kP - 1, y = (p / kP) % kP - 1, z = S::dim == 3 ? p / (kP * kP) - 1 : 0;
    if constexpr (kSources) {
      if (!is_boundary(flags(p, b))) {
        store_sources(k, p, b, x, y, z);
        return;
      }
    }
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
    pull(p, b, x, y, z, gp);
    raw_moments<S, Real>(gp, m);
    for (int j = 0; j < K; ++j) out(k, j) = m[j];
    for (int s = 0; s < sc.n; ++s) {
      if (sc.h_in[s].data() == nullptr) continue;  // finite volumes (refined_weno.hpp)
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

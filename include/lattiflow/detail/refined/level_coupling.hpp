// Coupling between refinement levels (docs/algorithms/level_coupling.md):
//
//   rebuild ... post-collision populations of a target level from a moment
//               record of a source level: f_eq + rescaled non-equilibrium
//               (stress + third-order Hermite part) + Guo source
//   rebuild_model, neq_scales .. the same for TRT / MRT / LES: even and odd
//               non-equilibrium parts rescaled with tau_+ and tau_-, then the
//               target level's collision
//   rebuild_hrr .. the same for the HRR collision (stress only)
//   HaloFill .. kernel filling the halo cells that face another level:
//                 coarse -> fine : time interpolation (weight w), linear
//                                  space interpolation, rebuild
//                 fine -> coarse : average of the 2^dim fine records, rebuild
// Same-level neighbours are not copied: they are read in place (read_up).
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/eddy_diffusivity.hpp"
#include "lattiflow/detail/cell/equilibrium.hpp"
#include "lattiflow/detail/cell/hrr.hpp"
#include "lattiflow/detail/refined/refined_moments.hpp"
#include "lattiflow/detail/formula/viscosity.hpp"

namespace lattiflow::detail {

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

// Non-equilibrium stress Pi_neq = {xx, yy, zz, xy, xz, yz} of a record with the
// source level's force fs -> the one of the target level, with its force ft.
// A force adds -(u F + F u) / 2 to Pi_neq whatever tau is; only the rest (the
// stress of the velocity gradients) is proportional to tau dx. half: 1/2, or 0
// with ForceTerm::FirstOrder, whose force adds nothing.
template <int D, class Real>
KOKKOS_FORCEINLINE_FUNCTION void rescale_stress(const Real* u, const Real* fs, const Real* ft,
                                                Real scale, Real* p, Real half = Real(0.5)) {
  constexpr int ia[6] = {0, 1, 2, 0, 0, 1}, ib[6] = {0, 1, 2, 1, 2, 2};
  LATTIFLOW_UNROLL
  for (int c = 0; c < (D == 2 ? 4 : 6); ++c) {
    if (D == 2 && c == 2) continue;
    const int a = ia[c], b = ib[c];
    p[c] = scale * (p[c] + half * (u[a] * fs[b] + u[b] * fs[a])) -
           half * (u[a] * ft[b] + u[b] * ft[a]);
  }
}

// Post-collision populations, in the units of a target level, of a cell whose
// pre-collision moments m were taken on a source level:
//   f* = f_eq(rho, u) + (1 - omega_t) * scale * f_neq + Guo source (target force)
// with f_neq regularised from the non-equilibrium stress
//   Pi_neq = S - rho c_s^2 I - rho u u,   f_neq_i = w_i / (2 c_s^4) Q_i : Pi_neq,
// and scale = (tau_t dx_t) / (tau_s dx_s): the non-equilibrium part is
// proportional to tau times the velocity gradient in lattice units
// (Dupuis & Chopard 2003), apart from its force part (rescale_stress). u includes the source level's half force fs / 2.
template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION void rebuild(const Real* m, const Real* fs, Real omega_t, Real scale,
                                         const Real* ft, Real* out) {
  constexpr Real cs2 = Real(1.0 / 3.0);
  const Real rho = m[0], inv = Real(1) / rho;
  Real ux, uy, uz = 0, pxx, pyy, pzz = 0, pxy, pxz = 0, pyz = 0;
  Real a3[7] = {0, 0, 0, 0, 0, 0, 0};  // third-order Hermite non-equilibrium coefficients
  ux = (m[1] + Real(0.5) * fs[0]) * inv;
  uy = (m[2] + Real(0.5) * fs[1]) * inv;
  if constexpr (S::dim == 2) {
    pxx = m[3] - rho * cs2 - rho * ux * ux;
    pyy = m[4] - rho * cs2 - rho * uy * uy;
    pxy = m[5] - rho * ux * uy;
    // sum_i H_xyy f_eq = 0 on D2Q9, so a_xyy = sum_i (c_x c_y^2 - c_s^2 c_x) f_i
    a3[0] = m[6] - cs2 * m[1];
    a3[1] = m[7] - cs2 * m[2];
  } else {
    uz = (m[3] + Real(0.5) * fs[2]) * inv;
    pxx = m[4] - rho * cs2 - rho * ux * ux;
    pyy = m[5] - rho * cs2 - rho * uy * uy;
    pzz = m[6] - rho * cs2 - rho * uz * uz;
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
  const Real uF = ux * ft[0] + uy * ft[1] + uz * ft[2];
  const Real u[3] = {ux, uy, uz};
  Real p[6] = {pxx, pyy, pzz, pxy, pxz, pyz};
  rescale_stress<S::dim>(u, fs, ft, scale, p);
  const Real kneq = (Real(1) - omega_t) * Real(4.5);
  const Real ksrc = Real(1) - Real(0.5) * omega_t;
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    const Real cx = Real(S::cx(i)), cy = Real(S::cy(i)), cz = Real(S::cz(i));
    Real qpi = (cx * cx - cs2) * p[0] + (cy * cy - cs2) * p[1] + (cz * cz - cs2) * p[2] +
               Real(2) * (cx * cy * p[3] + cx * cz * p[4] + cy * cz * p[5]);
    qpi += scale * third_order<S, Real>(a3, cx, cy, cz);
    const Real cu = cx * ux + cy * uy + cz * uz;
    const Real cF = cx * ft[0] + cy * ft[1] + cz * ft[2];
    // Pre-collision momentum is rho u - F_t / 2 (Guo), so the non-equilibrium
    // part also has a first-order term 3 w_i c_i . (-F_t / 2).
    out[i] = feq<S, Real>(i, rho, ux, uy, uz) +
             Real(S::w(i)) * (kneq * qpi - (Real(1) - omega_t) * Real(1.5) * cF) +
             ksrc * Real(S::w(i)) * (Real(3) * (cF - uF) + Real(9) * cu * cF);
  }
}

// ---- TRT / MRT / Smagorinsky (Config::collision, smagorinsky) ---------------
// Non-equilibrium parts of record m (source-level force fs), as in rebuild():
// rho, u (with fs / 2), Pi_neq = {xx, yy, zz, xy, xz, yz} and the third-order
// coefficients a3.
template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION void neq_parts(const Real* m, const Real* fs, Real& rho, Real* u,
                                           Real* p, Real* a3) {
  constexpr Real cs2 = Real(1.0 / 3.0);
  constexpr int D = S::dim;
  rho = m[0];
  LATTIFLOW_UNROLL
  for (int a = 0; a < 3; ++a) u[a] = a < D ? (m[1 + a] + Real(0.5) * fs[a]) / rho : Real(0);
  LATTIFLOW_UNROLL
  for (int c = 0; c < 7; ++c) a3[c] = 0;
  LATTIFLOW_UNROLL
  for (int c = 0; c < 6; ++c) p[c] = 0;
  const Real* s = m + 1 + D;  // second moments
  if constexpr (D == 2) {     // Sxx, Syy, Sxy, Sxyy, Sxxy
    p[0] = s[0] - rho * cs2 - rho * u[0] * u[0];
    p[1] = s[1] - rho * cs2 - rho * u[1] * u[1];
    p[3] = s[2] - rho * u[0] * u[1];
    a3[0] = s[3] - cs2 * m[1];
    a3[1] = s[4] - cs2 * m[2];
  } else {  // Sxx, Syy, Szz, Sxy, Sxz, Syz, Sxyy, Sxzz, Syxx, Syzz, Szxx, Szyy, Sxyz
    LATTIFLOW_UNROLL
    for (int a = 0; a < 3; ++a) p[a] = s[a] - rho * cs2 - rho * u[a] * u[a];
    p[3] = s[3] - rho * u[0] * u[1];
    p[4] = s[4] - rho * u[0] * u[2];
    p[5] = s[5] - rho * u[1] * u[2];
    LATTIFLOW_UNROLL
    for (int c = 0; c < 6; ++c) a3[c] = s[6 + c] - cs2 * m[1 + c / 2];
    a3[6] = s[12];
  }
}

// Factors (target / source) of the even (stress) and odd (third-order)
// non-equilibrium parts of record m: sp = tau+_t dx_t / (tau+_s dx_s), sm the
// same with tau_-. tau_s, tau_t are the molecular tau of the two levels,
// r = dx_t / dx_s, lam_s and lam_t their Lambda = (tau_+ - 1/2)(tau_- - 1/2)
// (bounded_lambda). With LES (filter width = the level's cell) tau_+ is local:
// tau_s from |Pi_neq| by smagorinsky_omega()'s closed form, and the eddy
// viscosity in level units scales like dt, so tau_t = tau0_t + r (tau_s - tau0_s).
// (The interior estimate also has the force term (u F + F u) / 2 in Pi; it is
// left out here.) Returns the eddy viscosity of the record, (tau_s - tau0_s) / 3.
// Model: CollisionModel, or FixedCollision (refined_rows.hpp), which knows kind and LES beforehand.
template <class Model>
KOKKOS_FORCEINLINE_FUNCTION bool has_les(const Model& model) {
  if constexpr (requires { Model::kLes; })
    return Model::kLes;
  else
    return model.cs2 > 0;
}
template <class S, class Real, class Model>
KOKKOS_FORCEINLINE_FUNCTION Real neq_scales(const Model& model, const Real* m, const Real* fs,
                                            Real tau_s, Real tau_t, Real r, Real lam_s, Real lam_t,
                                            Real& sp, Real& sm) {
  Real ts = tau_s, tt = tau_t, nu = 0;
  if (has_les(model)) {
    Real rho, u[3], p[6], a3[7];
    neq_parts<S>(m, fs, rho, u, p, a3);
    const Real pi = Kokkos::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2] +
                                 Real(2) * (p[3] * p[3] + p[4] * p[4] + p[5] * p[5]));
    const Real x = Real(18 * 1.4142135623730951) * model.cs2 * pi / rho;
    ts = Real(0.5) * (tau_s + Kokkos::sqrt(tau_s * tau_s + x));
    tt = tau_t + r * (ts - tau_s);
    nu = x / (Real(12) * ts);  // as smagorinsky_rate()
  }
  sp = tt * r / ts;
  sm = sp;
  if (model.kind != Collision::BGK) {
    const Real ms = Real(0.5) + lam_s / (ts - Real(0.5));
    const Real mt = Real(0.5) + lam_t / (tt - Real(0.5));
    sm = mt * r / ms;
  }
  return nu;
}

// rebuild() for TRT / MRT / LES: the pre-collision populations
//   f_i = f_eq + w_i [ 4.5 (Q_i : Pi_neq,t + sm H3_i) - 1.5 c_i . F_t ]
// with Pi_neq,t the stress rescaled by sp (rescale_stress)
// are collided by the target level's model, the operator of its interior
// cells. With BGK and sp = sm = scale this is rebuild(). MRT: the moments
// with fixed rates (class 3) are relaxed at their rates, not rescaled.
template <class S, class Real, class Model>
KOKKOS_FORCEINLINE_FUNCTION void rebuild_model(const Model& model, const Real* m, const Real* fs,
                                               Real omega_t, Real sp, Real sm, const Real* ft,
                                               Real* out) {
  constexpr Real cs2 = Real(1.0 / 3.0);
  Real rho, u[3], p[6], a3[7], f[S::Q];
  neq_parts<S>(m, fs, rho, u, p, a3);
  rescale_stress<S::dim>(u, fs, ft, sp, p, Real(0.5) * model.second);
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    const Real cx = Real(S::cx(i)), cy = Real(S::cy(i)), cz = Real(S::cz(i));
    const Real qpi = (cx * cx - cs2) * p[0] + (cy * cy - cs2) * p[1] + (cz * cz - cs2) * p[2] +
                     Real(2) * (cx * cy * p[3] + cx * cz * p[4] + cy * cz * p[5]);
    const Real cF = cx * ft[0] + cy * ft[1] + cz * ft[2];
    f[i] = feq<S, Real>(i, rho, u[0], u[1], u[2]) +
           Real(S::w(i)) * (Real(4.5) * (qpi + sm * third_order<S, Real>(a3, cx, cy, cz)) -
                            Real(1.5) * cF);
  }
  model.template collide<S, true>(f, omega_t, rho, u[0], u[1], u[2], ft[0], ft[1], ft[2], Real(1),
                                  [&](int i, Real v) { out[i] = v; });
}

// rebuild() for the HRR collision, which takes everything beyond the second
// moments from the stress a1 = Pi_neq + (u F + F u) / 2 (hrr.hpp): a1 of the
// record is rescaled by scale and the halo cell collided with it. There is no
// velocity gradient at a halo cell, so sigma = 1 there; to leading order a1 is
// the stress of the strain rate that sigma < 1 blends in.
template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION void rebuild_hrr(const Real* m, const Real* fs, Real omega_t,
                                             Real scale, const Real* ft, Real* out) {
  constexpr Real cs2 = Real(1.0 / 3.0);
  Real rho, u[3], p[6], a3[7], f[S::Q];
  neq_parts<S>(m, fs, rho, u, p, a3);
  // the Pi_neq of this level whose a1 is the rescaled one
  rescale_stress<S::dim>(u, fs, ft, scale, p);
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    const Real cx = Real(S::cx(i)), cy = Real(S::cy(i)), cz = Real(S::cz(i));
    const Real qpi = (cx * cx - cs2) * p[0] + (cy * cy - cs2) * p[1] + (cz * cz - cs2) * p[2] +
                     Real(2) * (cx * cy * p[3] + cx * cz * p[4] + cy * cz * p[5]);
    f[i] = feq<S, Real>(i, rho, u[0], u[1], u[2]) +
           Real(S::w(i)) * (Real(4.5) * qpi - Real(1.5) * (cx * ft[0] + cy * ft[1] + cz * ft[2]));
  }
  const HrrCell<Real> cell{Real(1), {}};
  cell.template collide<S, true>(f, omega_t, rho, u[0], u[1], u[2], ft[0], ft[1], ft[2], Real(1),
                                 [&](int i, Real v) { out[i] = v; });
}

// The heat of water and ice (refined_ice.hpp) in the halo cells: scalar s, -1 for none.
template <class Real, class Device>
struct IceHalo {
  int s = -1;
  CellId id = 0;
  Real part = 1;             // IceLaw::part
  Real kn[2][2] = {};        // [from the finer level][in ice]: (1 - omega) times the scale of the flux
  Real to_coarse = 1;        // the scale of the flux in ice from this level to the coarser one
  Kokkos::View<const CellId**, Kokkos::LayoutLeft, Device> flags = {};
};

// Fill the halo cells of one level that face another level (see the header
// comment). A halo cell taken from a coarser level sits a quarter coarse cell
// off the coarse centre in every direction; its moments are interpolated
// linearly with gradients from the coarse cell's face neighbours (central
// differences, one-sided next to walls; a neighbour inside the refined region
// is the average of its fine cells at the current time). Flow and scalar
// populations are then rebuilt from the moments.
//
// With a sponge or scalar sources (Src = BlockSources of this level) the
// records come without them (StoreMoments): the halo cell gets the sponge
// force of its own position and velocity, and its scalars the half source
// that stored populations hold (sum_i h*_i = C + Q/2).
template <class S, int B, class Real, class FView, class MView, class HaloView, class StencilView,
          class Model = BgkOnly, class Src = NoBlockSources>
struct HaloFill {
  // BgkOnly: rebuild(); HrrModel: rebuild_hrr(); CollisionModel (TRT / MRT /
  // LES): neq_scales() + rebuild_model()
  static constexpr bool kGeneral = !std::is_same_v<Model, BgkOnly> && !kIsHrr<Model>;
  static constexpr bool kSources = !std::is_same_v<Src, NoBlockSources>;
  using SS = ScalarLattice<S>;
  static constexpr int K = kMoments<S::dim>, KS = kScalarMoments<S::dim>;
  // With a viscosity per cell (ViscosityModel) the last column of a record is the viscosity of its cell, in
  // units of level 0.
  static constexpr bool kNu = kIsViscosity<Model>;
  static constexpr int KR = kRecord<S::dim> + (kNu ? 1 : 0);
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
  IceHalo<Real, typename FView::device_type> ice = {};
  FView hdst[kMaxScalars];      // scalar populations of this level, current time
  Real omega_s[kMaxScalars] = {}, scale_sc[kMaxScalars] = {}, scale_sf[kMaxScalars] = {};
  Real ref_s[kMaxScalars] = {};  // reference values (scalar_feq())
  Model model = {};
  Real tau_l = 1, tau_lc = 1, tau_lf = 1;  // molecular tau of this, the coarser, the finer level
  Real lam_c = 0, lam_f = 0;  // Lambda of the coarser, the finer level (this level: model.lambda)
  Src src = {};                            // this level's sponge and scalar sources

  KOKKOS_FORCEINLINE_FUNCTION int nm() const { return K + nsc * KS; }

  // Whether a halo cell and the cells that feed it are ice: no face between two levels lies at a surface.
  KOKKOS_FORCEINLINE_FUNCTION bool in_ice(const HaloEntry& e) const {
    return ice.s >= 0 && ice.flags(e.dst_cell, e.dst_block) == ice.id;
  }

  // Add the sponge force of halo cell (p, b) of this level to its force ft:
  // -sig rho (u - ut) with the record's velocity rho u = j + fs/2.
  KOKKOS_FORCEINLINE_FUNCTION void add_sponge(const Real* m, const Real* fs, int p, int b,
                                              Real* ft) const {
    const SpongeCell<Real> sp = src.cell(p, b);
    if (!(sp.sig > Real(0))) return;
    Real q[3] = {0, 0, 0}, wq[3];
    for (int a = 0; a < S::dim; ++a) q[a] = m[1 + a] + Real(0.5) * fs[a] - m[0] * sp.ut[a];
    drag_matrix(sp.w, q, wq);
    for (int a = 0; a < S::dim; ++a) ft[a] -= sp.sig * wq[a];
  }

  KOKKOS_FORCEINLINE_FUNCTION void coarse_at(int r, Real* m) const {
    for (int j = 0; j < nm(); ++j)
      m[j] = (Real(1) - w) * coarse_old(r, j) + w * coarse_new(r, j);
    if constexpr (kNu) m[KR - 1] = (Real(1) - w) * coarse_old(r, KR - 1) + w * coarse_new(r, KR - 1);
  }
  // Difference of a moment per coarse cell: mc at a coarse record, mm and mp at its two
  // neighbours, as far as there are any (hm, hp).
  KOKKOS_FORCEINLINE_FUNCTION static Real slope(bool hm, bool hp, Real mm, Real mc, Real mp) {
    return hm && hp ? Real(0.5) * (mp - mm) : hp ? mp - mc : hm ? mc - mm : Real(0);
  }
  // Average of the fine records of halo cell e.
  KOKKOS_FORCEINLINE_FUNCTION void mean_of_fine(const HaloEntry& e, Real* m) const {
    constexpr int n = S::dim == 2 ? 4 : 8;
    const auto mean = [&](int j) {
      Real sum = 0;
      for (int c = 0; c < n; ++c) sum += fine(e.m[c], j);
      m[j] = sum / Real(n);
    };
    for (int j = 0; j < nm(); ++j) mean(j);
    if constexpr (kNu) mean(KR - 1);
  }
  // Moments of face neighbour n of coarse record r, in coarse-level terms;
  // false if there are none.
  KOKKOS_FORCEINLINE_FUNCTION bool neighbour(int r, int n, Real* m, bool frozen) const {
    const int kind = stencil(r, 9 * n);
    if (kind == 1) {
      coarse_at(stencil(r, 9 * n + 1), m);
    } else if (kind == 2) {
      // Average of the fine cells (this level), converted to the coarse
      // level: j differs by the level's half force, and the non-equilibrium
      // parts scale with tau dx (factor 1 / scale_c).
      constexpr int nf = S::dim == 2 ? 4 : 8;
      const auto mean = [&](int j) {
        Real sum = 0;
        for (int c = 0; c < nf; ++c) sum += own(stencil(r, 9 * n + 1 + c), j);
        m[j] = sum / Real(nf);
      };
      for (int j = 0; j < nm(); ++j) mean(j);
      if constexpr (kNu) mean(KR - 1);
      to_coarse(m, n, frozen);
    }
    return kind != 0;
  }

  // With a viscosity per cell: the relaxation times of the record on its level (2^-L = ls) and on the target
  // level (lt), and with them the factors of neq_scales(). Returns the collision of the target cell, om its rate.
  KOKKOS_FORCEINLINE_FUNCTION CollisionModel<Real> viscosity_scales(const Real* m, const Real* fs, Real ls, Real lt,
                                                                    Real& om, Real& sp, Real& sm) const {
    const Real nu3 = Real(3) * m[KR - 1];
    const Real ts = nu3 / ls + Real(0.5), tt = nu3 / lt + Real(0.5);
    CollisionModel<Real> c = model;
    c.cs2 = 0;
    c.lambda = bounded_lambda(model.lambda, tt);
    neq_scales<S>(c, m, fs, ts, tt, lt / ls, bounded_lambda(model.lambda, ts), c.lambda, sp, sm);
    om = Real(1) / tt;
    return c;
  }

  // Scalar s with an eddy diffusivity, whose relaxation times are local as those of the flow in
  // neq_scales(). nu: eddy viscosity of the source level, r nu on the target level, r = dx_t / dx_s.
  // The diffusivity then jumps at the edge between two levels, and what is equal on both sides is the
  // flux D dC/dn, not the gradient. In: omega_t, scale = tau_t dx_t / (tau_s dx_s) and the flux
  // jn = J - C rho u of the source level along the normal of the edge, side = +-1 towards the cell. Out:
  // the local omega_t; scale = tau_t (tau_s - 1/2) / (tau_s (tau_t - 1/2)), the same number for equal
  // diffusivities; returns what to add to C, so that it lies on the straight line with the gradient of
  // the target level, half a cell from the edge.
  KOKKOS_FORCEINLINE_FUNCTION Real add_eddy(int s, Real nu, Real r, Real jn, Real side, Real& om,
                                            Real& scale) const {
    if constexpr (kIsEddy<Model>) {
      if (model.per_nu[s] > Real(0)) {
        const Real e = model.per_nu[s] * nu, tt = Real(1) / om + r * e, ts = r / (om * scale) + e;
        const Real k = (ts - Real(0.5)) / (tt - Real(0.5));  // gradient of the target / of the source
        om = Real(1) / tt;
        scale = tt / ts * k;
        return Real(-0.5 / SS::cs2) * side * (k - r) * jn / ts;
      }
    }
    return Real(0);
  }

  // Convert raw moments of this level to the coarser level (see neighbour() and its n).
  KOKKOS_FORCEINLINE_FUNCTION void to_coarse(Real* m, [[maybe_unused]] int n, bool frozen) const {
    const Real cs2 = Real(1.0 / 3.0);
    Real f[3], fc[3];
    buoy.template from_record<S::dim>(m, lev, f);
    buoy.template from_record<S::dim>(m, lev_c, fc);
    const Real rho = m[0];
    Real k = Real(1) / scale_c - Real(1);  // S += k * Pi_neq, and its force part (rescale_stress)
    Real k3 = k + Real(1);                 // third order: a *= k3
    [[maybe_unused]] Real nu = 0;          // eddy viscosity of this level
    Real half = Real(0.5);                 // of the force part: 0 with ForceTerm::FirstOrder
    if constexpr (kGeneral) {  // even and odd parts scale with tau_+ and tau_-
      Real sp, sm;
      if constexpr (kNu) {
        Real om;
        viscosity_scales(m, f, lev, lev_c, om, sp, sm);
      } else {
        nu = neq_scales<S>(model, m, f, tau_l, tau_lc, Real(2), model.lambda, lam_c, sp, sm);
      }
      k = sp - Real(1);
      k3 = sm;
      half *= model.second;
    }
    const Real ux = (m[1] + Real(0.5) * f[0]) / rho, uy = (m[2] + Real(0.5) * f[1]) / rho;
    Real uz = 0;
    // scalars: J = (C - C_ref) rho u + J_neq, J_neq scales like the stress (scalar tau)
    const Real ru[3] = {m[1] + Real(0.5) * f[0], m[2] + Real(0.5) * f[1],
                        S::dim == 3 ? m[3] + Real(0.5) * f[2] : Real(0)};
    for (int s = 0; s < nsc; ++s) {
      const Real c = m[K + s * KS], ref = ref_s[s];
      Real ks = Real(1) / scale_sc[s], ct = c;
      if (s == ice.s && frozen) {
        for (int a = 0; a < S::dim; ++a) m[K + s * KS + 1 + a] *= ice.to_coarse;
        continue;
      }
      if constexpr (kIsEddy<Model>) {
        Real om = Real(2) * scale_sc[s] * omega_s[s];
        ct += add_eddy(s, nu, Real(2), m[K + s * KS + 1 + n / 2] - (c - ref) * ru[n / 2], Real(n % 2 ? 1 : -1),
                       om, ks);
        m[K + s * KS] = ct;
      }
      for (int a = 0; a < S::dim; ++a) {
        Real& J = m[K + s * KS + 1 + a];
        J = (ct - ref) * ru[a] + ks * (J - (c - ref) * ru[a]);
      }
    }
    // force part: k u f / 2 + u (f - fc) / 2, symmetric
    const auto uf = [&](Real ua, int a, Real ub, int b) {
      const auto g = [&](int d) { return half * ((k + Real(1)) * f[d] - fc[d]); };
      return ua * g(b) + ub * g(a);
    };
    if constexpr (S::dim == 2) {  // m = rho, jx, jy, Sxx, Syy, Sxy, Sxyy, Sxxy
      m[3] += k * (m[3] - rho * cs2 - rho * ux * ux) + uf(ux, 0, ux, 0);
      m[4] += k * (m[4] - rho * cs2 - rho * uy * uy) + uf(uy, 1, uy, 1);
      m[5] += k * (m[5] - rho * ux * uy) + uf(ux, 0, uy, 1);
      // third order: a = S3 - c_s^2 j is scaled; then rebuilt on the new j below
      const Real axyy = (m[6] - cs2 * m[1]) * k3;
      const Real axxy = (m[7] - cs2 * m[2]) * k3;
      m[1] += Real(0.5) * (f[0] - fc[0]);
      m[2] += Real(0.5) * (f[1] - fc[1]);
      m[6] = axyy + cs2 * m[1];
      m[7] = axxy + cs2 * m[2];
    } else {  // m = rho, jx, jy, jz, Sxx, Syy, Szz, Sxy, Sxz, Syz, ...
      uz = (m[3] + Real(0.5) * f[2]) / rho;
      m[4] += k * (m[4] - rho * cs2 - rho * ux * ux) + uf(ux, 0, ux, 0);
      m[5] += k * (m[5] - rho * cs2 - rho * uy * uy) + uf(uy, 1, uy, 1);
      m[6] += k * (m[6] - rho * cs2 - rho * uz * uz) + uf(uz, 2, uz, 2);
      m[7] += k * (m[7] - rho * ux * uy) + uf(ux, 0, uy, 1);
      m[8] += k * (m[8] - rho * ux * uz) + uf(ux, 0, uz, 2);
      m[9] += k * (m[9] - rho * uy * uz) + uf(uy, 1, uz, 2);
      // third order: a = S_abb - c_s^2 j_a is scaled, then rebuilt on the new j
      Real a[6];
      for (int c = 0; c < 6; ++c) a[c] = (m[10 + c] - cs2 * m[1 + c / 2]) * k3;
      m[16] *= k3;  // a_xyz = S_xyz
      m[1] += Real(0.5) * (f[0] - fc[0]);
      m[2] += Real(0.5) * (f[1] - fc[1]);
      m[3] += Real(0.5) * (f[2] - fc[2]);
      for (int c = 0; c < 6; ++c) m[10 + c] = a[c] + cs2 * m[1 + c / 2];
    }
  }

  // Post-collision scalar populations of this level from moments m taken on
  // a source level (force fs there), the scalar analogue of rebuild():
  //   h*_i = w_i [ C + (C - C_ref) c_i . (rho u) / c_s^2 ]
  //        + (1 - omega_t) scale w_i c_i . (J - (C - C_ref) rho u) / c_s^2
  // nu, r: as add_eddy(). The populations along the normal of the edge are the ones that are read.
  KOKKOS_FORCEINLINE_FUNCTION void rebuild_scalars(const Real* m, const Real* fs,
                                                   const Real* scale, int dst_cell,
                                                   int dst_block, Real nu, Real r) const {
    constexpr Real inv_cs2 = Real(1.0 / SS::cs2);
    const Real ru[3] = {m[1] + Real(0.5) * fs[0], m[2] + Real(0.5) * fs[1],
                        S::dim == 3 ? m[3] + Real(0.5) * fs[2] : Real(0)};
    for (int s = 0; s < nsc; ++s) {
      if (hdst[s].data() == nullptr) continue;  // finite volumes (refined_weno.hpp)
      const Real ref = ref_s[s];
      Real c = m[K + s * KS];
      Real jn[3] = {0, 0, 0};
      for (int a = 0; a < S::dim; ++a) jn[a] = m[K + s * KS + 1 + a] - (c - ref) * ru[a];
      if (s == ice.s) {  // the diffusivity of water or of ice, which is at rest
        const bool frozen = ice.flags(dst_cell, dst_block) == ice.id;
        const Real kn = ice.kn[scale == scale_sf][frozen];
        for (int i = 0; i < SS::Q; ++i) {
          const Real cx = Real(SS::cx(i)), cy = Real(SS::cy(i)), cz = Real(SS::cz(i));
          const Real cru = cx * ru[0] + cy * ru[1] + cz * ru[2], cjn = cx * jn[0] + cy * jn[1] + cz * jn[2];
          const Real cj = cx * m[K + s * KS + 1] + cy * m[K + s * KS + 2] + (S::dim == 3 ? cz * m[K + s * KS + 3] : Real(0));
          hdst[s](dst_cell, i, dst_block) =
              Real(SS::w(i)) * (ice.part * c + inv_cs2 * (frozen ? kn * cj : (c - ref) * cru + kn * cjn));
        }
        continue;
      }
      Real om = omega_s[s], sc = scale[s];
      if constexpr (kIsEddy<Model>) {
        int at[3];
        BlockShape<S::dim, B, Real>::place(dst_cell, at[0], at[1], at[2]);
        for (int a = 0; a < S::dim; ++a)
          if (at[a] < 0 || at[a] == B) {
            c += add_eddy(s, nu, r, jn[a], Real(at[a] < 0 ? -1 : 1), om, sc);
            break;
          }
      }
      const Real kn = (Real(1) - om) * sc;
      if constexpr (kSources) {
        if (src.keep[s].data() != nullptr) src.keep[s](dst_cell, dst_block) = c;
        if (src.scalar.on[s]) {  // the equilibrium part holds C + Q/2
          Real q = src.scalar.source(s, dst_cell, dst_block, 0, ru[0], ru[1], ru[2], c);
          if constexpr (Src::kReact)
            q += src.react.rate(s, dst_cell, dst_block, [&](int o) { return o == s ? c : m[K + o * KS]; });
          const Real ce = c + Real(0.5) * q;
          for (int i = 0; i < SS::Q; ++i) {
            const Real cx = Real(SS::cx(i)), cy = Real(SS::cy(i)), cz = Real(SS::cz(i));
            const Real cru = cx * ru[0] + cy * ru[1] + cz * ru[2];
            const Real cjn = cx * jn[0] + cy * jn[1] + cz * jn[2];
            hdst[s](dst_cell, i, dst_block) =
                Real(SS::w(i)) * (ce + (ce - ref) * inv_cs2 * cru + kn * inv_cs2 * cjn);
          }
          continue;
        }
      }
      for (int i = 0; i < SS::Q; ++i) {
        const Real cx = Real(SS::cx(i)), cy = Real(SS::cy(i)), cz = Real(SS::cz(i));
        const Real cru = cx * ru[0] + cy * ru[1] + cz * ru[2];
        const Real cjn = cx * jn[0] + cy * jn[1] + cz * jn[2];
        hdst[s](dst_cell, i, dst_block) =
            Real(SS::w(i)) * (c + (c - ref) * inv_cs2 * cru + kn * inv_cs2 * cjn);
      }
    }
  }

  KOKKOS_FUNCTION void operator()(const int k) const {
    const HaloEntry& e = entries(k);
    Real m[KR], out[S::Q], fs[3], ft[3], nu = 0;
    if (e.kind == kHaloFromCoarse) {
      Real mc[KR];
      coarse_at(e.m[0], mc);
      for (int j = 0; j < nm(); ++j) m[j] = mc[j];
      if constexpr (kNu) m[KR - 1] = mc[KR - 1];
      const bool frozen = in_ice(e);
      for (int d = 0; d < S::dim; ++d) {
        Real mm[KR], mp[KR];
        const bool hm = neighbour(e.m[0], 2 * d, mm, frozen), hp = neighbour(e.m[0], 2 * d + 1, mp, frozen);
        const Real off = ((e.sub >> d) & 1) ? Real(0.25) : Real(-0.25);
        for (int j = 0; j < nm(); ++j) m[j] += off * slope(hm, hp, mm[j], mc[j], mp[j]);
        if constexpr (kNu) m[KR - 1] += off * slope(hm, hp, mm[KR - 1], mc[KR - 1], mp[KR - 1]);
      }
      buoy.template from_record<S::dim>(m, lev_c, fs);
      buoy.template from_record<S::dim>(m, lev, ft);
      if constexpr (kSources) add_sponge(m, fs, e.dst_cell, e.dst_block, ft);
      if constexpr (kNu) {
        Real om, sp, sm;
        const auto c = viscosity_scales(m, fs, lev_c, lev, om, sp, sm);
        rebuild_model<S>(c, m, fs, om, sp, sm, ft, out);
      } else if constexpr (kGeneral) {
        Real sp, sm;
        nu = neq_scales<S>(model, m, fs, tau_lc, tau_l, Real(0.5), lam_c, model.lambda, sp, sm);
        rebuild_model<S>(model, m, fs, omega, sp, sm, ft, out);
      } else if constexpr (kIsHrr<Model>) {
        rebuild_hrr<S, Real>(m, fs, omega, scale_c, ft, out);
      } else {
        rebuild<S, Real>(m, fs, omega, scale_c, ft, out);
      }
      rebuild_scalars(m, fs, scale_sc, e.dst_cell, e.dst_block, nu, Real(0.5));
    } else {
      mean_of_fine(e, m);
      buoy.template from_record<S::dim>(m, lev_f, fs);
      buoy.template from_record<S::dim>(m, lev, ft);
      if constexpr (kSources) add_sponge(m, fs, e.dst_cell, e.dst_block, ft);
      if constexpr (kNu) {
        Real om, sp, sm;
        const auto c = viscosity_scales(m, fs, lev_f, lev, om, sp, sm);
        rebuild_model<S>(c, m, fs, om, sp, sm, ft, out);
      } else if constexpr (kGeneral) {
        Real sp, sm;
        nu = neq_scales<S>(model, m, fs, tau_lf, tau_l, Real(2), lam_f, model.lambda, sp, sm);
        rebuild_model<S>(model, m, fs, omega, sp, sm, ft, out);
      } else if constexpr (kIsHrr<Model>) {
        rebuild_hrr<S, Real>(m, fs, omega, scale_f, ft, out);
      } else {
        rebuild<S, Real>(m, fs, omega, scale_f, ft, out);
      }
      rebuild_scalars(m, fs, scale_sf, e.dst_cell, e.dst_block, nu, Real(2));
    }
    for (int i = 0; i < S::Q; ++i) dst(e.dst_cell, i, e.dst_block) = out[i];
  }
};

}  // namespace lattiflow::detail

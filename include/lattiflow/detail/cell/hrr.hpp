// Hybrid recursive regularized (HRR) BGK collision (Config::collision = HRR,
// hrr_sigma; docs/methods.md §4.1, docs/algorithms/collision.md). Jacob,
// Malaspinas & Sagaut (2018), recursive regularization of Malaspinas (2015)
// and Coreixas et al. (2017).
//
//   f*_i = f_i^eq + (1 - omega) f_i^(1) + F_i / 2
//
//   f_i^eq  = the second-order equilibrium (equilibrium.hpp)
//             + w_i sum_k P_k(c_i) [rho u u u]_k / N_k          (third order)
//   f_i^(1) = w_i [ H2_i : a1 / (2 c_s^4) + sum_k P_k(c_i) [a1^(3)]_k / N_k ]
//   a1      = sigma Pi_neq + (1 - sigma) (-2 rho c_s^2 tau S)
//   Pi_neq  = sum_i c_i c_i (f_i - f_i^eq + F_i / 2)        (projected stress)
//
// The force term: BGK is f*_i = f_i^eq + (1 - omega) (f_i - f_i^eq + F_i/2)
// + F_i/2 exactly, and HRR replaces the bracket (zero mass and momentum) by
// f_i^(1). So the prefactor is 1/2, not BGK's (1 - omega/2): with that one
// the momentum would gain (3 - omega) F / 2 per step instead of F.
//   S       = (grad u + grad u^T) / 2                      (finite differences)
//   a1^(3)_abc = u_a a1_bc + u_b a1_ac + u_c a1_ab           (recursion)
//
// P_k are the third-order Hermite polynomials the lattice supports (HrrBasis
// below; N_k = sum_i w_i P_k(c_i)^2), [T]_k the matching combination of the
// components of a symmetric third-order tensor T. sigma = 1 is the projected
// recursive regularized BGK; sigma = 0 takes the stress from the strain alone.
//
// The strain rate comes from the velocities of the neighbouring cells at the
// previous time step, read from their post-collision populations (the
// time-step kernel calls velocity_gradient() below), so the scheme needs no
// stored field: the populations stay the whole state.
#pragma once

#include <Kokkos_Core.hpp>

#include <stdexcept>
#include <string>

#include "lattiflow/detail/cell/collision.hpp"

namespace lattiflow::detail {

// Third-order Hermite polynomials kept on each lattice, P_k = H_A + s H_B for
// index triples A, B (axes 0, 1, 2 = x, y, z) and s = +1, -1 or 0 (no B).
//   D2Q9 : H_xxy, H_xyy (all its third-order terms)
//   D3Q19: H_xxy +- H_yzz, H_xzz +- H_xyy, H_yyz +- H_xxz (no H_xyz: the
//          lattice has no (1,1,1) velocities; H_xxy and H_yzz alone are not
//          orthogonal on it, their sum and difference are)
//   D3Q27: H_xxy, H_xxz, H_xyy, H_yyz, H_xzz, H_yzz, H_xyz
// norm(k) = N_k / c_s^6; both are checked at compile time below.
template <class S>
struct HrrBasis;

template <>
struct HrrBasis<D2Q9> {
  static constexpr int n = 2;
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int axis(int k, int j) {  // j = 0..5: A, B
    constexpr int t[2][6] = {{0, 0, 1, 0, 0, 0}, {0, 1, 1, 0, 0, 0}};
    return t[k][j];
  }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int sign(int) { return 0; }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr double norm(int) { return 2.0; }
};

template <>
struct HrrBasis<D3Q19> {
  static constexpr int n = 6;
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int axis(int k, int j) {
    constexpr int t[3][6] = {{0, 0, 1, 1, 2, 2}, {0, 2, 2, 0, 1, 1}, {1, 1, 2, 0, 0, 2}};
    return t[k % 3][j];
  }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int sign(int k) { return k < 3 ? 1 : -1; }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr double norm(int k) { return k < 3 ? 2.0 : 6.0; }
};

template <>
struct HrrBasis<D3Q19C> : HrrBasis<D3Q19> {};

template <>
struct HrrBasis<D3Q27> {
  static constexpr int n = 7;
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int axis(int k, int j) {
    constexpr int t[7][3] = {{0, 0, 1}, {0, 0, 2}, {0, 1, 1}, {1, 1, 2},
                             {0, 2, 2}, {1, 2, 2}, {0, 1, 2}};
    return j < 3 ? t[k][j] : 0;
  }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int sign(int) { return 0; }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr double norm(int k) { return k < 6 ? 2.0 : 1.0; }
};

// Value of P_k at velocity i.
template <class S>
KOKKOS_FORCEINLINE_FUNCTION constexpr double hrr_poly(int k, int i) {
  using H = HrrBasis<S>;
  const double c[3] = {double(S::cx(i)), double(S::cy(i)), double(S::cz(i))};
  const auto h3 = [&](int a, int b, int g) {
    const double cs2 = 1.0 / 3.0;
    return c[a] * c[b] * c[g] -
           cs2 * (c[a] * (b == g) + c[b] * (a == g) + c[g] * (a == b));
  };
  const double p = h3(H::axis(k, 0), H::axis(k, 1), H::axis(k, 2));
  return H::sign(k) == 0 ? p : p + H::sign(k) * h3(H::axis(k, 3), H::axis(k, 4), H::axis(k, 5));
}

// Orthogonal (weighted by w_i) to each other and to 1, c_a, c_a c_b; the
// tabulated norms are right.
template <class S>
constexpr bool hrr_basis_ok() {
  constexpr double cs6 = 1.0 / 27.0;
  for (int k = 0; k < HrrBasis<S>::n; ++k) {
    for (int l = 0; l < HrrBasis<S>::n; ++l) {
      double s = 0;
      for (int i = 0; i < S::Q; ++i) s += S::w(i) * hrr_poly<S>(k, i) * hrr_poly<S>(l, i);
      const double want = k == l ? HrrBasis<S>::norm(k) * cs6 : 0.0;
      if (s - want > 1e-14 || want - s > 1e-14) return false;
    }
    for (int a = 0; a < 4; ++a)
      for (int b = 0; b < 4; ++b) {  // a, b = 3: the factor 1
        double s = 0;
        for (int i = 0; i < S::Q; ++i) {
          const double c[4] = {double(S::cx(i)), double(S::cy(i)), double(S::cz(i)), 1.0};
          s += S::w(i) * hrr_poly<S>(k, i) * c[a] * c[b];
        }
        if (s > 1e-14 || s < -1e-14) return false;
      }
  }
  return true;
}
static_assert(hrr_basis_ok<D2Q9>() && hrr_basis_ok<D3Q19>() && hrr_basis_ok<D3Q27>());

// Velocity gradient g[a][b] = d u_a / d x_b of a cell from its neighbours.
// vel(o, u) writes the velocity of the cell at offset o (o[3], each -2..2)
// and returns false if that cell is not fluid. Stencils along each axis, as
// in derivatives.hpp:
//   both neighbours fluid      (u_1 - u_-1) / 2
//   one side (+) fluid         (-3 u_0 + 4 u_1 - u_2) / 2, or u_1 - u_0 if
//                              u_2 is not fluid
//   no fluid neighbour         0
template <int Dim, class Real, class Vel>
KOKKOS_FORCEINLINE_FUNCTION void velocity_gradient(const Vel& vel, Real g[3][3]) {
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) g[a][b] = 0;
  Real u0[3] = {0, 0, 0};
  bool have0 = false;
  for (int b = 0; b < Dim; ++b) {
    int o[3] = {0, 0, 0};
    Real up[3], um[3];
    o[b] = 1;
    const bool p = vel(o, up);
    o[b] = -1;
    const bool m = vel(o, um);
    if (p && m) {
      for (int a = 0; a < 3; ++a) g[a][b] = Real(0.5) * (up[a] - um[a]);
      continue;
    }
    if (!p && !m) continue;
    const Real s = p ? Real(1) : Real(-1);
    const Real* u1 = p ? up : um;
    if (!have0) {
      o[b] = 0;
      vel(o, u0);
      have0 = true;
    }
    Real u2[3];
    o[b] = p ? 2 : -2;
    if (vel(o, u2)) {
      for (int a = 0; a < 3; ++a) g[a][b] = s * Real(0.5) * (-Real(3) * u0[a] + Real(4) * u1[a] - u2[a]);
    } else {
      for (int a = 0; a < 3; ++a) g[a][b] = s * (u1[a] - u0[a]);
    }
  }
}

// Velocity of a cell from its post-collision populations f*_i and the force
// F it was collided with: the collision adds F to the momentum, so
// u = (sum_i c_i f*_i - F / 2) / rho. In a sponge layer (sig > 0, factors w, target ut) F
// gains the sponge force (sponge_force in forcing.hpp). In a porous zone (eps < 1 or a drag: porous) as
// velocity_post().
template <class S, class Real, class Pop>
KOKKOS_FORCEINLINE_FUNCTION void post_collision_velocity(const Pop& pop, Real fx, Real fy, Real fz,
                                                         Real* u, Real sig = Real(0),
                                                         const Real* w = nullptr,
                                                         const Real* ut = nullptr, bool porous = false,
                                                         Real eps = Real(1), Real nuk = Real(0),
                                                         Real fe = Real(0)) {
  Real r = 0, jx = 0, jy = 0, jz = 0;
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    const Real v = pop(i);
    r += v;
    jx += Real(S::cx(i)) * v;
    jy += Real(S::cy(i)) * v;
    jz += Real(S::cz(i)) * v;
  }
  if (porous) {
    const Real j[3] = {jx, jy, jz};
    Real Fb[3] = {fx, fy, fz};
    if (sig > Real(0)) sponge_porous(sig, ut, r, eps, Fb, nuk);
    velocity_post(r, j, Fb, true, eps, nuk, fe, u);
    if (S::dim == 2) u[2] = 0;
    return;
  }
  if (sig > Real(0)) sponge_force(sig, w, ut, r, jx, jy, jz, fx, fy, fz, Real(-0.5));
  const Real inv = Real(1) / r;
  u[0] = (jx - Real(0.5) * fx) * inv;
  u[1] = (jy - Real(0.5) * fy) * inv;
  u[2] = S::dim == 3 ? (jz - Real(0.5) * fz) * inv : Real(0);
}

// The collision of one cell, with its velocity gradient g (from
// velocity_gradient()). Same interface as CollisionModel::collide().
template <class Real>
struct HrrCell {
  Real sigma;
  Real g[3][3];

  template <class S, bool Force, class Store>
  KOKKOS_FORCEINLINE_FUNCTION void collide(const Real* f, Real omega, Real rho, Real ux, Real uy,
                                           Real uz, Real fx, Real fy, Real fz, Real inv_eps,
                                           const Store& store) const {
    using H = HrrBasis<S>;
    constexpr Real cs2 = Real(1.0 / 3.0);
    const Real u[3] = {ux, uy, uz};
    Real eq[S::Q], F[S::Q];
    Real p[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};  // Pi_neq
    LATTIFLOW_UNROLL
    for (int i = 0; i < S::Q; ++i) {
      eq[i] = feq<S>(i, rho, ux, uy, uz, inv_eps);
      F[i] = Force ? guo_force<S>(i, ux, uy, uz, fx, fy, fz, inv_eps) : Real(0);
      const Real d = f[i] - eq[i] + Real(0.5) * F[i];
      const Real c[3] = {Real(S::cx(i)), Real(S::cy(i)), Real(S::cz(i))};
      for (int a = 0; a < 3; ++a)
        for (int b = a; b < 3; ++b) p[a][b] += c[a] * c[b] * d;
    }
    // a1 = sigma Pi_neq - (1 - sigma) rho c_s^2 tau (g + g^T)
    const Real fd = -(Real(1) - sigma) * rho * cs2 / omega;
    Real a1[3][3];
    for (int a = 0; a < 3; ++a)
      for (int b = a; b < 3; ++b) {
        a1[a][b] = sigma * p[a][b] + fd * (g[a][b] + g[b][a]);
        a1[b][a] = a1[a][b];
      }
    // Third-order coefficients [rho u u u + (1 - omega) a1^(3)]_k / N_k
    const Real keep = Real(1) - omega;
    const auto t3 = [&](int a, int b, int c) {
      return rho * u[a] * u[b] * u[c] + keep * (u[a] * a1[b][c] + u[b] * a1[a][c] + u[c] * a1[a][b]);
    };
    Real m3[H::n];
    LATTIFLOW_UNROLL
    for (int k = 0; k < H::n; ++k) {
      Real m = t3(H::axis(k, 0), H::axis(k, 1), H::axis(k, 2));
      if (H::sign(k) != 0) m += Real(H::sign(k)) * t3(H::axis(k, 3), H::axis(k, 4), H::axis(k, 5));
      m3[k] = m * Real(27.0 / H::norm(k));  // / (norm c_s^6)
    }
    LATTIFLOW_UNROLL
    for (int i = 0; i < S::Q; ++i) {
      const Real cx = Real(S::cx(i)), cy = Real(S::cy(i)), cz = Real(S::cz(i));
      const Real h2 = (cx * cx - cs2) * a1[0][0] + (cy * cy - cs2) * a1[1][1] +
                      (cz * cz - cs2) * a1[2][2] +
                      Real(2) * (cx * cy * a1[0][1] + cx * cz * a1[0][2] + cy * cz * a1[1][2]);
      Real h3 = 0;
      LATTIFLOW_UNROLL
      for (int k = 0; k < H::n; ++k) h3 += Real(hrr_poly<S>(k, i)) * m3[k];
      Real out = eq[i] + Real(S::w(i)) * (keep * Real(4.5) * h2 + h3);
      if constexpr (Force) out += Real(0.5) * F[i];  // see the header comment
      store(i, out);
    }
  }
};

// The solver-level parameters; at() binds a cell's velocity gradient.
template <class Real>
struct HrrModel {
  Real sigma = Real(0.995);
  KOKKOS_FORCEINLINE_FUNCTION HrrCell<Real> at(const Real g[3][3]) const {
    HrrCell<Real> c{sigma, {}};
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) c.g[a][b] = g[a][b];
    return c;
  }
};

template <class M>
inline constexpr bool kIsHrr = false;
template <class Real>
inline constexpr bool kIsHrr<HrrModel<Real>> = true;

// Config checks of both solvers.
inline void check_hrr(const Config& c) {
  if (!(c.hrr_sigma >= 0.0 && c.hrr_sigma <= 1.0))
    throw std::invalid_argument("lattiflow: hrr_sigma must be in [0, 1] (got " +
                                std::to_string(c.hrr_sigma) + ")");
  if (c.collision == Collision::HRR && c.smagorinsky != 0.0)
    throw std::invalid_argument("lattiflow: the HRR collision has no LES model; set "
                                "smagorinsky = 0 (or use BGK / TRT / MRT with LES)");
}

}  // namespace lattiflow::detail

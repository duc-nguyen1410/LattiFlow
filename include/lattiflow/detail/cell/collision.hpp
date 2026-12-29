// BGK collision with Guo forcing (docs/methods.md §4, §5):
//
//   f*_i = f_i - omega (f_i - f_i^eq) + (1 - omega/2) F_i
//
// omega = 1 / tau, f^eq from equilibrium.hpp, F_i from forcing.hpp.
// CollisionModel below adds TRT, MRT and the Smagorinsky LES model (§4.1).
#pragma once

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <type_traits>

#include "lattiflow/detail/cell/equilibrium.hpp"
#include "lattiflow/detail/cell/forcing.hpp"
#include "lattiflow/detail/cell/stencils.hpp"
#include "lattiflow/lattiflow.hpp"

namespace lattiflow::detail {

// Post-collision population i. With Force = false the forcing term is skipped
// (no force anywhere: the fastest path). The force term of first order
// (Config::forcing) goes through CollisionModel below, for BGK too.
template <class S, class Real, bool Force>
KOKKOS_FORCEINLINE_FUNCTION Real collide(int i, Real fi, Real omega, Real rho, Real ux, Real uy,
                                         Real uz, Real fx, Real fy, Real fz,
                                         Real inv_eps = Real(1)) {
  Real out = fi - omega * (fi - feq<S>(i, rho, ux, uy, uz, inv_eps));
  if constexpr (Force)
    out += (Real(1) - Real(0.5) * omega) * guo_force<S>(i, ux, uy, uz, fx, fy, fz, inv_eps);
  return out;
}

// ---- TRT, MRT and the Smagorinsky model (Config::collision, trt_lambda,
// smagorinsky; docs/methods.md §4.1). The default (BGK, Cs = 0) never gets
// here: the kernel then runs collide() above unchanged.

// Marks the default collision in the kernel: plain BGK through collide().
struct BgkOnly {};

// MRT moment bases: rows m_k(c_i) of an orthogonal moment matrix M
// (sum_i m_k m_l = n2(k) delta_kl, checked at compile time below) and the
// relaxation class of each row:
//   0 conserved (rho, j), 1 shear stress (rate omega, local with LES),
//   2 odd non-conserved (rate omega_- from Lambda, as in TRT),
//   3 other even moments (fixed rate(k)).
template <class S>
struct MrtBasis {
  static constexpr bool defined = false;
};

// D2Q9, Lallemand & Luo (2000): rho, e, eps, jx, qx, jy, qy, pxx, pxy.
template <>
struct MrtBasis<D2Q9> {
  static constexpr bool defined = true;
  KOKKOS_FORCEINLINE_FUNCTION static constexpr double m(int k, int i) {
    const double x = D2Q9::cx(i), y = D2Q9::cy(i), c2 = x * x + y * y;
    switch (k) {
      case 0: return 1.0;
      case 1: return -4.0 + 3.0 * c2;                     // e
      case 2: return 4.0 - 10.5 * c2 + 4.5 * c2 * c2;     // epsilon
      case 3: return x;                                   // jx
      case 4: return (-5.0 + 3.0 * c2) * x;               // qx
      case 5: return y;                                   // jy
      case 6: return (-5.0 + 3.0 * c2) * y;               // qy
      case 7: return x * x - y * y;                       // pxx
      default: return x * y;                              // pxy
    }
  }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr double n2(int k) {
    constexpr double t[9] = {9, 36, 36, 6, 12, 6, 12, 4, 4};
    return t[k];
  }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int kind(int k) {
    constexpr int t[9] = {0, 3, 3, 0, 2, 0, 2, 1, 1};
    return t[k];
  }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr double rate(int k) {
    constexpr double t[9] = {0, 1.64, 1.54, 0, 0, 0, 0, 0, 0};  // s_e, s_eps
    return t[k];
  }
};

// D3Q19, d'Humieres et al. (2002): rho, e, eps, jx, qx, jy, qy, jz, qz,
// 3pxx, 3pixx, pww, piww, pxy, pyz, pxz, mx, my, mz.
template <>
struct MrtBasis<D3Q19> {
  static constexpr bool defined = true;
  KOKKOS_FORCEINLINE_FUNCTION static constexpr double m(int k, int i) {
    const double x = D3Q19::cx(i), y = D3Q19::cy(i), z = D3Q19::cz(i);
    const double c2 = x * x + y * y + z * z;
    switch (k) {
      case 0: return 1.0;
      case 1: return 19.0 * c2 - 30.0;                              // e
      case 2: return 0.5 * (21.0 * c2 * c2 - 53.0 * c2 + 24.0);    // epsilon
      case 3: return x;                                             // jx
      case 4: return (5.0 * c2 - 9.0) * x;                          // qx
      case 5: return y;                                             // jy
      case 6: return (5.0 * c2 - 9.0) * y;                          // qy
      case 7: return z;                                             // jz
      case 8: return (5.0 * c2 - 9.0) * z;                          // qz
      case 9: return 3.0 * x * x - c2;                              // 3 pxx
      case 10: return (3.0 * c2 - 5.0) * (3.0 * x * x - c2);        // 3 pixx
      case 11: return y * y - z * z;                                // pww
      case 12: return (3.0 * c2 - 5.0) * (y * y - z * z);           // piww
      case 13: return x * y;                                        // pxy
      case 14: return y * z;                                        // pyz
      case 15: return x * z;                                        // pxz
      case 16: return (y * y - z * z) * x;                          // mx
      case 17: return (z * z - x * x) * y;                          // my
      default: return (x * x - y * y) * z;                          // mz
    }
  }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr double n2(int k) {
    constexpr double t[19] = {19, 2394, 252, 10, 40, 10, 40, 10, 40, 36,
                              72, 12, 24, 4, 4, 4, 8, 8, 8};
    return t[k];
  }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int kind(int k) {
    constexpr int t[19] = {0, 3, 3, 0, 2, 0, 2, 0, 2, 1, 3, 1, 3, 1, 1, 1, 2, 2, 2};
    return t[k];
  }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr double rate(int k) {
    // s_e = 1.19, s_eps = s_pi = 1.4 (d'Humieres et al. 2002)
    constexpr double t[19] = {0, 1.19, 1.4, 0, 0, 0, 0, 0, 0, 0,
                              1.4, 0, 1.4, 0, 0, 0, 0, 0, 0};
    return t[k];
  }
};

template <>
struct MrtBasis<D3Q19C> : MrtBasis<D3Q19> {};


template <class S>
constexpr bool mrt_basis_orthogonal() {
  for (int k = 0; k < S::Q; ++k)
    for (int l = 0; l < S::Q; ++l) {
      double s = 0;
      for (int i = 0; i < S::Q; ++i) s += MrtBasis<S>::m(k, i) * MrtBasis<S>::m(l, i);
      if (s != (k == l ? MrtBasis<S>::n2(k) : 0.0)) return false;
    }
  return true;
}
static_assert(mrt_basis_orthogonal<D2Q9>() && mrt_basis_orthogonal<D3Q19>());

// MRT relaxation time of the trace of the stress (moment e, row 1): 1 / s_e.
// 0 for a lattice without an MRT basis (the solvers refuse MRT there).
template <class S>
constexpr double mrt_bulk_tau() {
  if constexpr (MrtBasis<S>::defined)
    return 1.0 / MrtBasis<S>::rate(1);
  else
    return 0.0;
}

// TRT / MRT odd rate from the magic parameter
//   Lambda = (1/omega_+ - 1/2)(1/omega_- - 1/2).
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real omega_minus(Real omega_plus, Real lambda) {
  return Real(1) / (lambda / (Real(1) / omega_plus - Real(0.5)) + Real(0.5));
}

// The Lambda that TRT / MRT use: trt_lambda, but at most the value that gives
//     tau_- - 1/2 = 1/10 + 20 (tau_+ - 1/2),
// above the default Lambda = 3/16 for tau_+ >= 0.6. The two numbers are fits: a
// shear layer through a level interface was stable wherever BGK was, down to
// tau_+ = 0.505 at U = 0.05 and 0.1 (tests/test_refined_stability.cpp tests one
// case). A fixed Lambda lets tau_- grow without bound at tau_+ -> 1/2: the odd
// non-equilibrium part is then hardly damped, and flows with shear end in NaN,
// on a regular grid (known issue 26) and at a level interface (issue 24,
// docs/algorithms/level_coupling.md).
// least: the 1/10; two fluids on refined grids take kLeastTwoFluids.
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real bounded_lambda(Real lambda, Real tau, Real least = Real(0.1)) {
  const Real s = tau - Real(0.5);
  return Kokkos::min(lambda, s * (least + Real(20.0) * s));
}
// With 1/10 a dam break in the solver of two fluids ends in NaN that runs with Lambda as given; without
// a bound the edges of a level do (docs/algorithms/refined_phase.md).
constexpr double kLeastTwoFluids = 0.5;

// Smagorinsky: local relaxation rate 1/tau from the non-equilibrium stress
//   Pi_ab = sum_i c_ia c_ib (f_i - f_i^eq + F_i / 2),   |Pi| = sqrt(Pi_ab Pi_ab),
//   nu = nu_0 + (Cs dx)^2 |S|,  |S| = sqrt(2 S_ab S_ab),  S = -Pi / (2 rho c_s^2 tau)
//   =>  tau = (tau_0 + sqrt(tau_0^2 + 18 sqrt(2) Cs^2 |Pi| / rho)) / 2.
// p: Pi_ab in the order xx, yy, zz, xy, xz, yz. nu_t: where to put the eddy viscosity
// (tau - tau_0) / 3 (without the round-off of the difference), or nullptr (eddy_diffusivity.hpp).
template <class Real, class NuT = std::nullptr_t>
KOKKOS_FORCEINLINE_FUNCTION Real smagorinsky_rate(const Real* p, Real omega, Real rho, Real cs2,
                                                  NuT nu_t = nullptr) {
  const Real pi = Kokkos::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2] +
                               Real(2) * (p[3] * p[3] + p[4] * p[4] + p[5] * p[5]));
  const Real tau0 = Real(1) / omega;
  const Real tau =
      Real(0.5) * (tau0 + Kokkos::sqrt(tau0 * tau0 + Real(18 * 1.4142135623730951) * cs2 * pi / rho));
  if constexpr (!std::is_null_pointer_v<NuT>)
    *nu_t = Real(18 * 1.4142135623730951) * cs2 * pi / (Real(12) * rho * tau);
  return Real(1) / tau;
}
template <class S, class Real, class NuT = std::nullptr_t>
KOKKOS_FORCEINLINE_FUNCTION Real smagorinsky_omega(const Real* f, const Real* eq, const Real* F,
                                                   Real omega, Real rho, Real cs2, NuT nu_t = nullptr) {
  Real p[6] = {0, 0, 0, 0, 0, 0};  // xx, yy, zz, xy, xz, yz
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    const Real d = f[i] - eq[i] + Real(0.5) * F[i];
    const int cx = S::cx(i), cy = S::cy(i), cz = S::cz(i);
    add_c(p[0], cx * cx, d);
    add_c(p[1], cy * cy, d);
    add_c(p[2], cz * cz, d);
    add_c(p[3], cx * cy, d);
    add_c(p[4], cx * cz, d);
    add_c(p[5], cy * cz, d);
  }
  return smagorinsky_rate(p, omega, rho, cs2, nu_t);
}

// TRT or MRT (or BGK with LES) collision of one cell (collide(), the
// relaxation step alone: relax()), with Guo forcing split
// the same way as the populations. store(i, f*_i) writes the result.
//
// MRT is computed as TRT plus a correction: TRT relaxes every even moment at
// omega_+ and every odd one at omega_-, which is MRT with the rates of
// MrtBasis except for the class-3 rows (fixed rate s_k). The rates of the
// conserved rows do not matter (rho: f - f^eq and F have no mass; j: the
// result is j + F for any rate). With the projector m_k m_k^T / n2(k) of an
// orthogonal basis,
//   f*_MRT = f*_TRT - sum_{k in class 3} m_k (s_k - omega_+) (dm_k + dF_k / 2) / n2(k),
// dm_k = m_k . (f - f^eq), dF_k = m_k . F.
template <class Real>
struct CollisionModel {
  Collision kind = Collision::BGK;
  Real lambda = Real(3.0 / 16.0);  // TRT magic parameter
  Real cs2 = 0;                    // Smagorinsky Cs^2, 0 = off
  Real second = 1;  // factor of the second-order part of F_i: 0 with ForceTerm::FirstOrder

  template <class S, bool Force, class Store, class NuT = std::nullptr_t>
  KOKKOS_FORCEINLINE_FUNCTION void collide(const Real* f, Real omega, Real rho, Real ux, Real uy,
                                           Real uz, Real fx, Real fy, Real fz, Real inv_eps,
                                           const Store& store, NuT nu_t = nullptr) const {
    if constexpr (!Force) fx = fy = fz = Real(0);
    const Real kF = Force ? second * inv_eps : Real(0);  // a factor, not a branch: GCC vectorises it
    if constexpr (MrtBasis<S>::defined)
      if (kind == Collision::MRT)
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return collide_pairs<S, true>(f, omega, rho, ux, uy, uz, fx, fy, fz, inv_eps, kF, store,
                                      nu_t);
#else
        return collide_sums<S, Force>(f, omega, rho, ux, uy, uz, fx, fy, fz, inv_eps, store, nu_t);
#endif
    collide_pairs<S, false>(f, omega, rho, ux, uy, uz, fx, fy, fz, inv_eps, kF, store, nu_t);
  }

  // MRT on a CPU, direction by direction, in loops that the compiler can vectorize. A second form
  // next to collide_pairs() because MRT in pairs took 1.3 to 2 times as long there (D3Q19, 8 cores,
  // GCC 13); a GPU gains from the pairs. A function call: inlined next to collide_pairs(), it makes
  // the kernel so long that the compiler vectorizes neither.
  template <class S, bool Force, class Store, class NuT = std::nullptr_t>
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  KOKKOS_FORCEINLINE_FUNCTION
#elif defined(_MSC_VER)
  __declspec(noinline) KOKKOS_FUNCTION
#else
  __attribute__((noinline)) KOKKOS_FUNCTION
#endif
  void collide_sums(const Real* f, Real omega, Real rho, Real ux, Real uy, Real uz, Real fx, Real fy,
                    Real fz, Real inv_eps, const Store& store, NuT nu_t = nullptr) const {
    Real eq[S::Q], F[S::Q];
    // a factor, not a branch: GCC then vectorises the kernels as without the option (same bits)
    const Real part = second * inv_eps;
    LATTIFLOW_UNROLL
    for (int i = 0; i < S::Q; ++i) {
      eq[i] = feq<S>(i, rho, ux, uy, uz, inv_eps);
      F[i] = Force ? guo_force<S>(i, ux, uy, uz, fx, fy, fz, part) : Real(0);
    }
    const Real wp = cs2 > 0 ? smagorinsky_omega<S>(f, eq, F, omega, rho, cs2, nu_t) : omega;
    relax<S>(f, eq, F, wp, store);
  }

  // TRT, BGK with LES, or MRT on a GPU: two opposite directions i and o at a time. Their equilibria
  // and forcing terms are the same up to the sign of the odd part, so each part is computed once:
  //   s = f_i + f_o,   eq_s = 2 w rho (1 + k (4.5 (c.u)^2 - 1.5 u.u)),   F_s = 2 w kF (9 (c.u)(c.F) - 3 u.F),
  //   d = f_i - f_o,   eq_d = 6 w rho c.u,                               F_d = 6 w c.F,
  //   f*_i, f*_o = E +- O,   E = [s + F_s - omega_+ (s - eq_s + F_s / 2)] / 2,
  //                          O = [d + F_d - omega_- (d - eq_d + F_d / 2)] / 2,
  // the sums of relax() in another order: the same to round-off, with far fewer operations.
  // k, kF: factors of the terms of second order in the equilibrium and in the force (1, or 1 / eps
  // in a porous zone; kF = 0 with ForceTerm::FirstOrder). Only the even part has them.
  // Mrt: with the correction of the class-3 rows, which are even: E - sum_k m_k(i) a_k.
  // kLes: is this an LES (1) or not (0), for a caller that knows it when compiling; -1: cs2 says it.
  template <class S, bool Mrt, int kLes = -1, class Store, class NuT = std::nullptr_t>
  KOKKOS_FORCEINLINE_FUNCTION void collide_pairs(const Real* f, Real omega, Real rho, Real ux,
                                                 Real uy, Real uz, Real fx, Real fy, Real fz, Real k,
                                                 Real kF, const Store& store, NuT nu_t = nullptr) const {
    const Real krho = k * rho, uu = ux * ux + uy * uy + uz * uz;
    const Real uF = kF * (ux * fx + uy * fy + uz * fz);
    // eq_s - F_s / 2 = w (A + 9 (c.u)(c.a))
    const Real A = Real(2) * rho - Real(3) * krho * uu + Real(3) * uF;
    const Real ax = krho * ux - kF * fx, ay = krho * uy - kF * fy, az = krho * uz - kF * fz;
    using M = MrtBasis<S>;
    Real wp = omega, a[S::Q] = {};
    const bool les = kLes < 0 ? cs2 > 0 : kLes > 0;
    if (Mrt || les) {  // the stress of smagorinsky_omega(): the odd parts cancel in it
      Real p[6] = {0, 0, 0, 0, 0, 0};
      if constexpr (Mrt) {
        Real g = f[0] - Real(0.5 * S::w(0)) * A;
        if constexpr (kCorrectedEquilibrium<S>) g -= krho * feq_correction<S, Real>(0, ux, uy, uz);
        LATTIFLOW_UNROLL
        for (int r = 0; r < S::Q; ++r)
          if (M::kind(r) == 3) a[r] = Real(M::m(r, 0)) * g;
      }
      LATTIFLOW_UNROLL
      for (int i = 1; i < S::Q; ++i) {
        if (i > S::opp(i)) continue;
        const Real w = Real(S::w(i));
        Real g = f[i] + f[S::opp(i)] - w * A -
                 Real(9) * w * c_dot<S>(i, ux, uy, uz) * c_dot<S>(i, ax, ay, az);
        if constexpr (kCorrectedEquilibrium<S>)
          g -= Real(2) * krho * feq_correction<S, Real>(i, ux, uy, uz);
        const int cx = S::cx(i), cy = S::cy(i), cz = S::cz(i);
        add_c(p[0], cx * cx, g);
        add_c(p[1], cy * cy, g);
        add_c(p[2], cz * cz, g);
        add_c(p[3], cx * cy, g);
        add_c(p[4], cx * cz, g);
        add_c(p[5], cy * cz, g);
        if constexpr (Mrt) {
          LATTIFLOW_UNROLL
          for (int r = 0; r < S::Q; ++r)
            if (M::kind(r) == 3) a[r] += Real(M::m(r, i)) * g;
        }
      }
      if (les) wp = smagorinsky_rate(p, omega, rho, cs2, nu_t);
      if constexpr (Mrt) {
        LATTIFLOW_UNROLL
        for (int r = 0; r < S::Q; ++r)
          if (M::kind(r) == 3) a[r] *= (Real(M::rate(r)) - wp) * Real(1.0 / M::n2(r));
      }
    }
    const auto correction = [&](int i) {  // of MRT
      Real c = 0;
      if constexpr (Mrt) {
        LATTIFLOW_UNROLL
        for (int r = 0; r < S::Q; ++r)
          if (M::kind(r) == 3) c += Real(M::m(r, i)) * a[r];
      }
      return c;
    };
    const Real wm = kind == Collision::BGK ? wp : omega_minus(wp, lambda);
    const Real hp = Real(0.5) * wp, hm = Real(0.5) * wm;
    {
      const Real w = Real(S::w(0));
      Real eq = w * (rho - Real(1.5) * krho * uu);
      if constexpr (kCorrectedEquilibrium<S>) eq += krho * feq_correction<S, Real>(0, ux, uy, uz);
      store(0, f[0] - wp * (f[0] - eq) - (Real(1) - hp) * Real(3) * w * uF - correction(0));
    }
    // E = (1/2 - hp) s + w (B + 9 (c.u)(c.e)),   O = (1/2 - hm) d + w c.o
    const Real B = hp * A - Real(3) * uF;
    const Real ex = hp * ax + kF * fx, ey = hp * ay + kF * fy, ez = hp * az + kF * fz;
    const Real rm = Real(3) * wm * rho, fm = Real(3) - Real(3) * hm;
    const Real ox = rm * ux + fm * fx, oy = rm * uy + fm * fy, oz = rm * uz + fm * fz;
    LATTIFLOW_UNROLL
    for (int i = 1; i < S::Q; ++i) {
      const int o = S::opp(i);
      if (i > o) continue;
      const Real w = Real(S::w(i));
      Real E = (Real(0.5) - hp) * (f[i] + f[o]) + w * B +
               Real(9) * w * c_dot<S>(i, ux, uy, uz) * c_dot<S>(i, ex, ey, ez);
      if constexpr (kCorrectedEquilibrium<S>)
        E += wp * krho * feq_correction<S, Real>(i, ux, uy, uz);
      E -= correction(i);
      const Real O = (Real(0.5) - hm) * (f[i] - f[o]) + w * c_dot<S>(i, ox, oy, oz);
      store(i, E + O);
      store(o, E - O);
    }
  }

  // The relaxation itself, for any equilibrium eq[] and forcing term F[]
  // (also used by the two-phase hydrodynamics, phase_field.hpp); wp: the
  // shear rate omega_+.
  template <class S, class Store>
  KOKKOS_FORCEINLINE_FUNCTION void relax(const Real* f, const Real* eq, const Real* F, Real wp,
                                         const Store& store) const {
    if (kind == Collision::BGK) {  // BGK with a local rate (LES)
      LATTIFLOW_UNROLL
      for (int i = 0; i < S::Q; ++i)
        store(i, f[i] - wp * (f[i] - eq[i]) + (Real(1) - Real(0.5) * wp) * F[i]);
      return;
    }

    // TRT: f_i^+- = (f_i +- f_opp(i)) / 2, same split for f^eq and F_i
    const Real wm = omega_minus(wp, lambda);
    const auto trt = [&](int i) {
      const int o = S::opp(i);
      const Real fp = Real(0.5) * (f[i] + f[o]), fm = Real(0.5) * (f[i] - f[o]);
      const Real ep = Real(0.5) * (eq[i] + eq[o]), em = Real(0.5) * (eq[i] - eq[o]);
      const Real Fp = Real(0.5) * (F[i] + F[o]), Fm = Real(0.5) * (F[i] - F[o]);
      return f[i] - wp * (fp - ep) - wm * (fm - em) + (Real(1) - Real(0.5) * wp) * Fp +
             (Real(1) - Real(0.5) * wm) * Fm;
    };

    if constexpr (MrtBasis<S>::defined) {
      if (kind == Collision::MRT) {  // TRT and the correction of the class-3 rows
        using M = MrtBasis<S>;
        Real a[S::Q];
        LATTIFLOW_UNROLL
        for (int k = 0; k < S::Q; ++k) {
          a[k] = 0;
          if (M::kind(k) == 3) {
            Real d = 0;
            LATTIFLOW_UNROLL
            for (int i = 0; i < S::Q; ++i)
              d += Real(M::m(k, i)) * (f[i] - eq[i] + Real(0.5) * F[i]);
            a[k] = (Real(M::rate(k)) - wp) * d * Real(1.0 / M::n2(k));
          }
        }
        LATTIFLOW_UNROLL
        for (int i = 0; i < S::Q; ++i) {
          Real out = trt(i);
          LATTIFLOW_UNROLL
          for (int k = 0; k < S::Q; ++k)
            if (M::kind(k) == 3) out -= Real(M::m(k, i)) * a[k];
          store(i, out);
        }
        return;
      }
    }
    LATTIFLOW_UNROLL
    for (int i = 0; i < S::Q; ++i) store(i, trt(i));
  }
};

}  // namespace lattiflow::detail

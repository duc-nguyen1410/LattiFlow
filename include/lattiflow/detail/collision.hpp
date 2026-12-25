// BGK collision with Guo forcing (docs/methods.md §4, §5):
//
//   f*_i = f_i - omega (f_i - f_i^eq) + (1 - omega/2) F_i
//
// omega = 1 / tau, f^eq from equilibrium.hpp, F_i from forcing.hpp.
// CollisionModel below adds TRT, MRT and the Smagorinsky LES model (§4.1).
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/equilibrium.hpp"
#include "lattiflow/detail/forcing.hpp"
#include "lattiflow/detail/stencils.hpp"
#include "lattiflow/lattiflow.hpp"

namespace lattiflow::detail {

// Post-collision population i. With Force = false the forcing term is skipped
// (no force anywhere: the fastest path).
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
inline double bounded_lambda(double lambda, double tau) {
  const double s = tau - 0.5;
  return Kokkos::min(lambda, s * (0.1 + 20.0 * s));
}

// Smagorinsky: local relaxation rate 1/tau from the non-equilibrium stress
//   Pi_ab = sum_i c_ia c_ib (f_i - f_i^eq + F_i / 2),   |Pi| = sqrt(Pi_ab Pi_ab),
//   nu = nu_0 + (Cs dx)^2 |S|,  |S| = sqrt(2 S_ab S_ab),  S = -Pi / (2 rho c_s^2 tau)
//   =>  tau = (tau_0 + sqrt(tau_0^2 + 18 sqrt(2) Cs^2 |Pi| / rho)) / 2.
template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real smagorinsky_omega(const Real* f, const Real* eq, const Real* F,
                                                   Real omega, Real rho, Real cs2) {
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
  const Real pi = Kokkos::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2] +
                               Real(2) * (p[3] * p[3] + p[4] * p[4] + p[5] * p[5]));
  const Real tau0 = Real(1) / omega;
  const Real tau =
      Real(0.5) * (tau0 + Kokkos::sqrt(tau0 * tau0 + Real(18 * 1.4142135623730951) * cs2 * pi / rho));
  return Real(1) / tau;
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

  template <class S, bool Force, class Store>
  KOKKOS_FORCEINLINE_FUNCTION void collide(const Real* f, Real omega, Real rho, Real ux, Real uy,
                                           Real uz, Real fx, Real fy, Real fz, Real inv_eps,
                                           const Store& store) const {
    Real eq[S::Q], F[S::Q];
    LATTIFLOW_UNROLL
    for (int i = 0; i < S::Q; ++i) {
      eq[i] = feq<S>(i, rho, ux, uy, uz, inv_eps);
      F[i] = Force ? guo_force<S>(i, ux, uy, uz, fx, fy, fz, inv_eps) : Real(0);
    }
    const Real wp = cs2 > 0 ? smagorinsky_omega<S>(f, eq, F, omega, rho, cs2) : omega;
    relax<S>(f, eq, F, wp, store);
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

    // TRT on GPUs: without the correction below, which is zero but costs time. The CPU keeps
    // it: without it the compiler fuses the other terms in another order, and CPU and GPU
    // then differ by round-off. "Not MRT" instead of "TRT" tells the compiler that only MRT
    // is left below, so that it drops the test of kind in each row.
    KOKKOS_IF_ON_DEVICE((
        if (kind != Collision::MRT) {
          const Real wm = omega_minus(wp, lambda);
          LATTIFLOW_UNROLL
          for (int i = 0; i < S::Q; ++i) {
            const int o = S::opp(i);
            const Real fp = Real(0.5) * (f[i] + f[o]), fm = Real(0.5) * (f[i] - f[o]);
            const Real ep = Real(0.5) * (eq[i] + eq[o]), em = Real(0.5) * (eq[i] - eq[o]);
            const Real Fp = Real(0.5) * (F[i] + F[o]), Fm = Real(0.5) * (F[i] - F[o]);
            store(i, f[i] - wp * (fp - ep) - wm * (fm - em) + (Real(1) - Real(0.5) * wp) * Fp +
                         (Real(1) - Real(0.5) * wm) * Fm);
          }
          return;
        }))

    // MRT: coefficients of the class-3 rows (zero for TRT)
    [[maybe_unused]] Real a[S::Q];
    if constexpr (MrtBasis<S>::defined) {
      using M = MrtBasis<S>;
      LATTIFLOW_UNROLL
      for (int k = 0; k < S::Q; ++k) {
        a[k] = 0;
        if (M::kind(k) == 3 && kind == Collision::MRT) {
          Real d = 0;
          LATTIFLOW_UNROLL
          for (int i = 0; i < S::Q; ++i)
            d += Real(M::m(k, i)) * (f[i] - eq[i] + Real(0.5) * F[i]);
          a[k] = (Real(M::rate(k)) - wp) * d * Real(1.0 / M::n2(k));
        }
      }
    }

    // TRT: f_i^+- = (f_i +- f_opp(i)) / 2, same split for f^eq and F_i
    const Real wm = omega_minus(wp, lambda);
    LATTIFLOW_UNROLL
    for (int i = 0; i < S::Q; ++i) {
      const int o = S::opp(i);
      const Real fp = Real(0.5) * (f[i] + f[o]), fm = Real(0.5) * (f[i] - f[o]);
      const Real ep = Real(0.5) * (eq[i] + eq[o]), em = Real(0.5) * (eq[i] - eq[o]);
      const Real Fp = Real(0.5) * (F[i] + F[o]), Fm = Real(0.5) * (F[i] - F[o]);
      Real out = f[i] - wp * (fp - ep) - wm * (fm - em) + (Real(1) - Real(0.5) * wp) * Fp +
                 (Real(1) - Real(0.5) * wm) * Fm;
      if constexpr (MrtBasis<S>::defined) {
        LATTIFLOW_UNROLL
        for (int k = 0; k < S::Q; ++k)
          if (MrtBasis<S>::kind(k) == 3) out -= Real(MrtBasis<S>::m(k, i)) * a[k];
      }
      store(i, out);
    }
  }
};

}  // namespace lattiflow::detail

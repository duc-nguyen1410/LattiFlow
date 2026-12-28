// Discrete adjoint, one cell (docs/adjoint-guide.md §4, docs/algorithms/adjoint.md).
//
// The forward step of a fluid cell with a per-cell Brinkman field alpha(x)
// (Solver::set_brinkman) and its transpose. Forward, from the pre-collision
// populations f (after streaming and boundaries):
//
//   rho = sum_i f_i,  j = sum_i c_i f_i,  v = (j + Fb/2) / rho,
//   u = v / (1 + alpha/2),            (Guo implicit drag: rho u = j + F/2)
//   F = Fb - alpha rho u,             (total force: body force + Brinkman drag)
//   f*_i = f_i - w+ (f_i^+ - e_i^+) - w- (f_i^- - e_i^-)
//              + (1 - w+/2) F_i^+ + (1 - w-/2) F_i^-          (TRT; BGK: w- = w+)
//
// with e_i = feq(rho, u) and F_i = guo_force(u, F). alpha = 0 is plain fluid
// and the step is exactly flow_cell() of flow_cell.hpp; alpha -> infinity
// stops the flow (a solid). This is Guo & Zhao's porous model with eps = 1,
// nu/K = alpha and no Forchheimer term.
//
// The transpose (reverse mode, written by hand) maps the adjoint mu of f*
// to the adjoint of f and of alpha. The objective of a steady flow is a sum
// of per-cell terms of rho, u and the viscous stress (objective_cell).
//
// Dual: a number with one derivative, used only to run the forward code as
// its own tangent (Solver::tangent_step) for the dot-product tests.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/collision.hpp"
#include "lattiflow/detail/cell/equilibrium.hpp"
#include "lattiflow/detail/cell/forcing.hpp"
#include "lattiflow/detail/cell/stencils.hpp"

namespace lattiflow::detail {

// ---- a forward-mode number: value v and derivative d ------------------------
struct Dual {
  double v = 0, d = 0;
  KOKKOS_INLINE_FUNCTION Dual() = default;
  KOKKOS_INLINE_FUNCTION Dual(double value) : v(value), d(0) {}  // NOLINT: implicit on purpose
  KOKKOS_INLINE_FUNCTION Dual(double value, double deriv) : v(value), d(deriv) {}
  // the value alone, for decisions that do not depend on the perturbation
  // (e.g. moving_links_balanced() in boundary.hpp)
  KOKKOS_INLINE_FUNCTION explicit operator double() const { return v; }
  KOKKOS_INLINE_FUNCTION Dual& operator+=(const Dual& o) { v += o.v; d += o.d; return *this; }
  KOKKOS_INLINE_FUNCTION Dual& operator-=(const Dual& o) { v -= o.v; d -= o.d; return *this; }
  KOKKOS_INLINE_FUNCTION Dual& operator*=(const Dual& o) { d = d * o.v + v * o.d; v *= o.v; return *this; }
  KOKKOS_INLINE_FUNCTION Dual& operator/=(const Dual& o) {
    v /= o.v;
    d = (d - v * o.d) / o.v;
    return *this;
  }
};
KOKKOS_INLINE_FUNCTION Dual operator+(Dual a, const Dual& b) { return a += b; }
KOKKOS_INLINE_FUNCTION Dual operator-(Dual a, const Dual& b) { return a -= b; }
KOKKOS_INLINE_FUNCTION Dual operator*(Dual a, const Dual& b) { return a *= b; }
KOKKOS_INLINE_FUNCTION Dual operator/(Dual a, const Dual& b) { return a /= b; }
KOKKOS_INLINE_FUNCTION Dual operator-(const Dual& a) { return Dual(-a.v, -a.d); }
KOKKOS_INLINE_FUNCTION bool operator<(const Dual& a, const Dual& b) { return a.v < b.v; }
KOKKOS_INLINE_FUNCTION bool operator>(const Dual& a, const Dual& b) { return a.v > b.v; }

// Relaxation rates of the collision: TRT (w+, w-), BGK as w- = w+.
struct Rates {
  double wp = 1, wm = 1;
  bool trt = false;
};

// ---- forward ------------------------------------------------------------------
// Moments of a cell with Brinkman drag. Returns rho, u (with the half force)
// and the total force F; v and s = 1 / (1 + alpha/2) for the transpose.
template <class S, class R>
KOKKOS_INLINE_FUNCTION void brinkman_moments(const R* f, const R* Fb, const R& alpha, R& rho,
                                             R* v, R& s, R* u, R* F) {
  R j[3] = {R(0), R(0), R(0)};
  rho = R(0);
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    rho += f[i];
    j[0] += f[i] * R(S::cx(i));
    j[1] += f[i] * R(S::cy(i));
    if constexpr (S::dim == 3) j[2] += f[i] * R(S::cz(i));
  }
  const R inv_rho = R(1) / rho;  // as velocity() in moments.hpp
  s = R(1) / (R(1) + R(0.5) * alpha);
  for (int a = 0; a < 3; ++a) {
    v[a] = (j[a] + R(0.5) * Fb[a]) * inv_rho;
    u[a] = v[a] * s;
    F[a] = Fb[a] - alpha * rho * u[a];
  }
}

// Post-collision populations out[] of one cell from its pre-collision f[].
template <class S, class R>
KOKKOS_INLINE_FUNCTION void brinkman_collide(const R* f, const R* Fb, const R& alpha,
                                             const Rates& k, R* out) {
  R rho, v[3], s, u[3], F[3];
  brinkman_moments<S>(f, Fb, alpha, rho, v, s, u, F);
  if (!k.trt) {  // BGK: exactly collide() of collision.hpp
    LATTIFLOW_UNROLL
    for (int i = 0; i < S::Q; ++i)
      out[i] = collide<S, R, true>(i, f[i], R(k.wp), rho, u[0], u[1], u[2], F[0], F[1], F[2]);
    return;
  }
  R eq[S::Q], Fi[S::Q];  // TRT: CollisionModel::relax() of collision.hpp
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    eq[i] = feq<S>(i, rho, u[0], u[1], u[2]);
    Fi[i] = guo_force<S>(i, u[0], u[1], u[2], F[0], F[1], F[2]);
  }
  const R wp(k.wp), wm(k.wm);
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    const int o = S::opp(i);
    const R fp = R(0.5) * (f[i] + f[o]), fm = R(0.5) * (f[i] - f[o]);
    const R ep = R(0.5) * (eq[i] + eq[o]), em = R(0.5) * (eq[i] - eq[o]);
    const R Fp = R(0.5) * (Fi[i] + Fi[o]), Fm = R(0.5) * (Fi[i] - Fi[o]);
    out[i] = f[i] - wp * (fp - ep) - wm * (fm - em) + (R(1) - R(0.5) * wp) * Fp +
             (R(1) - R(0.5) * wm) * Fm;
  }
}

// ---- transpose ------------------------------------------------------------------
// The common tail of every transpose: given the adjoints rb of rho, ub of u
// and Fbar of the total force F, add the adjoint of f to fbar[] and of alpha
// to abar (through F = Fb - alpha rho u, u = s v, v = (j + Fb/2) / rho).
// Fbb (optional): += the adjoint of the body force Fb (buoyancy, scalar_adjoint.hpp).
template <class S>
KOKKOS_INLINE_FUNCTION void moments_adjoint(double rho, const double* v, double s, const double* u,
                                            double alpha, double rb, double* ub,
                                            const double* Fbar, double* fbar, double& abar,
                                            double* Fbb = nullptr) {
  double uF = 0;
  for (int a = 0; a < 3; ++a) {
    uF += u[a] * Fbar[a];
    ub[a] -= alpha * rho * Fbar[a];
  }
  rb -= alpha * uF;
  abar -= rho * uF;
  double vb[3], ubv = 0, vbv = 0;
  for (int a = 0; a < 3; ++a) {
    vb[a] = s * ub[a];
    ubv += ub[a] * v[a];
  }
  abar -= 0.5 * s * s * ubv;
  const double inv_rho = 1.0 / rho;
  double jb[3];
  for (int a = 0; a < 3; ++a) {
    jb[a] = vb[a] * inv_rho;
    vbv += vb[a] * v[a];
  }
  rb -= vbv * inv_rho;
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i)
    fbar[i] += rb + S::cx(i) * jb[0] + S::cy(i) * jb[1] + S::cz(i) * jb[2];
  if (Fbb)  // Fb enters F directly and v as Fb / (2 rho)
    for (int a = 0; a < 3; ++a) Fbb[a] += Fbar[a] + 0.5 * jb[a];
}

// (dC/df)^T mu -> fbar[], (dC/dalpha)^T mu -> abar, at the pre-collision f[].
template <class S>
KOKKOS_INLINE_FUNCTION void brinkman_collide_adjoint(const double* f, const double* Fb,
                                                     double alpha, const Rates& k,
                                                     const double* mu, double* fbar,
                                                     double& abar, double* Fbb = nullptr) {
  double rho, v[3], s, u[3], F[3];
  brinkman_moments<S>(f, Fb, alpha, rho, v, s, u, F);
  const double cp = 1.0 - 0.5 * k.wp, cm = 1.0 - 0.5 * k.wm;
  double rb = 0, ub[3] = {0, 0, 0}, Fbar[3] = {0, 0, 0};
  const double usq = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    const int o = S::opp(i);
    const double mp = 0.5 * (mu[i] + mu[o]), mm = 0.5 * (mu[i] - mu[o]);
    fbar[i] = mu[i] - k.wp * mp - k.wm * mm;  // the explicit f_i of the relaxation
    const double eb = k.wp * mp + k.wm * mm;  // adjoint of e_i
    const double Fib = cp * mp + cm * mm;     // adjoint of F_i
    const double c[3] = {double(S::cx(i)), double(S::cy(i)), double(S::cz(i))};
    const double cu = c[0] * u[0] + c[1] * u[1] + c[2] * u[2];
    const double cF = c[0] * F[0] + c[1] * F[1] + c[2] * F[2];
    const double w = S::w(i);
    // e_i = w rho (1 + 3 cu + 4.5 cu^2 - 1.5 u.u)
    rb += eb * w * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq);
    // F_i = w (3 c.F + 9 (c.u)(c.F) - 3 u.F)
    for (int a = 0; a < 3; ++a) {
      ub[a] += eb * w * rho * (3.0 * c[a] + 9.0 * cu * c[a] - 3.0 * u[a]);
      Fbar[a] += Fib * w * (3.0 * c[a] + 9.0 * cu * c[a] - 3.0 * u[a]);
      ub[a] += Fib * w * (9.0 * cF * c[a] - 3.0 * F[a]);
    }
  }
  abar = 0;
  moments_adjoint<S>(rho, v, s, u, alpha, rb, ub, Fbar, fbar, abar, Fbb);
}

// ---- objective: per-cell terms --------------------------------------------------
// J_cell = a rho + b . (rho u) + c/2 |u - ut|^2 + d phi,
//   phi = sigma : sigma / (2 rho nu) + alpha rho |u|^2   (dissipation density)
//   sigma = -(1 - w/2) P,  P = sum_i c_i c_i f_i - rho/3 I - rho u u + (F u + u F)/2
// (sigma: the viscous stress from the non-equilibrium moments with Guo's
// forcing correction, as smagorinsky_omega() in collision.hpp; nu = (1/w - 1/2)/3).
struct CellWeights {
  double a = 0, b[3] = {0, 0, 0}, c = 0, ut[3] = {0, 0, 0}, d = 0;
};

template <class S>
KOKKOS_INLINE_FUNCTION void stress_P(const double* f, double rho, const double* u, const double* F,
                                     double P[3][3]) {
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) P[a][b] = 0;
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    const double c[3] = {double(S::cx(i)), double(S::cy(i)), double(S::cz(i))};
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) P[a][b] += c[a] * c[b] * f[i];
  }
  for (int a = 0; a < S::dim; ++a)
    for (int b = 0; b < S::dim; ++b)
      P[a][b] += -(a == b ? rho / 3.0 : 0.0) - rho * u[a] * u[b] + 0.5 * (F[a] * u[b] + u[a] * F[b]);
}

template <class S>
KOKKOS_INLINE_FUNCTION double objective_cell(const double* f, const double* Fb, double alpha,
                                             double omega, const CellWeights& w) {
  double rho, v[3], s, u[3], F[3];
  brinkman_moments<S>(f, Fb, alpha, rho, v, s, u, F);
  double J = w.a * rho;
  double usq = 0, e2 = 0;
  for (int a = 0; a < 3; ++a) {
    J += w.b[a] * rho * u[a];
    usq += u[a] * u[a];
    e2 += (u[a] - w.ut[a]) * (u[a] - w.ut[a]);
  }
  J += 0.5 * w.c * e2;
  if (w.d != 0) {
    double P[3][3];
    stress_P<S>(f, rho, u, F, P);
    double PP = 0;
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) PP += P[a][b] * P[a][b];
    const double k = 1.0 - 0.5 * omega, nu = (1.0 / omega - 0.5) / 3.0;
    J += w.d * (k * k * PP / (2.0 * rho * nu) + alpha * rho * usq);
  }
  return J;
}

// dJ_cell/df -> fbar[], dJ_cell/dalpha (explicit) -> abar.
template <class S>
KOKKOS_INLINE_FUNCTION void objective_cell_adjoint(const double* f, const double* Fb, double alpha,
                                                   double omega, const CellWeights& w,
                                                   double* fbar, double& abar,
                                                   double* Fbb = nullptr) {
  double rho, v[3], s, u[3], F[3];
  brinkman_moments<S>(f, Fb, alpha, rho, v, s, u, F);
  for (int i = 0; i < S::Q; ++i) fbar[i] = 0;
  abar = 0;
  double rb = w.a, ub[3], Fbar[3] = {0, 0, 0}, usq = 0;
  for (int a = 0; a < 3; ++a) {
    rb += w.b[a] * u[a];
    ub[a] = w.b[a] * rho + w.c * (u[a] - w.ut[a]);
    usq += u[a] * u[a];
  }
  if (w.d != 0) {
    double P[3][3];
    stress_P<S>(f, rho, u, F, P);
    double PP = 0;
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) PP += P[a][b] * P[a][b];
    const double k = 1.0 - 0.5 * omega, nu = (1.0 / omega - 0.5) / 3.0;
    const double phiv = k * k * PP / (2.0 * rho * nu);
    rb -= w.d * phiv / rho;
    double Pb[3][3];  // adjoint of P (symmetric)
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) Pb[a][b] = w.d * k * k * P[a][b] / (rho * nu);
    // P = Pi - rho/3 I - rho u u + (F u + u F)/2
    double tr = 0;
    for (int a = 0; a < S::dim; ++a) {
      tr += Pb[a][a];
      for (int b = 0; b < S::dim; ++b) {
        rb -= u[a] * Pb[a][b] * u[b];
        ub[a] += -2.0 * rho * Pb[a][b] * u[b] + Pb[a][b] * F[b];
        Fbar[a] += Pb[a][b] * u[b];
      }
    }
    rb -= tr / 3.0;
    LATTIFLOW_UNROLL
    for (int i = 0; i < S::Q; ++i) {
      const double c[3] = {double(S::cx(i)), double(S::cy(i)), double(S::cz(i))};
      double t = 0;
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) t += Pb[a][b] * c[a] * c[b];
      fbar[i] += t;
    }
    // Brinkman part alpha rho |u|^2
    abar += w.d * rho * usq;
    rb += w.d * alpha * usq;
    for (int a = 0; a < 3; ++a) ub[a] += 2.0 * w.d * alpha * rho * u[a];
  }
  moments_adjoint<S>(rho, v, s, u, alpha, rb, ub, Fbar, fbar, abar, Fbb);
}

}  // namespace lattiflow::detail

// Forces on the fluid (docs/methods.md §5, §8, §9).
//
//   Forcing ..... body force per cell: uniform + Boussinesq buoyancy + IBM
//   guo_force ... Guo et al. (2002) forcing term F_i of the collision
//   porous_flow . Guo & Zhao (2002) velocity and drag in a porous zone
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/lattiflow.hpp"

namespace lattiflow::detail {

// Body force per cell: a uniform part plus Boussinesq buoyancy from the
// scalars,  F = f + sum_{s < n} b_s C_s(x),  with b_s = -g beta_s and the
// reference values folded into f (f = F_body + sum_s g beta_s C0_s).
// C_s(x) is the value the scalar step stored in the previous time step.
// With immersed bodies the IBM force field ib is added.
template <class Real, class CView>
struct Forcing {
  Real f[3] = {0, 0, 0};
  int n = 0;  // scalars 0..n-1 act on the flow
  Real b[kMaxScalars][3] = {};
  CView c[kMaxScalars];
  bool ibm = false;  // add the immersed-boundary force field ib
  CView ib[3];

  template <class T>
  KOKKOS_FORCEINLINE_FUNCTION void at(int x, int y, int z, T& fx, T& fy, T& fz) const {
    fx = T(f[0]);
    fy = T(f[1]);
    fz = T(f[2]);
    for (int s = 0; s < n; ++s) {
      const T cs = T(c[s](x, y, z));
      fx += T(b[s][0]) * cs;
      fy += T(b[s][1]) * cs;
      fz += T(b[s][2]) * cs;
    }
    if (ibm) {
      fx += T(ib[0](x, y, z));
      fy += T(ib[1](x, y, z));
      fz += T(ib[2](x, y, z));
    }
  }

  // at() with the scalar values C_s from c_of(s) instead of the stored c[s]:
  // for reading the force of another cell inside the time-step kernel, which
  // writes c[s] in the same pass (HrrStreamCollide, time_step.hpp).
  template <class T, class COf>
  KOKKOS_FORCEINLINE_FUNCTION void at(int x, int y, int z, T& fx, T& fy, T& fz,
                                      const COf& c_of) const {
    fx = T(f[0]);
    fy = T(f[1]);
    fz = T(f[2]);
    for (int s = 0; s < n; ++s) {
      const T cs = T(c_of(s));
      fx += T(b[s][0]) * cs;
      fy += T(b[s][1]) * cs;
      fz += T(b[s][2]) * cs;
    }
    if (ibm) {
      fx += T(ib[0](x, y, z));
      fy += T(ib[1](x, y, z));
      fz += T(ib[2](x, y, z));
    }
  }
};

// Guo forcing term of population i (the collision adds (1 - omega/2) F_i):
//   F_i = w_i [ 3 c_i.F + 9 (c_i.u)(c_i.F) - 3 u.F ]
// The nonlinear terms are divided by the porosity eps in a porous zone.
template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real guo_force(int i, Real ux, Real uy, Real uz, Real fx, Real fy,
                                           Real fz, Real inv_eps = Real(1)) {
  const Real cx = Real(S::cx(i)), cy = Real(S::cy(i)), cz = Real(S::cz(i));
  const Real cu = cx * ux + cy * uy + cz * uz;
  const Real cF = cx * fx + cy * fy + cz * fz;
  const Real uF = ux * fx + uy * fy + uz * fz;
  return Real(S::w(i)) * (Real(3) * cF + inv_eps * (Real(9) * cu * cF - Real(3) * uF));
}

// Porous cell, Guo & Zhao (2002), generalized lattice Boltzmann model for the
// Brinkman-Forchheimer equation. From the momentum j = sum_i c_i f_i and the
// body force per volume Fb (body force + buoyancy), the superficial velocity
//   u = v / (c0 + sqrt(c0^2 + c1 |v|)),  v = (j + eps Fb / 2) / rho,
//   c0 = (1 + eps nu / (2 K)) / 2,  c1 = eps F_eps / (2 sqrt(K)),
// and the total force F = -rho eps (nu / K + F_eps |u| / sqrt(K)) u + eps Fb.
// nuk = nu / K and fe = F_eps / sqrt(K) in the lattice units of the level.
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION void porous_flow(Real rho, const Real* j, const Real* Fb, Real eps,
                                             Real nuk, Real fe, Real* u, Real* F) {
  Real v[3], vm2 = 0;
  for (int a = 0; a < 3; ++a) {
    v[a] = (j[a] + Real(0.5) * eps * Fb[a]) / rho;
    vm2 += v[a] * v[a];
  }
  const Real c0 = Real(0.5) * (Real(1) + Real(0.5) * eps * nuk), c1 = Real(0.5) * eps * fe;
  const Real vm = Kokkos::sqrt(vm2);
  const Real den = c0 + Kokkos::sqrt(c0 * c0 + c1 * vm);
  const Real um = vm / den;
  for (int a = 0; a < 3; ++a) {
    u[a] = v[a] / den;
    F[a] = -rho * eps * (nuk + fe * um) * u[a] + eps * Fb[a];
  }
}

// Velocity from the populations the solvers store between steps, which are
// post-collision f*. The collision adds the total force F to the momentum,
// j* = j + F, and the kernel's velocity is rho u = j + F/2, so
//   rho u = j* - F/2.
// Outside porous zones F = Fb: u = (j* - Fb/2) / rho. In a porous zone F
// includes the drag (porous_flow), which depends on u:
//   u (1 - a - b |u|) = v,  v = (j* - eps Fb / 2) / rho,
//   a = eps nu / (2 K),  b = eps F_eps / (2 sqrt(K)),
// solved for m = |u| (the root that vanishes with v), then u = v / (1 - a - b m).
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION void velocity_post(Real rho, const Real* jpost, const Real* Fb,
                                               bool porous, Real eps, Real nuk, Real fe,
                                               Real* u) {
  if (!porous) {
    for (int a = 0; a < 3; ++a) u[a] = (jpost[a] - Real(0.5) * Fb[a]) / rho;
    return;
  }
  Real v[3], w2 = 0;
  for (int a = 0; a < 3; ++a) {
    v[a] = (jpost[a] - Real(0.5) * eps * Fb[a]) / rho;
    w2 += v[a] * v[a];
  }
  const Real w = Kokkos::sqrt(w2);
  const Real c = Real(1) - Real(0.5) * eps * nuk, b = Real(0.5) * eps * fe;
  // m (c - b m) = w if c - b m > 0, m (b m - c) = w otherwise
  const Real m = c > 0 ? Real(2) * w / (c + Kokkos::sqrt(Kokkos::fmax(c * c - Real(4) * b * w, Real(0))))
                       : Real(2) * w / (-c + Kokkos::sqrt(c * c + Real(4) * b * w));
  for (int a = 0; a < 3; ++a) u[a] = v[a] / (c - b * m);
}

}  // namespace lattiflow::detail

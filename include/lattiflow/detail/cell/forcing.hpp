// Forces on the fluid (docs/methods.md §5, §8, §9).
//
//   Forcing ..... body force per cell: uniform + Boussinesq buoyancy + IBM,
//                 and a given force per cell (set_body_force_field)
//   guo_force ... Guo et al. (2002) forcing term F_i of the collision
//   porous_flow . Guo & Zhao (2002) velocity and drag in a porous zone
//   sponge_force  relaxation towards a target velocity in a sponge layer
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/stencils.hpp"
#include "lattiflow/lattiflow.hpp"

namespace lattiflow::detail {

// In place of a forcing: a time-step kernel without the force term.
struct NoForcing {
  template <class Force>
  explicit NoForcing(const Force&) {}
};

// Body force per cell: a uniform part plus Boussinesq buoyancy from the
// scalars,  F = f + sum_{s < n} b_s C_s(x),  with b_s = -g beta_s and the
// reference values folded into f (f = F_body + sum_s g beta_s C0_s).
// C_s(x) is the value the scalar step stored in the previous time step.
// With immersed bodies the IBM force field ib is added.
template <class Real, class CView>
struct ForcingBase {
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

  // The uniform force and the buoyancy without the immersed bodies (surface of a porous zone, flow_cell.hpp).
  template <class T, class COf>
  KOKKOS_FORCEINLINE_FUNCTION void given(int, int, int, T* F, const COf& c_of) const {
    for (int a = 0; a < 3; ++a) F[a] = T(f[a]);
    for (int s = 0; s < n; ++s) {
      const T cs = T(c_of(s));
      for (int a = 0; a < 3; ++a) F[a] += T(b[s][a]) * cs;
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

// The force with a given force per cell ff (set_body_force_field; empty views:
// none), which is part of at(), and a sponge layer (sponge_force): rate sig(x)
// (times the matrix w, drag_matrix below) and the target velocity, uniform (ut)
// or per cell (utf, if allocated). The
// sponge is not part of at(): it depends on u. The kernels without either take
// the ForcingBase part only, so that they are the same code as without them.
template <class Real, class CView>
struct Forcing : ForcingBase<Real, CView> {
  CView ff[3];  // in 2D the third one stays empty
  bool sponge = false;
  CView sig;
  Real w[6] = {1, 1, 1, 0, 0, 0};  // drag_matrix
  Real ut[3] = {0, 0, 0};
  CView utf[3];

  // Add the given force of the cell to (fx, fy, fz).
  template <class T>
  KOKKOS_FORCEINLINE_FUNCTION void add_field(int x, int y, int z, T& fx, T& fy, T& fz) const {
    if (ff[0].data() == nullptr) return;
    fx += T(ff[0](x, y, z));
    fy += T(ff[1](x, y, z));
    if (ff[2].data() != nullptr) fz += T(ff[2](x, y, z));
  }
  template <class T>
  KOKKOS_FORCEINLINE_FUNCTION void at(int x, int y, int z, T& fx, T& fy, T& fz) const {
    ForcingBase<Real, CView>::at(x, y, z, fx, fy, fz);
    add_field(x, y, z, fx, fy, fz);
  }
  template <class T, class COf>
  KOKKOS_FORCEINLINE_FUNCTION void at(int x, int y, int z, T& fx, T& fy, T& fz,
                                      const COf& c_of) const {
    ForcingBase<Real, CView>::at(x, y, z, fx, fy, fz, c_of);
    add_field(x, y, z, fx, fy, fz);
  }

  template <class T, class COf>
  KOKKOS_FORCEINLINE_FUNCTION void given(int x, int y, int z, T* F, const COf& c_of) const {
    ForcingBase<Real, CView>::given(x, y, z, F, c_of);
    add_field(x, y, z, F[0], F[1], F[2]);
  }

  // Sponge rate at a cell (0: no sponge there) and its target velocity.
  template <class T>
  KOKKOS_FORCEINLINE_FUNCTION T sigma(int x, int y, int z) const {
    return sponge ? T(sig(x, y, z)) : T(0);
  }
  // The matrix of drag_matrix() at a cell: the same in every cell.
  template <class T>
  KOKKOS_FORCEINLINE_FUNCTION void matrix(int, int, int, T* m) const {
    for (int a = 0; a < 6; ++a) m[a] = T(w[a]);
  }
  template <class T>
  KOKKOS_FORCEINLINE_FUNCTION void target(int x, int y, int z, T* u) const {
    const bool field = utf[0].data() != nullptr;
    for (int a = 0; a < 3; ++a) u[a] = field ? T(utf[a](x, y, z)) : T(ut[a]);
  }
};

// Forcing with a rotation that differs from plane to plane of the z axis
// (set_rotation_profile; the vortex force of a Stokes drift), with or without
// a sponge layer of rate s(x) and target velocity ut(x):
//   F = Fb - s rho (u - ut) - rho Omega(z) x u.
// rot(z, 0) is the rate r of the plane, the largest |component| of Omega, and
// rot(z, 1..3) the direction Omega / r (0 where r = 0). The kernels use the
// same sponge_force() as for a uniform rotation: with ut' the velocity at
// which the two forces cancel, s ut' + Omega x ut' = s ut, the force is
//   F = Fb - sig W rho (u - ut'),   sig W = s I + [Omega x],
// with sig the larger of r and s, and W the matrix of drag_matrix() with the
// factors s / sig and Omega / sig. target() must return ut' (the solver
// stores it in ut / utf; 0 where s = 0). Without a sponge, sig = r and
// W = {0, 0, 0, Omega / r}: the numbers of a uniform rotation of this vector.
// The kernels of this type are compiled apart from those of Forcing, which
// stay the same code.
template <class Real, class CView, class RotView>
struct ForcingRot : Forcing<Real, CView> {
  RotView rot;

  ForcingRot() = default;
  ForcingRot(const Forcing<Real, CView>& F, const RotView& r) : Forcing<Real, CView>(F), rot(r) {}

  template <class T>
  KOKKOS_FORCEINLINE_FUNCTION T sigma(int x, int y, int z) const {
    const T s = this->sponge ? T(this->sig(x, y, z)) : T(0), r = T(rot(z, 0));
    return s > r ? s : r;
  }
  template <class T>
  KOKKOS_FORCEINLINE_FUNCTION void matrix(int x, int y, int z, T* m) const {
    const T s = this->sponge ? T(this->sig(x, y, z)) : T(0), r = T(rot(z, 0));
    T a = T(1), b = T(1);  // s / sig and r / sig
    if (s > r)
      b = r / s;
    else if (r > T(0))
      a = s / r;
    m[0] = m[1] = m[2] = a;
    for (int k = 0; k < 3; ++k) m[3 + k] = b * T(rot(z, 1 + k));
  }
};

// Guo forcing term of population i (the collision adds (1 - omega/2) F_i):
//   F_i = w_i [ 3 c_i.F + 9 (c_i.u)(c_i.F) - 3 u.F ]
// The nonlinear terms are divided by the porosity eps in a porous zone.
template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real guo_force(int i, Real ux, Real uy, Real uz, Real fx, Real fy,
                                           Real fz, Real inv_eps = Real(1)) {
  Real cu, cF;
  KOKKOS_IF_ON_HOST((  // as in c_dot(), with the constants shared: the same rounding as on GPUs
      const Real cx = Real(S::cx(i)), cy = Real(S::cy(i)), cz = Real(S::cz(i));
      cu = cx * ux + cy * uy + cz * uz;
      cF = cx * fx + cy * fy + cz * fz;))
  KOKKOS_IF_ON_DEVICE((
      cu = c_dot<S>(i, ux, uy, uz);
      cF = c_dot<S>(i, fx, fy, fz);))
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

// out = W q = {w[0] q0, w[1] q1, w[2] q2} + {w[3], w[4], w[5]} x q: the matrix of
// a drag with a factor per component and a rotation (Coriolis force), both
// relative to the rate sig.
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION void drag_matrix(const Real* w, const Real* q, Real* out) {
  out[0] = w[0] * q[0] + w[4] * q[2] - w[5] * q[1];
  out[1] = w[1] * q[1] + w[5] * q[0] - w[3] * q[2];
  out[2] = w[2] * q[2] + w[3] * q[1] - w[4] * q[0];
}

// Sponge (relaxation) layer: F = Fb - sig rho (u - ut) with the rate sig >= 0
// (per time step) and the target velocity ut. The force depends on u and u on
// half the force, rho u = j + F/2; the two are solved exactly (not lagged):
//   u = (j + Fb/2 + sig rho ut / 2) / (rho (1 + sig/2)),
//   F = Fb - k (j + Fb/2 - rho ut),   k = sig / (1 + sig/2).
// Replaces the body force (fx, fy, fz) = Fb by F, so that velocity(rho, j, F)
// is this u and the collision uses F like any other force. Per step the
// difference u - ut shrinks by (1 - sig/2) / (1 + sig/2) (Crank-Nicolson).
// half = -1/2: from the stored post-collision momentum j* = j + F, where
// rho u = j* - F/2 (the outputs); this needs sig < 2.
// w: the matrix of drag_matrix() in front of u - ut. With w = {1, 1, 1, 0, 0, 0}
// it is the identity; w[a] != 1: sig -> sig w[a] in component a (a drag that
// differs between the components). With a rotation part the components are
// coupled and the 3 x 3 system
//   (I + half sig W) q = j + half Fb - rho ut,   q = rho (u - ut),   F = Fb - sig W q
// is solved in closed form. The Coriolis force alone (w[0..2] = 0) then turns
// u by a fixed angle per step and keeps |u|.
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION void sponge_force(Real sig, const Real* w, const Real* ut, Real rho,
                                              Real jx, Real jy, Real jz, Real& fx, Real& fy,
                                              Real& fz, Real half = Real(0.5)) {
  if (w[3] != Real(0) || w[4] != Real(0) || w[5] != Real(0)) {
    const Real h = half * sig;
    const Real a0 = Real(1) + h * w[0], a1 = Real(1) + h * w[1], a2 = Real(1) + h * w[2];
    const Real c0 = h * w[3], c1 = h * w[4], c2 = h * w[5];
    const Real r0 = jx + half * fx - rho * ut[0], r1 = jy + half * fy - rho * ut[1],
               r2 = jz + half * fz - rho * ut[2];
    const Real inv = Real(1) / (a0 * a1 * a2 + a0 * c0 * c0 + a1 * c1 * c1 + a2 * c2 * c2);
    const Real q[3] = {
        inv * ((a1 * a2 + c0 * c0) * r0 + (c0 * c1 + a2 * c2) * r1 + (c0 * c2 - a1 * c1) * r2),
        inv * ((c0 * c1 - a2 * c2) * r0 + (a0 * a2 + c1 * c1) * r1 + (c1 * c2 + a0 * c0) * r2),
        inv * ((c0 * c2 + a1 * c1) * r0 + (c1 * c2 - a0 * c0) * r1 + (a0 * a1 + c2 * c2) * r2)};
    Real wq[3];
    drag_matrix(w, q, wq);
    fx -= sig * wq[0];
    fy -= sig * wq[1];
    fz -= sig * wq[2];
    return;
  }
  const auto k = [&](int a) { return sig * w[a] / (Real(1) + half * sig * w[a]); };
  fx -= k(0) * (jx + half * fx - rho * ut[0]);
  fy -= k(1) * (jy + half * fy - rho * ut[1]);
  fz -= k(2) * (jz + half * fz - rho * ut[2]);
}

// Sponge in a porous cell: the total force of porous_flow() gains
// -sig rho (u - ut), which is its own Darcy term and body force with
//   nu/K -> nu/K + sig/eps,   Fb -> Fb + sig rho ut / eps.
// The same rate in every direction only (the solvers refuse others there).
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION void sponge_porous(Real sig, const Real* ut, Real rho, Real eps,
                                               Real* Fb, Real& nuk) {
  for (int a = 0; a < 3; ++a) Fb[a] += sig * rho * ut[a] / eps;
  nuk += sig / eps;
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

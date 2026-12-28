// Two-phase flow with a conservative phase field (docs/methods.md §18):
// the per-cell physics, independent of how the grid stores its data.
//
// Interface tracking, conservative Allen-Cahn equation (Geier et al. 2015;
// Fakhari et al. 2017), phi = 0 light / 1 heavy fluid:
//   d phi/dt + div(phi u) = div[ M (grad phi - 4 phi (1 - phi) / W n) ],  n = grad phi / |grad phi|
//   h*_i = h_i - omega_phi (h_i - h_i^eq) + (1 - omega_phi / 2) R_i
//   h_i^eq = phi Gamma_i(u),  R_i = w_i c_i.n 4 phi (1 - phi) / W,  M = c_s^2 (1/omega_phi - 1/2)
// Hydrodynamics, velocity-based ("pressure") form (Fakhari et al. 2017):
//   g*_i = g_i - omega (g_i - g_i^eq) + (1 - omega / 2) F_i
//   g_i^eq = p* w_i + Gamma_i(u) - w_i,  F_i = w_i c_i.F / (rho_m c_s^2)
//   p* = sum_i g_i,  u = sum_i c_i g_i + F / (2 rho_m),  p = p* rho c_s^2
//   F = mu_phi grad phi + rho_m g + F_body - p* c_s^2 grad rho + nu (grad u + grad u^T) . grad rho
//   mu_phi = 4 beta phi (phi - 1)(phi - 1/2) - kappa lap phi,  beta = 12 sigma / W,  kappa = 3 sigma W / 2
//   (both divided by the part of sigma that an interface of W cells carries, see set_interface())
//   rho = rho_L + phi (rho_H - rho_L),  mu = mu_L + phi (mu_H - mu_L) (mu = rho nu), nu = mu / rho,  1/omega = nu / c_s^2 + 1/2
//   rho_m = rho(phi + lap phi / 4), the mean density of the cell and its neighbours
// Gamma_i(u) = w_i [1 + 3 c_i.u + 4.5 (c_i.u)^2 - 1.5 u.u] (c_s^2 = 1/3). The
// viscous force uses the local non-equilibrium stress of g instead of finite
// differences of u ("improved locality").
//
// Every function works on one cell and gets its neighbours through small
// lambdas, like flow_cell() in flow_cell.hpp, so the uniform solver
// (phase_step.hpp) and a refined level can share them.
#pragma once

#include <Kokkos_Core.hpp>

#include <type_traits>

#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/cell/collision.hpp"
#include "lattiflow/detail/cell/equilibrium.hpp"
#include "lattiflow/detail/cell/stencils.hpp"

namespace lattiflow::detail {

// Parameters of the two fluids and the interface, in lattice units of the
// grid the cell lives on.
template <class Real>
struct PhaseParams {
  Real rho_l = 1, rho_h = 1;  // densities of the light (phi = 0) / heavy (phi = 1) fluid
  Real nu_l = 0, nu_h = 0;    // kinematic viscosities
  Real beta = 0, kappa = 0;   // free-energy coefficients, set_interface()
  Real four_over_w = 1;       // 4 / W
  Real omega_phi = 1;         // 1 / (M / c_s^2 + 1/2)
  Real g[3] = {0, 0, 0};      // gravity: the force rho g
  Real f[3] = {0, 0, 0};      // uniform body force per volume

  // An interface of width W with the surface tension sigma. With beta = 12 sigma / W and
  // kappa = 3 sigma W / 2 an interface of W cells carries only the part
  // kappa sum_x (d phi/dx)^2 / sigma of it, 0.928 at W = 4 (docs/multiphase-guide.md, section 6.2).
  // Both are divided by that part; the formula is within 0.2 % of the sum for W >= 3.5.
  void set_interface(double sigma, double W) {
    sigma /= 1.0 - 4.0 / (3.0 * W * W) + 3.0 / (W * W * W * W);
    beta = Real(12.0 * sigma / W);
    kappa = Real(1.5 * sigma * W);
    four_over_w = Real(4.0 / W);
  }
};

// Fluid properties at phi: density and dynamic viscosity mu = rho nu linear
// in phi, nu = mu / rho (mu then stays between the two fluids' values; linear
// nu would give mu up to ~(1/4) rho_h nu_l in the interface). phi is clipped
// to [0, 1] so that a small overshoot never gives a negative density.
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION void phase_properties(const PhaseParams<Real>& pp, Real phi, Real& rho,
                                                  Real& nu) {
  const Real c = phi < Real(0) ? Real(0) : (phi > Real(1) ? Real(1) : phi);
  rho = pp.rho_l + c * (pp.rho_h - pp.rho_l);
  nu = (pp.rho_l * pp.nu_l + c * (pp.rho_h * pp.nu_h - pp.rho_l * pp.nu_l)) / rho;
}

// The phase behind a wall whose contact angle has the cosine wet, for a fluid cell with the
// phase phi beside it. Half way between them, at the wall, the profile of the interface tilted
// by that angle has the slope d phi/dn = -4 / W wet phi_w (1 - phi_w), n into the fluid
// (Fakhari & Bolster 2017; Liang et al. 2019, eq. 39). With phi - phi_w = 1/2 d phi/dn this is a
// quadratic equation for phi_w; its root in [0, 1] is taken. wet = 0 (90 degrees) gives phi
// itself, a zero normal gradient. Needs W > 2 |wet|.
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real phase_behind_wall(const PhaseParams<Real>& pp, Real phi, Real wet) {
  if (wet == Real(0)) return phi;
  const Real c = phi < Real(0) ? Real(0) : (phi > Real(1) ? Real(1) : phi);
  const Real k = pp.four_over_w * wet, q = Real(2) - k;
  const Real wall = Real(4) * c / (q + Kokkos::sqrt(q * q + Real(8) * k * c));
  return phi + Real(2) * (wall - c);
}

// phi at x + c_i where that cell is a wall, for a cell with the phase phi. A diagonal link along a
// wall starts from the fluid cell in front of the wall cell, so that all cells beside a flat wall
// see the same value in it: with the cell's own phase in its place a drop at rest misses its angle
// by up to 10 degrees. Where no such cell exists (a step of a staircase) it is the cell's own.
// wall(dx, dy, dz), at(dx, dy, dz): whether the cell at that distance is a wall, and its phase.
template <class S, class Real, class WallAt, class PhiAt>
KOKKOS_FORCEINLINE_FUNCTION Real phase_in_wall(const PhaseParams<Real>& pp, int i, Real phi, Real wet,
                                               const WallAt& wall, const PhiAt& at) {
  if (wet == Real(0)) return phi;
  const int cx = S::cx(i), cy = S::cy(i), cz = S::cz(i);
  const int dx = cx != 0 && wall(cx, 0, 0) ? 0 : cx, dy = cy != 0 && wall(0, cy, 0) ? 0 : cy,
            dz = cz != 0 && wall(0, 0, cz) ? 0 : cz;
  return phase_behind_wall(pp, wall(dx, dy, dz) ? phi : Real(at(dx, dy, dz)), wet);
}

// Isotropic finite differences on the stencil S (c_s^2 = 1/3):
//   grad phi = (1/c_s^2) sum_i w_i c_i phi(x + c_i),
//   lap phi  = (2/c_s^2) sum_i w_i [phi(x + c_i) - phi(x)].
// phi_nb(i): phi at x + c_i (the caller returns phase_in_wall() for a wall
// neighbour).
template <class S, class Real, class PhiNb>
KOKKOS_FORCEINLINE_FUNCTION void phase_gradients(const PhiNb& phi_nb, Real phi, Real* grad,
                                                 Real& lap) {
  grad[0] = grad[1] = grad[2] = lap = Real(0);
  LATTIFLOW_UNROLL
  for (int i = 1; i < S::Q; ++i) {
    const Real p = phi_nb(i), w = Real(S::w(i));
    grad[0] += w * Real(S::cx(i)) * p;
    grad[1] += w * Real(S::cy(i)) * p;
    grad[2] += w * Real(S::cz(i)) * p;
    lap += w * (p - phi);
  }
  for (int a = 0; a < 3; ++a) grad[a] *= Real(3);
  lap *= Real(6);
}

// Mean density of a cell and its neighbours, rho(phi + lap phi / 4): along a line
// (rho(x - 1) + 2 rho(x) + rho(x + 1)) / 4. The forces are divided by it, not by rho(phi):
// then a flat interface passes the whole pressure and momentum on, whatever the density ratio
// (docs/methods.md, section 18).
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real mean_density(const PhaseParams<Real>& pp, Real phi, Real lap) {
  Real rho, nu;
  phase_properties(pp, phi + Real(0.25) * lap, rho, nu);
  return rho;
}

// Chemical potential mu_phi = 4 beta phi (phi - 1)(phi - 1/2) - kappa lap phi.
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real chemical_potential(const PhaseParams<Real>& pp, Real phi,
                                                    Real lap) {
  return Real(4) * pp.beta * phi * (phi - Real(1)) * (phi - Real(0.5)) - pp.kappa * lap;
}

// Hydrodynamic equilibrium g_i^eq = p* w_i + Gamma_i(u) - w_i.
template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real pressure_eq(int i, Real ps, Real ux, Real uy, Real uz) {
  const Real cu = Real(S::cx(i)) * ux + Real(S::cy(i)) * uy + Real(S::cz(i)) * uz;
  const Real usq = ux * ux + uy * uy + uz * uz;
  return Real(S::w(i)) * (ps + Real(3) * cu + Real(4.5) * cu * cu - Real(1.5) * usq);
}

// Viscous force nu (grad u + grad u^T) . grad rho from the non-equilibrium
// stress Pi = sum_i c_i c_i (g_i - g_i^eq) = -(c_s^2 / omega)(grad u + grad u^T):
//   F_mu = -(nu omega / c_s^2) Pi . grad rho.
template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION void viscous_force(const Real* g, Real ps, const Real* u, Real nu,
                                               Real omega, const Real* drho, Real* Fmu) {
  Real p[6] = {0, 0, 0, 0, 0, 0};  // xx, yy, zz, xy, xz, yz
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    const Real d = g[i] - pressure_eq<S>(i, ps, u[0], u[1], u[2]);
    const Real cx = Real(S::cx(i)), cy = Real(S::cy(i)), cz = Real(S::cz(i));
    p[0] += cx * cx * d;
    p[1] += cy * cy * d;
    p[2] += cz * cz * d;
    p[3] += cx * cy * d;
    p[4] += cx * cz * d;
    p[5] += cy * cz * d;
  }
  const Real k = -Real(3) * nu * omega;
  Fmu[0] = k * (p[0] * drho[0] + p[3] * drho[1] + p[4] * drho[2]);
  Fmu[1] = k * (p[3] * drho[0] + p[1] * drho[1] + p[5] * drho[2]);
  Fmu[2] = k * (p[4] * drho[0] + p[5] * drho[1] + p[2] * drho[2]);
}

// Half-way bounce-back of both distributions of one fluid cell, for the
// links whose upstream cell x - c_i is a wall (moving walls add the momentum
// term to g only; h has no flux through any wall). own_g(i), own_h(i): this
// cell's post-collision values.
template <class S, class Real, class TableView, class NbrId, class OwnG, class OwnH>
KOKKOS_FORCEINLINE_FUNCTION void phase_boundaries(const TableView& table, const NbrId& nbr_id,
                                                  const OwnG& own_g, const OwnH& own_h, Real* g,
                                                  Real* h) {
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    const CellId id = nbr_id(i);
    if (!is_boundary(id)) continue;
    const BcEntry<Real> b = table(id);
    const Real cu = Real(S::cx(i)) * b.ux + Real(S::cy(i)) * b.uy + Real(S::cz(i)) * b.uz;
    g[i] = own_g(S::opp(i)) + Real(6) * Real(S::w(i)) * cu;
    h[i] = own_h(S::opp(i));
  }
}

// Results of one cell's step (for the outputs), and for phase_volumes.hpp the vector
// 4 phi (1 - phi) / W n that keeps the interface sharp.
template <class Real>
struct PhaseCellOut {
  Real rho, p, u[3], sharp[3];
};

// One time step of one fluid cell, after streaming and boundaries:
//   g[], h[]  : pre-collision populations of this cell (pulled)
//   phi       : sum_i h_i (the order parameter of this step)
//   phi_nb(i) : phi at x + c_i (phase_in_wall() for a wall neighbour)
//   store_g(i, v), store_h(i, v): write the post-collision values.
// Collision of g: BGK, or TRT / MRT through model.relax(); h: BGK.
template <class S, class Real, class PhiNb, class StoreG, class StoreH, class Model = BgkOnly>
KOKKOS_FORCEINLINE_FUNCTION PhaseCellOut<Real> phase_cell(const PhaseParams<Real>& pp,
                                                         const Real* g, const Real* h, Real phi,
                                                         const PhiNb& phi_nb, const StoreG& store_g,
                                                         const StoreH& store_h,
                                                         const Model& model = Model{}) {
  // interface: gradients, chemical potential, fluid properties
  Real grad[3], lap;
  phase_gradients<S>(phi_nb, phi, grad, lap);
  const Real mu = chemical_potential(pp, phi, lap);
  Real rho, nu;
  phase_properties(pp, phi, rho, nu);
  const Real rho_m = mean_density(pp, phi, lap);
  const Real omega = Real(1) / (Real(3) * nu + Real(0.5));
  const Real drho[3] = {(pp.rho_h - pp.rho_l) * grad[0], (pp.rho_h - pp.rho_l) * grad[1],
                        (pp.rho_h - pp.rho_l) * grad[2]};

  // pressure, forces without viscosity, first velocity
  Real ps = 0, j[3] = {0, 0, 0};
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    ps += g[i];
    j[0] += Real(S::cx(i)) * g[i];
    j[1] += Real(S::cy(i)) * g[i];
    j[2] += Real(S::cz(i)) * g[i];
  }
  Real F[3], u[3];
  for (int a = 0; a < 3; ++a) {
    F[a] = mu * grad[a] + rho_m * pp.g[a] + pp.f[a] - ps * drho[a] / Real(3);
    u[a] = j[a] + F[a] / (Real(2) * rho_m);
  }
  // viscous force from the local stress, and its half-force velocity correction
  Real Fmu[3];
  viscous_force<S>(g, ps, u, nu, omega, drho, Fmu);
  for (int a = 0; a < 3; ++a) {
    F[a] += Fmu[a];
    u[a] += Fmu[a] / (Real(2) * rho_m);
  }
  if constexpr (S::dim == 2) F[2] = u[2] = Real(0);

  // collision of g
  Real eq[S::Q], Fi[S::Q];
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    eq[i] = pressure_eq<S>(i, ps, u[0], u[1], u[2]);
    Fi[i] = Real(3) * Real(S::w(i)) *
            (Real(S::cx(i)) * F[0] + Real(S::cy(i)) * F[1] + Real(S::cz(i)) * F[2]) / rho_m;
  }
  if constexpr (std::is_same_v<Model, BgkOnly>) {
    LATTIFLOW_UNROLL
    for (int i = 0; i < S::Q; ++i)
      store_g(i, g[i] - omega * (g[i] - eq[i]) + (Real(1) - Real(0.5) * omega) * Fi[i]);
  } else {
    model.template relax<S>(g, eq, Fi, omega, store_g);
  }

  // collision of h: conservative Allen-Cahn
  const Real gn = Kokkos::sqrt(grad[0] * grad[0] + grad[1] * grad[1] + grad[2] * grad[2]);
  const Real s = gn > Real(1e-12) ? pp.four_over_w * phi * (Real(1) - phi) / gn : Real(0);
  const Real wp = pp.omega_phi;
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    const Real R = Real(S::w(i)) * s *
                   (Real(S::cx(i)) * grad[0] + Real(S::cy(i)) * grad[1] + Real(S::cz(i)) * grad[2]);
    store_h(i, h[i] - wp * (h[i] - feq<S>(i, phi, u[0], u[1], u[2])) + (Real(1) - Real(0.5) * wp) * R);
  }

  PhaseCellOut<Real> out;
  out.rho = rho;
  out.p = ps * rho / Real(3);
  for (int a = 0; a < 3; ++a) out.u[a] = u[a], out.sharp[a] = s * grad[a];
  return out;
}

}  // namespace lattiflow::detail

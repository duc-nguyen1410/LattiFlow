// Eddy diffusivity of the scalars with the Smagorinsky model (docs/methods.md §7). A scalar with a
// turbulent Prandtl number Pr_t (for salt: Schmidt number) diffuses with
//
//   D + nu_t / Pr_t,   nu_t = (Cs dx)^2 |S|,
//
// nu_t the eddy viscosity that the flow has in the same cell and step. The flow finds it from its
// local relaxation time (smagorinsky_omega in collision.hpp):
//
//   tau = (tau_0 + sqrt(tau_0^2 + X)) / 2,   X = 18 sqrt(2) Cs^2 |Pi| / rho,
//   nu_t = (tau - tau_0) / 3 = X / (6 (tau_0 + sqrt(tau_0^2 + X))),
//
// in the last form without the difference of two nearly equal numbers, and never below 0.
//   lattice scalar:       relaxation rate of the cell 1 / (1 / omega_s + nu_t / (c_s^2 Pr_t));
//   finite-volume scalar: nu_t is added up over the flow steps of a window; a face takes the mean
//                         of its two cells, a wall the value of the cell beside it.
//
// The kernels of a run with such a scalar are compiled for EddyModel instead of CollisionModel, and
// with EddyScalars and FvEddy: all other runs keep their kernels. Refined grids: HaloFill in
// level_coupling.hpp, RefinedWeno::close_eddy().
#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>

#include "lattiflow/detail/collision.hpp"
#include "lattiflow/detail/grid.hpp"

namespace lattiflow::detail {

// The collision of one cell, which also gives its eddy viscosity (in the units of the cell's grid).
template <class Real>
struct EddyCell {
  const CollisionModel<Real>& model;
  Real& nu_t;

  template <class S, bool Force, class Store>
  KOKKOS_FORCEINLINE_FUNCTION void collide(const Real* f, Real omega, Real rho, Real ux, Real uy,
                                           Real uz, Real fx, Real fy, Real fz, Real inv_eps,
                                           const Store& store) const {
    Real eq[S::Q], F[S::Q];
    const Real part = model.second * inv_eps;  // as CollisionModel::collide()
    LATTIFLOW_UNROLL
    for (int i = 0; i < S::Q; ++i) {
      eq[i] = feq<S>(i, rho, ux, uy, uz, inv_eps);
      F[i] = Force ? guo_force<S>(i, ux, uy, uz, fx, fy, fz, part) : Real(0);
    }
    const Real x = smagorinsky_stress<S>(f, eq, F, rho, model.cs2), tau0 = Real(1) / omega;
    const Real sum = tau0 + Kokkos::sqrt(tau0 * tau0 + x);  // 2 tau
    nu_t = x / (Real(6) * sum);
    model.template relax<S>(f, eq, F, Real(2) / sum, store);
  }
};

// The Smagorinsky model with what the scalars need of it.
template <class Real>
struct EddyModel : CollisionModel<Real> {
  Real per_nu[kMaxScalars] = {};  // 1 / (c_s^2 Pr_t) of scalar s, 0: no eddy diffusivity
  int width = 0;                  // refined grids: cells of a block along an axis, with its halo
};

template <class M>
inline constexpr bool kIsEddy = false;
template <class Real>
inline constexpr bool kIsEddy<EddyModel<Real>> = true;

// SS: the scalar lattice; scalars: ScalarField or ScalarInfo of the solvers.
template <class SS, class Real, class Scalars>
EddyModel<Real> eddy_model(const CollisionModel<Real>& model, const Scalars& scalars) {
  EddyModel<Real> m{model};
  for (std::size_t s = 0; s < scalars.size(); ++s)
    if (scalars[s].prandtl > 0.0) m.per_nu[s] = Real(1.0 / (SS::cs2 * scalars[s].prandtl));
  return m;
}
template <class Scalars>
bool any_eddy(const Scalars& scalars) {
  return std::any_of(scalars.begin(), scalars.end(), [](const auto& s) { return s.prandtl > 0.0; });
}

// The collision model of one cell: `model` itself, or for EddyModel one that sets nu_t.
template <class Model, class Real>
KOKKOS_FORCEINLINE_FUNCTION const Model& cell_collision(const Model& model, Real& /*nu_t*/) {
  return model;
}
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION EddyCell<Real> cell_collision(const EddyModel<Real>& model, Real& nu_t) {
  return {model, nu_t};
}

// The relaxation rate of lattice scalar s in that cell, from the one of its diffusivity.
template <class Model, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real scalar_rate(const Model&, int /*s*/, Real omega, Real /*nu_t*/) {
  return omega;
}
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real scalar_rate(const EddyModel<Real>& model, int s, Real omega, Real nu_t) {
  return omega / (Real(1) + omega * model.per_nu[s] * nu_t);
}

// The scalars of the flow kernel (Set) with the sum of nu_t for the finite-volume ones, or empty.
template <class Set, class View>
struct EddyScalars : Set {
  View sum;
  template <class Real>
  KOKKOS_FORCEINLINE_FUNCTION void keep(int i, int j, int k, Real nu_t) const {
    if (sum.data() != nullptr) sum(i, j, k) += nu_t;
  }
};

// ---- finite-volume scalars (weno_scalar.hpp) --------------------------------------------------
// Diffusivity times the time of a stage, for the fluxes of a cell: one number, or with an eddy
// diffusivity an FvCellD. Along an axis: at the lower (side 0) and the upper (side 1) face of the cell,
// and in the last cell before the wall on that side, which has the slope of a given flux.
template <class Real>
struct FvAxisD {
  Real face[2] = {}, wall[2] = {};
};
template <class Real>
struct FvCellD {
  FvAxisD<Real> axis[3];
};
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real fv_axis_d(Real D, int /*a*/) {
  return D;
}
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION const FvAxisD<Real>& fv_axis_d(const FvCellD<Real>& D, int a) {
  return D.axis[a];
}
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real fv_face_d(Real D, int /*side*/) {
  return D;
}
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real fv_face_d(const FvAxisD<Real>& D, int side) {
  return D.face[side];
}
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real fv_wall_d(Real D, int /*side*/) {
  return D;
}
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real fv_wall_d(const FvAxisD<Real>& D, int side) {
  return D.wall[side];
}
// The same from D dt of the scalar and the share of the eddy viscosities: nu(k) in the cell k cells
// away along the axis. lo, hi: cells to the walls (FvAxis), R: reach of the face values. A face takes the
// mean of its two cells, a face at a wall the value of the cell.
template <int R, class Real, class Nu>
KOKKOS_FORCEINLINE_FUNCTION FvAxisD<Real> fv_eddy_axis(Real D, Real share, int lo, int hi, const Nu& nu) {
  FvAxisD<Real> d;
  for (int side = 0; side < 2; ++side) {
    const int o = 2 * side - 1, to_wall = side ? hi : lo;
    d.face[side] = D + share * Real(0.5) * (nu(0) + nu(to_wall == 1 ? 0 : o));
    if (to_wall <= R) d.wall[side] = D + share * nu(o * (to_wall - 1));
  }
  return d;
}

// The eddy diffusivity of a stage, without and with one.
struct FvNoEddy {
  static constexpr bool on = false;
};
template <class Real, class CView>
struct FvEddy {
  static constexpr bool on = true;
  CView sum;       // nu_t of each cell added up over the flow steps of the window
  Real share = 0;  // the part of the window that the stage covers, divided by Pr_t
};

// The argument turbulent_prandtl of add_scalar(); 0 is no eddy diffusivity.
inline void check_turbulent_prandtl(double turbulent_prandtl, double smagorinsky) {
  if (turbulent_prandtl == 0.0) return;
  if (!(turbulent_prandtl > 0.0))
    throw std::invalid_argument("lattiflow::add_scalar: turbulent_prandtl must be > 0 (got " +
                                std::to_string(turbulent_prandtl) + ")");
  if (smagorinsky == 0.0)
    throw std::invalid_argument("lattiflow::add_scalar: turbulent_prandtl divides the eddy viscosity of "
                                "the Smagorinsky model, which is off: give the solver smagorinsky > 0 "
                                "(0.1 to 0.2 are common), or leave turbulent_prandtl out");
}
inline void check_nusselt(double turbulent_prandtl) {
  if (turbulent_prandtl > 0.0)
    throw std::logic_error("lattiflow::nusselt: not available for a scalar with an eddy diffusivity "
                           "(turbulent_prandtl): its formulas hold for a constant diffusivity");
}

}  // namespace lattiflow::detail

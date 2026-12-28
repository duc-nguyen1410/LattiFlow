// A viscosity that differs from cell to cell and changes in time (Solver::set_viscosity): a formula of the
// position, the scalars and the shear rate. One step:
//
//   1. nu = formula, kept between two limits; relaxation rate of each cell 1 / (3 nu + 1/2)
//      (KokkosSolver::update_viscosity; once only when the formula reads nothing but the position);
//   2. the flow step with that rate in the collision, the wall rules and the drag of porous zones;
//   3. the collision writes the shear rate for the next step, from the stress that a Smagorinsky
//      model forms (collision.hpp):
//        |g| = sqrt(2 S_ab S_ab) = 3 sqrt(2) |Pi| / (2 rho tau).
//
// So the viscosity follows the shear rate one step later. The kernels of a run with such a viscosity are
// compiled for ViscosityModel: all other runs keep theirs.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/collision.hpp"
#include "lattiflow/detail/formula/formula.hpp"
#include "lattiflow/detail/cell/grid.hpp"

namespace lattiflow::detail {

// CView: one value per cell.
template <class Real, class CView>
struct ViscosityModel : CollisionModel<Real> {
  CView rate;   // relaxation rate of each cell
  CView shear;  // where to put the shear rate, or empty
};
template <class M>
inline constexpr bool kIsViscosity = false;
template <class Real, class CView>
inline constexpr bool kIsViscosity<ViscosityModel<Real, CView>> = true;

// Step 1: the relaxation rate of each cell from the formula; as a sum, the number of cells outside the
// limits instead.
template <class Real, class CView, class FlagView>
struct ViscosityFill {
  Program<Real> formula;
  Real lowest, highest, wall;  // wall: the rate of boundary cells, which nothing reads
  FlagView flags;
  Kokkos::Array<CView, kMaxScalars> c;
  CView shear, rate;
  int nx, ny, nz;

  KOKKOS_FORCEINLINE_FUNCTION Real nu(int x, int y, int z) const {
    return formula.eval(0, formula.size, [&](int o, int s) {
      return o == Formula::Scalar      ? Real(c[s](x, y, z))
             : o == Formula::ShearRate ? Real(shear(x, y, z))
                                       : Real(o == Formula::X ? x : o == Formula::Y ? y : z);
    });
  }
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    int x, y, z;
    cell_coords<typename CView::array_layout>(idx, nx, ny, nz, x, y, z);
    if (is_boundary(flags(x, y, z))) {
      rate(x, y, z) = wall;
      return;
    }
    const Real v = nu(x, y, z);
    rate(x, y, z) = Real(1) / (Real(3) * (v > lowest ? Kokkos::min(v, highest) : lowest) + Real(0.5));
  }
  KOKKOS_FUNCTION void operator()(const index_t idx, long long& outside) const {
    int x, y, z;
    cell_coords<typename CView::array_layout>(idx, nx, ny, nz, x, y, z);
    if (is_boundary(flags(x, y, z))) return;
    const Real v = nu(x, y, z);
    if (!(v >= lowest && v <= highest)) ++outside;  // NaN too
  }
};

// Where the collision puts the shear rate. In the place of the eddy viscosity of a Smagorinsky model:
// the stress is the same, and the relaxation rate stays.
template <class Real>
struct ShearOut {
  Real* shear;
};
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real smagorinsky_rate(const Real* p, Real omega, Real rho, Real /*cs2*/,
                                                  ShearOut<Real> out) {
  const Real pi = Kokkos::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2] +
                               Real(2) * (p[3] * p[3] + p[4] * p[4] + p[5] * p[5]));
  *out.shear = Real(1.5 * 1.4142135623730951) * pi * omega / rho;
  return omega;
}

// The collision of one cell, which also gives its shear rate.
template <class Real, class CView>
struct ViscosityCell {
  const ViscosityModel<Real, CView>& model;
  Real& shear;

  template <class S, bool Force, class Store>
  KOKKOS_FORCEINLINE_FUNCTION void collide(const Real* f, Real omega, Real rho, Real ux, Real uy,
                                           Real uz, Real fx, Real fy, Real fz, Real inv_eps,
                                           const Store& store) const {
    CollisionModel<Real> m = model;
    m.lambda = bounded_lambda(m.lambda, Real(1) / omega);
    m.cs2 = model.shear.data() != nullptr ? Real(1) : Real(0);  // form the stress, or not
    m.template collide<S, Force>(f, omega, rho, ux, uy, uz, fx, fy, fz, inv_eps, store,
                                 ShearOut<Real>{&shear});
  }
};
template <class Real, class CView>
KOKKOS_FORCEINLINE_FUNCTION ViscosityCell<Real, CView> cell_collision(
    const ViscosityModel<Real, CView>& model, Real& shear) {
  return {model, shear};
}

// The relaxation rate of the flow in a cell, and the shear rate kept there.
template <class Model, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real cell_rate(const Model& model, Real omega, int x, int y, int z) {
  if constexpr (kIsViscosity<Model>)
    return model.rate(x, y, z);
  else
    return omega;
}
template <class Model, class Real>
KOKKOS_FORCEINLINE_FUNCTION void keep_shear(const Model& model, Real shear, int x, int y, int z) {
  if constexpr (kIsViscosity<Model>)
    if (model.shear.data() != nullptr) model.shear(x, y, z) = shear;
}

}  // namespace lattiflow::detail

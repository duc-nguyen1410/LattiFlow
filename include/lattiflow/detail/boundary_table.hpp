// The boundary table: what each cell id means on the device.
//   id 0                          fluid
//   1 .. kFirstPorousId - 1       boundaries (walls, inlets, outlets): not updated
//   kFirstPorousId .. 255         porous zones: fluid cells with a drag force
// The formulas that use these entries are in boundary.hpp (flow), scalar.hpp
// (scalars) and forcing.hpp (porous drag); docs/methods.md §6, §7, §9.
#pragma once

#include <Kokkos_Core.hpp>

#include <cmath>
#include <stdexcept>

#include "lattiflow/lattiflow.hpp"

namespace lattiflow::detail {

enum : int { kBcBounceBack = 0, kBcPressure = 1, kBcPorous = 2, kBcOutflow = 3 };  // flow
enum : int { kScZeroFlux = 0, kScValue = 1, kScOutflow = 2 };       // scalar behaviour

template <class Real>
struct BcEntry {
  int type = kBcBounceBack;
  Real ux = 0, uy = 0, uz = 0, rho = 1;  // wall velocity / outlet density
  int scalar_type[kMaxScalars] = {};    // per scalar
  Real scalar_value[kMaxScalars] = {};  // per scalar
  // porous zones (level-0 lattice units): porosity, 1 / K, F_eps / sqrt(K)
  Real porosity = 1, inv_k = 0, fe = 0;
  // moving wall: the momentum term uses the local fluid density, not rho
  bool local_rho = false;
  // convective outflow: rate at which the ghost values are pulled towards the density rho
  Real relax = 0;
};
constexpr int kMaxBoundaryIds = 256;

KOKKOS_FORCEINLINE_FUNCTION constexpr bool is_boundary(CellId id) {
  return id != kFluid && id < kFirstPorousId;
}

// Boundary table entry from the public description (both solvers).
template <class Real>
BcEntry<Real> make_bc_entry(const Boundary& b, int dim) {
  if (!(b.density > 0.0)) throw std::invalid_argument("lattiflow: boundary density must be > 0");
  BcEntry<Real> e;
  e.type = b.type == BoundaryType::Pressure  ? kBcPressure
           : b.type == BoundaryType::Outflow ? kBcOutflow
                                             : kBcBounceBack;
  e.ux = Real(b.velocity[0]);
  e.uy = Real(b.velocity[1]);
  e.uz = Real(dim == 3 ? b.velocity[2] : 0.0);
  e.rho = Real(b.density);
  // outflow: pull of the ghost values towards rho per step (outflow-guide.md, section 3.3)
  if (b.type == BoundaryType::Outflow) e.relax = Real(0.03);
  e.local_rho = b.type == BoundaryType::Wall && (e.ux != Real(0) || e.uy != Real(0) || e.uz != Real(0));
  for (int s = 0; s < kMaxScalars; ++s) {
    ScalarBC sbc = b.scalar_bc[s];
    if (sbc == ScalarBC::Auto)
      sbc = b.type == BoundaryType::Velocity                                      ? ScalarBC::Value
            : b.type == BoundaryType::Pressure || b.type == BoundaryType::Outflow ? ScalarBC::Outflow
                                                                                  : ScalarBC::ZeroFlux;
    e.scalar_type[s] = sbc == ScalarBC::Value     ? kScValue
                       : sbc == ScalarBC::Outflow ? kScOutflow
                                                  : kScZeroFlux;
    e.scalar_value[s] = Real(b.scalar_value[s]);
  }
  return e;
}

// Porous zone entry (Guo & Zhao 2002). The Forchheimer coefficient defaults to
// Ergun's F_eps = 1.75 / sqrt(150 eps^3).
template <class Real>
BcEntry<Real> make_porous_entry(const PorousZone& z) {
  if (!(z.porosity > 0.0 && z.porosity <= 1.0))
    throw std::invalid_argument("lattiflow: porosity must be in (0, 1]");
  if (!(z.permeability > 0.0))
    throw std::invalid_argument("lattiflow: permeability must be > 0");
  const double fe = z.forchheimer >= 0.0 ? z.forchheimer
                                         : 1.75 / std::sqrt(150.0 * std::pow(z.porosity, 3));
  BcEntry<Real> e;
  e.type = kBcPorous;
  e.porosity = Real(z.porosity);
  e.inv_k = Real(1.0 / z.permeability);
  e.fe = Real(fe / std::sqrt(z.permeability));
  return e;
}

}  // namespace lattiflow::detail

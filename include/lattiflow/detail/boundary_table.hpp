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

enum : int { kBcBounceBack = 0, kBcPressure = 1, kBcPorous = 2, kBcOutflow = 3,  // flow
             kBcSlip = 4, kBcZeroGradient = 5, kBcPressureExtrapolated = 6 };
enum : int { kScZeroFlux = 0, kScValue = 1, kScOutflow = 2, kScFlux = 3, kScRobin = 4 };  // scalar

template <class Real>
struct BcEntry {
  int type = kBcBounceBack;
  Real ux = 0, uy = 0, uz = 0, rho = 1;  // wall velocity / outlet density
  int scalar_type[kMaxScalars] = {};    // per scalar
  Real scalar_value[kMaxScalars] = {};  // per scalar
  Real scalar_transfer[kMaxScalars] = {};  // Robin: transfer coefficient h
  // porous zones (level-0 lattice units): porosity, 1 / K, F_eps / sqrt(K)
  Real porosity = 1, inv_k = 0, fe = 0;
  // moving wall: the momentum term uses the local fluid density, not rho
  bool local_rho = false;
  // convective outflow: rate at which the ghost values are pulled towards the density rho
  Real relax = 0;
  // free / partial slip: Navier slip length in level-0 lattice units (< 0: free slip)
  Real slip = -1;
  // velocity inlet with a per-cell profile: u_w = amp * profile(cell) (boundary.hpp)
  bool profile = false;
  Real amp = 1;
};
constexpr int kMaxBoundaryIds = 256;

KOKKOS_FORCEINLINE_FUNCTION constexpr bool is_boundary(CellId id) {
  return id != kFluid && id < kFirstPorousId;
}

// Boundary table entry from the public description (both solvers).
template <class Real>
BcEntry<Real> make_bc_entry(const Boundary& b, int dim) {
  if (!(b.density > 0.0)) throw std::invalid_argument("lattiflow: boundary density must be > 0");
  if (b.type == BoundaryType::PartialSlip && !(b.slip_length >= 0.0))
    throw std::invalid_argument("lattiflow: PartialSlip needs slip_length >= 0");
  BcEntry<Real> e;
  const bool slip = b.type == BoundaryType::FreeSlip || b.type == BoundaryType::PartialSlip;
  e.type = b.type == BoundaryType::Pressure       ? kBcPressure
           : b.type == BoundaryType::Outflow      ? kBcOutflow
           : slip                                 ? kBcSlip
           : b.type == BoundaryType::ZeroGradient ? kBcZeroGradient
           : b.type == BoundaryType::PressureExtrapolated ? kBcPressureExtrapolated
                                                  : kBcBounceBack;
  if (b.type == BoundaryType::PartialSlip) e.slip = Real(b.slip_length);
  // a velocity inlet imposes amplitude * velocity (or * its cell profile, see e.amp)
  const double a = b.type == BoundaryType::Velocity ? b.amplitude : 1.0;
  e.amp = Real(a);
  e.ux = Real(a * b.velocity[0]);
  e.uy = Real(a * b.velocity[1]);
  e.uz = Real(dim == 3 ? a * b.velocity[2] : 0.0);
  e.rho = Real(b.density);
  // outflow: pull of the ghost values towards rho per step (outflow-guide.md, section 3.3)
  if (b.type == BoundaryType::Outflow) e.relax = Real(0.03);
  e.local_rho = b.type == BoundaryType::Wall && (e.ux != Real(0) || e.uy != Real(0) || e.uz != Real(0));
  for (int s = 0; s < kMaxScalars; ++s) {
    ScalarBC sbc = b.scalar_bc[s];
    const bool open = b.type == BoundaryType::Pressure || b.type == BoundaryType::Outflow ||
                      b.type == BoundaryType::ZeroGradient ||
                      b.type == BoundaryType::PressureExtrapolated;
    if (sbc == ScalarBC::Auto)  // free / partial slip: zero flux (the mirror of the wall)
      sbc = b.type == BoundaryType::Velocity ? ScalarBC::Value
            : open                           ? ScalarBC::Outflow
                                             : ScalarBC::ZeroFlux;
    if (sbc == ScalarBC::Robin && !(b.scalar_transfer[s] >= 0.0))
      throw std::invalid_argument("lattiflow: a Robin scalar boundary needs scalar_transfer >= 0");
    e.scalar_type[s] = sbc == ScalarBC::Value     ? kScValue
                       : sbc == ScalarBC::Outflow ? kScOutflow
                       : sbc == ScalarBC::Flux    ? kScFlux
                       : sbc == ScalarBC::Robin   ? kScRobin
                                                  : kScZeroFlux;
    e.scalar_value[s] = Real(b.scalar_value[s]);
    e.scalar_transfer[s] = Real(b.scalar_transfer[s]);
  }
  return e;
}

// The boundary behaviours the adjoint and the two-phase step do not support
// (free / partial slip, zero gradient, extrapolated pressure, inlet profiles): their name, or "".
template <class Real>
const char* adjoint_unsupported_bc(const BcEntry<Real>& e) {
  if (e.type == kBcSlip) return "FreeSlip / PartialSlip boundaries";
  if (e.type == kBcZeroGradient) return "ZeroGradient boundaries";
  if (e.type == kBcPressureExtrapolated) return "PressureExtrapolated boundaries";
  if (e.profile) return "velocity profiles (set_boundary_profile)";
  return "";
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

// Flat ice: a wall that stays where it is, whose temperature T_b and salinity S_b follow from the melting there
// (Solver::add_ice with a wall, docs/algorithms/ice.md). For the regular solver (solver_flat_ice.hpp) and the refined one
// (refined_flat_ice.hpp).
//
// The melting rate m (cells per step, < 0: water freezes) in every face between a fluid cell and the wall:
//   T_b = Tm - G S_b,   heat into the water a_T (T_b - theta) = -L m,   salt into the water a_S (S_b - sigma) = -S_b m.
// a and theta or sigma are those of a wall with a fixed value: 2 w_i and h*_opp(i) / w_i for a lattice scalar
// (scalar_boundary()), 2 D and the value of the cell for finite volumes. So S_b solves B S_b^2 + b S_b = a_S sigma.
//
// For the scalars the wall is insulated, and these fluxes are added beside it, as those of AreaFlux (wall_flux.hpp).
// S_b is found at the start of a window of the salt and stays; the heat flux is that of every step, and at the end of
// the window the salt gets -S_b times what melted in it.
#pragma once

#include <Kokkos_Core.hpp>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/detail/cell/boundary_table.hpp"

namespace lattiflow::detail {

struct FlatIceLaw {
  double tm, latent, slope;
  KOKKOS_INLINE_FUNCTION double salinity(double a_t, double theta, double a_s, double sigma) const {
    if (!(sigma > 0)) return 0;
    const double B = a_t * slope / latent, b = a_t * (theta - tm) / latent + a_s, c = a_s * sigma;
    const double root = Kokkos::sqrt(b * b + 4 * B * c);
    return b > 0 ? 2 * c / (b + root) : (root - b) / (2 * B);
  }
  KOKKOS_INLINE_FUNCTION double rate(double a_t, double theta, double salt) const {
    return a_t * (theta - tm + slope * salt) / latent;
  }
};

// One wall. links: (place of the fluid cell) * Q + i, for the population i that comes from the wall.
template <class Device>
struct FlatIce {
  CellId id = kFluid;
  Ice ice;
  Kokkos::View<index_t*, Device> links;
  Kokkos::View<double*, Device> salt, melted, rate;  // S_b; since the start of the window; in the last step
  FlatIceLaw law() const { return {ice.melting_point, ice.latent_heat, ice.melting_slope}; }
  void resize() {
    const auto n = links.extent(0);
    salt = decltype(salt)("lattiflow::flat_ice_salt", n);
    melted = decltype(melted)("lattiflow::flat_ice_melted", n);
    rate = decltype(rate)("lattiflow::flat_ice_rate", n);
  }
};

template <class Device>
const FlatIce<Device>* flat_ice_at(const std::vector<FlatIce<Device>>& all, CellId id) {
  for (const auto& w : all)
    if (w.id == id) return &w;
  return nullptr;
}

// add_ice() with a wall, both solvers: the numbers, and the wall (at every run() too, for update_boundary()).
inline void check_flat_ice(const Ice& p) {
  const auto need = [](bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("lattiflow::add_ice: ") + what);
  };
  need(p.latent_heat > 0.0 && std::isfinite(p.latent_heat), "latent_heat must be > 0");
  need(p.conductivity == 1.0 && p.heat_capacity == 1.0,
       "flat ice takes no conductivity or heat_capacity: no heat goes into it");
  need(std::isfinite(p.melting_point), "melting_point must be a finite number");
  need(p.salt != p.temperature, "the salt and the temperature are the same scalar");
  need(std::isfinite(p.melting_slope) && p.melting_slope >= 0.0 && (p.melting_slope > 0.0) == (p.salt >= 0),
       "flat ice with salt needs a melting_point that falls with it (melting_slope > 0), without salt a number");
}
template <class Real>
void check_flat_ice_wall(const Ice& p, CellId id, const BcEntry<Real>& e, const char* call) {
  const auto insulated = [&](int s) { return s < 0 || e.scalar_type[s] == kScZeroFlux; };
  if (e.type != kBcBounceBack || e.ux != Real(0) || e.uy != Real(0) || e.uz != Real(0) || e.profile ||
      !insulated(p.temperature) || !insulated(p.salt))
    throw std::logic_error("lattiflow::" + std::string(call) + ": the flat ice at boundary " + std::to_string(int(id)) +
                           " must be a wall at rest, without a value or a flux for its temperature and salt");
}

}  // namespace lattiflow::detail

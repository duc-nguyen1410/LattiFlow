// Flat ice: a wall that stays where it is, whose temperature T_b and salinity S_b follow from the melting there
// (Solver::add_ice with a wall, docs/algorithms/ice.md). For the regular solver (solver_flat_ice.hpp) and the refined one
// (refined_flat_ice.hpp).
//
// The melting rate m (cells per step, < 0: water freezes) in every face between a fluid cell and the wall:
//   T_b = Tm - G S_b,   heat into the water a_T (T_b - theta) = -L m,   salt into the water a_S (S_b - sigma) = -S_b m.
// S_b solves B S_b^2 + b S_b = a_S sigma, with a = 2 D and the value of the cell for heat and salt. The heat of a step is
// that of a lattice wall with the value T_b (scalar_boundary()): a_T = 2 w_i, theta = h*_opp(i) / w_i. S_b must not use
// these: for a small D per step this theta is nearly the T_b of before, and S_b would follow much too late.
//
// For the scalars the wall is insulated, and these fluxes are added beside it, as those of AreaFlux (wall_flux.hpp).
// S_b is found at the start of a window of the salt and stays; the heat flux is that of every step, and at the end of
// the window the salt gets -S_b times what melted in it. theta can jump from step to step, so melting_rate() is the mean
// over the last window, as FluxRecord (wall_flux.hpp).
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
  Kokkos::View<double*, Device> before;              // rate of the step before the window
  int steps = 0;                                     // in `melted`; 0: no step yet with the present values
  bool more = false;                                 // `before` is known
  FlatIceLaw law() const { return {ice.melting_point, ice.latent_heat, ice.melting_slope}; }
  void resize() {
    const auto n = links.extent(0);
    salt = decltype(salt)("lattiflow::flat_ice_salt", n);
    melted = decltype(melted)("lattiflow::flat_ice_melted", n);
    rate = decltype(rate)("lattiflow::flat_ice_rate", n);
    before = decltype(before)("lattiflow::flat_ice_before", n);
    steps = 0;
  }
};

template <class Device>
const FlatIce<Device>* flat_ice_at(const std::vector<FlatIce<Device>>& all, CellId id) {
  for (const auto& w : all)
    if (w.id == id) return &w;
  return nullptr;
}

// add_ice() with a wall, both solvers: the numbers.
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

// The scalars and the walls, at every run() too: they can change. scalar(s): what the solver knows of scalar s.
template <class Device, class Scalar, class Table>
void check_flat_ice(const std::vector<FlatIce<Device>>& all, const Scalar& scalar, const Table& table, const char* call,
                    const char* other) {
  for (const auto& w : all) {
    const auto need = [&](bool ok, const std::string& what) {
      if (!ok) throw std::logic_error("lattiflow::" + std::string(call) + ": flat ice " + what);
    };
    const auto& e = table(w.id);
    bool insulated = true, eddy = false;
    const int used[] = {w.ice.temperature, w.ice.salt};
    for (const int s : used) {
      if (s < 0) continue;
      insulated = insulated && e.scalar_type[s] == kScZeroFlux;
      eddy = eddy || scalar(s).prandtl > 0;
    }
    need(!scalar(w.ice.temperature).fv, "needs a temperature of ScalarScheme::Lattice");
    need(w.ice.salt < 0 || scalar(w.ice.salt).fv, "needs a salt of a finite-volume scheme (ScalarScheme::Weno5, Muscl, ...)");
    need(!eddy, "does not work with an eddy diffusivity (turbulent_prandtl) yet");
    need(!other, "does not work with " + std::string(other ? other : "") + " yet");
    need(e.type == kBcBounceBack && e.ux == 0 && e.uy == 0 && e.uz == 0 && !e.profile && insulated,
         "at boundary " + std::to_string(int(w.id)) + " must be a wall at rest, without a value or a flux for its temperature and salt");
  }
}

// Adds a wall to `all`; check(): the check above.
template <class Device, class Check>
void add_flat_ice(std::vector<FlatIce<Device>>& all, const Ice& p, CellId wall, int next_id, const Check& check) {
  check_flat_ice(p);
  if (!is_boundary(wall) || wall >= next_id)
    throw std::invalid_argument("lattiflow::add_ice: id " + std::to_string(int(wall)) + " is not a registered boundary");
  if (flat_ice_at(all, wall))
    throw std::invalid_argument("lattiflow::add_ice: boundary " + std::to_string(int(wall)) + " is flat ice already");
  all.emplace_back();
  all.back().id = wall;
  all.back().ice = p;
  try {
    check();
  } catch (...) {
    all.pop_back();
    throw;
  }
}

// The same links in the same order?
template <class Exec, class List>
bool same_links(const List& a, const List& b) {
  if (a.extent(0) != b.extent(0)) return false;
  index_t other = 0;
  Kokkos::parallel_reduce(
      "lattiflow::same_links", Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, index_t(a.extent(0))),
      KOKKOS_LAMBDA(const index_t j, index_t& n) { n += a(j) != b(j); }, other);
  return other == 0;
}

// The loops over the links of one wall. Cell knows the grid: at(j): the place of link j, with its direction i;
// a_t, theta, sigma, a_s as above, d_t = 2 D and warm(at) of the heat for S_b (salt: false in fresh water);
// out(at): the population that goes into the wall;
// side(q, at, f): f(value) for the values of q in the cells of the salt at the face, r per side of a cell of the flow.
template <class Cell, class At>
KOKKOS_FUNCTION double flat_ice_salinity(const Cell& cell, const FlatIceLaw& law, const At& at) {
  return cell.salt ? law.salinity(cell.d_t, cell.warm(at), cell.a_s, cell.sigma(at)) : 0.0;
}

// Between two runs: S_b and the mean melting rate of the last window; before the first step those of the next step.
template <class Device, class Cell>
struct FlatIceNow {
  Cell cell;
  FlatIceLaw law;
  Kokkos::View<double*, Device> salt, melted, before;
  int steps;
  bool more;  // an odd number of steps, and the one before is known
  FlatIceNow(const FlatIce<Device>& w, const Cell& c)
      : cell(c), law(w.law()), salt(w.salt), melted(w.melted), before(w.before), steps(w.steps), more(w.more && w.steps % 2 == 1) {}
  template <class At>
  KOKKOS_FUNCTION double salinity(index_t j, const At& at) const {
    return steps > 0 ? salt(j) : flat_ice_salinity(cell, law, at);
  }
  template <class At>
  KOKKOS_FUNCTION double rate(index_t j, const At& at) const {
    if (steps == 0) return law.rate(cell.a_t(at), cell.theta(at), salinity(j, at));
    return more ? (melted(j) + before(j)) / (steps + 1) : melted(j) / steps;
  }
};

template <class Exec, class Device>
Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>> flat_ice_links(const FlatIce<Device>& w) {
  return {0, index_t(w.links.extent(0))};
}

// A window of the salt: S_b.
template <class Exec, class Device, class Cell>
void flat_ice_start(FlatIce<Device>& w, const Cell& cell) {
  const auto law = w.law();
  const auto salt = w.salt, melted = w.melted, rate = w.rate, before = w.before;
  Kokkos::parallel_for(
      "lattiflow::flat_ice_start", flat_ice_links<Exec>(w), KOKKOS_LAMBDA(const index_t j) {
        salt(j) = flat_ice_salinity(cell, law, cell.at(j));
        melted(j) = 0;
        before(j) = rate(j);
      });
  w.more = w.steps > 0;
  w.steps = 0;
}

// Before every step: the heat, into the temperature.
template <class Exec, class Device, class Cell>
void flat_ice_heat(FlatIce<Device>& w, const Cell& cell) {
  const auto law = w.law();
  const auto salt = w.salt, melted = w.melted, rate = w.rate;
  Kokkos::parallel_for(
      "lattiflow::flat_ice_heat", flat_ice_links<Exec>(w), KOKKOS_LAMBDA(const index_t j) {
        const auto at = cell.at(j);
        rate(j) = law.rate(cell.a_t(at), cell.theta(at), salt(j));
        melted(j) += rate(j);
        cell.out(at) -= law.latent * rate(j);
      });
  ++w.steps;
}

// After a window of m steps: into the source q of the salt, per step.
template <class Exec, class Device, class Cell, class View>
void flat_ice_salt(const FlatIce<Device>& w, const Cell& cell, const View& q, int m) {
  const auto salt = w.salt, melted = w.melted;
  Kokkos::parallel_for(
      "lattiflow::flat_ice_salt", flat_ice_links<Exec>(w), KOKKOS_LAMBDA(const index_t j) {
        using Value = typename View::non_const_value_type;
        const Value more = Value(-cell.r() * salt(j) * melted(j) / m);
        cell.side(q, cell.at(j), [&](Value& value) { Kokkos::atomic_add(&value, more); });  // a cell can be beside two walls
      });
}

// What the wall gives to the temperature (heat) or the salt: in the last step (salt: the last window), or now: in the next.
template <class Exec, class Device, class Cell>
double flat_ice_flux(const FlatIce<Device>& w, const Cell& cell, bool heat, bool now) {
  const auto law = w.law();
  const auto salt = w.salt, melted = w.melted, rate = w.rate;
  const FlatIceNow<Device, Cell> next(w, cell);
  double sum = 0;
  Kokkos::parallel_reduce(
      "lattiflow::flat_ice_flux", flat_ice_links<Exec>(w),
      KOKKOS_LAMBDA(const index_t j, double& acc) {
        if (now) {
          const auto at = cell.at(j);
          const double s_b = next.salinity(j, at);
          acc -= heat ? law.latent * law.rate(cell.a_t(at), cell.theta(at), s_b) : s_b * next.rate(j, at);
        } else {
          acc -= heat ? law.latent * rate(j) : salt(j) * melted(j);
        }
      },
      sum);
  return sum;
}

}  // namespace lattiflow::detail

// Boundary conditions of the flow (docs/methods.md §6, §11).
//
// The wall lies half-way between a fluid cell x and its boundary neighbour
// x - c_i. The population f_i(x) that would stream in from the boundary cell
// is built from this cell's own post-collision values f*:
//
//   wall / velocity (bounce-back, Ladd 1994):
//       f_i(x) = f*_opp(i)(x) + 6 w_i rho_w (c_i . u_w)
//       rho_w = the boundary's density (velocity inlet), or the local fluid
//       density rho(x) = sum_j f*_j(x) (moving wall)
//   pressure (anti-bounce-back):
//       f_i(x) = -f*_opp(i)(x) + 2 w_i rho_w [1 + 4.5 (c_i.u)^2 - 1.5 u.u]
//       with u the local fluid velocity from f*(x)
//   convective outflow (Lou, Guo & Shi 2013), ghost g_i = f*_i(x - c_i)
//   kept in the outflow cell itself:
//       f_i(x) = g_i_new = (g_i_old + lambda f*_i(x)) / (1 + lambda),
//       lambda = max(0, -c_i . u), u the local fluid velocity
//   curved wall (interpolated bounce-back, Bouzidi et al. 2001), wall at a
//   fraction q of the link from x along c_k = -c_i:
//       q <  1/2:  f_i(x) = 2q f*_k(x) + (1 - 2q) f*_k(x - c_k)
//       q >= 1/2:  f_i(x) = f*_k(x) / (2q) + (2q - 1) / (2q) f*_i(x)
#pragma once

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <type_traits>

#include "lattiflow/detail/boundary_table.hpp"
#include "lattiflow/detail/stencils.hpp"

namespace lattiflow::detail {

// Half-way bounce-back from a wall moving with velocity (b.ux, b.uy, b.uz);
// rho_w: the density in the momentum term (b.rho, or the local density for a
// moving wall, see moving_links_balanced).
template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real bounce_back(int i, Real f_opp, const BcEntry<Real>& b,
                                             Real rho_w) {
  const Real cu_w = Real(S::cx(i)) * b.ux + Real(S::cy(i)) * b.uy + Real(S::cz(i)) * b.uz;
  return f_opp + Real(6) * Real(S::w(i)) * rho_w * cu_w;
}

// Whether the momentum terms 6 w_i c_i . u_w of all moving-wall links into one
// fluid cell cancel, so that they add no mass to it (e.g. next to a flat
// moving wall). Only then is the local density used in them; where a moving
// wall meets a static one (a cavity corner) the set density b.rho is kept,
// so the mass these terms add is the same as before and cancels between the
// two ends of the wall. nbr_id(i): cell id of x - c_i.
template <class S, class TableView, class NbrId>
KOKKOS_FORCEINLINE_FUNCTION bool moving_links_balanced(const TableView& table,
                                                       const NbrId& nbr_id) {
  double sum = 0, size = 0;
  for (int i = 1; i < S::Q; ++i) {
    const CellId id = nbr_id(i);
    if (!is_boundary(id) || !table(id).local_rho) continue;
    const auto& b = table(id);
    const double t = S::w(i) * (S::cx(i) * double(b.ux) + S::cy(i) * double(b.uy) +
                                S::cz(i) * double(b.uz));
    sum += t;
    size += t < 0 ? -t : t;
  }
  return (sum < 0 ? -sum : sum) <= 1e-6 * size;
}

// Convective outflow: new ghost value g_i of the outflow cell x - c_i, carried
// out along the link at lambda = -c_i . u (implicit upwind, stable for every
// lambda) and pulled weakly (rate b.relax) towards the own population rescaled
// to the density b.rho. Backflow through the link (c_i . u >= 0): g_i is kept.
// g_old: the ghost value of the previous step.
template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real convective_outflow(int i, Real g_old, Real f_own, Real rho,
                                                    Real ux, Real uy, Real uz,
                                                    const BcEntry<Real>& b) {
  const Real cu = Real(S::cx(i)) * ux + Real(S::cy(i)) * uy + Real(S::cz(i)) * uz;
  if (!(cu < Real(0))) return g_old;  // backflow through this link: keep the ghost value
  const Real lambda = -cu;
  return (g_old + lambda * f_own + b.relax * (b.rho / rho) * f_own) / (Real(1) + lambda + b.relax);
}

// Writes the new ghost value of an outflow link: ghost(i, v) stores v as
// f*_i of the outflow cell x - c_i for the next step. NoGhost: no write (passes
// that only rebuild the populations, e.g. for output).
struct NoGhost {
  template <class Real>
  KOKKOS_FORCEINLINE_FUNCTION void operator()(int, Real) const {}
};

// Anti-bounce-back for a pressure (density rho_w) boundary.
template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real anti_bounce_back(int i, Real f_opp, Real rho_w, Real ux, Real uy,
                                                  Real uz) {
  const Real cu = Real(S::cx(i)) * ux + Real(S::cy(i)) * uy + Real(S::cz(i)) * uz;
  const Real usq = ux * ux + uy * uy + uz * uz;
  return -f_opp + Real(2) * Real(S::w(i)) * rho_w * (Real(1) + Real(4.5) * cu * cu - Real(1.5) * usq);
}

// Link fractions of one cell for interpolated bounce-back:
// q(k) = fraction of the link from the cell centre along c_k to the wall
// (< 0: plain half-way bounce-back), far(k) = f*_k of the neighbour x - c_k,
// far_ok(k) = whether that neighbour is fluid. NoLinks: no curved walls.
struct NoLinks {
  KOKKOS_FORCEINLINE_FUNCTION double q(int) const { return -1.0; }
  KOKKOS_FORCEINLINE_FUNCTION double far(int) const { return 0.0; }
  KOKKOS_FORCEINLINE_FUNCTION bool far_ok(int) const { return false; }
};
template <class Q, class Far, class Ok>
struct LinkFns {
  Q q;
  Far far;
  Ok far_ok;
};
template <class Q, class Far, class Ok>
KOKKOS_FORCEINLINE_FUNCTION LinkFns<Q, Far, Ok> make_link_fns(Q q, Far far, Ok ok) {
  return {q, far, ok};
}

// Interpolated bounce-back of population i = opp(k) (formulas at the top).
// fallback: the plain bounce-back value, used without a link fraction.
template <class Real, class Links>
KOKKOS_FORCEINLINE_FUNCTION Real interpolated_bb(const Links& links, int k, int i, Real f_k,
                                                 Real f_i, Real fallback) {
  const Real q = Real(links.q(k));
  if (q < Real(0)) return fallback;
  if (q < Real(0.5)) {
    if (!links.far_ok(k)) return fallback;  // one-cell gap: plain bounce-back
    return Real(2) * q * f_k + (Real(1) - Real(2) * q) * Real(links.far(k));
  }
  return f_k / (Real(2) * q) + (Real(2) * q - Real(1)) / (Real(2) * q) * f_i;
}

// Fill every population f_i of one fluid cell whose upstream neighbour is a
// boundary cell. nbr_id(i): cell id of x - c_i, nbr_f(i): its f*_i (the
// ghost value of an outflow cell), own_f(i): this cell's f*_i, ghost(i, v):
// stores the new ghost value of an outflow link (see NoGhost).
template <class S, class Real, class TableView, class NbrId, class NbrF, class OwnF,
          class Links = NoLinks, class Ghost = NoGhost>
KOKKOS_FORCEINLINE_FUNCTION void apply_boundaries(const TableView& table, const NbrId& nbr_id,
                                                  const NbrF& nbr_f, const OwnF& own_f, Real* f,
                                                  const Links& links = Links{},
                                                  const Ghost& ghost = Ghost{}) {
  // bit i: link i needs the local density / velocity (moving wall, pressure,
  // outflow), handled below
  std::uint32_t local_links = 0;
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    const CellId id = nbr_id(i);
    if (!is_boundary(id)) continue;  // fluid or porous: streamed normally
    const BcEntry<Real> b = table(id);
    if (b.type == kBcBounceBack && !b.local_rho) {
      f[i] = bounce_back<S>(i, own_f(S::opp(i)), b, b.rho);
      if constexpr (!std::is_same_v<Links, NoLinks>)  // curved static wall
        f[i] = interpolated_bb<Real>(links, S::opp(i), i, own_f(S::opp(i)), own_f(i), f[i]);
    } else {
      local_links |= (1u << i);
    }
  }
  if (local_links == 0) return;

  // Local density rho = sum_i f*_i and velocity u = sum_i c_i f*_i / rho.
  Real rho = 0, ux = 0, uy = 0, uz = 0;
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    const Real fi = own_f(i);
    rho += fi;
    ux += fi * Real(S::cx(i));
    uy += fi * Real(S::cy(i));
    uz += fi * Real(S::cz(i));
  }
  ux /= rho;
  uy /= rho;
  uz /= rho;
  const bool balanced = moving_links_balanced<S>(table, nbr_id);
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    if (!(local_links & (1u << i))) continue;
    const BcEntry<Real> b = table(nbr_id(i));
    if (b.type == kBcPressure) {
      f[i] = anti_bounce_back<S>(i, own_f(S::opp(i)), b.rho, ux, uy, uz);
    } else if (b.type == kBcOutflow) {
      f[i] = convective_outflow<S>(i, nbr_f(i), own_f(i), rho, ux, uy, uz, b);
      ghost(i, f[i]);
    } else {  // moving wall
      f[i] = bounce_back<S>(i, own_f(S::opp(i)), b, balanced ? rho : b.rho);
      if constexpr (!std::is_same_v<Links, NoLinks>)
        f[i] = interpolated_bb<Real>(links, S::opp(i), i, own_f(S::opp(i)), own_f(i), f[i]);
    }
  }
}

}  // namespace lattiflow::detail

// Boundary conditions of the flow (docs/methods.md §6, §11).
//
// The wall lies half-way between a fluid cell x and its boundary neighbour
// x - c_i. The population f_i(x) that would stream in from the boundary cell
// is built from this cell's own post-collision values f*:
//
//   wall / velocity (bounce-back, Ladd 1994):
//       f_i(x) = f*_opp(i)(x) + 6 w_i rho_w (c_i . u_w)
//   pressure (anti-bounce-back):
//       f_i(x) = -f*_opp(i)(x) + 2 w_i rho_w [1 + 4.5 (c_i.u)^2 - 1.5 u.u]
//       with u the local fluid velocity from f*(x)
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

// Half-way bounce-back from a wall moving with velocity (b.ux, b.uy, b.uz).
template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real bounce_back(int i, Real f_opp, const BcEntry<Real>& b) {
  const Real cu_w = Real(S::cx(i)) * b.ux + Real(S::cy(i)) * b.uy + Real(S::cz(i)) * b.uz;
  return f_opp + Real(6) * Real(S::w(i)) * b.rho * cu_w;
}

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
// boundary cell. nbr_id(i): cell id of x - c_i, own_f(i): this cell's f*_i.
template <class S, class Real, class TableView, class NbrId, class OwnF, class Links = NoLinks>
KOKKOS_FORCEINLINE_FUNCTION void apply_boundaries(const TableView& table, const NbrId& nbr_id,
                                                  const OwnF& own_f, Real* f,
                                                  const Links& links = Links{}) {
  std::uint32_t pressure_links = 0;  // bit i: link i hits a pressure boundary
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    const CellId id = nbr_id(i);
    if (!is_boundary(id)) continue;  // fluid or porous: streamed normally
    const BcEntry<Real> b = table(id);
    if (b.type == kBcBounceBack) {
      f[i] = bounce_back<S>(i, own_f(S::opp(i)), b);
      if constexpr (!std::is_same_v<Links, NoLinks>)  // curved static wall
        f[i] = interpolated_bb<Real>(links, S::opp(i), i, own_f(S::opp(i)), own_f(i), f[i]);
    } else {
      pressure_links |= (1u << i);  // needs the local velocity, below
    }
  }
  if (pressure_links == 0) return;

  // Local velocity u = sum_i c_i f*_i / sum_i f*_i of this cell.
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
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i)
    if (pressure_links & (1u << i))
      f[i] = anti_bounce_back<S>(i, own_f(S::opp(i)), table(nbr_id(i)).rho, ux, uy, uz);
}

}  // namespace lattiflow::detail

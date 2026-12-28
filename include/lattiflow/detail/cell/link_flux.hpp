// Mass flux that the links of the lattice carry through a cell face in one flow
// step (docs/algorithms/weno_scalar.md, "Mass flux"): the advecting flux of the
// finite-volume scalars. Post-collision populations f* leave cell P along c_i and
// arrive in Q = P + c_i, so the pair (P, Q) exchanges f*_i(P) - f*_opp(i)(Q). An
// axis link crosses one face; a diagonal one goes from P to Q through the cells
// between them, by every order of its components in equal parts (orders that
// would cross a solid cell are left out). For a cell without a boundary cell
// among its neighbours, streaming is nothing else, so
//
//   rho(t + 1) - rho(t) = - div J   to round-off.
//
// Links to a boundary cell are no face flux: what they give and take is
// E = rho(t) - rho(t + 1) - div J, known without repeating any boundary rule
// (fv_near_boundary(), fv_divergence() in weno_scalar.hpp). Two of them move mass
// along the wall and do cross a face between fluid cells:
//   - free slip: f*_i(P) is mirrored and arrives in the next cell along the wall;
//   - bounce-back at a wall that moves along itself: it takes 6 w_i c_i . u at one
//     end of the link and gives it back at the other.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/boundary.hpp"
#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/cell/stencils.hpp"

namespace lattiflow::detail {

// Part of a link with three components that crosses, as its step number n + 1,
// the face along component 0 after the components in `before` (bits 1, 2): the
// share of the orders whose cells are all fluid. fluid(mask): the cell after the
// components in mask.
template <class Fluid>
KOKKOS_INLINE_FUNCTION double link_share_3(const Fluid& fluid, int before) {
  int from[8] = {1, 0, 0, 0, 0, 0, 0, 0}, to[8] = {0, 0, 0, 0, 0, 0, 0, 1};
  for (int m = 1; m < 8; ++m)
    for (int c = 0; c < 3; ++c)
      if ((m >> c) & 1 && fluid(m)) from[m] += from[m ^ (1 << c)];
  for (int m = 6; m >= 0; --m)
    for (int c = 0; c < 3; ++c)
      if (!((m >> c) & 1) && fluid(m)) to[m] += to[m | (1 << c)];
  return from[7] == 0 ? 0.0 : double(from[before] * to[before | 1]) / from[7];
}

// wall_link_flux() below for a face without a boundary cell near it: the same terms in the
// same order, with the axis and every direction a constant of the machine code.
template <class S, class Real, int A, class F>
KOKKOS_INLINE_FUNCTION Real fluid_link_flux(const F& f) {
  Real J = 0;
  LATTIFLOW_UNROLL
  for (int i = 1; i < S::Q; ++i) {
    const int c[3] = {S::cx(i), S::cy(i), S::cz(i)};
    if (c[A] != 1) continue;
    const int u = c[(A + 1) % S::dim], v = S::dim == 3 ? c[(A + 2) % 3] : 0;
    const int k = 1 + (u != 0) + (v != 0);  // components
    LATTIFLOW_UNROLL
    for (int t = 0; t < 4; ++t) {  // bits: components made before the face
      const int tu = t >> 1, tv = t & 1, n = tu + tv;
      if ((tu && u == 0) || (tv && v == 0)) continue;
      int p[3] = {0, 0, 0}, q[3] = {0, 0, 0};  // the way from R to P and to Q = P + c_i
      p[A] = -1;
      p[(A + 1) % S::dim] = -tu * u;
      if (S::dim == 3) p[(A + 2) % 3] = -tv * v;
      for (int b = 0; b < 3; ++b) q[b] = p[b] + c[b];
      const Real share = k == 1 ? Real(1) : (k == 2 ? Real(0.5) : (n == 1 ? Real(1.0 / 6) : Real(1.0 / 3)));
      J += share * (Real(f(p, i)) - Real(f(q, S::opp(i))));
    }
  }
  return J;
}

// J through the lower face along axis A of cell R, positive along the axis; 0
// if R or the cell L below the face is a boundary cell. id(o), f(o, i): id and
// f*_i of the cell at R + o. nu3, lev: 3 nu and 2^-L of the level (partial slip). The
// loops have fixed lengths and are unrolled: then ids and the directions need no array.
template <class S, class Real, int A, class Id, class F, class TableView>
KOKKOS_INLINE_FUNCTION Real wall_link_flux(const Id& id, const F& f, const TableView& table,
                                           Real nu3, Real lev) {
  constexpr int D = S::dim, a = A;
  constexpr int a1 = (a + 1) % D, a2 = D == 3 ? (a + 2) % 3 : 2;
  const auto offset = [&](int s, int u, int v, int (&o)[3]) {  // s = 0: beside L, 1: beside R
    o[0] = o[1] = o[2] = 0;
    o[a] = s - 1;
    o[a1] = u;
    if (D == 3) o[a2] = v;
  };
  CellId ids[2][3][3] = {};
  bool any = false;
  LATTIFLOW_UNROLL
  for (int s = 0; s < 2; ++s)
    LATTIFLOW_UNROLL
    for (int u = -1; u <= 1; ++u)
      LATTIFLOW_UNROLL
      for (int v = (D == 3 ? -1 : 0); v <= (D == 3 ? 1 : 0); ++v) {
        int o[3];
        offset(s, u, v, o);
        ids[s][u + 1][v + 1] = id(o);
        any = any || is_boundary(ids[s][u + 1][v + 1]);
      }
  if (any && (is_boundary(ids[0][1][1]) || is_boundary(ids[1][1][1]))) return Real(0);
  const auto wall = [&](int s, int u, int v) { return any && is_boundary(ids[s][u + 1][v + 1]); };
  const auto slip = [&](int s, int u, int v) {
    return wall(s, u, v) && table(ids[s][u + 1][v + 1]).type == kBcSlip;
  };
  const auto pop = [&](int s, int u, int v, int i) {
    int o[3];
    offset(s, u, v, o);
    return Real(f(o, i));
  };
  Real J = 0;
  LATTIFLOW_UNROLL
  for (int i = 1; i < S::Q; ++i) {
    const int c[3] = {S::cx(i), S::cy(i), S::cz(i)};
    if (c[a] != 1) continue;
    const int u = c[a1], v = D == 3 ? c[a2] : 0;
    const int k = 1 + (u != 0) + (v != 0);  // components
    LATTIFLOW_UNROLL
    for (int b = 0; b < 4; ++b) {  // bits: components made before the face, P = L - them
      const int tu = b >> 1, tv = b & 1;
      if ((tu && u == 0) || (tv && v == 0)) continue;
      const int pu = -tu * u, pv = -tv * v, qu = pu + u, qv = pv + v, n = tu + tv;
      const Real even = k == 1 ? Real(1) : (k == 2 ? Real(0.5) : (n == 1 ? Real(1.0 / 6) : Real(1.0 / 3)));
      const bool wp = wall(0, pu, pv), wq = wall(1, qu, qv);
      if (!wp && !wq) {
        Real share = even;
        if (any && k == 2)
          share = (n == 0 ? wall(0, qu, qv) : wall(1, pu, pv)) ? Real(1) : Real(0.5);
        if (any && k == 3)
          share = Real(link_share_3(
              [&](int m) { return !wall(m & 1, pu + ((m >> 1) & 1) * u, pv + ((m >> 2) & 1) * v); },
              2 * tu + 4 * tv));
        J += share * (pop(0, pu, pv, i) - pop(1, qu, qv, S::opp(i)));
      } else if (wp != wq) {  // a wall that moves along the axis
        const auto& e = table(wp ? ids[0][pu + 1][pv + 1] : ids[1][qu + 1][qv + 1]);
        if (e.type == kBcBounceBack && !e.profile)
          J += even * Real(6.0 * S::w(i)) * e.rho * (a == 0 ? e.ux : (a == 1 ? e.uy : e.uz));
      }
    }
    if (!any || k == 1) continue;
    // Mirrored links: the components in M are normal to a slip wall, the others (r) move
    // the mass from P to P + e_a + r, two fluid cells beside it.
    LATTIFLOW_UNROLL
    for (int m = 1; m < 4; ++m) {  // bits: the components in M
      const int mu = m >> 1, mv = m & 1;
      if ((mu && u == 0) || (mv && v == 0)) continue;
      const int wu = mu * u, wv = mv * v, ru = u - wu, rv = v - wv;
      const bool two = ru != 0 || rv != 0;
      LATTIFLOW_UNROLL
      for (int t = 0; t < 2; ++t) {
        if (t && !two) continue;
        const int pu = -t * ru, pv = -t * rv, qu = pu + ru, qv = pv + rv;
        if (wall(0, pu, pv) || wall(1, qu, qv)) continue;
        bool ok = slip(0, pu + wu, pv + wv) && slip(1, qu + wu, qv + wv);
        if (mu) ok = ok && slip(0, pu + wu, pv) && slip(1, qu + wu, qv);
        if (mv) ok = ok && slip(0, pu, pv + wv) && slip(1, qu, qv + wv);
        if (!ok || slip(1, pu, pv) || slip(0, qu, qv)) continue;
        Real share = Real(1);
        if (two) share = (t == 0 ? wall(0, qu, qv) : wall(1, pu, pv)) ? Real(1) : Real(0.5);
        int back[3];  // the way from Q to P, against the same wall
        back[a] = -1;
        back[a1] = wu - ru;
        back[a2] = D == 3 ? wv - rv : 0;
        const Real len = table(ids[0][pu + wu + 1][pv + wv + 1]).slip;
        const Real spec = len < 0 ? Real(1) : Real(1) - nu3 / (nu3 + len / lev);
        J += share * spec *
             (pop(0, pu, pv, i) - pop(1, qu, qv, direction<S>(back[0], back[1], back[2])));
      }
    }
  }
  return J;
}

// The flux through the lower face along axis a. Walls: a boundary cell can be near the face.
template <class S, class Real, bool Walls, class Id, class F, class TableView>
KOKKOS_INLINE_FUNCTION Real link_flux(int a, const Id& id, const F& f, const TableView& table,
                                      Real nu3, Real lev) {
  if constexpr (Walls)
    return a == 0   ? wall_link_flux<S, Real, 0>(id, f, table, nu3, lev)
           : a == 1 ? wall_link_flux<S, Real, 1>(id, f, table, nu3, lev)
                    : wall_link_flux<S, Real, S::dim - 1>(id, f, table, nu3, lev);
  else
    return a == 0   ? fluid_link_flux<S, Real, 0>(f)
           : a == 1 ? fluid_link_flux<S, Real, 1>(f)
                    : fluid_link_flux<S, Real, S::dim - 1>(f);
}

// Whether a neighbour of the cell (all 3^dim - 1 of them) is a boundary cell.
// id(o) as above.
template <class S, class Id>
KOKKOS_INLINE_FUNCTION bool fv_near_boundary(const Id& id) {
  for (int z = (S::dim == 3 ? -1 : 0); z <= (S::dim == 3 ? 1 : 0); ++z)
    for (int y = -1; y <= 1; ++y)
      for (int x = -1; x <= 1; ++x)
        if (is_boundary(id({x, y, z}))) return true;
  return false;
}

// Whether the cell or one of its neighbours belongs to a porous zone (porous_surface()).
template <class S, class Id>
KOKKOS_INLINE_FUNCTION bool near_porous(const Id& id) {
  for (int z = (S::dim == 3 ? -1 : 0); z <= (S::dim == 3 ? 1 : 0); ++z)
    for (int y = -1; y <= 1; ++y)
      for (int x = -1; x <= 1; ++x)
        if (id({x, y, z}) >= kFirstPorousId) return true;
  return false;
}

}  // namespace lattiflow::detail

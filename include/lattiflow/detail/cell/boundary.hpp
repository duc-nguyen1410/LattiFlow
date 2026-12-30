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
//   pressure, non-equilibrium extrapolation (Guo, Zheng & Shi 2002):
//       f_i(x) = f_i^eq(rho_w, u) + f*_i(x - t) - f_i^eq(rho, u)
//       t = c_i without its outlet-normal part, rho and u of the cell x - t
//   convective outflow (Lou, Guo & Shi 2013), ghost g_i = f*_i(x - c_i)
//   kept in the outflow cell itself:
//       f_i(x) = g_i_new = (g_i_old + (lambda + r rho_w / rho) f*_i(x)) / (1 + lambda + r),
//       lambda = -c_i . u > 0 (else g_i stays), u the local velocity, r: weak pull to rho_w
//   velocity inlet with a cell profile: as bounce-back, with u_w = amp * u(x - c_i)
//   free / partial slip (Succi 2002), specular reflection mixed with bounce-back:
//       f_i(x) = r f*_opp(i)(x) + (1 - r) f*_j(x - t),   r = 3 nu / (3 nu + l_s)
//       c_j = c_i mirrored at the wall, t = c_i without its wall-normal part,
//       l_s = Navier slip length in this level's cells (free slip: r = 0)
//   zero gradient (Neumann outlet), the outlet cell x - c_i copies its fluid
//   neighbour along the outlet normal:
//       f_i(x) = f*_i(x - t),   t = c_i without its outlet-normal part
//       (f*_i(x) on the normal link, t = 0, or if x - t is a boundary cell)
//   curved wall (interpolated bounce-back, Bouzidi et al. 2001), wall at a
//   fraction q of the link from x along c_k = -c_i:
//       q <  1/2:  f_i(x) = 2q f*_k(x) + (1 - 2q) f*_k(x - c_k)
//       q >= 1/2:  f_i(x) = f*_k(x) / (2q) + (2q - 1) / (2q) f*_i(x)
#pragma once

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <type_traits>

#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/cell/equilibrium.hpp"
#include "lattiflow/detail/cell/stencils.hpp"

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

// Neighbour data for the slip walls and the inlet profiles (apply_boundaries), and porous zones:
//   f_at(k, j)   : f*_j of the cell x - c_k
//   wall_u(i, u) : the profile velocity u[0..2] of the boundary cell x - c_i
//   surface(f)   : adds to the f_i what the surface of a porous zone changes (pull_cell)
//   nu3          : 3 nu = tau - 1/2 of this level (partial slip)
//   lev          : 2^-L (the slip length in this level's cells is slip / lev)
//   Stress       : whether the kernel has the stress of a free-slip face (stress_term). It makes
//                  the step of every cell longer, so only the kernels with sources have it.
//   Porous       : whether a cell of the kernel can be at the surface of a porous zone: only in the
//                  kernels with sources too, for the same reason
// NoBcExtra: no such data, for passes that never meet these boundaries (the
// adjoint rejects them); there slip walls bounce back and profiles are 0.
struct NoBcExtra {};
template <class Real, bool Stress, bool Porous, class FAt, class WallU, class Surface>
struct BcExtra {
  static constexpr bool stress = Stress, porous = Porous;
  FAt f_at;
  WallU wall_u;
  Surface surface;
  Real nu3, lev;
};
template <class Real, bool Stress, bool Porous = true, class FAt, class WallU, class Surface>
KOKKOS_FORCEINLINE_FUNCTION BcExtra<Real, Stress, Porous, FAt, WallU, Surface> make_bc_extra(
    FAt f_at, WallU wall_u, Surface surface, Real nu3, Real lev) {
  return {f_at, wall_u, surface, nu3, lev};
}

// Index of the lattice velocity (cx, cy, cz), -1 if it is not one.
template <class S>
KOKKOS_FORCEINLINE_FUNCTION constexpr int direction(int cx, int cy, int cz) {
  for (int k = 0; k < S::Q; ++k)
    if (S::cx(k) == cx && S::cy(k) == cy && S::cz(k) == cz) return k;
  return -1;
}

// Components of c_i that cross a boundary face of type `type`: component a is
// normal if the axis neighbour x - c_ia e_a is a boundary of that type. m: c_i
// with the normal components negated (mirror image), t: c_i without them
// (the tangential part). Returns whether any component is normal.
template <class S, class TableView, class NbrId>
KOKKOS_FORCEINLINE_FUNCTION bool normal_components(int i, const TableView& table,
                                                   const NbrId& nbr_id, int type, int* m, int* t) {
  const int c[3] = {S::cx(i), S::cy(i), S::cz(i)};
  bool any = false;
  for (int a = 0; a < 3; ++a) m[a] = t[a] = c[a];
  for (int a = 0; a < S::dim; ++a) {
    if (c[a] == 0) continue;
    const CellId id = nbr_id(direction<S>(a == 0 ? c[0] : 0, a == 1 ? c[1] : 0, a == 2 ? c[2] : 0));
    if (is_boundary(id) && table(id).type == type) {
      m[a] = -c[a];
      t[a] = 0;
      any = true;
    }
  }
  return any;
}

// Free / partial slip link i from the boundary cell x - c_i (Succi 2002):
//   f_i(x) = r f*_opp(i)(x) + (1 - r) f*_j(x - t)
// Specular part: every component a of c_i whose axis neighbour x - c_ia e_a is
// a slip boundary is mirrored, c_j = c_i with those components negated, and
// t = c_i without them; the population f*_j leaving x - t hits the wall
// half-way and arrives at x along c_i. Nothing to mirror (a convex corner):
// bounce-back. At x - t a zero-gradient outlet stands for its fluid
// neighbour x (the outlet corner of a slip channel); any other boundary
// there: bounce-back. Bounce-back fraction r = 3 nu / (3 nu + l_s) gives the
// Navier slip length l_s (docs/boundaries/boundary-guide.md, section 3); free
// slip (b.slip < 0) is r = 0. A stress s along a free-slip face adds
// 18 w_i c_i . s: over the links that come in through a face, sum w_i c_t c_t is
// 1/18 on every lattice, so the cell gains the momentum s per step and the
// linear shear flow is exact up to the face.
template <class S, class Real, class TableView, class NbrId>
KOKKOS_FORCEINLINE_FUNCTION Real stress_term(int i, const TableView& table, const NbrId& nbr_id) {
  const int c[3] = {S::cx(i), S::cy(i), S::cz(i)};
  Real sum = 0;
  for (int a = 0; a < S::dim; ++a) {  // the faces that the link crosses
    if (c[a] == 0) continue;
    const CellId id = nbr_id(direction<S>(a == 0 ? c[0] : 0, a == 1 ? c[1] : 0, a == 2 ? c[2] : 0));
    if (!is_boundary(id) || table(id).type != kBcSlip) continue;
    if (a != 0) sum += Real(c[0]) * table(id).sx;
    if (a != 1) sum += Real(c[1]) * table(id).sy;
    if (a != 2) sum += Real(c[2]) * table(id).sz;
  }
  return Real(18) * Real(S::w(i)) * sum;
}
// v plus this stress, if the kernel has it.
template <class S, class Extra, class Real, class TableView, class NbrId>
KOKKOS_FORCEINLINE_FUNCTION Real with_stress(Real v, int i, const TableView& table,
                                             const NbrId& nbr_id) {
  if constexpr (Extra::stress) return v + stress_term<S, Real>(i, table, nbr_id);
  else return v;
}
template <class S, class Real, class TableView, class NbrId, class OwnF, class Extra>
KOKKOS_FORCEINLINE_FUNCTION Real slip_link(int i, const BcEntry<Real>& b, const TableView& table,
                                           const NbrId& nbr_id, const OwnF& own_f,
                                           const Extra& extra) {
  const Real bb = own_f(S::opp(i));
  if constexpr (std::is_same_v<Extra, NoBcExtra>) {
    return bb;
  } else {
    int m[3], t[3];
    if (!normal_components<S>(i, table, nbr_id, kBcSlip, m, t)) return bb;
    const int j = direction<S>(m[0], m[1], m[2]);
    Real spec;
    if (t[0] == 0 && t[1] == 0 && t[2] == 0) {
      spec = own_f(j);  // the normal link, or a concave corner: j = opp(i)
    } else {
      const int kt = direction<S>(t[0], t[1], t[2]);
      const CellId id = nbr_id(kt);
      if (!is_boundary(id)) spec = Real(extra.f_at(kt, j));
      else if (table(id).type == kBcZeroGradient) spec = own_f(j);
      else return b.slip < Real(0) ? with_stress<S, Extra>(bb, i, table, nbr_id) : bb;
    }
    if (b.slip < Real(0)) return with_stress<S, Extra>(spec, i, table, nbr_id);  // free slip
    const Real r = extra.nu3 / (extra.nu3 + b.slip / extra.lev);
    return r * bb + (Real(1) - r) * spec;
  }
}

// Zero-gradient outlet link i from the outlet cell x - c_i: the outlet cell is
// a copy of its fluid neighbour along the outlet normal, x - t (t: c_i without
// the components that cross an outlet face), so f_i(x) = f*_i(x - t). t = 0
// (the normal link) or a boundary at x - t: f*_i(x).
template <class S, class Real, class TableView, class NbrId, class OwnF, class Extra>
KOKKOS_FORCEINLINE_FUNCTION Real zero_gradient_link(int i, const TableView& table,
                                                    const NbrId& nbr_id, const OwnF& own_f,
                                                    const Extra& extra) {
  if constexpr (std::is_same_v<Extra, NoBcExtra>) {
    return own_f(i);
  } else {
    int m[3], t[3];
    if (!normal_components<S>(i, table, nbr_id, kBcZeroGradient, m, t) ||
        (t[0] == 0 && t[1] == 0 && t[2] == 0))
      return own_f(i);
    const int kt = direction<S>(t[0], t[1], t[2]);
    return is_boundary(nbr_id(kt)) ? own_f(i) : Real(extra.f_at(kt, i));
  }
}

// Pressure outlet link i from the outlet cell x - c_i by non-equilibrium
// extrapolation: the outlet cell has the density rho_w, and the velocity and
// non-equilibrium part of its fluid neighbour along the normal, x - t (t as in
// zero_gradient_link; a boundary at x - t: this cell x instead).
template <class S, class Real, class TableView, class NbrId, class OwnF, class Extra>
KOKKOS_FORCEINLINE_FUNCTION Real extrapolated_pressure_link(int i, Real rho_w,
                                                            const TableView& table,
                                                            const NbrId& nbr_id, const OwnF& own_f,
                                                            const Extra& extra) {
  const auto from = [&](const auto& f) {
    Real rho = 0, ux = 0, uy = 0, uz = 0;
    for (int j = 0; j < S::Q; ++j) {
      const Real fj = f(j);
      rho += fj;
      ux += fj * Real(S::cx(j));
      uy += fj * Real(S::cy(j));
      uz += fj * Real(S::cz(j));
    }
    // f_i^eq is linear in rho at a given u
    return f(i) + feq<S, Real>(i, rho_w - rho, ux / rho, uy / rho, uz / rho);
  };
  if constexpr (!std::is_same_v<Extra, NoBcExtra>) {
    int m[3], t[3];
    if (normal_components<S>(i, table, nbr_id, kBcPressureExtrapolated, m, t) &&
        (t[0] != 0 || t[1] != 0 || t[2] != 0)) {
      const int kt = direction<S>(t[0], t[1], t[2]);
      if (!is_boundary(nbr_id(kt))) return from([&](int j) { return Real(extra.f_at(kt, j)); });
    }
  }
  return from([&](int j) { return Real(own_f(j)); });
}
// The same as a function call. Inlined into the 3D kernels (called from the 2D
// ones) the link changes how the compiler rounds the other cells, and the
// regular and the refined solver no longer agree bit by bit.
template <class S, class Real, class TableView, class NbrId, class OwnF, class Extra>
#if defined(_MSC_VER)
__declspec(noinline)
#elif !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
__attribute__((noinline))
#endif
KOKKOS_FUNCTION Real extrapolated_pressure_call(int i, Real rho_w, const TableView& table,
                                                const NbrId& nbr_id, const OwnF& own_f,
                                                const Extra& extra) {
  return extrapolated_pressure_link<S, Real>(i, rho_w, table, nbr_id, own_f, extra);
}

// Bounce-back of an inlet with a cell profile: u_w = amp * u(x - c_i).
template <class S, class Real, class Extra>
KOKKOS_FORCEINLINE_FUNCTION Real profile_bounce_back(int i, Real f_opp, const BcEntry<Real>& b,
                                                     const Extra& extra) {
  if constexpr (std::is_same_v<Extra, NoBcExtra>) {
    return f_opp;
  } else {
    Real u[3];
    extra.wall_u(i, u);
    const Real cu = Real(S::cx(i)) * u[0] + Real(S::cy(i)) * u[1] + Real(S::cz(i)) * u[2];
    return f_opp + Real(6) * Real(S::w(i)) * b.rho * b.amp * cu;
  }
}

// Anti-bounce-back for a pressure (density rho_w) boundary.
template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real anti_bounce_back(int i, Real f_opp, Real rho_w, Real ux, Real uy,
                                                  Real uz) {
  const Real cu = Real(S::cx(i)) * ux + Real(S::cy(i)) * uy + Real(S::cz(i)) * uz;
  const Real usq = ux * ux + uy * uy + uz * uz;
  if constexpr (kCorrectedEquilibrium<S>)  // 2 w_i rho_w [...] is f_i^eq + f_opp(i)^eq
    return -f_opp + Real(2) * Real(S::w(i)) * rho_w * (Real(1) + Real(4.5) * cu * cu - Real(1.5) * usq) +
           Real(2) * rho_w * feq_correction<S, Real>(i, ux, uy, uz);
  else
    return -f_opp + Real(2) * Real(S::w(i)) * rho_w * (Real(1) + Real(4.5) * cu * cu - Real(1.5) * usq);
}

// The same with the velocity taken from the populations f*_j = own(j) of the cell, as in the time step.
template <class S, class Own>
KOKKOS_FUNCTION double pressure_link(int i, double f_opp, double rho_w, const Own& own) {
  double rho = 0, u[3] = {0, 0, 0};
  for (int j = 0; j < S::Q; ++j) {
    rho += own(j);
    u[0] += own(j) * S::cx(j);
    u[1] += own(j) * S::cy(j);
    u[2] += own(j) * S::cz(j);
  }
  return anti_bounce_back<S>(i, f_opp, rho_w, u[0] / rho, u[1] / rho, u[2] / rho);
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
// stores the new ghost value of an outflow link (see NoGhost), extra: data of
// slip walls and inlet profiles (see NoBcExtra).
template <class S, class Real, class TableView, class NbrId, class NbrF, class OwnF,
          class Links = NoLinks, class Ghost = NoGhost, class Extra = NoBcExtra>
KOKKOS_FORCEINLINE_FUNCTION void apply_boundaries(const TableView& table, const NbrId& nbr_id,
                                                  const NbrF& nbr_f, const OwnF& own_f, Real* f,
                                                  const Links& links = Links{},
                                                  const Ghost& ghost = Ghost{},
                                                  const Extra& extra = Extra{}) {
  // bit i: link i needs the local density / velocity (moving wall, pressure,
  // outflow), handled below
  std::uint32_t local_links = 0;
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    const CellId id = nbr_id(i);
    if (!is_boundary(id)) continue;  // fluid or porous: streamed normally
    const BcEntry<Real> b = table(id);
    if (b.type == kBcBounceBack && !b.local_rho) {
      f[i] = b.profile ? profile_bounce_back<S>(i, own_f(S::opp(i)), b, extra)
                       : bounce_back<S>(i, own_f(S::opp(i)), b, b.rho);
      if constexpr (!std::is_same_v<Links, NoLinks>)  // curved static wall
        f[i] = interpolated_bb<Real>(links, S::opp(i), i, own_f(S::opp(i)), own_f(i), f[i]);
    } else if (b.type == kBcSlip) {
      f[i] = slip_link<S>(i, b, table, nbr_id, own_f, extra);
    } else if (b.type == kBcZeroGradient) {
      f[i] = zero_gradient_link<S, Real>(i, table, nbr_id, own_f, extra);
    } else if (b.type == kBcPressureExtrapolated) {
      if constexpr (S::dim == 2)
        f[i] = extrapolated_pressure_link<S, Real>(i, b.rho, table, nbr_id, own_f, extra);
      else
        f[i] = extrapolated_pressure_call<S, Real>(i, b.rho, table, nbr_id, own_f, extra);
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

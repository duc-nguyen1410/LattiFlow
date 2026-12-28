// One time step of one fluid cell, shared by the uniform and the refined solver
// (docs/methods.md §4). The algorithm, in the order it runs:
//
//   1. streaming        f_i(x) = f*_i(x - c_i)              streaming.hpp
//   2. boundaries       links from boundary cells            boundary.hpp
//                       links through the surface of a porous zone
//   3. moments          rho, u (+ porous drag, sponge)       moments.hpp, forcing.hpp
//   4. collision        f*_i = f_i - omega (f_i - f_i^eq) + (1 - omega/2) F_i
//                       (or TRT / MRT / Smagorinsky)         collision.hpp
//   5. scalars          advection-diffusion with rho u       scalar.hpp
//                       (+ source terms)
//
// All steps of a cell run in one GPU pass (one read and one write of each
// population per step), so the split into functions costs no speed.
#pragma once

#include <Kokkos_Core.hpp>

#include <type_traits>

#include "lattiflow/detail/cell/boundary.hpp"
#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/cell/collision.hpp"
#include "lattiflow/detail/cell/eddy_diffusivity.hpp"
#include "lattiflow/detail/cell/forcing.hpp"
#include "lattiflow/detail/cell/grid.hpp"
#include "lattiflow/detail/cell/hrr.hpp"
#include "lattiflow/detail/cell/moments.hpp"
#include "lattiflow/detail/cell/streaming.hpp"

namespace lattiflow::detail {

// Links through the surface of a porous zone. The momentum flux of a cell of porosity eps holds
// eps p, so without more eps p would be continuous there and not the pressure p. The force
// p grad(eps) of the pressure on the solid part puts that right. With the two populations of a link
//
//   E_i = f*_i(x - c_i) + f*_-i(x) - 2 w_i - (their parts of the order u u / eps)
//         + 18 w_i nu c_i . (j(x) - j(x - c_i)) + 27/8 w_i h_i c_i . (F(x) - F(x - c_i))   (= 6 w_i p)
//   f_i(x) += E_i (eps(x) - eps(x - c_i)) / (eps(x) + eps(x - c_i))
//
// E_i = 3 w_i p (eps(x) + eps(x - c_i)) in a fluid at rest. The opposite link gets the same amount
// with the other sign: mass is conserved, and a uniform p at rest is an exact steady state. The exchange
// of the populations alone keeps sum f_i^2 / (w_i eps), so it is stable down to tau = 1/2; the
// density of the two cells in place of the populations is not.
// The terms with u u take the momentum flux out of E_i: p falls by rho u^2 (1 / eps^2 - 1) / 2 where
// the fluid enters the pores (Bernoulli). The term with nu takes the viscous stress out, which is
// continuous. The momentum j has a kink there, since the force F jumps, and the difference of j misses F / 8 of
// the shear stress: h_i = |c_i|^2 - 1 - (d - 1) / 3 gives that to the shear and nothing to the
// pressure. F: the drag, and eps times the given force and the buoyancy; without immersed bodies.
// (docs/methods.md §9)
template <class Real, class TableView>
KOKKOS_INLINE_FUNCTION Real porosity_of(const TableView& table, CellId id) {
  return id >= kFirstPorousId ? Real(table(id).porosity) : Real(1);
}
template <class Real>
struct PorousSide {  // a cell at a link: porosity, 1 / (rho eps), momentum, force
  Real eps, k, j[3], F[3];
};
// pop(i): f*_i of the cell, whose momentum is j + F / 2; G: given force. nu3 = 3 nu, lev = 2^-L.
template <class S, class Real, class TableView, class Pop>
KOKKOS_INLINE_FUNCTION PorousSide<Real> porous_side(const TableView& table, CellId id, Real nu3,
                                                    Real lev, const Real* G, const Pop& pop) {
  Real f[S::Q], rho, js[3];
  for (int i = 0; i < S::Q; ++i) f[i] = Real(pop(i));
  PorousSide<Real> s;
  density_momentum<S>(f, rho, js[0], js[1], js[2]);
  s.eps = porosity_of<Real>(table, id);
  for (int a = 0; a < 3; ++a) s.j[a] = js[a] - (a < S::dim ? Real(0.5) * s.eps * G[a] : Real(0));
  s.k = Real(1) / (rho * s.eps);
  Real g = 0;  // -drag / (2 j), at most 1/2: a dense medium stops the fluid within a step
  if (id >= kFirstPorousId) {
    const auto e = table(id);
    const Real speed = Kokkos::sqrt(s.j[0] * s.j[0] + s.j[1] * s.j[1] + s.j[2] * s.j[2]) / rho;
    g = Real(0.5) * s.eps * (nu3 / Real(3) * Real(e.inv_k) * lev * lev + Real(e.fe) * lev * speed);
    g = Kokkos::fmin(g, Real(0.5));
  }
  for (int a = 0; a < 3; ++a) {
    s.j[a] /= Real(1) - g;
    s.F[a] = Real(2) * (js[a] - s.j[a]);
  }
  return s;
}
// E_i, with f = f*_i(x - c_i) + f*_-i(x), a: the cell x, b: x - c_i.
template <class S, class Real>
KOKKOS_INLINE_FUNCTION Real porous_link(int i, Real f, const PorousSide<Real>& a, const PorousSide<Real>& b,
                                        Real nu3) {
  const Real c[3] = {Real(S::cx(i)), Real(S::cy(i)), Real(S::cz(i))};
  const auto along = [&](const Real(&v)[3]) { return c[0] * v[0] + c[1] * v[1] + c[2] * v[2]; };
  const auto flux = [&](const PorousSide<Real>& s) {
    const Real cj = along(s.j);
    return s.k * (Real(4.5) * cj * cj - Real(1.5) * (s.j[0] * s.j[0] + s.j[1] * s.j[1] + s.j[2] * s.j[2]));
  };
  const Real w = Real(S::w(i)), h = along(c) - Real(1) - Real(S::dim - 1) / Real(3);
  return f - Real(2) * w - w * (flux(a) + flux(b)) + Real(6) * w * nu3 * (along(a.j) - along(b.j)) +
         Real(3.375) * w * h * (along(a.F) - along(b.F));
}
template <class S, class Real, class TableView, class NbrId, class OwnF, class FAt, class Given>
KOKKOS_INLINE_FUNCTION void porous_surface(const TableView& table, const NbrId& nbr_id,
                                           const OwnF& own_f, CellId own, const FAt& f_at,
                                           const Given& given, Real nu3, Real lev, Real* f) {
  Real G[3];
  given(0, G);
  const auto a = porous_side<S, Real>(table, own, nu3, lev, G, own_f);
  for (int i = 1; i < S::Q; ++i) {
    const CellId id = nbr_id(i);
    if (id == own || is_boundary(id)) continue;
    given(i, G);
    const auto b = porous_side<S, Real>(table, id, nu3, lev, G, [&](int j) { return f_at(i, j); });
    f[i] += porous_link<S>(i, Real(f_at(i, i)) + Real(own_f(S::opp(i))), a, b, nu3) * (a.eps - b.eps) /
            (a.eps + b.eps);
  }
}
// The same as a function call, on a copy of f. Few cells need it, and inlined it makes the step of
// every other cell slower.
template <class S, class Real, class TableView, class NbrId, class OwnF, class Extra>
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
KOKKOS_FUNCTION void porous_surface_call(const TableView& table, const NbrId& nbr_id, const OwnF& own_f,
                                         CellId own, const Extra& extra, Real* f) {
  porous_surface<S, Real>(table, nbr_id, own_f, own, extra.f_at, extra.given, extra.nu3_level, extra.lev, f);
}
// The force of that pressure on the solid part of the zone `own` at one of its cells, per link i:
// add(i, k) gets the force k c_i, which acts at x - c_i / 2.
template <class S, class TableView, class NbrId, class OwnF, class FAt, class Given, class Add>
KOKKOS_INLINE_FUNCTION void porous_surface_force(const TableView& table, const NbrId& nbr_id,
                                                 const OwnF& own_f, CellId own, const FAt& f_at,
                                                 const Given& given, double nu3, double lev,
                                                 const Add& add) {
  double G[3];
  given(0, G);
  const auto a = porous_side<S, double>(table, own, nu3, lev, G, own_f);
  for (int i = 1; i < S::Q; ++i) {
    const CellId id = nbr_id(i);
    if (id == own || is_boundary(id)) continue;
    given(i, G);
    const auto b = porous_side<S, double>(table, id, nu3, lev, G, [&](int j) { return f_at(i, j); });
    add(i, 2 * porous_link<S>(i, double(f_at(i, i)) + double(own_f(S::opp(i))), a, b, nu3) * (1 - a.eps) /
               (a.eps + b.eps));
  }
}

template <class Extra>
inline constexpr bool has_porous = Extra::porous;
template <>
inline constexpr bool has_porous<NoBcExtra> = false;

// Steps 1 + 2: the pre-collision populations f of one fluid cell; own_id: its id.
template <class S, class Real, bool General, class TableView, class NbrId, class NbrF,
          class OwnF, class Links = NoLinks, class Ghost = NoGhost, class Extra = NoBcExtra>
KOKKOS_FORCEINLINE_FUNCTION void pull_cell(const TableView& table, const NbrId& nbr_id,
                                           const NbrF& nbr_f, const OwnF& own_f, Real* f,
                                           const Links& links = Links{},
                                           const Ghost& ghost = Ghost{},
                                           const Extra& extra = Extra{},
                                           [[maybe_unused]] CellId own_id = kFluid) {
  stream<S, Real, General>(nbr_id, nbr_f, f);
  if constexpr (General) {
    apply_boundaries<S, Real>(table, nbr_id, nbr_f, own_f, f, links, ghost, extra);
    if constexpr (has_porous<Extra>) {
      bool surface = false;
      LATTIFLOW_UNROLL
      for (int i = 1; i < S::Q; ++i) {
        const CellId id = nbr_id(i);
        surface = surface || (id != own_id && (id >= kFirstPorousId || own_id >= kFirstPorousId));
      }
      if (surface) {
        Real g[S::Q];  // a copy: the address of f itself would keep it out of the registers
        for (int i = 0; i < S::Q; ++i) g[i] = f[i];
        porous_surface_call<S, Real>(table, nbr_id, own_f, own_id, extra, g);
        LATTIFLOW_UNROLL
        for (int i = 0; i < S::Q; ++i) f[i] = g[i];
      }
    }
  }
}

// Steps 1 - 4 for one fluid cell, shared by the regular and the block-refined
// solver. The caller supplies the memory access:
//   nbr_id(i)  : cell id of the upstream neighbour x - c_i   (General only)
//   nbr_f(i)   : post-collision f*_i of that neighbour
//   own_f(i)   : this cell's own post-collision f*_i (boundary links)
//   store(i, v): write the new post-collision f*_i
//   ghost(i, v): write the new ghost value of an outflow link (boundary.hpp)
//   extra      : slip walls and inlet profiles (BcExtra, boundary.hpp)
// Force = false: walls, but no force and no porous zone.
// (fx, fy, fz): force at this cell (Force only). own_id: this cell's id
// (Force only); a porous zone id switches to the Guo-Zhao model, whose
// permeability is scaled to the level by lev = 2^-L (K_L = 4^L K_0 in level
// lattice units). sponge (a SpongeCell) with sig > 0: sponge layer with the
// target velocity ut (sponge_force in forcing.hpp). Returns rho and u (u includes the half force).
struct NoSponge {};
template <class Real>
struct SpongeCell {  // sponge layer at one cell: rate, drag_matrix (forcing.hpp), target velocity
  Real sig = 0;
  Real w[6] = {1, 1, 1, 0, 0, 0};
  Real ut[3] = {0, 0, 0};
};

template <class S, class Real, bool General, bool Force = General, class TableView, class NbrId,
          class NbrF, class OwnF, class Store, class Links = NoLinks, class Model = BgkOnly,
          class Ghost = NoGhost, class Extra = NoBcExtra, class Sponge = NoSponge>
KOKKOS_FORCEINLINE_FUNCTION void flow_cell(const TableView& table, const NbrId& nbr_id,
                                           const NbrF& nbr_f, const OwnF& own_f,
                                           const Store& store, Real omega, Real fx, Real fy,
                                           Real fz, CellId own_id, Real lev, Real& rho,
                                           Real& ux, Real& uy, Real& uz,
                                           const Links& links = Links{},
                                           const Model& model = Model{},
                                           const Ghost& ghost = Ghost{},
                                           const Extra& extra = Extra{},
                                           [[maybe_unused]] const Sponge& sponge = Sponge{}) {
  // 1 + 2. streaming and boundaries
  Real f[S::Q];
  pull_cell<S, Real, General>(table, nbr_id, nbr_f, own_f, f, links, ghost, extra, own_id);

  // 3. moments
  Real jx, jy, jz;
  density_momentum<S>(f, rho, jx, jy, jz);
  Real inv_eps = 1;  // 1 / porosity
  if constexpr (Force) {
    if (own_id >= kFirstPorousId) {  // porous zone: Darcy-Forchheimer drag
      const BcEntry<Real> e = table(own_id);
      const Real nu = (Real(1) / omega - Real(0.5)) / Real(3);
      const Real j[3] = {jx, jy, jz}, Fb[3] = {fx, fy, fz};
      Real u[3], F[3];
      if constexpr (std::is_same_v<Sponge, NoSponge>) {
        porous_flow(rho, j, Fb, e.porosity, nu * e.inv_k * lev * lev, e.fe * lev, u, F);
      } else {
        Real Fs[3] = {fx, fy, fz}, nuk = nu * e.inv_k * lev * lev;
        if (sponge.sig > Real(0))
          sponge_porous(sponge.sig, sponge.ut, rho, e.porosity, Fs, nuk);
        porous_flow(rho, j, Fs, e.porosity, nuk, e.fe * lev, u, F);
      }
      ux = u[0];
      uy = u[1];
      uz = u[2];
      fx = F[0];  // the collision uses the total force (drag included)
      fy = F[1];
      fz = F[2];
      inv_eps = Real(1) / e.porosity;
    } else {
      if constexpr (!std::is_same_v<Sponge, NoSponge>) {
        if (sponge.sig > Real(0))
          sponge_force(sponge.sig, sponge.w, sponge.ut, rho, jx, jy, jz, fx, fy, fz);
      }
      velocity(rho, jx, jy, jz, fx, fy, fz, ux, uy, uz);
    }
  } else {
    velocity(rho, jx, jy, jz, Real(0), Real(0), Real(0), ux, uy, uz);
  }

  // 4. collision: BGK, or TRT / MRT / LES (CollisionModel)
  if constexpr (std::is_same_v<Model, BgkOnly>) {
    LATTIFLOW_UNROLL
    for (int i = 0; i < S::Q; ++i)
      store(i, collide<S, Real, Force>(i, f[i], omega, rho, ux, uy, uz, fx, fy, fz, inv_eps));
  } else {
    model.template collide<S, Force>(f, omega, rho, ux, uy, uz, fx, fy, fz, inv_eps, store);
  }
}

}  // namespace lattiflow::detail

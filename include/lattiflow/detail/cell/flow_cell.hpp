// One time step of one fluid cell, shared by the uniform and the refined solver
// (docs/methods.md §4). The algorithm, in the order it runs:
//
//   1. streaming        f_i(x) = f*_i(x - c_i)              streaming.hpp
//   2. boundaries       links from boundary cells            boundary.hpp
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

// Steps 1 + 2: the pre-collision populations f of one fluid cell.
template <class S, class Real, bool General, class TableView, class NbrId, class NbrF,
          class OwnF, class Links = NoLinks, class Ghost = NoGhost, class Extra = NoBcExtra>
KOKKOS_FORCEINLINE_FUNCTION void pull_cell(const TableView& table, const NbrId& nbr_id,
                                           const NbrF& nbr_f, const OwnF& own_f, Real* f,
                                           const Links& links = Links{},
                                           const Ghost& ghost = Ghost{},
                                           const Extra& extra = Extra{}) {
  stream<S, Real, General>(nbr_id, nbr_f, f);
  if constexpr (General)
    apply_boundaries<S, Real>(table, nbr_id, nbr_f, own_f, f, links, ghost, extra);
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
  pull_cell<S, Real, General>(table, nbr_id, nbr_f, own_f, f, links, ghost, extra);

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

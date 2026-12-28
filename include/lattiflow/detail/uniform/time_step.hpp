// The time-step kernels of the uniform solver: flow_cell() (flow_cell.hpp) on every cell, then the scalars.
#pragma once

#include <Kokkos_Core.hpp>

#include <type_traits>

#include "lattiflow/detail/cell/flow_cell.hpp"
#include "lattiflow/detail/cell/step_cells.hpp"
#include "lattiflow/detail/formula/viscosity.hpp"

namespace lattiflow::detail {

// The time-step kernel of the regular (dense) solver: flow_cell() on every
// cell, then the scalars of that cell.
//   General = false : fully periodic, no force (fastest path)
//   General = true  : boundary cells and/or body force / buoyancy
//   Scalars = true  : also update the scalars (needs General)
//   Sources = true  : a sponge layer, a force per cell, scalar sources, a stress on a free-slip
//                     face and/or a porous zone (needs General).
//                     A separate instantiation, so that the kernels without
//                     them stay exactly as they were (same results bit for bit).
template <class S, class Real, class FView, class FlagView, class TableView, class ForcingT,
          class ScalarSetT, class LinkIdx, class LinkQ, bool General, bool Scalars,
          class Model = BgkOnly, bool Sources = false, class OwnIds = FlagView>
struct StreamCollide {
  static_assert(General || !Scalars);
  static_assert(General || !Sources);
  static constexpr bool kForce = General && !std::is_same_v<ForcingT, NoForcing>;
  using Layout = typename FView::array_layout;
  // Read-only input through the read-only data cache on GPUs.
  using FViewIn = Kokkos::View<const Real****, Layout, typename FView::device_type,
                               Kokkos::MemoryTraits<Kokkos::RandomAccess>>;
  FViewIn f_in;  // f* at time t
  FView f_out;   // f* at time t + 1
  FlagView flags;  // the neighbours' ids: a view, or FluidIds
  TableView table;
  ForcingT forcing;  // NoForcing: no force term
  ScalarSetT scalars;
  LinkIdx link_row;  // (x, y, z) -> row of link_q, or -1 (empty: no interpolated walls)
  LinkQ link_q;      // (row, i): wall fraction of link i, < 0 = plain bounce-back
  Real omega;
  int nx, ny, nz;
  Model model;  // BgkOnly (default collision), CollisionModel, EddyModel or ViscosityModel
  FView bc_u = {};  // (x, y, z, a): inlet profile velocities (set_boundary_profile), or empty
  OwnIds own_ids = {};  // the cell's own id; cells with a boundary id are left out (FluidIds: none)

  KOKKOS_FORCEINLINE_FUNCTION void operator()(const index_t idx) const {
    int x, y, z;
    cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
    [[maybe_unused]] Real fx = 0, fy = 0, fz = 0;
    std::conditional_t<Sources, SpongeCell<Real>, NoSponge> sponge;
    CellId own = kFluid;
    if constexpr (!std::is_same_v<OwnIds, FluidIds>) {
      own = own_ids(x, y, z);
      if (is_boundary(own)) return;  // boundary cells are not updated
    }
    if constexpr (kForce) {
      forcing.at(x, y, z, fx, fy, fz);
      if constexpr (Sources) {
        sponge.sig = forcing.template sigma<Real>(x, y, z);
        forcing.matrix(x, y, z, sponge.w);
        forcing.target(x, y, z, sponge.ut);
      }
    }

    const Real rate = cell_rate(model, omega, x, y, z);
    const Upstream<S> up(x, y, z, nx, ny, nz);  // up(i, xs, ys, zs): the cell x - c_i
    const int row = (General && link_row.data() != nullptr) ? link_row(x, y, z) : -1;
    const auto links = make_link_fns(
        [&](int k) { return row >= 0 ? double(link_q(row, k)) : -1.0; },
        [&](int k) {
          int xs, ys, zs;
          up(k, xs, ys, zs);
          return double(f_in(xs, ys, zs, k));
        },
        [&](int k) {
          int xs, ys, zs;
          up(k, xs, ys, zs);
          return !is_boundary(flags(xs, ys, zs));
        });
    const auto extra = make_bc_extra<Real, Sources, Sources && !std::is_same_v<FlagView, FluidIds>>(
        [&](int k, int j) {  // f*_j of x - c_k
          int xs, ys, zs;
          up(k, xs, ys, zs);
          return Real(f_in(xs, ys, zs, j));
        },
        [&](int i, Real* u) {  // profile velocity of x - c_i
          int xs, ys, zs;
          up(i, xs, ys, zs);
          for (int a = 0; a < 3; ++a) u[a] = a < S::dim ? Real(bc_u(xs, ys, zs, a)) : Real(0);
        },
        [&](int i, Real* F) {  // given force and buoyancy at x - c_i, from what this pass does not write
          for (int a = 0; a < 3; ++a) F[a] = 0;
          if constexpr (kForce) {
            int xs, ys, zs;
            up(i, xs, ys, zs);
            forcing.given(xs, ys, zs, F, [&](int s) {
              if constexpr (Scalars)
                return scalars.value_in(s, xs, ys, zs);
              else
                return Real(0);
            });
          }
        },
        Real(1) / rate - Real(0.5), Real(1) / omega - Real(0.5), Real(1));
    Real rho, ux, uy, uz;
    [[maybe_unused]] Real nu_t = 0;  // EddyModel: eddy viscosity; ViscosityModel: shear rate
    flow_cell<S, Real, General, kForce>(
        table,
        [&](int i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          return flags(xs, ys, zs);
        },
        [&](int i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          return Real(f_in(xs, ys, zs, i));
        },
        [&](int i) { return Real(f_in(x, y, z, i)); },
        [&](int i, Real v) { f_out(x, y, z, i) = v; }, rate, fx, fy, fz, own, Real(1), rho, ux,
        uy, uz, links, cell_collision(model, nu_t),
        [&](int i, Real v) {  // outflow ghost: only this cell writes (i, x - c_i)
          int xs, ys, zs;
          up(i, xs, ys, zs);
          f_out(xs, ys, zs, i) = v;
        },
        extra, sponge);
    keep_shear(model, nu_t, x, y, z);

    // 5. scalars, advected with the mass flux rho*u (including the half
    // force). Its divergence vanishes in steady flow (mass conservation), so
    // a uniform scalar stays exactly uniform; advecting with u instead would
    // add a spurious source C div(u) = O(Ma^2) in weakly compressible flow.
    // The source terms (ScalarSources) use the same flux.
    if constexpr (Scalars) {
      const Real jux = rho * ux, juy = rho * uy, juz = rho * uz;
      if constexpr (kIsEddy<Model>) scalars.keep(x, y, z, nu_t);
      constexpr bool kReact = std::decay_t<decltype(scalars)>::kReact;
      Real rates[kReact ? kMaxScalars : 1];  // of reactions that read several scalars
      if constexpr (kReact) {
        if (scalars.react.mixed)
          scalars.reaction_rates(x, y, z, nx, ny, nz, flags, table, jux, juy, juz, rates);
      }
      for (int s = 0; s < scalars.n; ++s) {
        const Real om = scalar_rate(model, s, scalars.omega[s], nu_t);
        if constexpr (Sources)
          scalars.update_source(s, x, y, z, nx, ny, nz, flags, table, jux, juy, juz, om, rates);
        else
          scalars.update(s, x, y, z, nx, ny, nz, flags, table, jux, juy, juz, om);
      }
    }
  }
};

// StreamCollide for the HRR collision (Model = HrrModel): the same steps
// plus the velocity gradient from the neighbours that HRR needs. A separate
// kernel, so that StreamCollide, and with it the GPU code of the other
// collisions, stays exactly as it was.
template <class S, class Real, class FView, class FlagView, class TableView, class ForcingT,
          class ScalarSetT, class LinkIdx, class LinkQ, bool General, bool Scalars,
          class Model, bool Sources = false, class OwnIds = FlagView>
struct HrrStreamCollide {
  static_assert(General || !Scalars);
  static_assert(General || !Sources);
  static constexpr bool kForce = General && !std::is_same_v<ForcingT, NoForcing>;
  using Layout = typename FView::array_layout;
  // Read-only input through the read-only data cache on GPUs.
  using FViewIn = Kokkos::View<const Real****, Layout, typename FView::device_type,
                               Kokkos::MemoryTraits<Kokkos::RandomAccess>>;
  FViewIn f_in;  // f* at time t
  FView f_out;   // f* at time t + 1
  FlagView flags;  // the neighbours' ids: a view, or FluidIds
  TableView table;
  ForcingT forcing;  // NoForcing: no force term
  ScalarSetT scalars;
  LinkIdx link_row;  // (x, y, z) -> row of link_q, or -1 (empty: no interpolated walls)
  LinkQ link_q;      // (row, i): wall fraction of link i, < 0 = plain bounce-back
  Real omega;
  int nx, ny, nz;
  Model model;  // HrrModel
  FView bc_u = {};  // inlet profile velocities, as in StreamCollide
  OwnIds own_ids = {};

  KOKKOS_FORCEINLINE_FUNCTION void operator()(const index_t idx) const {
    int x, y, z;
    cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
    [[maybe_unused]] Real fx = 0, fy = 0, fz = 0;
    std::conditional_t<Sources, SpongeCell<Real>, NoSponge> sponge;
    CellId own = kFluid;
    if constexpr (!std::is_same_v<OwnIds, FluidIds>) {
      own = own_ids(x, y, z);
      if (is_boundary(own)) return;  // boundary cells are not updated
    }
    if constexpr (kForce) {
      forcing.at(x, y, z, fx, fy, fz);
      if constexpr (Sources) {
        sponge.sig = forcing.template sigma<Real>(x, y, z);
        forcing.matrix(x, y, z, sponge.w);
        forcing.target(x, y, z, sponge.ut);
      }
    }

    const Upstream<S> up(x, y, z, nx, ny, nz);  // up(i, xs, ys, zs): the cell x - c_i
    const int row = (General && link_row.data() != nullptr) ? link_row(x, y, z) : -1;
    const auto links = make_link_fns(
        [&](int k) { return row >= 0 ? double(link_q(row, k)) : -1.0; },
        [&](int k) {
          int xs, ys, zs;
          up(k, xs, ys, zs);
          return double(f_in(xs, ys, zs, k));
        },
        [&](int k) {
          int xs, ys, zs;
          up(k, xs, ys, zs);
          return !is_boundary(flags(xs, ys, zs));
        });
    Real rho, ux, uy, uz;
    // Strain rate from the neighbours' velocities at time t, read from their
    // post-collision populations (hrr.hpp).
    const auto vel = [&](const int* o, Real* u) {
      const int xs = wrap(wrap(x + o[0], nx), nx), ys = wrap(wrap(y + o[1], ny), ny);
      const int zs = S::dim == 3 ? wrap(wrap(z + o[2], nz), nz) : 0;
      Real Fx = 0, Fy = 0, Fz = 0;
      [[maybe_unused]] Real sg = 0, ug[3] = {0, 0, 0}, wg[6] = {1, 1, 1, 0, 0, 0};
      if constexpr (General) {
        if (is_boundary(flags(xs, ys, zs))) return false;
        // The stored C of the buoyancy force is written in this pass
        // (scalars.update below): reading a neighbour's would be a data race.
        // Its C comes from the scalar's input populations instead.
        if constexpr (Scalars)
          forcing.at(xs, ys, zs, Fx, Fy, Fz,
                     [&](int s) { return scalars.value_in(s, xs, ys, zs); });
        else if constexpr (kForce)
          forcing.at(xs, ys, zs, Fx, Fy, Fz);
        if constexpr (Sources) {
          sg = forcing.template sigma<Real>(xs, ys, zs);
          forcing.matrix(xs, ys, zs, wg);
          forcing.target(xs, ys, zs, ug);
        }
      }
      if constexpr (Sources)
        post_collision_velocity<S, Real>([&](int i) { return Real(f_in(xs, ys, zs, i)); }, Fx,
                                         Fy, Fz, u, sg, wg, ug);
      else
        post_collision_velocity<S, Real>([&](int i) { return Real(f_in(xs, ys, zs, i)); }, Fx,
                                         Fy, Fz, u);
      return true;
    };
    Real g[3][3];
    velocity_gradient<S::dim, Real>(vel, g);
    const auto extra = make_bc_extra<Real, Sources, Sources && !std::is_same_v<FlagView, FluidIds>>(
        [&](int k, int j) {  // f*_j of x - c_k
          int xs, ys, zs;
          up(k, xs, ys, zs);
          return Real(f_in(xs, ys, zs, j));
        },
        [&](int i, Real* u) {  // profile velocity of x - c_i
          int xs, ys, zs;
          up(i, xs, ys, zs);
          for (int a = 0; a < 3; ++a) u[a] = a < S::dim ? Real(bc_u(xs, ys, zs, a)) : Real(0);
        },
        [&](int i, Real* F) {  // given force and buoyancy at x - c_i, from what this pass does not write
          for (int a = 0; a < 3; ++a) F[a] = 0;
          if constexpr (kForce) {
            int xs, ys, zs;
            up(i, xs, ys, zs);
            forcing.given(xs, ys, zs, F, [&](int s) {
              if constexpr (Scalars)
                return scalars.value_in(s, xs, ys, zs);
              else
                return Real(0);
            });
          }
        },
        Real(1) / omega - Real(0.5), Real(1) / omega - Real(0.5), Real(1));
    flow_cell<S, Real, General, kForce>(
        table,
        [&](int i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          return flags(xs, ys, zs);
        },
        [&](int i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          return Real(f_in(xs, ys, zs, i));
        },
        [&](int i) { return Real(f_in(x, y, z, i)); },
        [&](int i, Real v) { f_out(x, y, z, i) = v; }, omega, fx, fy, fz, own, Real(1), rho, ux,
        uy, uz, links, model.at(g),
        [&](int i, Real v) {  // outflow ghost: only this cell writes (i, x - c_i)
          int xs, ys, zs;
          up(i, xs, ys, zs);
          f_out(xs, ys, zs, i) = v;
        },
        extra, sponge);

    // 5. scalars, advected with the mass flux rho*u (including the half
    // force). Its divergence vanishes in steady flow (mass conservation), so
    // a uniform scalar stays exactly uniform; advecting with u instead would
    // add a spurious source C div(u) = O(Ma^2) in weakly compressible flow.
    // The source terms (ScalarSources) use the same flux.
    if constexpr (Scalars) {
      const Real jux = rho * ux, juy = rho * uy, juz = rho * uz;
      constexpr bool kReact = std::decay_t<decltype(scalars)>::kReact;
      Real rates[kReact ? kMaxScalars : 1];  // of reactions that read several scalars
      if constexpr (kReact) {
        if (scalars.react.mixed)
          scalars.reaction_rates(x, y, z, nx, ny, nz, flags, table, jux, juy, juz, rates);
      }
      for (int s = 0; s < scalars.n; ++s) {
        if constexpr (Sources)
          scalars.update_source(s, x, y, z, nx, ny, nz, flags, table, jux, juy, juz, scalars.omega[s],
                                rates);
        else
          scalars.update(s, x, y, z, nx, ny, nz, flags, table, jux, juy, juz, scalars.omega[s]);
      }
    }
  }
};

}  // namespace lattiflow::detail

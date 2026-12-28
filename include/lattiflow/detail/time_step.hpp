// One time step of one fluid cell, and the kernel that runs it on every cell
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

#include "lattiflow/detail/boundary.hpp"
#include "lattiflow/detail/boundary_table.hpp"
#include "lattiflow/detail/collision.hpp"
#include "lattiflow/detail/eddy_diffusivity.hpp"
#include "lattiflow/detail/forcing.hpp"
#include "lattiflow/detail/grid.hpp"
#include "lattiflow/detail/hrr.hpp"
#include "lattiflow/detail/moments.hpp"
#include "lattiflow/detail/streaming.hpp"
#include "lattiflow/detail/viscosity.hpp"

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

// Cell ids where no cell is a boundary cell: with them the compiler leaves out all that belongs
// to boundaries, which takes most of the time of a step on a CPU.
struct FluidIds {
  template <class... Index>
  KOKKOS_FORCEINLINE_FUNCTION CellId operator()(Index...) const {
    return kFluid;
  }
};

// A kernel on the cells of a list instead of all cells.
template <class Kernel, class List>
struct OnCells {
  Kernel kernel;
  List cells;
  KOKKOS_FUNCTION void operator()(const index_t k) const { kernel(cells(k)); }
};

// Exec runs on a CPU, not on a GPU.
template <class Exec>
inline constexpr bool kOnCpu =
    Kokkos::SpaceAccessibility<Kokkos::HostSpace, typename Exec::memory_space>::accessible;

// One pass of a time-step kernel over all cells. make(general, force, ids, own_ids) gives the
// kernel; general, force: std::true_type or std::false_type, its switch General and whether it
// has the force term; ids: those of the neighbours; own_ids: those of the cells themselves.
// On a CPU with boundary cells in the grid two kernels run: a short one for the cells without a
// boundary cell around them (inner: the ids with all other cells marked as boundary cells), and
// the full one for the cells of the list `near`. If MayBePlain, the short one is that of a
// periodic flow when there is no force. On a GPU the full kernel steps all cells, if MayBePlain
// without the force term when there is no force: the boundary rules cost little there, and the
// cells of a list are not next to each other in memory.
template <class Exec, bool General, bool MayBePlain, class Make, class Ids, class List>
void step_cells(const std::string& name, index_t cells, const Make& make, const Ids& ids,
                const Ids& inner, const List& near, bool boundaries, bool force) {
  using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>;
  const Range all(0, cells);
  if constexpr (!General) {
    Kokkos::parallel_for(name, all, make(std::false_type{}, std::false_type{}, FluidIds{}, FluidIds{}));
  } else if constexpr (!kOnCpu<Exec>) {
    if constexpr (MayBePlain) {
      if (!force) {
        Kokkos::parallel_for(name, all, make(std::true_type{}, std::false_type{}, ids, ids));
        return;
      }
    }
    Kokkos::parallel_for(name, all, make(std::true_type{}, std::true_type{}, ids, ids));
  } else if (!boundaries) {
    Kokkos::parallel_for(name, all, make(std::true_type{}, std::true_type{}, FluidIds{}, ids));
  } else {
    bool plain = false;
    if constexpr (MayBePlain) {
      plain = !force;
      if (plain)
        Kokkos::parallel_for(name, all, make(std::false_type{}, std::false_type{}, FluidIds{}, inner));
    }
    if (!plain)
      Kokkos::parallel_for(name, all, make(std::true_type{}, std::true_type{}, FluidIds{}, inner));
    const auto kernel = make(std::true_type{}, std::true_type{}, ids, ids);
    using Near = OnCells<std::decay_t<decltype(kernel)>, List>;
    Kokkos::parallel_for(name + "_near", Range(0, index_t(near.extent(0))), Near{kernel, near});
  }
}

// The cells for which near(idx) is true, as a list for step_cells().
template <class Exec, class List, class Near>
List list_cells(const char* name, index_t cells, const Near& near) {
  const Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>> all(0, cells);
  index_t count = 0;
  Kokkos::parallel_reduce(
      name, all, KOKKOS_LAMBDA(const index_t idx, index_t& n) { n += near(idx) ? 1 : 0; }, count);
  List list(name, count);
  Kokkos::parallel_scan(
      name, all, KOKKOS_LAMBDA(const index_t idx, index_t& n, const bool final) {
        if (!near(idx)) return;
        if (final) list(n) = idx;
        ++n;
      });
  return list;
}

// The time-step kernel of the regular (dense) solver: flow_cell() on every
// cell, then the scalars of that cell.
//   General = false : fully periodic, no force (fastest path)
//   General = true  : boundary cells and/or body force / buoyancy
//   Scalars = true  : also update the scalars (needs General)
//   Sources = true  : a sponge layer, a force per cell, scalar sources and/or a stress on a
//                     free-slip face (needs General).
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
    const auto extra = make_bc_extra<Real, Sources>(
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
        Real(1) / rate - Real(0.5), Real(1));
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
    const auto extra = make_bc_extra<Real, Sources>(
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
        Real(1) / omega - Real(0.5), Real(1));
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

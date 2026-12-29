// One time step of one level of the refined solver, inner part
// (docs/algorithms/refined_step.md): the BlockStreamCollide kernel runs the
// regular solver's flow_cell() (flow_cell.hpp) on every interior cell of
// every block of a level, then the scalars of that cell. Only the memory
// access differs from the regular solver (read_up instead of a periodic
// wrap). The level loop around it (halo fill, store moments, finer levels)
// is RefinedKokkosSolver::step_level() in refined_impl.hpp.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/hrr.hpp"
#include "lattiflow/detail/refined/refined_ibm.hpp"
#include "lattiflow/detail/refined/refined_links.hpp"
#include "lattiflow/detail/refined/refined_moments.hpp"
#include "lattiflow/detail/refined/refined_weno.hpp"
#include "lattiflow/detail/cell/flow_cell.hpp"
#include "lattiflow/detail/cell/step_cells.hpp"
#include "lattiflow/detail/formula/viscosity.hpp"

namespace lattiflow::detail {

// The scalars of one level, updated inside the flow kernel (one launch per
// step for every field, like the regular solver).
template <class Real, class FView, class CView>
struct BlockScalars {
  using FViewIn = Kokkos::View<const Real***, Kokkos::LayoutLeft, typename FView::device_type,
                               Kokkos::MemoryTraits<Kokkos::RandomAccess>>;
  int n = 0;
  FViewIn h_in[kMaxScalars];
  FView h_out[kMaxScalars];
  CView c[kMaxScalars];  // (cell, block): C per cell, for buoyancy
  int n_buoyant = 0;
  Real omega[kMaxScalars] = {};
  Real ref[kMaxScalars] = {};  // reference value (scalar_feq())
  Buoyancy<Real> buoy;   // this level's force: buoy.f0 / b already times 2^-L
};

// Stream + collide the interior cells of every block of one level, flow and
// scalars.
// Src = BlockSources: a sponge layer and/or scalar source terms (needs
// General). A separate instantiation, like StreamCollide with Sources, so
// that the kernels without them stay exactly as they were.
template <class S, class Real, class FView, class FlagView, class TableView, class NbrView,
          class ScalarsT, int B, bool General, bool Scalars, class Model = BgkOnly,
          class Src = NoBlockSources, class OwnIds = FlagView>
struct BlockStreamCollide {
  static constexpr bool kSources = !std::is_same_v<Src, NoBlockSources>;
  static_assert(General || !Scalars);
  static_assert(General || !kSources);
  using Shape = BlockShape<S::dim, B, Real>;
  using SS = ScalarLattice<S>;
  using FViewIn = Kokkos::View<const Real***, Kokkos::LayoutLeft, typename FView::device_type,
                               Kokkos::MemoryTraits<Kokkos::RandomAccess>>;
  FViewIn g_in;
  FView g_out;
  FlagView flags;  // the neighbours' ids: a view whose halo cells hold those of the next block, or FluidIds
  TableView table;
  NbrView nbr;
  ScalarsT sc;
  Real omega, fx, fy, fz;  // uniform force of this level (without buoyancy)
  Real lev;                // 2^-L, scales the porous zones' permeability and slip lengths
  Model model = {};        // BgkOnly (default), CollisionModel (TRT / MRT / LES) or HrrModel
  // Immersed bodies on this level: their force field (refined_ibm.hpp), off by default.
  RefinedIbmField<Real, typename FView::device_type> ib = {};
  FView bc_u = {};  // (padded cell, a, block): inlet profile velocities, or empty
  Src src = {};     // this level's sponge and scalar sources (refined_moments.hpp)
  // Wall fractions of interpolated bounce-back (refined_links.hpp), or empty.
  BlockLinks<typename FView::device_type> links = {};
  OwnIds own_ids = {};  // the cell's own id; cells with a boundary id are left out (FluidIds: none)
  CellValues<Real, typename FView::device_type> jump = {};  // Src::planes: the surfaces of porous zones, or empty

  // Velocity at time t of the cell at offset o (one axis, up to 2 cells) from
  // cell (x, y, z) of block b, from its post-collision populations, for the
  // strain rate of the HRR collision (hrr.hpp); false if it is not fluid or not
  // stored. A neighbour block of this level is read in place. Across a level
  // interface the halo cell holds the f* of this level at time t (HaloFill has
  // run before this kernel); the halo is one cell wide. Not force-inlined: it is
  // called several times per cell, and the GPU compiler needs hours otherwise.
  KOKKOS_FUNCTION bool velocity_at(int x, int y, int z, int b, const int* o,
                                               Real* u) const {
    int c[3] = {x + o[0], y + o[1], z + o[2]}, d[3] = {0, 0, 0};
    bool halo = false;
    for (int a = 0; a < S::dim; ++a) d[a] = c[a] < 0 ? -1 : (c[a] >= B ? 1 : 0);
    if (d[0] != 0 || d[1] != 0 || d[2] != 0) {
      const int nb = nbr((d[0] + 1) + 3 * (d[1] + 1) + 9 * (d[2] + 1), b);
      halo = nb < 0;
      if (!halo) {
        b = nb;
        for (int a = 0; a < 3; ++a) c[a] -= d[a] * B;
      }
    }
    if (halo)
      for (int a = 0; a < S::dim; ++a)
        if (c[a] < -1 || c[a] > B) return false;
    const int p = Shape::index(c[0], c[1], c[2]);
    Real Fx = fx, Fy = fy, Fz = fz;
    if constexpr (General) {
      if (is_boundary(flags(p, b))) return false;
      if constexpr (Scalars) {
        // The stored C of the buoyancy force is written in this pass; a
        // neighbour's C comes from the scalar's input populations instead
        // (as in HrrStreamCollide, time_step.hpp).
        if (sc.n_buoyant > 0) {
          Fx = sc.buoy.f0[0];
          Fy = sc.buoy.f0[1];
          Fz = sc.buoy.f0[2];
          for (int s = 0; s < sc.n_buoyant; ++s) {
            if (sc.h_in[s].data() == nullptr) continue;  // finite volumes (refined_weno.hpp)
            Real cs = 0;
            for (int i = 0; i < SS::Q; ++i) cs += Real(sc.h_in[s](p, i, b));
            Fx += sc.buoy.b[s][0] * cs;
            Fy += sc.buoy.b[s][1] * cs;
            Fz += sc.buoy.b[s][2] * cs;
          }
        }
      }
      if constexpr (kSources) src.sponge.add_field(p, b, 0, Fx, Fy, Fz);
      ib.add(p, b, Fx, Fy, Fz);
    }
    const auto pop = [&](int i) { return Real(g_in(p, i, b)); };
    if constexpr (kSources) {
      const SpongeCell<Real> sp = src.cell(p, b);
      const CellId id = flags(p, b);
      const bool porous = id >= kFirstPorousId;
      const auto e = porous ? table(id) : BcEntry<Real>{};
      post_collision_velocity<S, Real>(pop, Fx, Fy, Fz, u, sp.sig, sp.w, sp.ut, porous, e.porosity,
                                       (Real(1) / omega - Real(0.5)) / Real(3) * e.inv_k * lev * lev, e.fe * lev);
    } else {
      post_collision_velocity<S, Real>(pop, Fx, Fy, Fz, u);
    }
    return true;
  }
  // The collision of this cell: the model itself, or HRR with the cell's
  // velocity gradient; EddyModel also sets nu_t.
  KOKKOS_FORCEINLINE_FUNCTION auto cell_model(int x, int y, int z, int b, Real& nu_t) const {
    if constexpr (kIsHrr<Model>) {
      Real g[3][3];
      velocity_gradient<S::dim, Real>(
          [&](const int* o, Real* u) { return velocity_at(x, y, z, b, o, u); }, g);
      return model.at(g);
    } else {
      return cell_collision(model, nu_t);
    }
  }

  // The scalars of a cell with reactions (Src::kReact): a rate may read them all, so their sums come first.
  KOKKOS_FORCEINLINE_FUNCTION void react(int p, int b, int x, int y, int z, Real jx, Real jy, Real jz,
                                         Real nu_t) const {
    Real k[kMaxScalars][SS::Q], m[kMaxScalars], rates[kMaxScalars];
    for (int s = 0; s < sc.n; ++s)
      m[s] = pull_scalar<SS, B, Real>(sc.h_in[s], flags, table, nbr, s, x, y, z, b, k[s]);
    src.react.rates(sc.n, src.scalar, p, b, jx, jy, jz, m, rates);
    for (int s = 0; s < sc.n; ++s) {
      Real c = m[s], Q = 0;
      if (src.scalar.on[s]) src.react.solve(src.scalar, s, p, b, jx, jy, jz, m[s], rates[s], c, Q);
      sc.c[s](p, b) = c;
      const Real om = scalar_rate(model, s, sc.omega[s], nu_t), half = Real(1) - Real(0.5) * om;
      LATTIFLOW_UNROLL
      for (int i = 0; i < SS::Q; ++i)
        sc.h_out[s](p, i, b) = k[s][i] - om * (k[s][i] - scalar_feq<SS>(i, c, jx, jy, jz, sc.ref[s])) +
                               half * scalar_feq<SS>(i, Q, jx, jy, jz);
    }
  }

  KOKKOS_FORCEINLINE_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Shape::interior;
    int x, y, z;
    Shape::coords(idx - b * Shape::interior, x, y, z);
    const int p = Shape::index(x, y, z);
    CellId own = kFluid;
    if constexpr (!std::is_same_v<OwnIds, FluidIds>) {
      own = own_ids(p, b);
      if (is_boundary(own)) return;
    }
    // The force on this cell: every per-cell force term is added here.
    Real Fx = fx, Fy = fy, Fz = fz;
    if constexpr (Scalars) {  // buoyancy from the previous step's C
      if (sc.n_buoyant > 0) {
        Fx = sc.buoy.f0[0];
        Fy = sc.buoy.f0[1];
        Fz = sc.buoy.f0[2];
        for (int s = 0; s < sc.n_buoyant; ++s) {
          const Real c = sc.c[s](p, b);
          Fx += sc.buoy.b[s][0] * c;
          Fy += sc.buoy.b[s][1] * c;
          Fz += sc.buoy.b[s][2] * c;
        }
      }
    }
    ib.add(p, b, Fx, Fy, Fz);  // immersed bodies (IBM force field of this level)
    std::conditional_t<kSources, SpongeCell<Real>, NoSponge> sponge;
    if constexpr (kSources) {
      src.sponge.add_field(p, b, 0, Fx, Fy, Fz);  // given force per cell
      sponge = src.cell(p, b);
    }
    const Real rate = cell_rate(model, omega, p, b, 0);
    const auto extra = make_bc_extra<Real, Src::planes, Src::planes && !std::is_same_v<FlagView, FluidIds>>(
        [&](int k, int j) { return Real(read_at<S, B, Real>(g_in, nbr, x, y, z, b, k, j)); },
        [&](int i, Real* u) {
          const int q = p + Shape::up(S::cx(i), S::cy(i), S::cz(i));
          for (int a = 0; a < 3; ++a) u[a] = a < S::dim ? Real(bc_u(q, a, b)) : Real(0);
        },
        [&](Real* f) { jump.template add_to<S>(p + index_t(b) * Shape::cells, f); }, Real(1) / rate - Real(0.5),
        lev);
    const int row = General ? links.at(p, b) : -1;
    const auto link_fns = make_link_fns(
        [&](int k) { return links.frac(row, k); },
        [&](int k) { return double(read_up<S, B, Real>(g_in, nbr, x, y, z, b, k)); },
        [&](int k) { return !is_boundary(flags(p + Shape::up(S::cx(k), S::cy(k), S::cz(k)), b)); });
    Real rho, ux, uy, uz;
    [[maybe_unused]] Real nu_t = 0;
    flow_cell<S, Real, General>(
        table, [&](int i) { return flags(p + Shape::up(S::cx(i), S::cy(i), S::cz(i)), b); },
        [&](int i) { return Real(read_up<S, B, Real>(g_in, nbr, x, y, z, b, i)); },
        [&](int i) { return Real(g_in(p, i, b)); }, [&](int i, Real v) { g_out(p, i, b) = v; },
        rate, Fx, Fy, Fz, own, lev, rho, ux, uy, uz, link_fns, cell_model(x, y, z, b, nu_t),
        [&](int i, Real v) { write_up<S, B, Real>(g_out, nbr, x, y, z, b, i, v); },  // outflow ghost
        extra, sponge);
    keep_shear(model, nu_t, p, b, 0);
    if constexpr (Scalars) {
      // Advected with the mass flux rho*u (see ScalarSet in scalar.hpp).
      const Real jx = rho * ux, jy = rho * uy, jz = rho * uz;
      if constexpr (kIsEddy<Model>) sc.keep(FvShape<S::dim, B>::index(x, y, z), 0, b, nu_t);
      if constexpr (Src::kReact) {
        react(p, b, x, y, z, jx, jy, jz, nu_t);
        return;
      }
      for (int s = 0; s < sc.n; ++s) {
        if (sc.h_in[s].data() == nullptr) continue;  // finite volumes (refined_weno.hpp)
        Real k[SS::Q];
        const Real c = pull_scalar<SS, B, Real>(sc.h_in[s], flags, table, nbr, s, x, y, z, b, k);
        if constexpr (kSources) {
          if (src.scalar.on[s]) {  // source term: C = sum_i h_i + Q/2 (ScalarSet::update_source)
            Real cv, Q;
            src.scalar.solve(s, p, b, 0, jx, jy, jz, c, cv, Q);
            sc.c[s](p, b) = cv;
            const Real oms = scalar_rate(model, s, sc.omega[s], nu_t), half = Real(1) - Real(0.5) * oms;
            LATTIFLOW_UNROLL
            for (int i = 0; i < SS::Q; ++i)
              sc.h_out[s](p, i, b) = k[i] - oms * (k[i] - scalar_feq<SS>(i, cv, jx, jy, jz, sc.ref[s])) +
                                     half * scalar_feq<SS>(i, Q, jx, jy, jz);
            continue;
          }
        }
        sc.c[s](p, b) = c;  // for buoyancy next step (and when made buoyant later)
        const Real om = scalar_rate(model, s, sc.omega[s], nu_t);
        LATTIFLOW_UNROLL
        for (int i = 0; i < SS::Q; ++i)
          sc.h_out[s](p, i, b) = k[i] + om * (scalar_feq<SS>(i, c, jx, jy, jz, sc.ref[s]) - k[i]);
      }
    }
  }
};

// The shear rate sqrt(2 S_ab S_ab) of the velocity field, for the first step of a viscosity that reads it: a
// new state is an equilibrium and holds no stress. step: BlockStreamCollide of the level, its halo filled.
template <class S, class Real, int B, class Step, class CView>
struct StartShear {
  using Shape = BlockShape<S::dim, B, Real>;
  Step step;
  CView shear;
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Shape::interior;
    int x, y, z;
    Shape::coords(idx - index_t(b) * Shape::interior, x, y, z);
    const int p = Shape::index(x, y, z);
    if (is_boundary(step.own_ids(p, b))) return;
    Real g[3][3], s = 0;
    velocity_gradient<S::dim, Real>([&](const int* o, Real* u) { return step.velocity_at(x, y, z, b, o, u); }, g);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) s += Real(0.5) * (g[i][j] + g[j][i]) * (g[i][j] + g[j][i]);
    shear(p, b) = Kokkos::sqrt(s);
  }
};

// The level interfaces with a given force per cell (set_body_force_field):
// StoreMoments and HaloFill know a uniform force f0 plus buoyancy, so each
// cell runs them with the force of that cell added to f0. A record is read
// with the force of the halo cell it is interpolated to; the difference to the
// force of the record's own cells is a linear interpolation error (second
// order) for a smooth force and zero for a uniform one.
template <class Real, class Store>
struct StoreMomentsForce {
  Store st;
  KOKKOS_FUNCTION void operator()(const int k) const {
    Store s = st;
    Real* f = s.sc.buoy.f0;  // in units of this level
    st.src.sponge.add_field(st.cells(k, 0), st.cells(k, 1), 0, f[0], f[1], f[2]);
    s(k);
  }
};
template <class Real, class Fill>
struct HaloFillForce {
  Fill fill;
  KOKKOS_FUNCTION void operator()(const int k) const {
    Fill h = fill;
    const auto& e = fill.entries(k);
    Real f[3] = {0, 0, 0};
    fill.src.sponge.add_field(e.dst_cell, e.dst_block, 0, f[0], f[1], f[2]);
    for (int a = 0; a < 3; ++a) h.buoy.f0[a] += f[a] / fill.lev;  // in level-0 units
    h(k);
  }
};

}  // namespace lattiflow::detail

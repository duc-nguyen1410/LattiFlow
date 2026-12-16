// One time step of one level of the refined solver, inner part
// (docs/algorithms/refined_step.md): the BlockStreamCollide kernel runs the
// regular solver's flow_cell() (time_step.hpp) on every interior cell of
// every block of a level, then the scalars of that cell. Only the memory
// access differs from the regular solver (read_up instead of a periodic
// wrap). The level loop around it (halo fill, store moments, finer levels)
// is RefinedKokkosSolver::step_level() in refined_impl.hpp.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/refined_ibm.hpp"
#include "lattiflow/detail/refined_links.hpp"
#include "lattiflow/detail/refined_moments.hpp"
#include "lattiflow/detail/time_step.hpp"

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
  Buoyancy<Real> buoy;   // this level's force: buoy.f0 / b already times 2^-L
};

// Stream + collide the interior cells of every block of one level, flow and
// scalars.
// Src = BlockSources: a sponge layer and/or scalar source terms (needs
// General). A separate instantiation, like StreamCollide with Sources, so
// that the kernels without them stay exactly as they were.
template <class S, class Real, class FView, class FlagView, class TableView, class NbrView,
          class ScalarsT, int B, bool General, bool Scalars, class Model = BgkOnly,
          class Src = NoBlockSources>
struct BlockStreamCollide {
  static constexpr bool kSources = !std::is_same_v<Src, NoBlockSources>;
  static_assert(General || !Scalars);
  static_assert(General || !kSources);
  using Shape = BlockShape<S::dim, B>;
  using SS = ScalarLattice<S>;
  using FViewIn = Kokkos::View<const Real***, Kokkos::LayoutLeft, typename FView::device_type,
                               Kokkos::MemoryTraits<Kokkos::RandomAccess>>;
  FViewIn g_in;
  FView g_out;
  FlagView flags;  // halo cells hold the neighbours' ids
  TableView table;
  NbrView nbr;
  ScalarsT sc;
  Real omega, fx, fy, fz;  // uniform force of this level (without buoyancy)
  Real lev;                // 2^-L, scales the porous zones' permeability and slip lengths
  Model model = {};        // BgkOnly (default) or CollisionModel: TRT / MRT / LES
  // Immersed bodies on this level: their force field (refined_ibm.hpp), off by default.
  RefinedIbmField<Real, typename FView::device_type> ib = {};
  FView bc_u = {};  // (padded cell, a, block): inlet profile velocities, or empty
  Src src = {};     // this level's sponge and scalar sources (refined_moments.hpp)
  // Wall fractions of interpolated bounce-back (refined_links.hpp), or empty.
  BlockLinks<typename FView::device_type> links = {};

  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Shape::interior;
    int x, y, z;
    Shape::coords(idx - b * Shape::interior, x, y, z);
    const int p = Shape::index(x, y, z);
    CellId own = kFluid;
    if constexpr (General) {
      own = flags(p, b);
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
    const auto extra = make_bc_extra<Real>(
        [&](int k, int j) { return Real(read_at<S, B>(g_in, nbr, x, y, z, b, k, j)); },
        [&](int i, Real* u) {
          const int q = p + Shape::up(S::cx(i), S::cy(i), S::cz(i));
          for (int a = 0; a < 3; ++a) u[a] = a < S::dim ? Real(bc_u(q, a, b)) : Real(0);
        },
        Real(1) / omega - Real(0.5), lev);
    const int row = General ? links.at(p, b) : -1;
    const auto link_fns = make_link_fns(
        [&](int k) { return links.frac(row, k); },
        [&](int k) { return double(read_up<S, B>(g_in, nbr, x, y, z, b, k)); },
        [&](int k) { return !is_boundary(flags(p + Shape::up(S::cx(k), S::cy(k), S::cz(k)), b)); });
    Real rho, ux, uy, uz;
    flow_cell<S, Real, General>(
        table, [&](int i) { return flags(p + Shape::up(S::cx(i), S::cy(i), S::cz(i)), b); },
        [&](int i) { return Real(read_up<S, B>(g_in, nbr, x, y, z, b, i)); },
        [&](int i) { return Real(g_in(p, i, b)); }, [&](int i, Real v) { g_out(p, i, b) = v; },
        omega, Fx, Fy, Fz, own, lev, rho, ux, uy, uz, link_fns, model,
        [&](int i, Real v) { write_up<S, B>(g_out, nbr, x, y, z, b, i, v); },  // outflow ghost
        extra, sponge);
    if constexpr (Scalars) {
      // Advected with the mass flux rho*u (see ScalarSet in scalar.hpp).
      const Real jx = rho * ux, jy = rho * uy, jz = rho * uz;
      for (int s = 0; s < sc.n; ++s) {
        Real k[SS::Q];
        const Real c = pull_scalar<SS, B, Real>(sc.h_in[s], flags, table, nbr, s, x, y, z, b, k);
        if constexpr (kSources) {
          if (src.scalar.on[s]) {  // source term: C = sum_i h_i + Q/2 (ScalarSet::update_source)
            Real cv, Q;
            src.scalar.solve(s, p, b, 0, jx, jy, jz, c, cv, Q);
            sc.c[s](p, b) = cv;
            const Real oms = sc.omega[s], half = Real(1) - Real(0.5) * oms;
            LATTIFLOW_UNROLL
            for (int i = 0; i < SS::Q; ++i)
              sc.h_out[s](p, i, b) = k[i] - oms * (k[i] - scalar_feq<SS>(i, cv, jx, jy, jz)) +
                                     half * scalar_feq<SS>(i, Q, jx, jy, jz);
            continue;
          }
        }
        sc.c[s](p, b) = c;  // for buoyancy next step (and when made buoyant later)
        const Real om = sc.omega[s];
        LATTIFLOW_UNROLL
        for (int i = 0; i < SS::Q; ++i)
          sc.h_out[s](p, i, b) = k[i] + om * (scalar_feq<SS>(i, c, jx, jy, jz) - k[i]);
      }
    }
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

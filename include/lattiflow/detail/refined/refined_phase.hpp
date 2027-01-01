// Two immiscible fluids on a refined grid (docs/algorithms/refined_phase.md). The model is that
// of the regular solver (phase_field.hpp): populations h carry the phase phi (0 light, 1 heavy),
// populations g the pressure p* = 3 p / rho and the velocity.
//
// The finest level holds the interface, some cells away from its edge. Every block of a coarser
// level holds one fluid: phi is exactly 0 or 1 there. So h lives on the finest level only, and only
// g crosses the edge of a level, in one fluid of one density and one viscosity.
//
//   finest level : PhaseSumBlocks and PhaseInterfaceStep, the two kernels of phase_step.hpp
//   other levels : PhaseBulkStep, g alone
//   halo cells   : PhaseHalo, g from the record of the other level (its moments before the
//                  collision, as HaloFill in level_coupling.hpp); h and phi of the fluid there
//
// With PhaseField::scheme = Weno5 there is no h: PhaseMoveBlocks (phase_volumes.hpp) takes the place
// of PhaseSumBlocks, and the array h holds s and u of the last step (Level::Phase).
//
// Units of level L (its dx and dt are 2^-L of level 0): viscosity and mobility 2^L nu, surface
// tension 2^L sigma, gravity and force 2^-L g. p* and u are the same on every level.
//
// Far from the interface phi of the regular solver is not exactly 1: d phi/dt = -phi div u, and
// div u = -d p*/dt is of the order of the Mach number squared. Here it is 0 or 1 in the coarser
// blocks, so the sum of phi over all cells is not kept by itself: keep_light() gives the difference
// back at the interface.
#pragma once

#include "lattiflow/detail/cell/phase_field.hpp"
#include "lattiflow/detail/cell/phase_volumes.hpp"
#include "lattiflow/detail/refined/refined_impl.hpp"

namespace lattiflow::detail {

// phi may differ by this from 0 or 1 in a coarser block at the start, and in the cells at the edge
// of the finest level during the run: at the interface of width W it does up to 1.15 W from its
// middle.
constexpr double kPhaseEdge = 0.01;
// Level-0 steps from one keep_light() to the next.
constexpr int kKeepLight = 8;

// The collision of g on the finest level: Lambda has the bound of bounded_lambda() with tau of the
// cell, as in the coarser blocks. With Lambda as given tau_- of the fine cells is 10 times that of
// the coarse ones at tau = 0.52, and a flow through the edge grows without limit.
template <class Real>
struct PhaseCollision {
  CollisionModel<Real> model;
  template <class S, class Store>
  KOKKOS_FORCEINLINE_FUNCTION void relax(const Real* g, const Real* eq, const Real* F, Real omega,
                                         const Store& store) const {
    CollisionModel<Real>{model.kind, bounded_lambda(model.lambda, Real(1) / omega, Real(kLeastTwoFluids))}
        .template relax<S>(g, eq, F, omega, store);
  }
};

// One fluid in the units of one level.
template <class Real>
struct PhaseBulk {
  Real rho = 1, omega = 1, lambda = 0;  // density, 1 / tau, Lambda of TRT and MRT
  Real a[3] = {0, 0, 0};                // acceleration by gravity and the body force
  Collision kind = Collision::BGK;

  template <class S>
  KOKKOS_FORCEINLINE_FUNCTION Real along(int i) const {  // c_i . a
    const Real ca = Real(S::cx(i)) * a[0] + Real(S::cy(i)) * a[1];
    if constexpr (S::dim == 3) return ca + Real(S::cz(i)) * a[2];
    return ca;
  }
  // The velocity of a record of this level.
  template <int D>
  KOKKOS_FORCEINLINE_FUNCTION void velocity(const Real* m, Real* u) const {
    u[2] = Real(0);
    for (int d = 0; d < D; ++d) u[d] = m[1 + d] + Real(0.5) * a[d];
  }

  // g after the collision, from g before it, p* and u (with half of the acceleration).
  template <class S, class Store>
  KOKKOS_FORCEINLINE_FUNCTION void collide(const Real* g, Real ps, const Real* u,
                                           const Store& store) const {
    Real eq[S::Q], F[S::Q];
    LATTIFLOW_UNROLL
    for (int i = 0; i < S::Q; ++i) {
      eq[i] = pressure_eq<S>(i, ps, u[0], u[1], u[2]);
      F[i] = Real(3) * Real(S::w(i)) * along<S>(i);
    }
    CollisionModel<Real>{kind, lambda}.template relax<S>(g, eq, F, omega, store);
  }

  // The same from a record of this level: g before the collision has its moments.
  template <class S, class Store>
  KOKKOS_FORCEINLINE_FUNCTION void collide_record(const Real* m, const Store& store) const {
    constexpr Real cs2 = Real(1.0 / 3.0);
    Real u[3], g[S::Q];
    velocity<S::dim>(m, u);
    if constexpr (S::dim == 2) {
      const Real pxx = m[3] - m[0] * cs2 - u[0] * u[0], pyy = m[4] - m[0] * cs2 - u[1] * u[1],
                 pxy = m[5] - u[0] * u[1];
      const Real a3[7] = {m[6] - cs2 * m[1], m[7] - cs2 * m[2]};
      LATTIFLOW_UNROLL
      for (int i = 0; i < S::Q; ++i) {
        const Real cx = Real(S::cx(i)), cy = Real(S::cy(i));
        const Real q = (cx * cx - cs2) * pxx + (cy * cy - cs2) * pyy + Real(2) * cx * cy * pxy +
                       third_order<S, Real>(a3, cx, cy, Real(0));
        g[i] = pressure_eq<S>(i, m[0], u[0], u[1], Real(0)) +
               Real(S::w(i)) * (Real(4.5) * q - Real(1.5) * along<S>(i));
      }
    } else {
      const Real pxx = m[4] - m[0] * cs2 - u[0] * u[0], pyy = m[5] - m[0] * cs2 - u[1] * u[1],
                 pzz = m[6] - m[0] * cs2 - u[2] * u[2], pxy = m[7] - u[0] * u[1], pxz = m[8] - u[0] * u[2],
                 pyz = m[9] - u[1] * u[2];
      Real a3[7];
      for (int c = 0; c < 6; ++c) a3[c] = m[10 + c] - cs2 * m[1 + c / 2];
      a3[6] = m[16];
      LATTIFLOW_UNROLL
      for (int i = 0; i < S::Q; ++i) {
        const Real cx = Real(S::cx(i)), cy = Real(S::cy(i)), cz = Real(S::cz(i));
        const Real q = (cx * cx - cs2) * pxx + (cy * cy - cs2) * pyy + (cz * cz - cs2) * pzz +
                       Real(2) * (cx * cy * pxy + cx * cz * pxz + cy * cz * pyz) +
                       third_order<S, Real>(a3, cx, cy, cz);
        g[i] = pressure_eq<S>(i, m[0], u[0], u[1], u[2]) +
               Real(S::w(i)) * (Real(4.5) * q - Real(1.5) * along<S>(i));
      }
    }
    collide<S>(g, m[0], u, store);
  }
};

// The record m (raw_moments() with p* in place of rho) of level s in the units of level t, the same
// fluid; r = dx_t / dx_s. p* and u = j + a/2 stay. The parts of the second and third moments beyond
// the equilibrium go with tau dx (tau of the odd moments for the third). The forcing term has no
// second moment here (phase_cell()), so there is no part of the force as in rescale_stress().
template <int D, class Real>
KOKKOS_FORCEINLINE_FUNCTION void phase_change_level(const PhaseBulk<Real>& s, const PhaseBulk<Real>& t,
                                                    Real r, Real* m) {
  constexpr Real cs2 = Real(1.0 / 3.0), half = Real(0.5);
  const Real sp = r * s.omega / t.omega;
  const Real sm = s.kind == Collision::BGK
                      ? sp
                      : r * omega_minus(s.omega, s.lambda) / omega_minus(t.omega, t.lambda);
  const Real p = m[0] * cs2;
  Real u[3];
  s.template velocity<D>(m, u);
  for (int d = 0; d < D; ++d) {
    Real& own = m[1 + D + d];
    own = p + u[d] * u[d] + sp * (own - p - u[d] * u[d]);
  }
  if constexpr (D == 2) {
    m[5] = u[0] * u[1] + sp * (m[5] - u[0] * u[1]);
    for (int d = 0; d < 2; ++d) {
      const Real a3 = m[6 + d] - cs2 * m[1 + d];
      m[1 + d] = u[d] - half * t.a[d];
      m[6 + d] = cs2 * m[1 + d] + sm * a3;
    }
  } else {
    m[7] = u[0] * u[1] + sp * (m[7] - u[0] * u[1]);
    m[8] = u[0] * u[2] + sp * (m[8] - u[0] * u[2]);
    m[9] = u[1] * u[2] + sp * (m[9] - u[1] * u[2]);
    for (int d = 0; d < 3; ++d) {  // S_abb and S_acc of the axis a = d
      const Real b = m[10 + 2 * d] - cs2 * m[1 + d], c = m[11 + 2 * d] - cs2 * m[1 + d];
      m[1 + d] = u[d] - half * t.a[d];
      m[10 + 2 * d] = cs2 * m[1 + d] + sm * b;
      m[11 + 2 * d] = cs2 * m[1 + d] + sm * c;
    }
    m[16] *= sm;
  }
}

// h of a cell in one fluid f (0 or 1) with the velocity u: the populations, or s = 0 and u.
template <class S, class FView, class Real>
KOKKOS_FORCEINLINE_FUNCTION void phase_of_one_fluid(const FView& h, int p, int b, Real f, const Real* u) {
  if (h.extent_int(1) == S::Q) {
    for (int i = 0; i < S::Q; ++i) h(p, i, b) = f * feq<S>(i, Real(1), u[0], u[1], u[2]);
  } else {
    for (int d = 0; d < S::dim; ++d) h(p, d, b) = Real(0), h(p, S::dim + d, b) = u[d];
  }
}

// The cells of one level: T is the solver, g and h the populations after the last collision (h on
// the finest level only).
template <class S, class Real, int B, class T>
struct PhaseCells {
  using Shape = BlockShape<S::dim, B, Real>;
  typename T::FView g, h;
  typename T::FlagView flags;
  typename T::TableView table;
  typename T::NbrView nbr;

  // Id of the cell x - c_i of padded cell p.
  KOKKOS_FORCEINLINE_FUNCTION CellId up(int p, int b, int i) const {
    return flags(p + Shape::up(S::cx(i), S::cy(i), S::cz(i)), b);
  }

  // Streaming and walls: g before the collision, and h if H.
  template <bool H>
  KOKKOS_FORCEINLINE_FUNCTION void pull(int x, int y, int z, int b, Real* gi, Real* hi) const {
    const int p = Shape::index(x, y, z);
    LATTIFLOW_UNROLL
    for (int i = 0; i < S::Q; ++i) {
      if (is_boundary(up(p, b, i))) continue;  // phase_boundaries() below
      gi[i] = read_up<S, B, Real>(g, nbr, x, y, z, b, i);
      if constexpr (H) hi[i] = read_up<S, B, Real>(h, nbr, x, y, z, b, i);
    }
    phase_boundaries<S, Real>(
        table, [&](int i) { return up(p, b, i); }, [&](int i) { return Real(g(p, i, b)); },
        [&](int i) {
          if constexpr (H)
            return Real(h(p, i, b));
          else
            return Real(0);
        },
        gi, hi);
  }

  // A cell of the finest level, as PhaseStreamCollide. wall[i]: phi at x + c_i where that is a wall.
  template <bool Volumes, class CView, class Wall, class StoreG, class StoreH>
  KOKKOS_FORCEINLINE_FUNCTION PhaseCellOut<Real> interface_cell(
      const PhaseParams<Real>& pp, const PhaseCollision<Real>& model, const CView& phi, const Wall& wall,
      int x, int y, int z, int b, const StoreG& store_g, const StoreH& store_h) const {
    const int p = Shape::index(x, y, z);
    Real gi[S::Q], hi[S::Q];
    pull<!Volumes>(x, y, z, b, gi, hi);
    if constexpr (Volumes) {  // phase_cell() then computes nothing for h that is used
      LATTIFLOW_UNROLL
      for (int i = 0; i < S::Q; ++i) hi[i] = Real(0);
    }
    return phase_cell<S, Real>(
        pp, gi, hi, Real(phi(p, b)),
        [&](int i) {
          if (is_boundary(up(p, b, S::opp(i)))) return Real(wall[i]);
          return phi_up(phi, x, y, z, b, S::opp(i));
        },
        store_g, store_h, model);
  }
  // phi at x - c_k.
  template <class CView>
  KOKKOS_FORCEINLINE_FUNCTION Real phi_up(const CView& phi, int x, int y, int z, int b, int k) const {
    return read_at<S, B, Real>([&](int q, int, int n) { return Real(phi(q, n)); }, nbr, x, y, z, b, k, 0);
  }
  // phase_in_wall() for the wall at x + c_i of padded cell p.
  template <class PhiAt>
  KOKKOS_FORCEINLINE_FUNCTION Real in_wall(const PhaseParams<Real>& pp, int p, int b, int i, Real here,
                                           const PhiAt& at) const {
    return phase_in_wall<S, Real>(
        pp, i, here, table(up(p, b, S::opp(i))).wet,
        [&](int dx, int dy, int dz) { return is_boundary(flags(p - Shape::up(dx, dy, dz), b)); }, at);
  }

  // A cell of a coarser level, in fluid q.
  template <class Store>
  KOKKOS_FORCEINLINE_FUNCTION PhaseCellOut<Real> bulk_cell(const PhaseBulk<Real>& q, int x, int y,
                                                           int z, int b, const Store& store) const {
    Real gi[S::Q], none[S::Q];
    pull<false>(x, y, z, b, gi, none);
    PhaseCellOut<Real> out{q.rho, 0, {Real(0.5) * q.a[0], Real(0.5) * q.a[1], Real(0.5) * q.a[2]}};
    LATTIFLOW_UNROLL
    for (int i = 0; i < S::Q; ++i) {
      out.p += gi[i];
      out.u[0] += Real(S::cx(i)) * gi[i];
      out.u[1] += Real(S::cy(i)) * gi[i];
      if constexpr (S::dim == 3) out.u[2] += Real(S::cz(i)) * gi[i];
    }
    q.template collide<S>(gi, out.p, out.u, store);
    out.p *= q.rho / Real(3);
    return out;
  }
};

// phi = sum_i h_i after streaming, on the finest level.
template <class S, class Real, int B, class T>
struct PhaseSumBlocks {
  using Shape = BlockShape<S::dim, B, Real>;
  PhaseCells<S, Real, B, T> in;
  typename T::CView phi;
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Shape::interior;
    int x, y, z;
    Shape::coords(idx - index_t(b) * Shape::interior, x, y, z);
    const int p = Shape::index(x, y, z);
    if (is_boundary(in.flags(p, b))) return;
    Real s = 0;
    LATTIFLOW_UNROLL
    for (int i = 0; i < S::Q; ++i)
      s += is_boundary(in.up(p, b, i)) ? Real(in.h(p, S::opp(i), b))
                                       : Real(read_up<S, B, Real>(in.h, in.nbr, x, y, z, b, i));
    phi(p, b) = s;
  }
};

// out = phi one step later, on the finest level, by finite volumes, from s and u in the array h.
template <class S, class Real, int B, class T>
struct PhaseMoveBlocks {
  using Shape = BlockShape<S::dim, B, Real>;
  PhaseCells<S, Real, B, T> in;
  typename T::CView phi, out;
  Real mobility;
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Shape::interior;
    int x, y, z;
    Shape::coords(idx - index_t(b) * Shape::interior, x, y, z);
    const int p = Shape::index(x, y, z);
    if (is_boundary(in.flags(p, b))) return;
    const auto at = [&](const auto& view, int dx, int dy, int dz) {
      return read_beside<S, B, Real>(view, in.nbr, x + dx, y + dy, z + dz, b);
    };
    const auto kept = [&](int k, int dx, int dy, int dz) {
      return at([&](int q, int n) { return Real(in.h(q, k, n)); }, dx, dy, dz);
    };
    out(p, b) = phase_volume_step<S, Real>(
        mobility, [&](int dx, int dy, int dz) { return Real(at(phi, dx, dy, dz)); },
        [&](int a, int dx, int dy, int dz) { return kept(a, dx, dy, dz); },
        [&](int a, int dx, int dy, int dz) { return kept(S::dim + a, dx, dy, dz); },
        [&](int dx, int dy, int dz) { return is_boundary(at(in.flags, dx, dy, dz)); });
  }
};

// One step of the finest level. Volumes: h is written where the last s and u were.
template <class S, class Real, int B, class T, bool Volumes>
struct PhaseInterfaceStep {
  using Shape = BlockShape<S::dim, B, Real>;
  PhaseCells<S, Real, B, T> in;
  typename T::FView g, h;  // after the collision
  typename T::CView phi;
  PhaseParams<Real> pp;
  PhaseCollision<Real> model;
  CellValues<Real, typename T::DeviceT> walls;  // phi in the walls (wall_phase()), or empty: the cell's own
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Shape::interior;
    int x, y, z;
    Shape::coords(idx - index_t(b) * Shape::interior, x, y, z);
    const int p = Shape::index(x, y, z);
    if (is_boundary(in.flags(p, b))) return;
    const auto out = in.template interface_cell<Volumes>(
        pp, model, phi, walls.links(idx, phi(p, b)), x, y, z, b, [&](int i, Real v) { g(p, i, b) = v; },
        [&](int i, Real v) {
          if constexpr (!Volumes) h(p, i, b) = v;
        });
    if constexpr (Volumes) {
      LATTIFLOW_UNROLL
      for (int a = 0; a < S::dim; ++a) {
        h(p, a, b) = out.sharp[a];
        h(p, S::dim + a, b) = out.u[a];
      }
    }
  }
};

// One step of a coarser level.
template <class S, class Real, int B, class T>
struct PhaseBulkStep {
  using Shape = BlockShape<S::dim, B, Real>;
  PhaseCells<S, Real, B, T> in;
  typename T::FView g;  // after the collision
  typename T::BlockInts fluid;
  PhaseBulk<Real> bulk[2];
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Shape::interior;
    int x, y, z;
    Shape::coords(idx - index_t(b) * Shape::interior, x, y, z);
    const int p = Shape::index(x, y, z);
    if (is_boundary(in.flags(p, b))) return;
    in.bulk_cell(bulk[fluid(b)], x, y, z, b, [&](int i, Real v) { g(p, i, b) = v; });
  }
};

// The records of one level: the moments of g before the last collision. On the finest level phi is
// not exactly 0 or 1: there p* becomes that of the one fluid of the other level at the pressure of
// the cell. (In the light fluid phi = 1e-5 is 1 % of the density at a ratio of 1000.) shift: added
// to p* in the fluid (refined_phase_follow.hpp).
template <class S, class Real, int B, class T>
struct PhaseRecords {
  PhaseCells<S, Real, B, T> in;
  typename T::CellList cells;
  typename T::MView out;
  typename T::CView phi;  // finest level; empty: one fluid per block
  PhaseParams<Real> pp;
  Real shift;
  KOKKOS_FUNCTION void operator()(const index_t k) const {
    const int p = cells(k, 0), b = cells(k, 1);
    constexpr int D = S::dim, K = kMoments<D>;
    Real m[K] = {};
    if (!is_boundary(in.flags(p, b))) {
      Real gi[S::Q], none[S::Q];
      int x, y, z;
      BlockShape<D, B, Real>::place(p, x, y, z);
      in.template pull<false>(x, y, z, b, gi, none);
      raw_moments<S, Real>(gi, m);
      if (phi.data() != nullptr) {
        Real rho, nu;
        phase_properties(pp, Real(phi(p, b)), rho, nu);
        const Real more = m[0] * (rho / (phi(p, b) > Real(0.5) ? pp.rho_h : pp.rho_l) - Real(1));
        m[0] += more;
        for (int d = 0; d < D; ++d) m[1 + D + d] += more / Real(3);
      }
      m[0] += shift;
    }
    for (int j = 0; j < K; ++j) out(k, j) = m[j];
  }
};

// The halo cells of one level that face another level, as HaloFill.
template <class S, class Real, int B, class T>
struct PhaseHalo {
  static constexpr int D = S::dim, K = kMoments<D>, N = 1 << D;  // N: fine cells in a coarse one
  typename T::HaloView entries;
  typename T::FView g, h;  // of this level; h, phi: finest level only
  typename T::CView phi, phi_next;
  typename T::MView coarse_old, coarse_new, own, fine;  // records, as in HaloFill
  typename T::CellList coarse_cells, stencil;           // of the coarser level
  typename T::BlockInts fluid, coarse_fluid;            // of the blocks of this and the coarser level
  PhaseBulk<Real> here[2], coarser[2], finer[2];
  Real w;  // time weight of coarse_new

  KOKKOS_FORCEINLINE_FUNCTION void coarse_at(int r, Real* m) const {
    for (int j = 0; j < K; ++j) m[j] = (Real(1) - w) * coarse_old(r, j) + w * coarse_new(r, j);
  }
  // Moments beside coarse record r, in units of the coarser level; false if there are none.
  KOKKOS_FORCEINLINE_FUNCTION bool beside(int r, int n, int f, Real* m) const {
    const int kind = stencil(r, 9 * n);
    if (kind == 1) coarse_at(stencil(r, 9 * n + 1), m);
    if (kind == 2) {
      for (int j = 0; j < K; ++j) {
        m[j] = 0;
        for (int c = 1; c <= N; ++c) m[j] += Real(1.0 / N) * own(stencil(r, 9 * n + c), j);
      }
      phase_change_level<D>(here[f], coarser[f], Real(2), m);
    }
    return kind != 0;
  }

  KOKKOS_FUNCTION void operator()(const index_t k) const {
    const HaloEntry& e = entries(k);
    const int p = e.dst_cell, b = e.dst_block;
    Real m[K];
    int f;
    if (e.kind == kHaloFromCoarse) {
      Real c[K], lo[K], hi[K];
      f = coarse_fluid(coarse_cells(e.m[0], 1));
      coarse_at(e.m[0], c);
      for (int j = 0; j < K; ++j) m[j] = c[j];
      for (int d = 0; d < D; ++d) {
        const bool l = beside(e.m[0], 2 * d, f, lo), u = beside(e.m[0], 2 * d + 1, f, hi);
        const Real off = ((e.sub >> d) & 1) ? Real(0.25) : Real(-0.25);
        for (int j = 0; j < K; ++j)
          m[j] += off * (l && u ? Real(0.5) * (hi[j] - lo[j]) : u ? hi[j] - c[j] : l ? c[j] - lo[j] : Real(0));
      }
      phase_change_level<D>(coarser[f], here[f], Real(0.5), m);
    } else {
      f = fluid(b);
      for (int j = 0; j < K; ++j) {
        m[j] = 0;
        for (int c = 0; c < N; ++c) m[j] += Real(1.0 / N) * fine(e.m[c], j);
      }
      phase_change_level<D>(finer[f], here[f], Real(2), m);
    }
    here[f].template collide_record<S>(m, [&](int i, Real v) { g(p, i, b) = v; });
    if (h.data() == nullptr) return;
    Real u[3];
    here[f].template velocity<D>(m, u);
    phase_of_one_fluid<S>(h, p, b, Real(f), u);
    phi(p, b) = Real(f);
    if (phi_next.data() != nullptr) phi_next(p, b) = Real(f);
  }
};

// The state at the start: at rest with phi and p. g after the collision holds half a step of the
// force, g before it lacks it; the force is that of the first step. (A state in balance then stays
// at rest; the regular solver starts from w_i p*, a velocity of -F / (2 rho_m).)
template <class S, class Real, int B, class T>
struct PhaseStart {
  using Shape = BlockShape<S::dim, B, Real>;
  PhaseCells<S, Real, B, T> to;  // g, h after the collision
  typename T::FView g_old, h_old;
  typename T::CView phi, pres;  // values per padded cell
  typename T::BlockInts fluid;
  PhaseParams<Real> pp;
  PhaseBulk<Real> bulk[2];
  bool finest;

  // p* and the acceleration in fluid f alone: a coarser block, or the records. The function phi of
  // set_phase() is not exactly 0 or 1 there.
  KOKKOS_FORCEINLINE_FUNCTION Real one_fluid(int p, int b, int f, Real* a) const {
    for (int d = 0; d < S::dim; ++d) a[d] = bulk[f].a[d];
    return Real(3) * pres(p, b) / bulk[f].rho;
  }
  // p* and force / rho_m of an interior cell, as in phase_cell().
  KOKKOS_FORCEINLINE_FUNCTION Real state(int p, int b, Real* a) const {
    if (!finest) return one_fluid(p, b, fluid(b), a);
    const Real here = phi(p, b);
    Real rho, nu, grad[3], lap;
    phase_properties(pp, here, rho, nu);
    const Real ps = Real(3) * pres(p, b) / rho;
    phase_gradients<S>(
        [&](int i) {  // phi is set in the halo cells too
          const auto at = [&](int dx, int dy, int dz) { return Real(phi(p - Shape::up(dx, dy, dz), b)); };
          return is_boundary(to.up(p, b, S::opp(i))) ? to.in_wall(pp, p, b, i, here, at)
                                                     : at(S::cx(i), S::cy(i), S::cz(i));
        },
        here, grad, lap);
    const Real mu = chemical_potential(pp, here, lap), rho_m = mean_density(pp, here, lap);
    for (int d = 0; d < S::dim; ++d)
      a[d] = (mu * grad[d] + rho_m * pp.g[d] + pp.f[d] - ps * (pp.rho_h - pp.rho_l) * grad[d] / Real(3)) / rho_m;
    return ps;
  }
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Shape::interior;
    int x, y, z;
    Shape::coords(idx - index_t(b) * Shape::interior, x, y, z);
    const int p = Shape::index(x, y, z);
    const bool wall = is_boundary(to.flags(p, b));
    Real a[3] = {0, 0, 0};
    const Real ps = wall ? Real(0) : state(p, b, a);
    LATTIFLOW_UNROLL
    for (int i = 0; i < S::Q; ++i) {
      const Real ca = Real(1.5) * (Real(S::cx(i)) * a[0] + Real(S::cy(i)) * a[1] + Real(S::cz(i)) * a[2]);
      to.g(p, i, b) = Real(S::w(i)) * (ps + ca);
      g_old(p, i, b) = Real(S::w(i)) * (ps - ca);
      if (finest && h_old.data() != nullptr)
        to.h(p, i, b) = h_old(p, i, b) = wall ? Real(0) : Real(S::w(i)) * phi(p, b);
    }
  }
};
// The records that go with it.
template <class S, class Real, int B, class T>
struct PhaseStartRecords {
  PhaseStart<S, Real, B, T> from;
  typename T::CellList cells;
  typename T::MView out, out_old;
  KOKKOS_FUNCTION void operator()(const index_t k) const {
    const int p = cells(k, 0), b = cells(k, 1);
    constexpr int D = S::dim, K = kMoments<D>, third = 1 + D + D * (D + 1) / 2;
    Real a[3] = {0, 0, 0}, m[K] = {};
    if (!is_boundary(from.to.flags(p, b))) {
      m[0] = from.one_fluid(p, b, from.finest ? from.phi(p, b) > Real(0.5) : from.fluid(b), a);
      for (int d = 0; d < D; ++d) {
        m[1 + d] = -Real(0.5) * a[d];
        m[1 + D + d] = m[0] / Real(3);
        for (int c = 0; c < D - 1; ++c) m[third + (D - 1) * d + c] = m[1 + d] / Real(3);
      }
    }
    for (int j = 0; j < K; ++j) out(k, j) = out_old(k, j) = m[j];
  }
};

// The fields of a level: 0 density, 1 velocity, 2 phi, 3 pressure (block, interior cell, component).
// They are those of the last step, computed again from the populations before it; after set_phase()
// (fresh) `in` holds the populations after the collision instead.
template <class S, class Real, int B, class T>
struct PhaseValues {
  using Shape = BlockShape<S::dim, B, Real>;
  PhaseCells<S, Real, B, T> in;
  typename T::CView phi;
  typename T::BlockInts fluid;
  PhaseParams<Real> pp;
  PhaseBulk<Real> bulk[2];
  PhaseCollision<Real> model;
  typename T::TableView walls;  // the walls as they are now; in.table: as they were in the last step
  bool finest, fresh, with_h;  // with_h: the phase has populations
  int what;
  typename T::ValuesView out;
  CellValues<Real, typename T::DeviceT> in_wall;  // phi in the walls, as in the last step
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Shape::interior, r = idx - index_t(b) * Shape::interior;
    int x, y, z;
    Shape::coords(r, x, y, z);
    const int p = Shape::index(x, y, z);
    const CellId id = in.flags(p, b);
    PhaseCellOut<Real> c{pp.rho_l, 0, {0, 0, 0}};
    Real f = 0;
    const auto none = [](int, Real) {};
    if (is_boundary(id)) {
      const auto e = walls(id);
      c.u[0] = e.ux;
      c.u[1] = e.uy;
      c.u[2] = e.uz;
    } else {
      f = finest ? Real(phi(p, b)) : Real(fluid(b));
      if (!fresh) {
        const auto wall = in_wall.links(idx, phi.data() != nullptr ? Real(phi(p, b)) : Real(0));
        c = !finest       ? in.bulk_cell(bulk[fluid(b)], x, y, z, b, none)
            : with_h      ? in.template interface_cell<false>(pp, model, phi, wall, x, y, z, b, none, none)
                          : in.template interface_cell<true>(pp, model, phi, wall, x, y, z, b, none, none);
      } else {
        Real nu;
        phase_properties(pp, f, c.rho, nu);
        for (int i = 0; i < S::Q; ++i) c.p += in.g(p, i, b) * c.rho / Real(3);
      }
    }
    for (int a = 0; a < 3; ++a) out(b, r, a) = what == 1 ? double(c.u[a]) : 0.0;
    if (what != 1) out(b, r, 0) = what == 0 ? double(c.rho) : what == 2 ? double(f) : double(c.p);
  }
};

// Weight of a cell in the correction of keep_light(): the interface alone.
KOKKOS_INLINE_FUNCTION double phase_interface(double phi) {
  return phi > kPhaseEdge && phi < 1.0 - kPhaseEdge ? phi * (1.0 - phi) : 0.0;
}
// Sums over the fluid cells of a level: the light fluid 1 - phi and the weights of the interface.
template <class S, class Real, int B, class T>
struct PhaseSums {
  using Shape = BlockShape<S::dim, B, Real>;
  typename T::FlagView flags;
  typename T::CView phi;        // finest level; empty: one fluid per block
  typename T::BlockInts fluid;
  KOKKOS_FUNCTION void operator()(const index_t idx, double& light, double& interface) const {
    const int b = idx / Shape::interior;
    int x, y, z;
    Shape::coords(idx - index_t(b) * Shape::interior, x, y, z);
    const int p = Shape::index(x, y, z);
    if (is_boundary(flags(p, b))) return;
    const double f = phi.data() != nullptr ? double(phi(p, b)) : double(fluid(b));
    light += 1.0 - f;
    interface += phase_interface(f);
  }
};
// phi += rate * weight, in h and in phi.
template <class S, class Real, int B, class T>
struct PhaseShift {
  using Shape = BlockShape<S::dim, B, Real>;
  typename T::FlagView flags;
  typename T::FView h;
  typename T::CView phi;
  double rate;
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Shape::interior;
    int x, y, z;
    Shape::coords(idx - index_t(b) * Shape::interior, x, y, z);
    const int p = Shape::index(x, y, z);
    const double f = phi(p, b), d = rate * phase_interface(f);
    if (is_boundary(flags(p, b)) || d == 0.0) return;
    phi(p, b) = Real(f + d);
    if (h.data() == nullptr) return;
    for (int i = 0; i < S::Q; ++i) h(p, i, b) = Real(double(h(p, i, b)) + S::w(i) * d);
  }
};

// The largest difference between phi in the cells at the edge of the finest level and in the halo.
template <int D, int B, class T>
struct PhaseEdge {
  using Shape = BlockShape<D, B, typename T::CView::non_const_value_type>;
  typename T::HaloView entries;
  typename T::FlagView flags;
  typename T::CView phi;
  KOKKOS_FUNCTION void operator()(const index_t k, double& most) const {
    const HaloEntry& e = entries(k);
    int x, y, z;
    Shape::place(e.dst_cell, x, y, z);
    const int p = Shape::index(Kokkos::clamp(x, 0, B - 1), Kokkos::clamp(y, 0, B - 1), Kokkos::clamp(z, 0, B - 1)),
              b = e.dst_block;
    if (is_boundary(flags(p, b)) || is_boundary(flags(e.dst_cell, b))) return;
    most = Kokkos::max(most, Kokkos::abs(double(phi(p, b)) - double(phi(e.dst_cell, b))));
  }
};

// ---- the solver ---------------------------------------------------------------------------------
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::add_phase_field(const PhaseField& p) {
  if (first_order())  // as KokkosSolver::add_phase_field()
    throw std::invalid_argument("lattiflow::add_phase_field: two-phase flow does not support the "
                                "first-order force term (Config::forcing); use the force term guo");
  const std::pair<double, const char*> positive[] = {
      {p.rho_light, "rho_light"}, {p.rho_heavy, "rho_heavy"}, {p.nu_light, "nu_light"},
      {p.nu_heavy, "nu_heavy"},   {p.width, "width"},         {p.mobility, "mobility"}};
  for (const auto& [value, name] : positive)
    if (!(value > 0.0))
      throw std::invalid_argument(std::string("lattiflow::add_phase_field: ") + name +
                                  " must be > 0 (got " + std::to_string(value) + ")");
  if (!(p.sigma >= 0.0))
    throw std::invalid_argument("lattiflow::add_phase_field: sigma must be >= 0");
  if (p.scheme != ScalarScheme::Lattice && p.scheme != ScalarScheme::Weno5)
    throw std::invalid_argument("lattiflow::add_phase_field: scheme must be lattice or weno5");
  if (two_.on && p.scheme != two_.fluids.scheme)
    throw std::logic_error("lattiflow::add_phase_field: the scheme of the phase cannot change after "
                           "the first call");
  const bool first = !two_.on;
  if (first && follow_.rule.every > 0)
    throw std::logic_error("lattiflow::RefinedSolver::add_phase_field: call it before "
                           "set_adaptive_refinement()");
  two_.fluids = p;
  if (first) two_.table = TableView("lattiflow::phase_boundaries", kMaxBoundaryIds);
  two_.on = true;
  if (first && !levels_.empty()) set_phase({}, {});  // later calls: new parameters, same state
}

template <class S, class Exec, class Real, int B>
PhaseParams<Real> RefinedKokkosSolver<S, Exec, Real, B>::phase_params(int L, double t) const {
  const PhaseField& p = t > 0.0 ? two_.fluids : two_.last.fluids;
  const double up = std::ldexp(1.0, L);
  PhaseParams<Real> pp;
  pp.rho_l = Real(p.rho_light);
  pp.rho_h = Real(p.rho_heavy);
  pp.nu_l = Real(up * p.nu_light);
  pp.nu_h = Real(up * p.nu_heavy);
  // the width is given in cells of the finest level, the only one with an interface
  pp.set_interface(up * p.sigma, std::ldexp(p.width, L + 1 - num_levels()));
  pp.omega_phi = Real(1.0 / (3.0 * (up * p.mobility) + 0.5));
  for (int a = 0; a < 3; ++a) {
    const double g = two_.last.gravity[a], f = two_.last.force[a];
    pp.g[a] = Real((g + t * (gravity_[a] - g)) / up);
    pp.f[a] = Real((f + t * (force_[a] - f)) / up);
  }
  return pp;
}

// Fluid f (0 light, 1 heavy) on level L.
template <class S, class Exec, class Real, int B>
PhaseBulk<Real> RefinedKokkosSolver<S, Exec, Real, B>::phase_bulk(int L, int f, double t) const {
  const PhaseParams<Real> pp = phase_params(L, t);
  const PhaseField& p = t > 0.0 ? two_.fluids : two_.last.fluids;
  const double tau = 3.0 * std::ldexp(f ? p.nu_heavy : p.nu_light, L) + 0.5;
  PhaseBulk<Real> q;
  q.rho = f ? pp.rho_h : pp.rho_l;
  q.omega = Real(1.0 / tau);
  q.lambda = Real(bounded_lambda(cfg_.trt_lambda, tau, kLeastTwoFluids));
  for (int a = 0; a < D; ++a) q.a[a] = pp.g[a] + pp.f[a] / q.rho;
  q.kind = cfg_.collision;
  return q;
}

// The state from here on belongs to what is set now.
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::keep_phase_inputs() {
  two_.last = {two_.fluids, gravity_, force_};
  if (two_.new_table) Kokkos::deep_copy(two_.table, table_);
  two_.new_table = false;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::check_two_fluids() const {
  const char* no =
      cfg_.collision == Collision::HRR ? "the HRR collision"
      : cfg_.smagorinsky != 0.0        ? "the Smagorinsky model"
      : !scalars_.empty()              ? "scalars"
      : brinkman_                      ? "a Brinkman field (set_brinkman)"
      : sponge_on()                    ? "a sponge layer, a drag or a rotation (set_sponge, set_drag, set_rotation)"
      : force_field_on()               ? "a body force per cell (set_body_force_field)"
      : ibm_.num_bodies() > 0          ? "immersed (IBM) bodies"
      : !wall_bodies_.empty()          ? "interpolated bounce-back bodies (put a body at rest into the geometry function of build(); in Python method='staircase')"
      : next_porous_ > kFirstPorousId  ? "porous zones"
                                       : "";
  for (int id = 1; id < next_id_ && !*no; ++id) {
    const auto& e = table_host_(id);
    no = e.type == kBcPressure  ? "Pressure boundaries"
         : e.type == kBcOutflow ? "Outflow boundaries"
                                : adjoint_unsupported_bc(e);
  }
  if (*no)
    throw std::logic_error(std::string("lattiflow::RefinedSolver::run: ") + no +
                           " cannot be combined with a phase field");
  const double most = std::ldexp(kMostMobility<S>, 1 - num_levels());  // as KokkosSolver::add_phase_field()
  if (phase_volumes() && two_.fluids.mobility >= most)
    throw std::logic_error("lattiflow::RefinedSolver::run: scheme weno5 of the phase needs mobility < " +
                           std::to_string(most) + " with " + std::to_string(num_levels()) + " levels (got " +
                           std::to_string(two_.fluids.mobility) + ")");
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_phase(const ScalarFn& phi, const ScalarFn& pressure) {
  require_built("set_phase");
  need_two_fluids("set_phase");
  using T = RefinedKokkosSolver;
  const ScalarFn zero = [](std::size_t n, const double*, const double*, const double*, double* v) {
    std::fill(v, v + n, 0.0);
  };
  if (follow_.rule.every > 0) phase_blocks(phi ? phi : zero);
  const auto f = eval_cells(phi ? phi : zero), p = eval_cells(pressure ? pressure : zero);
  const int M = num_levels() - 1;
  std::vector<BlockInts> fluid;  // of every block; nothing is changed yet if one holds both
  std::vector<std::vector<int>> of(M + 1);
  for (int L = 0; L <= M; ++L) {
    const Level& l = levels_[L];
    const auto ids = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.flags);
    fluid.push_back(BlockInts("lattiflow::phase_fluid", l.nblocks));
    const auto host = Kokkos::create_mirror_view(fluid[L]);
    for (int b = 0; b < l.nblocks; ++b) {
      double lo = 1.0, hi = 0.0;
      bool solid = true;  // no fluid cell inside: a block behind a wall, whatever its halo holds
      for (int c = 0; c < Shape::cells; ++c) {  // with the halo: the neighbours hold the same fluid
        if (is_boundary(ids(c, b))) continue;
        lo = std::min(lo, f[L][std::size_t(b) * Shape::cells + c]);
        hi = std::max(hi, f[L][std::size_t(b) * Shape::cells + c]);
        int x, y, z;
        Shape::place(c, x, y, z);
        solid = solid && (std::min({x, y, z}) < 0 || std::max({x, y, z}) >= B);
      }
      if (solid) lo = hi = 0.0;
      host(b) = lo + hi > 1.0;
      of[L].push_back(host(b));
      if (L < M && std::max(hi - host(b), host(b) - lo) > kPhaseEdge) {
        const double size = std::ldexp(double(B), -L);
        throw std::invalid_argument(
            "lattiflow::set_phase: the interface between the two fluids reaches the block of level " +
            std::to_string(L) + " at (" + std::to_string(l.coords[b][0] * size) + ", " +
            std::to_string(l.coords[b][1] * size) +
            (D == 3 ? ", " + std::to_string(l.coords[b][2] * size) : "") + ") (level-0 cells). It must lie inside the "
            "finest level, level " + std::to_string(M) +
            ", with some cells to spare: refine there, or give set_adaptive_refinement() this "
            "max_level");
      }
    }
    Kokkos::deep_copy(fluid[L], host);
  }
  keep_phase_inputs();
  for (int L = 0; L <= M; ++L) {
    Level& l = levels_[L];
    l.phase = {};
    l.phase.fluid = fluid[L];
    l.phase.of = of[L];
    const CView v = to_cells(L, f[L], 1.0, "lattiflow::refined_phase");
    if (L == M) {
      const auto alloc = [&](const char* name) {
        return FView(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(name)),
                     Shape::cells, S::Q, l.nblocks);
      };
      l.phase.phi = v;
      if (phase_volumes()) {  // at rest, and s is known after the first step
        l.phase.h = FView("lattiflow::refined_phase_kept", Shape::cells, kPhaseKept, l.nblocks);
        l.phase.phi_next = CView("lattiflow::refined_phase_next", Shape::cells, l.nblocks);
      } else {
        l.phase.h = alloc("lattiflow::refined_phase_h");
        l.phase.h_old = alloc("lattiflow::refined_phase_h_old");
      }
    }
    const PhaseStart<S, Real, B, T> start{
        {l.cur, l.phase.h, l.flags, table_, l.nbr}, l.old, l.phase.h_old, v,
        to_cells(L, p[L], 1.0, "lattiflow::refined_pressure"), fluid[L], phase_params(L, 0),
        {phase_bulk(L, 0, 0), phase_bulk(L, 1, 0)}, L == M};
    Kokkos::parallel_for("lattiflow::phase_start", Policy(0, Shape::interior * index_t(l.nblocks)), start);
    Kokkos::parallel_for("lattiflow::phase_start_records", Policy(0, l.mom_cells.extent(0)),
                         PhaseStartRecords<S, Real, B, T>{start, l.mom_cells, l.mom_new, l.mom_old});
  }
  Kokkos::fence();
  time_step_ = 0;
  mark_state();
  two_.fresh = true;
  two_.coarse = 0.0;
  for (int L = 0; L < M; ++L) two_.coarse += std::ldexp(phase_sums(levels_[L])[0], D * (M - L));
  two_.light = phase_sums(levels_[M])[0] + two_.coarse;
}

// The light fluid of a level and the weight of the interface there, in cells of the level.
template <class S, class Exec, class Real, int B>
std::array<double, 2> RefinedKokkosSolver<S, Exec, Real, B>::phase_sums(const Level& l) const {
  double light = 0, interface = 0;
  Kokkos::parallel_reduce(
      "lattiflow::phase_sums", Policy(0, Shape::interior * index_t(l.nblocks)),
      PhaseSums<S, Real, B, RefinedKokkosSolver>{l.flags, l.phase.phi, l.phase.fluid}, light, interface);
  return {light, interface};
}

// Gives the light fluid that went through the edge of the finest level back at the interface, which
// moves by the same tiny distance everywhere, and checks that it is away from the edge.
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::keep_light() {
  using T = RefinedKokkosSolver;
  const Level& l = levels_.back();
  if (l.halo.extent(0) == 0 && follow_.rule.every == 0) return;  // one level: nothing is lost
  const auto [light, interface] = phase_sums(l);
  if (!std::isfinite(light))
    throw std::runtime_error(
        "lattiflow::run: the flow of the two fluids is not finite any more (time step " + std::to_string(time_step_) +
        "). Its relaxation time is probably too close to 1/2: take finer cells or larger viscosities");
  const double more = light + two_.coarse - two_.light;
  if (interface > 0.0) {
    Kokkos::parallel_for("lattiflow::phase_shift", Policy(0, Shape::interior * index_t(l.nblocks)),
                         PhaseShift<S, Real, B, T>{l.flags, phase_volumes() ? FView() : l.phase.h,
                                                   l.phase.phi, more / interface});
    follow_.report.light -= std::ldexp(more, -D * (num_levels() - 1));
  }
  if (time_step_ % (4 * kKeepLight) != 0) return;
  double most = 0;
  Kokkos::parallel_reduce("lattiflow::phase_edge", Policy(0, l.halo.extent(0)),
                          PhaseEdge<D, B, T>{l.halo, l.flags, l.phase.phi}, Kokkos::Max<double>(most));
  if (!(most <= kPhaseEdge))
    throw std::runtime_error(
        "lattiflow::run: the interface between the two fluids is at the edge of the finest level "
        "(time step " + std::to_string(time_step_) + "): refine a larger region around it. If it is "
        "far away or the blocks follow it, the flow is too fast there: take a smaller time step");
}

// Volume of the light fluid in level-0 cells.
template <class S, class Exec, class Real, int B>
double RefinedKokkosSolver<S, Exec, Real, B>::light_fluid() const {
  return std::ldexp(phase_sums(levels_.back())[0] + two_.coarse, -D * (num_levels() - 1));
}

// One step of level L, from the time t of the step of level 0 on, and two of the next one, as
// step_level(). Each level gains the mean of the old and the new force in a step of level 0, whatever
// its number of steps: the force is that of the time. The records and the halo belong to the time t.
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::phase_step(int L, Real w, double t) {
  using T = RefinedKokkosSolver;
  Level& l = levels_[L];
  const bool finest = L + 1 == num_levels();
  const double end = t + std::ldexp(1.0, -L);
  if (l.halo.extent(0) > 0) {
    PhaseHalo<S, Real, B, T> fill;
    fill.entries = l.halo;
    fill.g = l.cur;
    fill.h = l.phase.h;
    fill.phi = l.phase.phi;
    fill.phi_next = l.phase.phi_next;
    fill.own = l.mom_new;
    fill.fluid = l.phase.fluid;
    fill.w = w;
    if (L > 0) {
      const Level& c = levels_[L - 1];
      fill.coarse_old = c.mom_old;
      fill.coarse_new = c.mom_new;
      fill.coarse_cells = c.mom_cells;
      fill.stencil = c.stencil;
      fill.coarse_fluid = c.phase.fluid;
    }
    if (!finest) fill.fine = levels_[L + 1].mom_new;
    for (int f = 0; f < 2; ++f) {
      fill.here[f] = phase_bulk(L, f, t);
      // The coarser records are the mean in time of j = u - a / 2, but with a force that changes u
      // goes with the square of the time: with a at w^2 instead of w this gives u at w.
      if (L > 0) fill.coarser[f] = phase_bulk(L - 1, f, t - std::ldexp(double(w * (1 - w)), 1 - L));
      if (!finest) fill.finer[f] = phase_bulk(L + 1, f, t);
    }
    Kokkos::parallel_for("lattiflow::phase_halo", Policy(0, l.halo.extent(0)), fill);
  }
  const PhaseCells<S, Real, B, T> in{l.cur, l.phase.h, l.flags, table_, l.nbr};
  const Policy cells(0, Shape::interior * index_t(l.nblocks));
  if (finest) {
    if (phase_volumes()) {
      Kokkos::parallel_for("lattiflow::phase_move_blocks_by_volumes", cells,
                           PhaseMoveBlocks<S, Real, B, T>{in, l.phase.phi, l.phase.phi_next,
                                                          Real(std::ldexp(two_.fluids.mobility, L))});
      std::swap(l.phase.phi, l.phase.phi_next);
    } else {
      Kokkos::parallel_for("lattiflow::phase_sum_blocks", cells,
                           PhaseSumBlocks<S, Real, B, T>{in, l.phase.phi});
    }
    CellValues<Real, DeviceT> walls;
    if (has_boundaries_) {
      wall_phase(L, phase_params(L, end), in);
      walls = l.wall_phi;
    }
    const auto step = [&](auto volumes, const FView& h) {
      Kokkos::parallel_for("lattiflow::phase_interface_step", cells,
                           PhaseInterfaceStep<S, Real, B, T, decltype(volumes)::value>{
                               in, l.old, h, l.phase.phi, phase_params(L, end), {phase_model()}, walls});
    };
    if (phase_volumes()) {
      step(std::true_type{}, l.phase.h);
    } else {
      step(std::false_type{}, l.phase.h_old);
      std::swap(l.phase.h, l.phase.h_old);
    }
  } else {
    Kokkos::parallel_for("lattiflow::phase_bulk_step", cells,
                         PhaseBulkStep<S, Real, B, T>{in, l.old, l.phase.fluid,
                                                      {phase_bulk(L, 0, end), phase_bulk(L, 1, end)}});
  }
  std::swap(l.cur, l.old);
  std::swap(l.mom_old, l.mom_new);
  Kokkos::parallel_for("lattiflow::phase_records", Policy(0, l.mom_cells.extent(0)),
                       PhaseRecords<S, Real, B, T>{in, l.mom_cells, l.mom_new, l.phase.phi,
                                                   phase_params(L, end), 0});
  if (!finest) {
    phase_step(L + 1, Real(0), t);
    phase_step(L + 1, Real(0.5), t + std::ldexp(0.5, -L));
  }
}

template <class S, class Exec, class Real, int B>
template <class Cells>
void RefinedKokkosSolver<S, Exec, Real, B>::wall_phase(int L, const PhaseParams<Real>& pp, const Cells& in) const {
  const Level& l = levels_[L];
  if (!l.wall_phi_known) {  // the fluid cells beside a boundary cell
    l.wall_phi = list_cell_values<S::Q, Exec, Real, DeviceT>(
        Shape::interior * index_t(l.nblocks), KOKKOS_LAMBDA(const index_t idx) {
          const int b = idx / Shape::interior;
          int x, y, z;
          Shape::coords(idx - index_t(b) * Shape::interior, x, y, z);
          const int p = Shape::index(x, y, z);
          if (is_boundary(in.flags(p, b))) return false;
          for (int i = 1; i < S::Q; ++i)
            if (is_boundary(in.up(p, b, i))) return true;
          return false;
        });
    l.wall_phi_known = true;
  }
  const auto cells = l.wall_phi.cells;
  const auto value = l.wall_phi.value;
  const CView phi = l.phase.phi;
  Kokkos::parallel_for(
      "lattiflow::wall_phase", Kokkos::RangePolicy<Exec>(0, cells.extent(0)), KOKKOS_LAMBDA(const int k) {
        const int b = cells(k) / Shape::interior;
        int x, y, z;
        Shape::coords(cells(k) - index_t(b) * Shape::interior, x, y, z);
        const int p = Shape::index(x, y, z);
        for (int i = 1; i < S::Q; ++i) {
          if (!is_boundary(in.up(p, b, S::opp(i)))) continue;
          value(k, i) = in.in_wall(pp, p, b, i, phi(p, b), [&](int dx, int dy, int dz) {
            int c = 0;
            while (S::cx(c) != -dx || S::cy(c) != -dy || S::cz(c) != -dz) ++c;
            return in.phi_up(phi, x, y, z, b, c);
          });
        }
      });
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::advance_two_fluids(int steps) {
  check_two_fluids();
  // Before the first step with all blocks on one level a new force starts as in the regular solver.
  if (steps > 0 && two_.fresh && levels_.back().halo.extent(0) == 0) keep_phase_inputs();
  for (int s = 0; s < steps; ++s) {
    phase_step(0, Real(0), 0.0);
    keep_phase_inputs();
    ++time_step_;
    two_.fresh = false;
    if (time_step_ % kKeepLight == 0) keep_light();
  }
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::phase_values(int L, int what, const ValuesView& d) const {
  const Level& l = levels_[L];
  const bool fresh = two_.fresh;
  const double t = what == 0 ? 1.0 : 0.0;  // the density is that of the fluids set now
  const bool finest = L + 1 == num_levels();
  const PhaseCells<S, Real, B, RefinedKokkosSolver> in{
      fresh ? l.cur : l.old, fresh ? l.phase.h : l.phase.h_old, l.flags, two_.table, l.nbr};
  if (finest && !fresh) wall_phase(L, phase_params(L, t), in);
  Kokkos::parallel_for(
      "lattiflow::phase_values", Policy(0, Shape::interior * index_t(l.nblocks)),
      PhaseValues<S, Real, B, RefinedKokkosSolver>{
          in, l.phase.phi, l.phase.fluid, phase_params(L, t), {phase_bulk(L, 0, t), phase_bulk(L, 1, t)},
          {phase_model()}, table_, finest, fresh, !phase_volumes(), what, d, l.wall_phi});
}

template <class S, class Exec, class Real, int B>
std::vector<double> RefinedKokkosSolver<S, Exec, Real, B>::phase(int level) const {
  need_two_fluids("phase");
  return sample(level, 2);
}
template <class S, class Exec, class Real, int B>
std::vector<double> RefinedKokkosSolver<S, Exec, Real, B>::pressure(int level) const {
  if (two_.on) return sample(level, 3);
  std::vector<double> p = density(level);
  for (double& v : p) v /= 3.0;
  return p;
}

}  // namespace lattiflow::detail

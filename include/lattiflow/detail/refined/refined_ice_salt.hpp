// RefinedKokkosSolver: ice in salt water (refined_ice.hpp), as the regular solver does it in solver_ice.hpp.
//
// Everything here works on the finest level, where the surface of the ice lies, and once per flow step of it.
// The values of the salt are those of the finite volumes (RefinedWeno, with their halo of three cells).
#pragma once

#include "lattiflow/detail/refined/refined_ice.hpp"

namespace lattiflow::detail {

// Room for the salt in a water cell in the finite volumes: rho - 1 + phi in place of rho.
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::ice_room() {
  const Level& l = levels_.back();
  const typename Weno::MeanView r0 = fv_.levels.back().r0, r1 = fv_.levels.back().r1;
  const CView water = ice_.phi.back();
  const FlagView flags = l.flags;
  Kokkos::parallel_for(
      "lattiflow::refined_ice_room", Policy(0, Shape::interior * index_t(l.nblocks)), KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Shape::interior;
        int x, y, z;
        Shape::coords(idx - b * index_t(Shape::interior), x, y, z);
        const int p = Shape::index(x, y, z);
        if (is_boundary(flags(p, b))) return;
        r0(p, b) += double(water(p, b)) - 1.0;
        r1(p, b) += double(water(p, b)) - 1.0;
      });
}

// Water passes on a link between two ice cells that touch at a corner, where the finite volumes have no face
// (KokkosSolver::ice_corners).
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::ice_corners(bool after) {
  const Level& l = levels_.back();
  auto& v = fv_.levels.back();
  const FView f = l.old, c = v.sc.at(ice_.law.salt).now, next = v.c1;  // f: the populations that streamed in this step
  const typename Weno::MeanView r1 = v.r1;
  const CView ex = v.ex;
  const FlagView flags = l.flags;
  const auto walls = v.walls;
  const CellHome<D, B, NbrView> home{l.nbr};
  using Fv = typename Weno::Shape;
  const Policy cells(0, Shape::interior * index_t(l.nblocks));
  Kokkos::parallel_for(
      "lattiflow::refined_ice_corners", cells, KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Shape::interior;
        int x, y, z;
        Shape::coords(idx - b * index_t(Shape::interior), x, y, z);
        const int p = Shape::index(x, y, z), q = Fv::index(x, y, z);
        if (after) next(q, 0, b) = c(q, 0, b);
        if (!walls(b) || is_boundary(flags(p, b))) return;
        double mass = 0, salt = 0, leaves = 0;
        for (int i = 1; i < S::Q; ++i) {
          const int o[3] = {-S::cx(i), -S::cy(i), -S::cz(i)};
          if (is_boundary(flags(Shape::index(x + o[0], y + o[1], z + o[2]), b)) ||
              !closed_corner(o, [&](const int(&d)[3]) {
                return is_boundary(flags(Shape::index(x + d[0], y + d[1], z + d[2]), b));
              }))
            continue;
          int s[3] = {x + o[0], y + o[1], z + o[2]}, sb = b;
          home(s, sb);
          const double J = double(f(Shape::index(s[0], s[1], s[2]), i, sb)) - double(f(p, S::opp(i), b));
          mass += J;
          if (after && J > 0) salt += J * double(c(Fv::index(s[0], s[1], s[2]), 0, sb));
          if (J < 0) leaves += J;
        }
        if (!after) {
          r1(p, b) -= mass;
          ex(p, b) += Real(mass);
        } else if (mass != 0 || salt != 0 || leaves != 0) {
          const double room = r1(p, b);
          next(q, 0, b) = Real((double(c(q, 0, b)) * (room + leaves) + salt) / (room + mass));
        }
      });
  if (!after) return;
  Kokkos::parallel_for(
      "lattiflow::refined_ice_corners_copy", cells, KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Shape::interior;
        int x, y, z;
        Shape::coords(idx - b * index_t(Shape::interior), x, y, z);
        const int q = Fv::index(x, y, z);
        c(q, 0, b) = next(q, 0, b);
      });
}

// Ice cells and the water beside them exchange salt (KokkosSolver::ice_exchange).
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::ice_exchange() {
  const Level& l = levels_.back();
  const FView f = l.cur, h = l.sc[ice_.law.temperature].h_old, c = fv_.levels.back().sc.at(ice_.law.salt).now;
  const CView water = ice_.phi.back(), held = ice_.salt.back(), give = ice_.give;
  const FlagView flags = l.flags;
  const IceLaw<Real> law = ice_law();
  const CellId ice = ice_.id;
  const CellHome<D, B, NbrView> home{l.nbr};
  using Fv = typename Weno::Shape;
  const Policy cells(0, Shape::interior * index_t(l.nblocks));
  Kokkos::parallel_for(
      "lattiflow::refined_ice_gives", cells, KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Shape::interior;
        int x, y, z;
        Shape::coords(idx - b * index_t(Shape::interior), x, y, z);
        const int p = Shape::index(x, y, z);
        if (flags(p, b) != ice) return;
        Real sum = 0, H = h(p, 0, b);
        int n = 0;
        for (int i = 1; i < SS::Q; ++i) {
          H += h(p, i, b);
          if (is_boundary(flags(p + Shape::up(SS::cx(i), SS::cy(i), SS::cz(i)), b))) continue;
          int s[3] = {x - SS::cx(i), y - SS::cy(i), z - SS::cz(i)}, sb = b;
          home(s, sb);
          sum += c(Fv::index(s[0], s[1], s[2]), 0, sb);
          ++n;
        }
        give(p, b) = 0;
        if (n == 0) return;
        const Real mean = Kokkos::max(sum / n, Real(0));
        // The ice never takes more than this share of the salt beside it. mean is 0 where the finite volumes left a salinity
        // just below 0: then it takes nothing, and the division below is safe.
        const Real e = Kokkos::max(Real(kIceSalt) * (held(p, b) - law.share(H, mean) * mean), -Real(kIceSalt) * mean);
        held(p, b) -= e;
        give(p, b) = e < Real(0) ? e / sum : e / n;  // per salinity of the other cell, or per cell
      });
  Kokkos::parallel_for(
      "lattiflow::refined_ice_takes", cells, KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Shape::interior;
        int x, y, z;
        Shape::coords(idx - b * index_t(Shape::interior), x, y, z);
        const int p = Shape::index(x, y, z), q = Fv::index(x, y, z);
        if (is_boundary(flags(p, b))) return;
        const Real S0 = c(q, 0, b);
        Real sum = 0;
        bool any = false;
        for (int i = 1; i < SS::Q; ++i) {
          if (flags(p + Shape::up(SS::cx(i), SS::cy(i), SS::cz(i)), b) != ice) continue;
          int s[3] = {x - SS::cx(i), y - SS::cy(i), z - SS::cz(i)}, sb = b;
          home(s, sb);
          const Real g = give(Shape::index(s[0], s[1], s[2]), sb);
          sum += g < Real(0) ? g * S0 : g;
          any = any || g != Real(0);
        }
        if (!any) return;
        double r = 0;
        for (int k = 0; k < S::Q; ++k) r += double(f(p, k, b));
        c(q, 0, b) = Real(S0 + sum / (r - 1.0 + double(water(p, b))));
      });
}

// The ids that the finite volumes read: on the finest level those of its cells and of the blocks beside, and on the
// level above in the halo cells that lie in it (RefinedWeno::build). No face between two levels changes: the
// surface does not reach one (ice_step() throws).
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::ice_salt_ids() {
  const Level& l = levels_.back();
  auto& v = fv_.levels.back();
  using Fv = typename Weno::Shape;
  const FlagView flags = l.flags, ids = v.flags;
  const auto walls = v.walls;
  const CellHome<D, B, NbrView> home{l.nbr};
  Kokkos::deep_copy(Exec(), walls, false);
  Kokkos::parallel_for(
      "lattiflow::refined_ice_salt_ids", Policy(0, Fv::cells * index_t(l.nblocks)), KOKKOS_LAMBDA(const index_t idx) {
        const int own = idx / Fv::cells, q = idx - own * index_t(Fv::cells);
        int c[3], b = own;
        fv_coords<D, B>(q, c[0], c[1], c[2]);
        home(c, b);
        bool inside = true;
        for (int a = 0; a < D; ++a) inside = inside && c[a] >= 0 && c[a] < B;
        if (inside) ids(q, own) = flags(Shape::index(c[0], c[1], c[2]), b);
        if (is_boundary(ids(q, own))) Kokkos::atomic_store(&walls(own), true);
      });
  if (num_levels() == 1) return;
  auto& up = fv_.levels[num_levels() - 2];
  const auto links = up.fine;
  const FlagView above = up.flags;
  const auto walls_above = up.walls;
  Kokkos::parallel_for(
      "lattiflow::refined_ice_salt_ids_above", Policy(0, links.extent(0)), KOKKOS_LAMBDA(const index_t k) {
        const FvLink e = links(k);
        CellId id = ids(e.q + Fv::child((1 << D) - 1), e.qb);
        for (int c = (1 << D) - 2; c >= 0; --c)
          if (const CellId one = ids(e.q + Fv::child(c), e.qb); is_boundary(one)) id = one;
        above(e.p, e.b) = id;
        if (is_boundary(id)) Kokkos::atomic_store(&walls_above(e.b), true);
      });
}

template <class S, class Exec, class Real, int B>
double RefinedKokkosSolver<S, Exec, Real, B>::ice_needles() const {
  if (!ice_.on) return 0.0;
  const Level& l = levels_.back();
  const FlagView flags = l.flags;
  const CellId ice = ice_.id;
  long long surface = 0, thin = 0;
  Kokkos::parallel_reduce(
      "lattiflow::refined_ice_needles", Policy(0, Shape::interior * index_t(l.nblocks)),
      KOKKOS_LAMBDA(const index_t idx, long long& all, long long& two) {
        const int b = idx / Shape::interior;
        int x, y, z;
        Shape::coords(idx - b * index_t(Shape::interior), x, y, z);
        const int p = Shape::index(x, y, z);
        if (flags(p, b) != ice) return;
        bool any = false, both = false;
        for (int i = 1; i < SS::Q; ++i) {
          const int up = Shape::up(SS::cx(i), SS::cy(i), SS::cz(i));
          const bool wet = !is_boundary(flags(p + up, b));
          any = any || wet;
          both = both || (wet && !is_boundary(flags(p - up, b)));
        }
        all += any;
        two += both;
      },
      surface, thin);
  return surface > 0 ? double(thin) / double(surface) : 0.0;
}

}  // namespace lattiflow::detail

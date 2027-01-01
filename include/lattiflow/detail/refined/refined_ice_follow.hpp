// Adaptive refinement with ice (docs/algorithms/ice.md): the finest level lies around the surface of the ice.
//
// Every block with cells of the surface, or with some closer than kIceMargin cells of the finest level, is on that
// level. A block that is made or removed therefore holds water or ice alone, and its new cells take their phase from
// the cells at their place. What moves with the moments of change_blocks() is the temperature and the part N of its
// flux that is not carried by the flow, as for every lattice scalar, but in ice too; the share of water of a coarse
// cell goes to its fine cells as it is, so that latent heat is kept.
//
// In salt water the melting point differs from cell to cell, so heat does not follow from the temperature and the share
// of water alone: the heat itself and the salt that the ice holds move too. The salinity goes with the finite volumes.
#pragma once

#include "lattiflow/detail/refined/refined_ice.hpp"

namespace lattiflow::detail {

constexpr double kIceMargin = 8.0;

// The surface of the ice in the blocks of level L, for find_boxes().
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::find_ice(int L, int first) {
  const Level& l = levels_[L];
  const FlagView flags = l.flags;
  const CView water = ice_.phi[L];
  const BoxView box = follow_.box;
  const CellId ice = ice_.id;
  const int wanted = follow_.rule.max_level - 1;
  const Real margin = Real(std::ldexp(kIceMargin, L - follow_.rule.max_level));
  const bool salted = salty();
  const CView c = l.sc[ice_.law.temperature].c;
  const FView salinity = salted ? fv_.levels[L].sc.at(ice_.law.salt).now : FView();
  const IceLaw<Real> law = ice_law();
  Kokkos::parallel_for(
      "lattiflow::find_ice", Policy(0, Shape::interior * index_t(l.nblocks)), KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Shape::interior;
        int x[3];
        Shape::coords(idx - b * index_t(Shape::interior), x[0], x[1], x[2]);
        const int p = Shape::index(x[0], x[1], x[2]);
        const CellId id = flags(p, b);
        if (is_boundary(id) && id != ice) return;
        // in salt water ice holds a little water far from the surface, and water shares its salt with any ice in the cell
        bool front = salted ? id != ice && water(p, b) < Real(1) : water(p, b) > Real(0.01) && water(p, b) < Real(0.99);
        const bool cold = salted && id != ice &&  // freezes where it touches a wall
                          c(p, b) < law.tm - law.slope * salinity(Weno::Shape::index(x[0], x[1], x[2]), 0, b);
        for (int i = 1; i < SS::Q; ++i) {
          const CellId there = flags(p + Shape::up(SS::cx(i), SS::cy(i), SS::cz(i)), b);
          front = front || (id == ice ? !is_boundary(there) : there == ice) || (cold && is_boundary(there));
        }
        if (!front) return;
        for (int a = 0; a < S::dim; ++a) {
          Kokkos::atomic_min(&box(a, wanted, first + b), float(Real(x[a]) - margin));
          Kokkos::atomic_min(&box(S::dim + a, wanted, first + b), float(-(Real(x[a]) + Real(1) + margin)));
        }
      });
}

// Before the new blocks are filled: T and N in the columns of the moments, the records of the blocks that stay, the
// ids, the share of water and the salt in the ice of all new blocks. Returns per level and row of the moments the
// share of water, the phase (0 water, 1 ice, -1 wall, 2 cells of both: a mean beside the new blocks, which gives no
// slope), the salt in the ice and the heat.
template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::ice_transfer(const std::vector<PhaseMoves>& moves, std::vector<Level>& next)
    -> std::vector<IceRows> {
  constexpr index_t N = Shape::interior;
  constexpr int H = B / 2;
  const int s = ice_.law.temperature, at = kMoments<D> + s * kScalarMoments<D>, nlev = int(next.size());
  const CellId ice = ice_.id;
  const IceLaw<Real> law = ice_law();
  const Real ref = Real(scalars_[s].reference), cs2 = Real(SS::cs2);
  const bool unused = set_at_ < 0;  // the state is set anew after this
  const bool salted = salty();
  const std::vector<CView> before = ice_.phi, held_before = ice_.salt;
  std::vector<CView> water, held;
  for (const Level& l : next) {
    water.emplace_back("lattiflow::refined_water", Shape::cells, l.nbr.extent(1));
    Kokkos::deep_copy(water.back(), Real(1));
    if (salted) held.emplace_back("lattiflow::refined_ice_salt", Shape::cells, l.nbr.extent(1));
  }
  std::vector<IceRows> rows;
  for (int L = 0; L < int(moves.size()) && !unused; ++L) {
    rows.emplace_back("lattiflow::refined_ice_rows", moves[L].mom.extent(0));
    if (L >= num_levels() || levels_[L].nblocks == 0) continue;
    if (L < nlev) {
      const CellList own = std::exchange(levels_[L].mom_cells, moves[L].before);
      ice_records(L, next[L].mom_new);
      levels_[L].mom_cells = own;
    }
    const auto pull = ice_pull(L);
    const CellList cells = moves[L].cells;
    const MView mom = moves[L].mom;
    const IceRows out = rows[L];
    const FlagView flags = levels_[L].flags;
    const CView c = levels_[L].sc[s].c, phi = before[L], salt = salted ? held_before[L] : CView();
    Kokkos::parallel_for(
        "lattiflow::rebuild_ice_cells", Policy(0, cells.extent(0)), KOKKOS_LAMBDA(const index_t k) {
          const int p = cells(k, 0), b = cells(k, 1);
          const CellId id = flags(p, b);
          out(k, 1) = id == ice ? Real(1) : is_boundary(id) ? Real(-1) : Real(0);
          out(k, 0) = phi(p, b);
          out(k, 2) = salt.data() != nullptr ? salt(p, b) : Real(0);
          out(k, 3) = 0;
          for (int a = 0; a <= S::dim; ++a) mom(k, at + a) = 0;
          if (is_boundary(id) && id != ice) return;
          int x, y, z, meets;
          Shape::place(p, x, y, z);
          Real h[SS::Q], J[3] = {0, 0, 0};
          bool by_ice;
          out(k, 3) = pull(x, y, z, b, h, by_ice, meets);
          for (int i = 1; i < SS::Q; ++i) {
            J[0] += h[i] * Real(SS::cx(i));
            J[1] += h[i] * Real(SS::cy(i));
            J[2] += h[i] * Real(SS::cz(i));
          }
          mom(k, at) = c(p, b);
          for (int a = 0; a < S::dim; ++a) mom(k, at + 1 + a) = J[a] - (id == ice ? Real(0) : (c(p, b) - ref) * mom(k, 1 + a));
        });
  }
  // N on level t for the same gradient as on level s: 2^(s-t) tau_t / tau_s, with tau of the phase
  for (int L = int(moves.size()) - 2; L >= 0 && !unused; --L) {
    const auto list = moves[L].mean;
    const MView fine = moves[L + 1].mom, mom = moves[L].mom;
    const IceRows in = rows[L + 1], out = rows[L];
    const Real up = Real(std::ldexp(1.0, L)), from = Real(std::ldexp(1.0, L + 1));
    Kokkos::parallel_for(
        "lattiflow::rebuild_ice_mean", Policy(0, list.extent(0) * N),
        KOKKOS_LAMBDA(const index_t idx) {
          const int k = idx / N, r = idx - k * N;
          int x, y, z;
          Shape::coords(r, x, y, z);
          const index_t f = index_t(list(k, 1 + x / H + 2 * (y / H) + 4 * (z / H))) * N +
                            2 * (x % H + B * (y % H + B * (z % H)));
          const index_t to = index_t(list(k, 0)) * N + r;
          Real sum[S::dim + 2] = {}, salt = 0, heat = 0;
          Real phase = in(f, 1);
          for (int c = 0; c < (1 << S::dim); ++c) {
            const index_t one = f + (c & 1) + B * (((c >> 1) & 1) + B * (c >> 2));
            if (in(one, 1) != phase) phase = Real(2);
            for (int a = 0; a <= S::dim; ++a) sum[a] += fine(one, at + a);
            sum[S::dim + 1] += in(one, 0);
            salt += in(one, 2);
            heat += in(one, 3);
          }
          const Real part = Real(1.0 / (1 << S::dim)), phi = part * sum[S::dim + 1], odd = law.odd(phi, cs2);
          const Real change = Real(2) * (up * odd + Real(0.5)) / (from * odd + Real(0.5));
          mom(to, at) = part * sum[0];
          for (int a = 1; a <= S::dim; ++a) mom(to, at + a) = change * part * sum[a];
          out(to, 0) = phi;
          out(to, 1) = phase;
          out(to, 2) = part * salt;
          out(to, 3) = part * heat;
        });
  }
  for (int L = 1; L < int(moves.size()) && !unused; ++L) {
    const auto list = moves[L].refine;
    const MView coarse = moves[L - 1].mom, mom = moves[L].mom;
    const IceRows in = rows[L - 1], out = rows[L];
    const Real down = Real(std::ldexp(1.0, L)), from = Real(std::ldexp(1.0, L - 1));
    Kokkos::parallel_for(
        "lattiflow::rebuild_ice_refine", Policy(0, list.extent(0) * N), KOKKOS_LAMBDA(const index_t idx) {
          const int k = idx / N, r = idx - k * N, part = list(k, 2), step[3] = {1, B, B * B};
          int x[3], c[3];  // as in FromCoarse
          Shape::coords(r, x[0], x[1], x[2]);
          for (int d = 0; d < 3; ++d) c[d] = (((part >> d) & 1) * B + x[d]) / 2;
          const index_t row = c[0] + B * (c[1] + B * c[2]), own = index_t(list(k, 1)) * N + row;
          const index_t to = index_t(list(k, 0)) * N + r;
          const Real phase = in(own, 1), odd = law.odd(in(own, 0), cs2);
          Real m[S::dim + 1], heat = in(own, 3);
          for (int j = 0; j <= S::dim; ++j) m[j] = coarse(own, at + j);
          for (int d = 0; d < S::dim; ++d) {
            const int lo = list(k, 3 + 2 * d), hi = list(k, 4 + 2 * d), across = (B - 1) * step[d];
            index_t a = c[d] > 0 ? own - step[d] : lo >= 0 ? index_t(lo) * N + row + across : -1;
            index_t b = c[d] < B - 1 ? own + step[d] : hi >= 0 ? index_t(hi) * N + row - across : -1;
            if (a >= 0 && in(a, 1) != phase) a = -1;  // slopes in one phase only
            if (b >= 0 && in(b, 1) != phase) b = -1;
            for (int j = 0; j <= S::dim; ++j) {
              const Real v = coarse(own, at + j);
              const Real slope = a >= 0 && b >= 0 ? Real(0.5) * (coarse(b, at + j) - coarse(a, at + j))
                                 : b >= 0         ? coarse(b, at + j) - v
                                 : a >= 0         ? v - coarse(a, at + j)
                                                  : Real(0);
              m[j] += (x[d] % 2 ? Real(0.25) : Real(-0.25)) * slope;
            }
            const Real rise = a >= 0 && b >= 0 ? Real(0.5) * (in(b, 3) - in(a, 3)) : b >= 0 ? in(b, 3) - in(own, 3)
                              : a >= 0         ? in(own, 3) - in(a, 3) : Real(0);
            heat += (x[d] % 2 ? Real(0.25) : Real(-0.25)) * rise;
          }
          const Real change = Real(0.5) * (down * odd + Real(0.5)) / (from * odd + Real(0.5));
          mom(to, at) = m[0];
          for (int a = 1; a <= S::dim; ++a) mom(to, at + a) = change * m[a];
          out(to, 0) = in(own, 0);
          out(to, 1) = phase;
          out(to, 2) = in(own, 2);
          out(to, 3) = heat;
        });
  }
  for (int L = 0; L < nlev && !unused; ++L) {
    const auto blocks = moves[L].blocks;
    const IceRows in = rows[L];
    const bool there = L < num_levels();
    const FlagView was = there ? levels_[L].flags : FlagView(), flags = next[L].flags;
    const CView phi_was = there ? before[L] : CView(), phi = water[L];
    const CView salt_was = salted && there ? held_before[L] : CView(), salt = salted ? held[L] : CView();
    const NbrView nbr = next[L].nbr;
    const index_t n = nbr.extent(1);
    long long mixed = 0;
    Kokkos::parallel_reduce(
        "lattiflow::rebuild_ice_ids", Policy(0, n * N),
        KOKKOS_LAMBDA(const index_t idx, long long& both) {
          const int b = idx / N, r = idx - b * N, old = blocks(b, 0);
          int x, y, z;
          Shape::coords(r, x, y, z);
          const int p = Shape::index(x, y, z);
          const index_t row = old >= 0 ? 0 : index_t(blocks(b, 1)) * N + r;
          phi(p, b) = old >= 0 ? phi_was(p, old) : in(row, 0);
          if (salt.data() != nullptr) salt(p, b) = old >= 0 ? salt_was(p, old) : in(row, 2);
          if (old >= 0 ? was(p, old) == ice : in(row, 1) == Real(1)) flags(p, b) = ice;
          if (old < 0 && in(row, 1) == Real(2)) ++both;
        },
        mixed);
    if (mixed > 0)
      throw std::runtime_error("lattiflow::RefinedSolver: the surface of the ice lies in blocks that would become coarser");
    Kokkos::parallel_for(  // the halo cells: as the block beside, else as the cells inside next to them
        "lattiflow::rebuild_ice_halo_ids", Policy(0, n * Shape::cells), KOKKOS_LAMBDA(const index_t idx) {
          const int b = idx / Shape::cells, p = idx - b * index_t(Shape::cells);
          int c[3], d[3], near[3];
          Shape::place(p, c[0], c[1], c[2]);
          for (int a = 0; a < 3; ++a) {
            d[a] = a >= D ? 0 : c[a] < 0 ? -1 : c[a] >= B ? 1 : 0;
            near[a] = c[a] - d[a];
          }
          if ((d[0] == 0 && d[1] == 0 && d[2] == 0) || is_boundary(flags(p, b))) return;
          const int nb = nbr((d[0] + 1) + 3 * (d[1] + 1) + 9 * (d[2] + 1), b);
          if (nb >= 0) {
            if (flags(Shape::index(c[0] - d[0] * B, c[1] - d[1] * B, c[2] - d[2] * B), nb) == ice) flags(p, b) = ice;
            return;
          }
          for (int k = 0; k < (D == 3 ? 27 : 9); ++k) {  // the nearest first, then those around it; walls do not count
            const int j = (k + (D == 3 ? 13 : 4)) % (D == 3 ? 27 : 9);
            const int q[3] = {near[0] + j % 3 - 1, near[1] + j / 3 % 3 - 1, near[2] + (D == 3 ? j / 9 - 1 : 0)};
            bool inside = true;
            for (int a = 0; a < D; ++a) inside = inside && q[a] >= 0 && q[a] < B;
            if (!inside) continue;
            const CellId id = flags(Shape::index(q[0], q[1], q[2]), b);
            if (is_boundary(id) && id != ice) continue;
            if (id == ice) flags(p, b) = ice;
            return;
          }
        });
  }
  ice_.phi = water;
  ice_.salt = held;
  if (salted) ice_.give = CView("lattiflow::refined_ice_give", Shape::cells, next.back().nbr.extent(1));
  ice_.next = FlagView("lattiflow::refined_ice_ids", Shape::cells, next.back().nbr.extent(1));
  return rows;
}

// The populations of the heat in the new blocks of level L: copied, or from T, N and the share of water.
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::ice_fill(int L, const PhaseMoves& moves, const IceRows& rows,
                                                     const FView& h_was, const CView& c_was, const FView& h,
                                                     const CView& c) {
  constexpr index_t N = Shape::interior;
  const int s = ice_.law.temperature, at = kMoments<D> + s * kScalarMoments<D>;
  const auto blocks = moves.blocks;
  const MView mom = moves.mom;
  const CView water = ice_.phi[L], held = salty() ? ice_.salt[L] : CView();
  const IceLaw<Real> law = ice_law();
  const Real ref = Real(scalars_[s].reference), scale = Real(std::ldexp(1.0, L));
  Kokkos::parallel_for(
      "lattiflow::rebuild_ice", Policy(0, index_t(blocks.extent(0)) * N), KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / N, r = idx - b * N, old = blocks(b, 0);
        int x, y, z;
        Shape::coords(r, x, y, z);
        const int p = Shape::index(x, y, z);
        if (old >= 0) {
          for (int i = 0; i < SS::Q; ++i) h(p, i, b) = h_was(p, i, old);
          c(p, b) = c_was(p, old);
          return;
        }
        const index_t row = index_t(blocks(b, 1)) * N + r;
        if (rows(row, 1) < Real(0)) {  // a wall: never read
          for (int i = 0; i < SS::Q; ++i) h(p, i, b) = 0;
          c(p, b) = 0;
          return;
        }
        Real T, phi = water(p, b), ru[3] = {0, 0, 0}, n[3] = {0, 0, 0};
        const bool salted = held.data() != nullptr;
        const Real H = salted ? rows(row, 3) : law.heat(mom(row, at), phi, Real(0));
        if (salted && rows(row, 1) == Real(0))  // water far from the ice, maybe colder than its melting point
          phi = 1, T = H - law.latent;
        else
          law.state(H, salted ? law.slope * held(p, b) : Real(0), T, phi);
        for (int a = 0; a < S::dim; ++a) {
          if (rows(row, 1) == Real(0)) ru[a] = mom(row, 1 + a);
          n[a] = mom(row, at + 1 + a);
        }
        const Real kn = Real(1) - Real(1) / (scale * law.odd(phi, Real(SS::cs2)) + Real(0.5));
        for (int i = 0; i < SS::Q; ++i) {
          const Real cn = Real(SS::cx(i)) * n[0] + Real(SS::cy(i)) * n[1] + Real(SS::cz(i)) * n[2];
          h(p, i, b) = ice_feq<SS>(i, law.part, H, T, ru[0], ru[1], ru[2], ref) +
                       kn * Real(SS::w(i)) * Real(1.0 / SS::cs2) * cn;
        }
        c(p, b) = T;
        water(p, b) = phi;
      });
}

}  // namespace lattiflow::detail

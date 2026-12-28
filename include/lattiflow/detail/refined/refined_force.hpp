// Force and torque on a bounce-back wall of the refined solver by momentum
// exchange (docs/algorithms/momentum_exchange.md, docs/methods.md §12): the
// regular solver's MomentumExchange (momentum_exchange.hpp) on the blocks of
// one level.
//
// Every link from a fluid cell x of this level along c_k into a cell of the
// wall carries c_k (f*_k(x) + f_i(x)) per step of this level, with f_i
// (i = opp(k)) the population bounced back into x by the rule of the time
// step (bounce_back(), or interpolated_bb() where the cell has wall fractions
// q: boundary.hpp, refined_links.hpp). The kernel sums over the interior
// cells of every block. The wall cell x + c_k may lie in the block's halo:
// the halo holds the ids of the neighbours, of this level or another, so
// every link is counted once, at the fluid cell that owns it.
//
// The sums are in this level's lattice units; the torque arm
// r = x + q c_k - centre (q = 1/2 without a wall fraction) is in level-0
// cells. RefinedKokkosSolver::
// boundary_force() multiplies the sum of level L by 2^(-(dim - 1) L) to get
// level-0 units: a level-L link carries 2^(-dim L) of the mass of a level-0
// link, 2^L times per level-0 step. The same holds for the mass that the links
// bring into the fluid (boundary_flow()).
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/boundary.hpp"
#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/cell/grid.hpp"
#include "lattiflow/detail/refined/refined_blocks.hpp"
#include "lattiflow/detail/refined/refined_links.hpp"
#include "lattiflow/detail/cell/stencils.hpp"

namespace lattiflow::detail {

template <class S, class Real, class FView, class FlagView, class TableView, class CoordView,
          class NbrView, int B>
struct BlockMomentumExchange {
  using value_type = double[];
  using size_type = int;
  using Shape = BlockShape<S::dim, B, Real>;
  int value_count = 7;  // Fx, Fy, Fz, Tx, Ty, Tz, mass into the fluid
  FView f;              // (padded cell, i, block): post-collision populations f*
  FlagView flags;       // halo cells hold the neighbours' ids
  TableView table;
  CoordView coords;     // (block, a): block coordinates at this level
  CellId id;            // the wall
  double h;             // cell size of this level, 2^-L level-0 cells
  double centre[3];     // level-0 units
  NbrView nbr;          // same-level neighbour blocks (read_up)
  BlockLinks<typename FView::device_type> links;  // wall fractions, or empty
  FView bc_u;           // inlet profile velocities, or empty

  KOKKOS_FUNCTION void init(value_type v) const {
    for (int k = 0; k < value_count; ++k) v[k] = 0;
  }
  KOKKOS_FUNCTION void join(value_type dst, const value_type src) const {
    for (int k = 0; k < value_count; ++k) dst[k] += src[k];
  }
  KOKKOS_FUNCTION void operator()(const index_t idx, value_type acc) const {
    const int b = idx / Shape::interior;
    int x, y, z;
    Shape::coords(idx - b * Shape::interior, x, y, z);
    const int p = Shape::index(x, y, z);
    if (is_boundary(flags(p, b))) return;
    const int row = links.at(p, b);
    const auto link_fns = make_link_fns(
        [&](int k) { return links.frac(row, k); },
        [&](int k) { return double(read_up<S, B, Real>(f, nbr, x, y, z, b, k)); },
        [&](int k) { return !is_boundary(flags(p + Shape::up(S::cx(k), S::cy(k), S::cz(k)), b)); });
    for (int k = 1; k < S::Q; ++k) {
      // downstream cell x + c_k: is it part of the wall?
      const int pw = p - Shape::up(S::cx(k), S::cy(k), S::cz(k));
      if (flags(pw, b) != id) continue;
      const int i = S::opp(k);
      BcEntry<double> e{kBcBounceBack, double(table(id).ux), double(table(id).uy),
                        double(table(id).uz), double(table(id).rho)};
      if (table(id).profile && bc_u.data() != nullptr) {
        e.ux = double(table(id).amp) * double(bc_u(pw, 0, b));
        e.uy = double(table(id).amp) * double(bc_u(pw, 1, b));
        e.uz = double(table(id).amp) * double(bc_u(pw, 2, b));
      }
      double rho_w = e.rho;  // a moving wall: the local density as in boundary.hpp
      if (table(id).local_rho && moving_links_balanced<S>(table, [&](int j) {
            return flags(p + Shape::up(S::cx(j), S::cy(j), S::cz(j)), b);
          })) {
        rho_w = 0.0;
        for (int j = 0; j < S::Q; ++j) rho_w += double(f(p, j, b));
      }
      const double fk = f(p, k, b), fi = f(p, i, b);
      const double plain = bounce_back<S>(i, fk, e, rho_w);
      const double back = interpolated_bb<double>(link_fns, k, i, fk, fi, plain);
      const double m = fk + back;  // f*_k + f_i
      const double c[3] = {double(S::cx(k)), double(S::cy(k)), double(S::cz(k))};
      const double q = links.frac(row, k) >= 0 ? links.frac(row, k) : 0.5;
      const double r[3] = {
          (coords(b, 0) * B + x + 0.5 + q * c[0]) * h - centre[0],
          (coords(b, 1) * B + y + 0.5 + q * c[1]) * h - centre[1],
          (S::dim == 3 ? (coords(b, 2) * B + z + 0.5 + q * c[2]) * h : 0.0) - centre[2]};
      for (int a = 0; a < 3; ++a) acc[a] += m * c[a];
      acc[3] += m * (r[1] * c[2] - r[2] * c[1]);
      acc[4] += m * (r[2] * c[0] - r[0] * c[2]);
      acc[5] += m * (r[0] * c[1] - r[1] * c[0]);
      acc[6] += (table(id).type == kBcPressure
                     ? pressure_link<S>(i, fk, e.rho, [&](int j) { return double(f(p, j, b)); })
                     : back) - fk;
    }
  }
};

}  // namespace lattiflow::detail

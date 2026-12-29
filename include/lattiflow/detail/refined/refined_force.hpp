// Force and torque on a bounce-back wall of the refined solver by momentum
// exchange (docs/algorithms/momentum_exchange.md, docs/methods.md §12):
// wall_force() (cell/body_force.hpp) summed over the blocks of one level.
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

#include "lattiflow/detail/cell/body_force.hpp"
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
  double rest;          // wall_force()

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
    const auto id_at = [&](int i) { return flags(p + Shape::up(S::cx(i), S::cy(i), S::cz(i)), b); };
    const int X[3] = {coords(b, 0) * B + x, coords(b, 1) * B + y, S::dim == 3 ? coords(b, 2) * B + z : 0};
    wall_force<S>(
        table, id, X, h, centre, id_at, [&](int j) { return double(f(p, j, b)); },
        make_link_fns([&](int k) { return links.frac(row, k); },
                      [&](int k) { return double(read_up<S, B, Real>(f, nbr, x, y, z, b, k)); },
                      [&](int k) { return !is_boundary(id_at(k)); }),
        [&](int i, double* u) {
          if (bc_u.data() == nullptr) return false;
          for (int a = 0; a < 3; ++a) u[a] = double(bc_u(p + Shape::up(S::cx(i), S::cy(i), S::cz(i)), a, b));
          return true;
        },
        rest, acc);
  }
};

}  // namespace lattiflow::detail

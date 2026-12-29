// Force and torque of the fluid on the medium of a porous zone on the refined
// solver: porous_force() (cell/body_force.hpp) summed over the blocks of one level.
//
// The kernel sums over the interior cells of every block of the level that
// carry the id of the zone
//
//   rho eps (nu_L / K_L + F_L |u|) u,   nu_L / K_L = nu_L 2^-2L / K,  F_L = 2^-L F_eps / sqrt(K),
//
// the drag of the last collision of that level in its lattice units, with rho and
// u of block_cell_values() (refined_output.hpp). The torque arm, cell centre -
// centre, is in level-0 cells. RefinedKokkosSolver::boundary_force() multiplies
// the sum of level L by 2^(-(dim - 1) L) to get level-0 units: a cell of level L
// has 2^(-dim L) of the volume of a level-0 cell and its drag acts 2^L times per
// level-0 step. In level-0 units this is the sum over the cells of
// rho eps (nu / K + F_eps |u| / sqrt(K)) u times the volume of the cell.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/body_force.hpp"
#include "lattiflow/detail/refined/refined_blocks.hpp"
#include "lattiflow/detail/refined/refined_output.hpp"

namespace lattiflow::detail {

template <class S, class SS, class Real, class FView, class FlagView, class TableView,
          class ScalarsT, class IbT, class Src, class CoordView, class NbrView, int B>
struct BlockPorousDrag {
  using value_type = double[];
  using size_type = int;
  using Shape = BlockShape<S::dim, B, Real>;
  int value_count = 6;  // Fx, Fy, Fz, Tx, Ty, Tz
  FView g, none;        // (padded cell, i, block): post-collision populations f*; an empty view
  FlagView flags;
  TableView table;
  ScalarsT sc;      // the arguments of block_cell_values(): the force of the last step
  Real fx, fy, fz;
  double nu, lv;    // lattice viscosity of this level, 2^-L
  IbT ib;
  Src src;
  CoordView coords;  // (block, a): block coordinates at this level
  CellId id;         // the zone
  double centre[3];  // level-0 units
  NbrView nbr;       // the blocks beside each block; a halo from another level is one step older

  KOKKOS_FUNCTION void init(value_type v) const {
    for (int k = 0; k < 6; ++k) v[k] = 0;
  }
  KOKKOS_FUNCTION void join(value_type dst, const value_type src_) const {
    for (int k = 0; k < 6; ++k) dst[k] += src_[k];
  }
  KOKKOS_FUNCTION void operator()(const index_t idx, value_type acc) const {
    const int b = idx / Shape::interior;
    int x, y, z;
    Shape::coords(idx - b * Shape::interior, x, y, z);
    const int p = Shape::index(x, y, z);
    if (flags(p, b) != id) return;
    double rho[3], u[3];
    block_cell_values<S, SS>(g, none, flags, table, sc, fx, fy, fz, nu, lv, 0, p, b, rho);
    block_cell_values<S, SS>(g, none, flags, table, sc, fx, fy, fz, nu, lv, 1, p, b, u, ib, src);
    const double r[3] = {(coords(b, 0) * B + x + 0.5) * lv - centre[0],
                         (coords(b, 1) * B + y + 0.5) * lv - centre[1],
                         (S::dim == 3 ? (coords(b, 2) * B + z + 0.5) * lv : 0.0) - centre[2]};
    porous_force<S>(
        table, id, nu, lv, rho[0], u, r,
        [&](int i) { return flags(p + Shape::up(S::cx(i), S::cy(i), S::cz(i)), b); },
        [&](int j) { return double(g(p, j, b)); },
        [&](int i, int j) { return double(read_at<S, B, Real>(g, nbr, x, y, z, b, i, j)); },
        [&](int i, double* F) { block_given_force<S, SS, B, Real>(sc, src, nbr, x, y, z, b, i, F); }, acc);
  }
};

}  // namespace lattiflow::detail

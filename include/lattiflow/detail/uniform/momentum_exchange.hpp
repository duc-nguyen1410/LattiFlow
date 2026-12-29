// Hydrodynamic force and torque on a wall by momentum exchange, and the mass that comes in through an
// inlet or outlet (boundary_flow()): wall_force() (cell/body_force.hpp) summed over the cells of a uniform
// grid.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/body_force.hpp"
#include "lattiflow/detail/cell/grid.hpp"
#include "lattiflow/detail/cell/stencils.hpp"

namespace lattiflow::detail {

template <class S, class Real, class FView, class FlagView, class TableView, class LinkIdx,
          class LinkQ>
struct MomentumExchange {
  using value_type = double[];
  using size_type = int;
  using Layout = typename FView::array_layout;
  int value_count = 7;  // Fx, Fy, Fz, Tx, Ty, Tz, mass into the fluid
  FView f;              // post-collision populations f*
  FlagView flags;
  TableView table;
  LinkIdx link_row;
  LinkQ link_q;
  CellId id;  // the wall
  int nx, ny, nz;
  double centre[3];
  FView bc_u;  // inlet profile velocities, or empty
  double rest;  // wall_force()

  KOKKOS_FUNCTION void init(value_type v) const {
    for (int k = 0; k < value_count; ++k) v[k] = 0;
  }
  KOKKOS_FUNCTION void join(value_type dst, const value_type src) const {
    for (int k = 0; k < value_count; ++k) dst[k] += src[k];
  }
  KOKKOS_FUNCTION void operator()(const index_t idx, value_type acc) const {
    int x, y, z;
    cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
    if (is_boundary(flags(x, y, z))) return;
    const int row = link_row.data() != nullptr ? link_row(x, y, z) : -1;
    const Upstream<S> up(x, y, z, nx, ny, nz);
    const auto id_at = [&](int i) {
      int xs, ys, zs;
      up(i, xs, ys, zs);
      return flags(xs, ys, zs);
    };
    const int X[3] = {x, y, z};
    wall_force<S>(
        table, id, X, 1.0, centre, id_at, [&](int j) { return double(f(x, y, z, j)); },
        make_link_fns([&](int k) { return row >= 0 ? double(link_q(row, k)) : -1.0; },
                      [&](int k) {  // x - c_k
                        int xs, ys, zs;
                        up(k, xs, ys, zs);
                        return double(f(xs, ys, zs, k));
                      },
                      [&](int k) { return !is_boundary(id_at(k)); }),
        [&](int i, double* u) {
          if (bc_u.data() == nullptr) return false;
          int xs, ys, zs;
          up(i, xs, ys, zs);
          for (int a = 0; a < 3; ++a) u[a] = double(bc_u(xs, ys, zs, a));
          return true;
        },
        rest, acc);
  }
};

}  // namespace lattiflow::detail

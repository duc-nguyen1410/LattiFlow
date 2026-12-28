// Force and torque of the fluid on the medium of a porous zone (docs/methods.md §9).
//
// In a cell of the zone the collision takes the drag of Guo & Zhao (2002) from the
// fluid (porous_flow(), forcing.hpp), so the medium gets the opposite:
//
//   F = sum_cells rho eps (nu / K + F_eps |u| / sqrt(K)) u,   T = sum_cells r x (...),
//
// with rho and u of cell_moments() (fields.hpp): the velocity of the last collision,
// rho u = j + F_total / 2, read back from the stored populations. The sum is the
// momentum that the medium took from the fluid in the last time step. The body force
// on the fluid in the zone (eps G per cell) is part of it in a steady flow: the fluid
// passes it on to the medium. r: cell centre - centre.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/uniform/fields.hpp"
#include "lattiflow/detail/cell/grid.hpp"

namespace lattiflow::detail {

template <class S, class FView, class FlagView, class TableView, class ForcingT>
struct PorousDrag {
  using value_type = double[];
  using size_type = int;
  using Layout = typename FView::array_layout;
  int value_count = 6;  // Fx, Fy, Fz, Tx, Ty, Tz
  FView f;              // post-collision populations f*
  FlagView flags;
  TableView table;
  ForcingT forcing;  // the force of the last step (output_forcing)
  double nu;         // lattice viscosity of that step
  CellId id;         // the zone
  int nx, ny, nz;
  double centre[3];

  KOKKOS_FUNCTION void init(value_type v) const {
    for (int k = 0; k < 6; ++k) v[k] = 0;
  }
  KOKKOS_FUNCTION void join(value_type dst, const value_type src) const {
    for (int k = 0; k < 6; ++k) dst[k] += src[k];
  }
  KOKKOS_FUNCTION void operator()(const index_t idx, value_type acc) const {
    int x, y, z;
    cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
    if (flags(x, y, z) != id) return;
    double rho, u[3];
    cell_moments<S>(f, flags, table, forcing, nu, x, y, z, rho, u[0], u[1], u[2]);
    const auto e = table(id);
    const double speed = Kokkos::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    const double k = rho * double(e.porosity) * (nu * double(e.inv_k) + double(e.fe) * speed);
    const double d[3] = {k * u[0], k * u[1], k * u[2]};
    const double r[3] = {x + 0.5 - centre[0], y + 0.5 - centre[1],
                         (S::dim == 3 ? z + 0.5 : 0.0) - centre[2]};
    for (int a = 0; a < 3; ++a) acc[a] += d[a];
    acc[3] += r[1] * d[2] - r[2] * d[1];
    acc[4] += r[2] * d[0] - r[0] * d[2];
    acc[5] += r[0] * d[1] - r[1] * d[0];
  }
};

}  // namespace lattiflow::detail

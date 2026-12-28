// Hydrodynamic force and torque on a wall by momentum exchange
// (docs/methods.md §12, Ladd 1994; Mei et al. 2002 for curved walls).
//
// Every link from a fluid cell x along c_k into a cell of the wall carries
// the momentum c_k (f*_k(x) + f_i(x)) per step, with f_i (i = opp(k)) the
// population bounced back into x (interpolated where link fractions exist):
//
//   F = sum_links c_k (f*_k(x) + f_i(x)),   T = sum_links r x (...),
//
// with the torque arm r = x + q c_k - centre (the wall point). The mass that they bring into the
// fluid per step, sum_links f_i(x) - f*_k(x), is the flow through an inlet or outlet (boundary_flow()).
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/boundary.hpp"
#include "lattiflow/detail/cell/boundary_table.hpp"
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
    const auto links = make_link_fns(
        [&](int k) { return row >= 0 ? double(link_q(row, k)) : -1.0; },
        [&](int k) {  // x - c_k
          return double(f(wrap(x - S::cx(k), nx), wrap(y - S::cy(k), ny),
                          S::dim == 3 ? wrap(z - S::cz(k), nz) : 0, k));
        },
        [&](int k) {
          return !is_boundary(flags(wrap(x - S::cx(k), nx), wrap(y - S::cy(k), ny),
                                    S::dim == 3 ? wrap(z - S::cz(k), nz) : 0));
        });
    for (int k = 1; k < S::Q; ++k) {
      // downstream cell x + c_k: is it part of the wall?
      const int xs = wrap(x + S::cx(k), nx), ys = wrap(y + S::cy(k), ny);
      const int zs = S::dim == 3 ? wrap(z + S::cz(k), nz) : 0;
      if (flags(xs, ys, zs) != id) continue;
      const int i = S::opp(k);
      BcEntry<double> b{kBcBounceBack, double(table(id).ux), double(table(id).uy),
                        double(table(id).uz), double(table(id).rho)};
      if (table(id).profile && bc_u.data() != nullptr) {
        b.ux = double(table(id).amp) * double(bc_u(xs, ys, zs, 0));
        b.uy = double(table(id).amp) * double(bc_u(xs, ys, zs, 1));
        b.uz = double(table(id).amp) * double(bc_u(xs, ys, zs, 2));
      }
      double rho_w = b.rho;  // a moving wall: the local density as in boundary.hpp
      if (table(id).local_rho && moving_links_balanced<S>(table, [&](int j) {
            return flags(wrap(x - S::cx(j), nx), wrap(y - S::cy(j), ny),
                         S::dim == 3 ? wrap(z - S::cz(j), nz) : 0);
          })) {
        rho_w = 0.0;
        for (int j = 0; j < S::Q; ++j) rho_w += double(f(x, y, z, j));
      }
      const double fk = f(x, y, z, k), fi = f(x, y, z, i);
      const double plain = bounce_back<S>(i, fk, b, rho_w);
      const double back = interpolated_bb<double>(links, k, i, fk, fi, plain);
      const double m = fk + back;  // f*_k + f_i
      const double c[3] = {double(S::cx(k)), double(S::cy(k)), double(S::cz(k))};
      const double q = row >= 0 && link_q(row, k) >= 0 ? double(link_q(row, k)) : 0.5;
      const double r[3] = {x + 0.5 + q * c[0] - centre[0], y + 0.5 + q * c[1] - centre[1],
                           (S::dim == 3 ? z + 0.5 + q * c[2] : 0.0) - centre[2]};
      for (int a = 0; a < 3; ++a) acc[a] += m * c[a];
      acc[3] += m * (r[1] * c[2] - r[2] * c[1]);
      acc[4] += m * (r[2] * c[0] - r[0] * c[2]);
      acc[5] += m * (r[0] * c[1] - r[1] * c[0]);
      acc[6] += (table(id).type == kBcPressure
                     ? pressure_link<S>(i, fk, b.rho, [&](int j) { return double(f(x, y, z, j)); })
                     : back) - fk;
    }
  }
};

}  // namespace lattiflow::detail

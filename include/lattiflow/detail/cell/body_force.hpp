// Force and torque of the fluid on a body: what one cell gives. The kernels that go over the cells of a
// grid are in uniform/momentum_exchange.hpp, uniform/porous_force.hpp, refined/refined_force.hpp and
// refined/refined_porous_force.hpp.
//
//   wall_force() ... momentum exchange (docs/methods.md §12, Ladd 1994; Mei et al. 2002 for curved
//                    walls). Every link from a fluid cell x along c_k into a cell of the wall carries
//                    the momentum c_k (f*_k(x) + f_i(x)) per step, with f_i (i = opp(k)) the population
//                    bounced back into x (interpolated where link fractions exist). It acts at the wall
//                    point x + q c_k, q = 1/2 without a link fraction. The mass that the links bring
//                    into the fluid, sum_links f_i(x) - f*_k(x), is the flow through an inlet or outlet.
//   porous_force() . the drag of a porous zone in one of its cells and the pressure on its solid part at
//                    the surface (docs/methods.md §9, porous_surface_force() in flow_cell.hpp).
//
// A grid gives the access to its cells: id_at(i) the id of the cell x - c_i, h the width of a cell.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/boundary.hpp"
#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/cell/flow_cell.hpp"
#include "lattiflow/detail/cell/stencils.hpp"

namespace lattiflow::detail {

// The force w at the place r to acc = {Fx, Fy, Fz, Tx, Ty, Tz}.
KOKKOS_FORCEINLINE_FUNCTION void add_force_at(const double (&r)[3], const double (&w)[3], double* acc) {
  for (int a = 0; a < 3; ++a) acc[a] += w[a];
  acc[3] += r[1] * w[2] - r[2] * w[1];
  acc[4] += r[2] * w[0] - r[0] * w[2];
  acc[5] += r[0] * w[1] - r[1] * w[0];
}

// The links of the fluid cell X (its place in cells of the level) into the wall `id`. f(j): f*_j of the
// cell, links: as in boundary.hpp, inlet(i, u): the velocity of an inlet with a profile at x - c_i, false
// if there is none. centre: of the torque, in the unit of h. rest: density whose pressure does not count, 1 with
// openings (mark_opening()): the wall of a vessel is open there, so that the pressure at rest would not cancel.
// acc: force, torque, mass into the fluid.
template <class S, class TableView, class NbrId, class OwnF, class Links, class Inlet>
KOKKOS_INLINE_FUNCTION void wall_force(const TableView& table, CellId id, const int (&X)[3], double h,
                                       const double* centre, const NbrId& id_at, const OwnF& f,
                                       const Links& links, const Inlet& inlet, double rest, double* acc) {
  const auto& e = table(id);
  for (int k = 1; k < S::Q; ++k) {
    const int i = S::opp(k);  // the cell x + c_k = x - c_i: is it part of the wall?
    if (id_at(i) != id) continue;
    BcEntry<double> b{kBcBounceBack, double(e.ux), double(e.uy), double(e.uz), double(e.rho)};
    double u[3];
    if (e.profile && inlet(i, u)) {
      b.ux = double(e.amp) * u[0];
      b.uy = double(e.amp) * u[1];
      b.uz = double(e.amp) * u[2];
    }
    double rho_w = b.rho;  // a moving wall: the local density as in boundary.hpp
    if (e.local_rho && moving_links_balanced<S>(table, id_at)) {
      rho_w = 0.0;
      for (int j = 0; j < S::Q; ++j) rho_w += f(j);
    }
    const double fk = f(k), fi = f(i);
    const double plain = bounce_back<S>(i, fk, b, rho_w);
    const double back = e.type == kBcPressure ? pressure_link<S>(i, fk, b.rho, f)
                                              : interpolated_bb<double>(links, k, i, fk, fi, plain);
    const double m = fk + back - 2.0 * rest * double(S::w(k));  // f*_k + f_i
    const double c[3] = {double(S::cx(k)), double(S::cy(k)), double(S::cz(k))};
    const double q = links.q(k) >= 0 ? links.q(k) : 0.5;
    double r[3];
    for (int a = 0; a < 3; ++a) r[a] = (a < S::dim ? (X[a] + 0.5 + q * c[a]) * h : 0.0) - centre[a];
    add_force_at(r, {m * c[0], m * c[1], m * c[2]}, acc);
    acc[6] += back - fk;
  }
}

// A cell of the porous zone `id` at r (cell centre - centre of the torque, in cells of level 0) with rho and u
// of the last collision. In the cell the collision takes the drag of Guo & Zhao (2002) from the fluid
// (porous_flow(), forcing.hpp), so the medium gets the opposite, rho eps (nu / K + F_eps |u| / sqrt(K)) u, in
// the units of the level: K / h^2 and F_eps h. nu: viscosity of the level. own(j): f*_j of the cell, f_at(i, j)
// that of the cell x - c_i, given(i, F): the body force there.
template <class S, class TableView, class NbrId, class OwnF, class FAt, class Given>
KOKKOS_INLINE_FUNCTION void porous_force(const TableView& table, CellId id, double nu, double h, double rho,
                                         const double (&u)[3], const double (&r)[3], const NbrId& id_at,
                                         const OwnF& own, const FAt& f_at, const Given& given, double* acc) {
  const auto e = table(id);
  const double speed = Kokkos::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
  const double k = rho * double(e.porosity) * (nu * double(e.inv_k) * h * h + double(e.fe) * h * speed);
  add_force_at(r, {k * u[0], k * u[1], k * u[2]}, acc);
  porous_surface_force<S>(table, id_at, own, id, f_at, given, 3 * nu, h, [&](int i, double p) {
    const double c[3] = {double(S::cx(i)), double(S::cy(i)), double(S::cz(i))};
    add_force_at({r[0] - 0.5 * h * c[0], r[1] - 0.5 * h * c[1], r[2] - 0.5 * h * c[2]},
                 {p * c[0], p * c[1], p * c[2]}, acc);
  });
}

}  // namespace lattiflow::detail

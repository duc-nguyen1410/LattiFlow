// Initial states and outputs of the regular solver: populations from (rho, u),
// and (rho, u) / total mass from the populations.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/boundary_table.hpp"
#include "lattiflow/detail/equilibrium.hpp"
#include "lattiflow/detail/forcing.hpp"
#include "lattiflow/detail/grid.hpp"
#include "lattiflow/detail/stencils.hpp"

namespace lattiflow::detail {

// Set both population buffers to the equilibrium of uniform (rho, u).
template <class S, class Exec, class FView>
void fill_uniform(const FView& f, const FView& f2, double rho, double ux, double uy, double uz) {
  using Layout = typename FView::array_layout;
  using Real = typename FView::non_const_value_type;
  const int nx = f.extent(0), ny = f.extent(1), nz = f.extent(2);
  Kokkos::parallel_for(
      "lattiflow::fill_uniform", Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        LATTIFLOW_UNROLL
        for (int i = 0; i < S::Q; ++i) {
          const Real v = Real(feq<S, double>(i, rho, ux, uy, uz));
          f(x, y, z, i) = v;
          f2(x, y, z, i) = v;
        }
      });
}

// Equilibrium of per-cell fields. rho: (nx, ny, nz), u: (dim, nx, ny, nz),
// both double in Exec's memory. Evaluated in double, rounded once to Real.
template <class S, class Exec, class FView, class RhoView, class UView>
void fill_from_fields(const FView& f, const FView& f2, const RhoView& rho, const UView& u) {
  using Layout = typename FView::array_layout;
  using Real = typename FView::non_const_value_type;
  const int nx = f.extent(0), ny = f.extent(1), nz = f.extent(2);
  Kokkos::parallel_for(
      "lattiflow::fill_from_fields",
      Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        const double ux = u(0, x, y, z);
        const double uy = u(1, x, y, z);
        double uz = 0.0;
        if constexpr (S::dim == 3) uz = u(2, x, y, z);
        LATTIFLOW_UNROLL
        for (int i = 0; i < S::Q; ++i) {
          const Real v = Real(feq<S, double>(i, rho(x, y, z), ux, uy, uz));
          f(x, y, z, i) = v;
          f2(x, y, z, i) = v;
        }
      });
}

// Density and/or velocity in double (pass an empty view to skip one).
// Boundary cells report their boundary's density / velocity; porous cells the
// superficial (Darcy) velocity. nu: lattice viscosity.
template <class S, class Exec, class FView, class FlagView, class TableView, class ForcingT,
          class RhoView, class UView>
void compute_moments(const FView& f, const FlagView& flags, const TableView& table,
                     const ForcingT& forcing, const RhoView& rho, const UView& u, double nu) {
  using Layout = typename FView::array_layout;
  const int nx = f.extent(0), ny = f.extent(1), nz = f.extent(2);
  const bool want_rho = rho.data() != nullptr;
  const bool want_u = u.data() != nullptr;
  Kokkos::parallel_for(
      "lattiflow::compute_moments",
      Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        double r, vx, vy, vz;
        const CellId id = flags(x, y, z);
        if (is_boundary(id)) {
          const auto b = table(id);
          r = b.rho;
          vx = b.ux;
          vy = b.uy;
          vz = b.uz;
        } else {
          double jx = 0.0, jy = 0.0, jz = 0.0;
          r = 0.0;
          LATTIFLOW_UNROLL
          for (int i = 0; i < S::Q; ++i) {
            const double fi = f(x, y, z, i);
            r += fi;
            jx += fi * S::cx(i);
            jy += fi * S::cy(i);
            jz += fi * S::cz(i);
          }
          double fx, fy, fz;
          forcing.at(x, y, z, fx, fy, fz);
          if (id >= kFirstPorousId) {
            const auto e = table(id);
            const double j[3] = {jx, jy, jz}, Fb[3] = {fx, fy, fz};
            double uu[3], F[3];
            porous_flow(r, j, Fb, double(e.porosity), nu * double(e.inv_k), double(e.fe), uu, F);
            vx = uu[0];
            vy = uu[1];
            vz = uu[2];
          } else {
            vx = (jx + 0.5 * fx) / r;
            vy = (jy + 0.5 * fy) / r;
            vz = (jz + 0.5 * fz) / r;
          }
        }
        if (want_rho) rho(x, y, z) = r;
        if (want_u) {
          u(0, x, y, z) = vx;
          u(1, x, y, z) = vy;
          if constexpr (S::dim == 3) u(2, x, y, z) = vz;
        }
      });
}

// Sum of all populations over fluid cells, accumulated in double: the fluid
// mass (flow) or the total amount of a scalar.
template <class S, class Exec, class FView, class FlagView>
double sum_populations(const FView& f, const FlagView& flags) {
  using Layout = typename FView::array_layout;
  const int nx = f.extent(0), ny = f.extent(1), nz = f.extent(2);
  double total = 0.0;
  Kokkos::parallel_reduce(
      "lattiflow::sum_populations",
      Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx, double& acc) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        if (is_boundary(flags(x, y, z))) return;
        LATTIFLOW_UNROLL
        for (int i = 0; i < S::Q; ++i) acc += double(f(x, y, z, i));
      },
      total);
  return total;
}

}  // namespace lattiflow::detail

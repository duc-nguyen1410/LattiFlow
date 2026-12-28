// Initial states and outputs of the regular solver: populations from (rho, u),
// and (rho, u) / point probes / total mass from the populations.
#pragma once

#include <string>

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/cell/equilibrium.hpp"
#include "lattiflow/detail/cell/forcing.hpp"
#include "lattiflow/detail/cell/grid.hpp"
#include "lattiflow/detail/cell/scalar.hpp"
#include "lattiflow/detail/cell/stencils.hpp"

namespace lattiflow::detail {

// The stored populations are post-collision f*, which the outputs read as
// rho u = j* - F/2 (cell_moments). So that a state set with a body force reads
// back as the given u (and the run is not shifted by half a step), fluid cells
// store f^eq(rho, u + F/(2 rho)): j* = rho u + F/2, as after a collision whose
// velocity was u. F: the force per cell (forcing.at), in a sponge layer with
// the sponge force of this u, -sig rho (u - ut). Boundary cells store
// f^eq(rho, u). In porous and Brinkman cells the force of that collision
// includes the drag, which the outputs take out again (a sponge: sponge_porous):
//   porous zone (velocity_post, forcing.hpp; nu: lattice viscosity):
//     j* = rho u (1 - a - b |u|) + eps F/2,  a = eps nu / (2 K),  b = eps F_eps / (2 sqrt(K))
//   Brinkman cell (skip = the Brinkman field alpha, or an empty view: none):
//     j* = rho u (1 - alpha/2) + F/2
template <class S, class FlagView, class TableView, class ForcingT, class SkipView>
KOKKOS_INLINE_FUNCTION void add_half_force(const FlagView& flags, const TableView& table,
                                           const ForcingT& forcing, const SkipView& skip,
                                           double nu, int x, int y, int z, double rho,
                                           double& ux, double& uy, double& uz) {
  const CellId id = flags(x, y, z);
  if (is_boundary(id)) return;
  double fx, fy, fz;
  forcing.at(x, y, z, fx, fy, fz);
  if (id >= kFirstPorousId) {
    const auto e = table(id);
    const double eps = e.porosity;
    double Fb[3] = {fx, fy, fz}, nuk = nu * double(e.inv_k);
    const double sig = forcing.template sigma<double>(x, y, z);
    if (sig > 0.0) {
      double ut[3];
      forcing.target(x, y, z, ut);
      sponge_porous(sig, ut, rho, eps, Fb, nuk);
    }
    const double keep =
        1.0 - 0.5 * eps * (nuk + double(e.fe) * Kokkos::sqrt(ux * ux + uy * uy + uz * uz));
    ux = ux * keep + 0.5 * eps * Fb[0] / rho;
    uy = uy * keep + 0.5 * eps * Fb[1] / rho;
    if constexpr (S::dim == 3) uz = uz * keep + 0.5 * eps * Fb[2] / rho;
    return;
  }
  if (skip.data() && skip(x, y, z) != 0.0) {
    const double keep = 1.0 - 0.5 * double(skip(x, y, z));
    ux *= keep;
    uy *= keep;
    uz *= keep;
  } else {
    const double sig = forcing.template sigma<double>(x, y, z);
    if (sig > 0.0) {
      double ut[3];
      forcing.target(x, y, z, ut);
      double w[6], wq[3];
      forcing.matrix(x, y, z, w);
      const double q[3] = {rho * (ux - ut[0]), rho * (uy - ut[1]), rho * (uz - ut[2])};
      drag_matrix(w, q, wq);
      fx -= sig * wq[0];
      fy -= sig * wq[1];
      fz -= sig * wq[2];
    }
  }
  ux += 0.5 * fx / rho;
  uy += 0.5 * fy / rho;
  if constexpr (S::dim == 3) uz += 0.5 * fz / rho;
}

// Set both population buffers to the equilibrium of uniform (rho, u), with
// the half force of add_half_force.
template <class S, class Exec, class FView, class FlagView, class TableView, class ForcingT,
          class SkipView>
void fill_uniform(const FView& f, const FView& f2, const FlagView& flags, const TableView& table,
                  const ForcingT& forcing, const SkipView& skip, double nu,
                  double rho, double ux0, double uy0, double uz0) {
  using Layout = typename FView::array_layout;
  using Real = typename FView::non_const_value_type;
  const int nx = f.extent(0), ny = f.extent(1), nz = f.extent(2);
  Kokkos::parallel_for(
      "lattiflow::fill_uniform", Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        double ux = ux0, uy = uy0, uz = uz0;
        add_half_force<S>(flags, table, forcing, skip, nu, x, y, z, rho, ux, uy, uz);
        LATTIFLOW_UNROLL
        for (int i = 0; i < S::Q; ++i) {
          const Real v = Real(feq<S, double>(i, rho, ux, uy, uz));
          f(x, y, z, i) = v;
          f2(x, y, z, i) = v;
        }
      });
}

// Equilibrium of per-cell fields, with the half force of add_half_force.
// rho: (nx, ny, nz), u: (dim, nx, ny, nz), both double in Exec's memory.
// Evaluated in double, rounded once to Real.
template <class S, class Exec, class FView, class FlagView, class TableView, class ForcingT,
          class RhoView, class UView, class SkipView>
void fill_from_fields(const FView& f, const FView& f2, const FlagView& flags,
                      const TableView& table, const ForcingT& forcing, const SkipView& skip,
                      double nu, const RhoView& rho, const UView& u) {
  using Layout = typename FView::array_layout;
  using Real = typename FView::non_const_value_type;
  const int nx = f.extent(0), ny = f.extent(1), nz = f.extent(2);
  Kokkos::parallel_for(
      "lattiflow::fill_from_fields",
      Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        double ux = u(0, x, y, z);
        double uy = u(1, x, y, z);
        double uz = 0.0;
        if constexpr (S::dim == 3) uz = u(2, x, y, z);
        add_half_force<S>(flags, table, forcing, skip, nu, x, y, z, rho(x, y, z), ux, uy, uz);
        LATTIFLOW_UNROLL
        for (int i = 0; i < S::Q; ++i) {
          const Real v = Real(feq<S, double>(i, rho(x, y, z), ux, uy, uz));
          f(x, y, z, i) = v;
          f2(x, y, z, i) = v;
        }
      });
}

// Density r and velocity v of cell (x, y, z) in double, from the stored
// post-collision populations: the velocity of the last collision. Boundary cells
// report their boundary's density / velocity; porous cells the superficial
// (Darcy) velocity. nu: lattice viscosity. Shared by compute_moments and
// probe_cells, so probes equal the full fields exactly.
// bc_u: the inlet profiles (set_boundary_profile), or empty.
template <class S, class FView, class FlagView, class TableView, class ForcingT>
KOKKOS_INLINE_FUNCTION void cell_moments(const FView& f, const FlagView& flags,
                                         const TableView& table, const ForcingT& forcing,
                                         double nu, int x, int y, int z, double& r, double& vx,
                                         double& vy, double& vz, const FView& bc_u = FView()) {
  const CellId id = flags(x, y, z);
  if (is_boundary(id)) {
    const auto b = table(id);
    const bool profile = b.profile && bc_u.data() != nullptr;
    r = b.rho;
    vx = profile ? double(b.amp) * double(bc_u(x, y, z, 0)) : double(b.ux);
    vy = profile ? double(b.amp) * double(bc_u(x, y, z, 1)) : double(b.uy);
    vz = profile ? double(b.amp) * double(bc_u(x, y, z, 2)) : double(b.uz);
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
    // f holds post-collision populations: rho u = j* - F/2 (forcing.hpp)
    double fx, fy, fz;
    forcing.at(x, y, z, fx, fy, fz);
    const double j[3] = {jx, jy, jz};
    double Fb[3] = {fx, fy, fz};
    double uu[3];
    const bool porous = id >= kFirstPorousId;
    double eps = 1, nuk = 0, fe = 0;
    if (porous) {
      const auto e = table(id);
      eps = e.porosity;
      nuk = nu * double(e.inv_k);
      fe = e.fe;
    }
    const double sig = forcing.template sigma<double>(x, y, z);
    if (sig > 0.0) {  // sponge layer: its force is part of F (forcing.hpp)
      double ut[3];
      double w[6];
      forcing.matrix(x, y, z, w);
      forcing.target(x, y, z, ut);
      if (porous)
        sponge_porous(sig, ut, r, eps, Fb, nuk);
      else
        sponge_force(sig, w, ut, r, jx, jy, jz, Fb[0], Fb[1], Fb[2], -0.5);
    }
    velocity_post(r, j, Fb, porous, eps, nuk, fe, uu);
    vx = uu[0];
    vy = uu[1];
    vz = uu[2];
  }
}

// Density and/or velocity in double (pass an empty view to skip one), see
// cell_moments.
template <class S, class Exec, class FView, class FlagView, class TableView, class ForcingT,
          class RhoView, class UView>
void compute_moments(const FView& f, const FlagView& flags, const TableView& table,
                     const ForcingT& forcing, const RhoView& rho, const UView& u, double nu,
                     const FView& bc_u = FView()) {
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
        cell_moments<S>(f, flags, table, forcing, nu, x, y, z, r, vx, vy, vz, bc_u);
        if (want_rho) rho(x, y, z) = r;
        if (want_u) {
          u(0, x, y, z) = vx;
          u(1, x, y, z) = vy;
          if constexpr (S::dim == 3) u(2, x, y, z) = vz;
        }
      });
}

// The density in double and the largest mass fluxes of the fluid cells, in one pass, for the start
// of a window of the finite-volume scalars: cell, the largest sum over the axes of
// |rho u_a| in one cell; axis[a], the largest |rho u_a| wherever it occurs.
template <class S, class Exec, class FView, class FlagView, class TableView, class ForcingT,
          class RhoView>
void density_and_flux(const FView& f, const FlagView& flags, const TableView& table,
                      const ForcingT& forcing, const RhoView& rho, double nu, const FView& bc_u,
                      double& cell, double (&axis)[3]) {
  using Layout = typename FView::array_layout;
  const int nx = f.extent(0), ny = f.extent(1), nz = f.extent(2);
  Kokkos::parallel_reduce(
      "lattiflow::fv_start", Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx, double& s, double& m0, double& m1, double& m2) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        double r, vx, vy, vz;
        cell_moments<S>(f, flags, table, forcing, nu, x, y, z, r, vx, vy, vz, bc_u);
        rho(x, y, z) = r;
        if (is_boundary(flags(x, y, z))) return;
        const double jx = Kokkos::fabs(r * vx), jy = Kokkos::fabs(r * vy);
        const double jz = S::dim == 3 ? Kokkos::fabs(r * vz) : 0.0;
        s = Kokkos::fmax(s, jx + jy + jz);
        m0 = Kokkos::fmax(m0, jx);
        m1 = Kokkos::fmax(m1, jy);
        m2 = Kokkos::fmax(m2, jz);
      },
      Kokkos::Max<double>(cell), Kokkos::Max<double>(axis[0]), Kokkos::Max<double>(axis[1]),
      Kokkos::Max<double>(axis[2]));
}

// Point probes: rho, u and the scalars at listed cells, by the per-cell code
// of compute_moments / compute_scalar, so they equal density(), velocity()
// and scalar() there exactly. cells(p, :) = (x, y, z); writes out(p, :) =
// rho, u_0 .. u_{dim-1}, C_0 .. C_{ns-1}. h: the ns scalar populations;
// stored: the per-cell values of the scalars with a source term (cell_scalar).
template <class S, class SS, class Exec, class FView, class FlagView, class TableView,
          class ForcingT, class CellView, class OutView, class Stored>
void probe_cells(const FView& f, const Kokkos::Array<FView, kMaxScalars>& h, int ns,
                 const FlagView& flags, const TableView& table, const ForcingT& forcing,
                 double nu, const CellView& cells, const OutView& out,
                 const Kokkos::Array<Stored, kMaxScalars>& stored, const FView& bc_u = FView()) {
  Kokkos::parallel_for(
      "lattiflow::probe_cells", Kokkos::RangePolicy<Exec>(0, int(cells.extent(0))),
      KOKKOS_LAMBDA(const int p) {
        const int x = cells(p, 0), y = cells(p, 1), z = cells(p, 2);
        double r, v[3];
        cell_moments<S>(f, flags, table, forcing, nu, x, y, z, r, v[0], v[1], v[2], bc_u);
        out(p, 0) = r;
        for (int d = 0; d < S::dim; ++d) out(p, 1 + d) = v[d];
        for (int s = 0; s < ns; ++s)
          out(p, 1 + S::dim + s) = cell_scalar<SS>(h[s], flags, table, s, x, y, z, stored[s]);
      });
}

// Scalar populations at equilibrium with the mass flux rho u of the stored flow
// (cell_moments: the velocity the outputs give), for C given per cell (C order
// view) or uniformly (pass an empty view and `uniform`). Also fills the per-cell
// value c_out used by the buoyancy force. With a source term (src.on[s]) the
// populations get C + Q/2, as after a collision whose value was C. alpha: the Brinkman
// field of the stored flow, or an empty view; its velocity is that of cell_moments
// divided by 1 - alpha/2 (adjoint_solver.hpp fix_velocity). ref: scalar_feq().
template <class S, class SS, class Exec, class FView, class COut, class CView, class FlagView,
          class TableView, class ForcingT, class Src, class AView>
void fill_scalar(const FView& h, const FView& h2, const COut& c_out, const FView& f,
                 const FlagView& flags, const TableView& table, const ForcingT& forcing, double nu,
                 const CView& cvals, double uniform, const Src& src, int s, const AView& alpha,
                 double ref) {
  using Layout = typename FView::array_layout;
  using Real = typename FView::non_const_value_type;
  const int nx = f.extent(0), ny = f.extent(1), nz = f.extent(2);
  const bool per_cell = cvals.data() != nullptr, brinkman = alpha.data() != nullptr;
  Kokkos::parallel_for(
      "lattiflow::fill_scalar", Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        double r, vx, vy, vz;  // read before c_out is written: it is part of a buoyancy force
        cell_moments<S>(f, flags, table, forcing, nu, x, y, z, r, vx, vy, vz);
        if (brinkman && !is_boundary(flags(x, y, z))) r /= 1.0 - 0.5 * double(alpha(x, y, z));
        const double jx = r * vx, jy = r * vy, jz = r * vz;
        double c = per_cell ? cvals(x, y, z) : uniform;
        c_out(x, y, z) = Real(c);
        if (src.on[s])
          c += 0.5 * double(src.source(s, x, y, z, Real(jx), Real(jy), Real(jz), Real(c)));
        LATTIFLOW_UNROLL
        for (int i = 0; i < SS::Q; ++i) {
          const Real v = Real(scalar_feq<SS, double>(i, c, jx, jy, jz, ref));
          h(x, y, z, i) = v;
          h2(x, y, z, i) = v;
        }
      });
}

// The stored populations of a scalar with a source term hold sum_i h*_i =
// C + Q/2 (scalar.hpp). When its source changes from `before` to `after`
// (set_scalar_source, set_sponge) they are shifted by (Q_after - Q_before) / 2,
// so that the value C (kept in c) does not jump. The flux is that of the stored
// flow populations (cell_moments).
template <class S, class SS, class Exec, class FView, class CView, class FlagView,
          class TableView, class ForcingT, class Src>
void shift_scalar_source(const FView& h, const CView& c, const FView& f, const FlagView& flags,
                         const TableView& table, const ForcingT& forcing, double nu,
                         const Src& before, const Src& after, int s) {
  using Layout = typename FView::array_layout;
  using Real = typename FView::non_const_value_type;
  const int nx = f.extent(0), ny = f.extent(1), nz = f.extent(2);
  Kokkos::parallel_for(
      "lattiflow::shift_scalar_source",
      Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        if (is_boundary(flags(x, y, z))) return;
        double r, vx, vy, vz;
        cell_moments<S>(f, flags, table, forcing, nu, x, y, z, r, vx, vy, vz);
        const Real jx = Real(r * vx), jy = Real(r * vy), jz = Real(r * vz), cv = c(x, y, z);
        Real d = 0;
        if (after.on[s]) d += after.source(s, x, y, z, jx, jy, jz, cv);
        if (before.on[s]) d -= before.source(s, x, y, z, jx, jy, jz, cv);
        d *= Real(0.5);
        LATTIFLOW_UNROLL
        for (int i = 0; i < SS::Q; ++i) h(x, y, z, i) += scalar_feq<SS>(i, d, jx, jy, jz);
      });
}

// The same for the reaction of a scalar (set_reaction), whose rates per cell were `before` and are now
// `after` (empty: none).
template <class S, class SS, class Exec, class FView, class CView, class FlagView, class TableView,
          class ForcingT>
void shift_reaction(const FView& h, const FView& f, const FlagView& flags, const TableView& table,
                    const ForcingT& forcing, double nu, const CView& before, const CView& after) {
  using Layout = typename FView::array_layout;
  using Real = typename FView::non_const_value_type;
  const int nx = f.extent(0), ny = f.extent(1), nz = f.extent(2);
  Kokkos::parallel_for(
      "lattiflow::shift_reaction",
      Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        if (is_boundary(flags(x, y, z))) return;
        double r, vx, vy, vz;
        cell_moments<S>(f, flags, table, forcing, nu, x, y, z, r, vx, vy, vz);
        const Real jx = Real(r * vx), jy = Real(r * vy), jz = Real(r * vz);
        Real d = 0;
        if (after.data() != nullptr) d += after(x, y, z);
        if (before.data() != nullptr) d -= before(x, y, z);
        d *= Real(0.5);
        LATTIFLOW_UNROLL
        for (int i = 0; i < SS::Q; ++i) h(x, y, z, i) += scalar_feq<SS>(i, d, jx, jy, jz);
      });
}

// The value C of scalar s per fluid cell from its stored populations, for a
// scalar with a source term: sum_i h*_i = C + Q/2 solved for C (set_populations).
template <class S, class SS, class Exec, class FView, class CView, class FlagView,
          class TableView, class ForcingT, class Src>
void scalar_from_populations(const FView& h, const CView& c, const FView& f,
                             const FlagView& flags, const TableView& table,
                             const ForcingT& forcing, double nu, const Src& src, int s) {
  using Layout = typename FView::array_layout;
  using Real = typename FView::non_const_value_type;
  const int nx = f.extent(0), ny = f.extent(1), nz = f.extent(2);
  Kokkos::parallel_for(
      "lattiflow::scalar_from_populations",
      Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        if (is_boundary(flags(x, y, z))) return;
        double r, vx, vy, vz;
        cell_moments<S>(f, flags, table, forcing, nu, x, y, z, r, vx, vy, vz);
        Real m = 0;
        LATTIFLOW_UNROLL
        for (int i = 0; i < SS::Q; ++i) m += h(x, y, z, i);
        c(x, y, z) = src.value_post(s, x, y, z, Real(r * vx), Real(r * vy), Real(r * vz), m);
      });
}

// Sum of a per-cell value over fluid cells, in double.
template <class Exec, class CView, class FlagView>
double sum_cells(const CView& c, const FlagView& flags) {
  using Layout = typename CView::array_layout;
  const int nx = c.extent(0), ny = c.extent(1), nz = c.extent(2);
  double total = 0.0;
  Kokkos::parallel_reduce(
      "lattiflow::sum_cells", Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx, double& acc) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        if (!is_boundary(flags(x, y, z))) acc += double(c(x, y, z));
      },
      total);
  return total;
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

// A per-cell view of the kernels (Real) from a device view of doubles (nx, ny, nz).
template <class Real, class CView, class Exec, class DView>
CView cells_from(const DView& values, int nx, int ny, int nz, const char* label) {
  CView out(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), nx, ny, nz);
  Kokkos::parallel_for(
      "lattiflow::cells_from",
      Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {nx, ny, nz}),
      KOKKOS_LAMBDA(const int x, const int y, const int z) {
        out(x, y, z) = Real(values(x, y, z));
      });
  return out;
}

}  // namespace lattiflow::detail

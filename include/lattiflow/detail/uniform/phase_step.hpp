// The two-phase time step of the regular (dense) solver (docs/methods.md §18).
// Two kernels per step, both pull-streaming from the previous step's
// post-collision populations:
//
//   PhaseSum            phi(x) = sum_i h_i(x)   after streaming (needed by the
//                       neighbours' gradients in the next kernel)
//   PhaseStreamCollide  stream g and h, walls, then phase_cell() (phase_field.hpp):
//                       gradients, chemical potential, forces, both collisions
//
// With PhaseField::scheme = Weno5 there is no h: PhaseMove (phase_volumes.hpp) takes the place of
// PhaseSum.
//
// plus the initial state and the outputs (phi, rho, p, u).
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/cell/cell_values.hpp"
#include "lattiflow/detail/cell/equilibrium.hpp"
#include "lattiflow/detail/cell/grid.hpp"
#include "lattiflow/detail/cell/phase_field.hpp"
#include "lattiflow/detail/cell/phase_volumes.hpp"
#include "lattiflow/detail/cell/stencils.hpp"

namespace lattiflow::detail {

// Upstream neighbour x - c_i (sign = -1) or downstream x + c_i (sign = +1),
// periodic wrap.
template <class S>
KOKKOS_FORCEINLINE_FUNCTION void phase_nbr(int i, int sign, int x, int y, int z, int nx, int ny,
                                           int nz, int& xs, int& ys, int& zs) {
  xs = wrap(x + sign * S::cx(i), nx);
  ys = wrap(y + sign * S::cy(i), ny);
  zs = 0;
  if constexpr (S::dim == 3) zs = wrap(z + sign * S::cz(i), nz);
}

// phi = sum_i h_i of every fluid cell after streaming (bounce-back at walls).
template <class S, class Real, class FView, class CView, class FlagView>
struct PhaseSum {
  using Layout = typename FView::array_layout;
  FView h_in;
  FlagView flags;
  CView phi;
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    int x, y, z;
    cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
    if (is_boundary(flags(x, y, z))) return;
    Real s = 0;
    LATTIFLOW_UNROLL
    for (int i = 0; i < S::Q; ++i) {
      int xs, ys, zs;
      phase_nbr<S>(i, -1, x, y, z, nx, ny, nz, xs, ys, zs);
      s += is_boundary(flags(xs, ys, zs)) ? Real(h_in(x, y, z, S::opp(i))) : Real(h_in(xs, ys, zs, i));
    }
    phi(x, y, z) = s;
  }
};

// out = phi one step later, by finite volumes, from u and s of the last step.
template <class S, class Real, class CView, class FlagView>
struct PhaseMove {
  using Layout = typename CView::array_layout;
  CView phi, out, u[3], s[3];
  FlagView flags;
  Real mobility;
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    int x, y, z;
    cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
    if (is_boundary(flags(x, y, z))) return;
    const auto at = [&](const auto& view, int dx, int dy, int dz) {
      return view(wrap(x + dx, nx), wrap(y + dy, ny), S::dim == 3 ? wrap(z + dz, nz) : 0);
    };
    out(x, y, z) = phase_volume_step<S, Real>(
        mobility, [&](int dx, int dy, int dz) { return at(phi, dx, dy, dz); },
        [&](int a, int dx, int dy, int dz) { return at(s[a], dx, dy, dz); },
        [&](int a, int dx, int dy, int dz) { return at(u[a], dx, dy, dz); },
        [&](int dx, int dy, int dz) { return is_boundary(at(flags, dx, dy, dz)); });
  }
};

// Streaming, walls and phase_cell() on every fluid cell: (g, h) at t -> t + 1.
// Also stores p and u of the cell for the outputs. flags, own_ids: the ids of the
// neighbours and of the cell itself (step_cells() in step_cells.hpp). Angles: some wall has a contact
// angle other than 90 degrees; a kernel of its own, because one more read per link costs up to 4 % on a GPU.
// Volumes: the phase is moved by PhaseMove: no h, and s of each cell is stored for its next step.
template <class S, class Real, class FView, class CView, class FlagView, class TableView,
          class Model, class OwnIds = FlagView, bool Angles = false, bool Volumes = false>
struct PhaseStreamCollide {
  using Layout = typename FView::array_layout;
  FView g_in, h_in, g_out, h_out;
  CView phi;
  FlagView flags;
  TableView table;
  PhaseParams<Real> pp;
  CView p_out, ux_out, uy_out, uz_out;
  int nx, ny, nz;
  Model model;
  OwnIds own_ids = {};
  // With Angles: phi at x + c_i where that cell is a wall (wall_phase()). At 90 degrees it is the cell's own.
  CellValues<Real, typename FView::device_type> in_wall = {};
  CView s_out[3] = {};

  KOKKOS_FORCEINLINE_FUNCTION void operator()(const index_t idx) const {
    int x, y, z;
    cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
    if (is_boundary(own_ids(x, y, z))) return;

    // 1 + 2. streaming and walls
    Real g[S::Q], h[S::Q];
    LATTIFLOW_UNROLL
    for (int i = 0; i < S::Q; ++i) {
      int xs, ys, zs;
      phase_nbr<S>(i, -1, x, y, z, nx, ny, nz, xs, ys, zs);
      if (is_boundary(flags(xs, ys, zs))) continue;  // phase_boundaries() below
      g[i] = g_in(xs, ys, zs, i);
      if constexpr (!Volumes) h[i] = h_in(xs, ys, zs, i);
    }
    phase_boundaries<S, Real>(
        table,
        [&](int i) {
          int xs, ys, zs;
          phase_nbr<S>(i, -1, x, y, z, nx, ny, nz, xs, ys, zs);
          return flags(xs, ys, zs);
        },
        [&](int i) { return Real(g_in(x, y, z, i)); },
        [&](int i) {
          if constexpr (Volumes) return Real(0);
          else return Real(h_in(x, y, z, i));
        },
        g, h);
    if constexpr (Volumes) {  // phase_cell() then computes nothing for h that is used
      LATTIFLOW_UNROLL
      for (int i = 0; i < S::Q; ++i) h[i] = Real(0);
    }

    // 3 - 5. interface, forces, collisions
    const Real phi_c = phi(x, y, z);
    [[maybe_unused]] const auto wall = [&] {
      if constexpr (Angles) return in_wall.links(idx, phi(x, y, z));
      else return 0;
    }();
    const auto out = phase_cell<S, Real>(
        pp, g, h, phi_c,
        [&](int i) {
          int xs, ys, zs;
          phase_nbr<S>(i, +1, x, y, z, nx, ny, nz, xs, ys, zs);
          if constexpr (Angles) {
            const Real& beside = is_boundary(flags(xs, ys, zs)) ? wall[i] : phi(xs, ys, zs);
            return beside;
          } else {
            return is_boundary(flags(xs, ys, zs)) ? phi_c : Real(phi(xs, ys, zs));
          }
        },
        [&](int i, Real v) { g_out(x, y, z, i) = v; },
        [&](int i, Real v) {
          if constexpr (!Volumes) h_out(x, y, z, i) = v;
        },
        model);
    if constexpr (Volumes) {
      LATTIFLOW_UNROLL
      for (int a = 0; a < S::dim; ++a) s_out[a](x, y, z) = out.sharp[a];
    }
    p_out(x, y, z) = out.p;
    ux_out(x, y, z) = out.u[0];
    uy_out(x, y, z) = out.u[1];
    uz_out(x, y, z) = out.u[2];
  }
};

// Initial state from phi and p (C order, double, in Exec's memory; an empty
// pres view means p = 0): fluid at rest, h_i = w_i phi, g_i = w_i p* with
// p* = p / (rho(phi) c_s^2), in both buffers. Boundary cells get phi = p = 0. h may be empty.
template <class S, class Exec, class FView, class CView, class FlagView, class PhiView, class PReal>
void fill_phase(const FView& g, const FView& g2, const FView& h, const FView& h2, const CView& phi,
                const CView& p, const CView (&u)[3], const FlagView& flags, const PhiView& values,
                const PhiView& pres, const PhaseParams<PReal>& pp) {
  using Layout = typename FView::array_layout;
  using Real = typename FView::non_const_value_type;
  const int nx = g.extent(0), ny = g.extent(1), nz = g.extent(2);
  const CView ux = u[0], uy = u[1], uz = u[2];
  const bool has_p = pres.data() != nullptr, has_h = h.data() != nullptr;
  Kokkos::parallel_for(
      "lattiflow::fill_phase", Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        const bool wall = is_boundary(flags(x, y, z));
        const double v = wall ? 0.0 : values(x, y, z);
        const double pv = (wall || !has_p) ? 0.0 : pres(x, y, z);
        Real rho, nu;
        phase_properties(pp, Real(v), rho, nu);
        const double ps = 3.0 * pv / double(rho);
        LATTIFLOW_UNROLL
        for (int i = 0; i < S::Q; ++i) {
          const Real hv = Real(S::w(i) * v), gv = Real(S::w(i) * ps);
          if (has_h) h(x, y, z, i) = h2(x, y, z, i) = hv;
          g(x, y, z, i) = gv;
          g2(x, y, z, i) = gv;
        }
        phi(x, y, z) = Real(v);
        p(x, y, z) = Real(pv);
        ux(x, y, z) = uy(x, y, z) = uz(x, y, z) = Real(0);
      });
}

// Outputs in double, C order (pass an empty view to skip one): phi, rho(phi),
// p and u of the last step. Boundary cells: phi = 0, rho = rho_L, p = 0,
// u = the wall velocity.
template <class S, class Exec, class CView, class FlagView, class TableView, class Real,
          class OutS, class OutV>
void compute_phase_outputs(const CView& phi, const CView& p, const CView (&u)[3],
                           const FlagView& flags, const TableView& table,
                           const PhaseParams<Real>& pp, const OutS& phi_out, const OutS& rho_out,
                           const OutS& p_out, const OutV& u_out) {
  using Layout = typename CView::array_layout;
  const int nx = phi.extent(0), ny = phi.extent(1), nz = phi.extent(2);
  const CView ux = u[0], uy = u[1], uz = u[2];
  const bool w_phi = phi_out.data() != nullptr, w_rho = rho_out.data() != nullptr,
             w_p = p_out.data() != nullptr, w_u = u_out.data() != nullptr;
  Kokkos::parallel_for(
      "lattiflow::compute_phase_outputs",
      Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        const CellId id = flags(x, y, z);
        const bool wall = is_boundary(id);
        const Real f = wall ? Real(0) : Real(phi(x, y, z));
        Real rho, nu;
        phase_properties(pp, f, rho, nu);
        if (w_phi) phi_out(x, y, z) = double(f);
        if (w_rho) rho_out(x, y, z) = double(rho);
        if (w_p) p_out(x, y, z) = wall ? 0.0 : double(p(x, y, z));
        if (w_u) {
          double v[3] = {double(ux(x, y, z)), double(uy(x, y, z)), double(uz(x, y, z))};
          if (wall) {
            const auto b = table(id);
            v[0] = b.ux;
            v[1] = b.uy;
            v[2] = b.uz;
          }
          for (int d = 0; d < S::dim; ++d) u_out(d, x, y, z) = v[d];
        }
      });
}

}  // namespace lattiflow::detail

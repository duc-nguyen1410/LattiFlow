// Passive scalars (temperature, concentration): advection-diffusion on
// D2Q5 / D3Q7 (docs/methods.md §7).
//
//   equilibrium : h_i^eq = w_i C (1 + c_i.j / c_s^2)  with the mass flux j = rho u
//                 (why rho u and not u: see time_step.hpp)
//   collision   : h*_i = h_i - omega_s (h_i - h_i^eq),  omega_s = 1 / (D / c_s^2 + 1/2)
//   value       : C = sum_i h_i
//
// Boundary links (pull, wall half-way):
//   zero flux : h_i(x) = h*_opp(i)(x)                   (bounce-back)
//   value C_w : h_i(x) = -h*_opp(i)(x) + 2 w_i C_w      (anti-bounce-back)
//   outflow   : h_i(x) = h*_i(x)                        (zero normal gradient)
//   flux q    : h_i(x) = h*_opp(i)(x) + q                (q into the fluid per unit
//               area and step: the link carries exactly h_i - h*_opp)
//   Robin     : flux q = h (C_inf - C_w) with the wall value of the value rule,
//               C_w = (h_i + h*_opp) / (2 w_i), solved for h_i:
//               h_i(x) = [(2 w_i - h) h*_opp(i)(x) + 2 w_i h C_inf] / (2 w_i + h)
//
// The scalars are updated inside the flow kernel (time_step.hpp), right after
// the flow at the same cell, so rho*u never leaves registers.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/boundary_table.hpp"
#include "lattiflow/detail/grid.hpp"
#include "lattiflow/detail/stencils.hpp"

namespace lattiflow::detail {

// Equilibrium of scalar population i for value c and mass flux (jx, jy, jz).
template <class SS, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real scalar_feq(int i, Real c, Real jx, Real jy, Real jz) {
  const Real cj = Real(SS::cx(i)) * jx + Real(SS::cy(i)) * jy + Real(SS::cz(i)) * jz;
  return Real(SS::w(i)) * c * (Real(1) + Real(1.0 / SS::cs2) * cj);
}

// Incoming scalar population i at a fluid cell whose upstream neighbour is
// boundary `e` (formulas at the top). h_own(k): this cell's h*_k.
template <class SS, class Real, class OwnH>
KOKKOS_FORCEINLINE_FUNCTION Real scalar_boundary(int i, int s, const BcEntry<Real>& e,
                                                 const OwnH& h_own) {
  const int type = e.scalar_type[s];
  // Outflow: first-order zero gradient. Linear extrapolation from the next
  // cell inward was tried and was less accurate near outlet corners.
  if (type == kScOutflow) return h_own(i);
  if (type == kScValue)
    return -h_own(SS::opp(i)) + Real(2) * Real(SS::w(i)) * e.scalar_value[s];
  if (type == kScFlux) return h_own(SS::opp(i)) + e.scalar_value[s];
  if (type == kScRobin) {
    const Real w2 = Real(2) * Real(SS::w(i)), h = e.scalar_transfer[s];
    return ((w2 - h) * h_own(SS::opp(i)) + w2 * h * e.scalar_value[s]) / (w2 + h);
  }
  return h_own(SS::opp(i));  // zero flux
}

template <class SS, class Real, class FView, class CView>
struct ScalarSet {
  using FViewIn = Kokkos::View<const Real****, typename FView::array_layout,
                               typename FView::device_type,
                               Kokkos::MemoryTraits<Kokkos::RandomAccess>>;
  int n = 0;  // number of scalars
  FViewIn h_in[kMaxScalars];
  FView h_out[kMaxScalars];
  CView c_out[kMaxScalars];  // C per cell for the buoyancy force, or empty
  Real omega[kMaxScalars] = {};

  // C of scalar s at cell (x, y, z) at the start of this step, from the input
  // populations. The collision conserves C, so this is the value the last
  // step stored in c_out, up to rounding; unlike c_out it is not written in
  // this pass, so any cell may read it.
  KOKKOS_FORCEINLINE_FUNCTION Real value_in(int s, int x, int y, int z) const {
    Real c = 0;
    LATTIFLOW_UNROLL
    for (int i = 0; i < SS::Q; ++i) c += Real(h_in[s](x, y, z, i));
    return c;
  }

  // Stream + collide scalar s at fluid cell (x, y, z), advected by the mass
  // flux (jx, jy, jz) = rho*u of this step's flow update.
  template <class FlagView, class TableView>
  KOKKOS_FORCEINLINE_FUNCTION void update(int s, int x, int y, int z, int nx, int ny, int nz,
                                          const FlagView& flags, const TableView& table, Real jx,
                                          Real jy, Real jz) const {
    const FViewIn& hi = h_in[s];
    const auto h_own = [&](int k) { return Real(hi(x, y, z, k)); };
    // streaming + boundaries
    Real h[SS::Q];
    Real c = 0;
    LATTIFLOW_UNROLL
    for (int i = 0; i < SS::Q; ++i) {
      const int xs = wrap(x - SS::cx(i), nx);
      const int ys = wrap(y - SS::cy(i), ny);
      int zs = 0;
      if constexpr (SS::dim == 3) zs = wrap(z - SS::cz(i), nz);
      const CellId id = flags(xs, ys, zs);
      h[i] = is_boundary(id) ? scalar_boundary<SS>(i, s, table(id), h_own) : hi(xs, ys, zs, i);
      c += h[i];
    }
    if (c_out[s].data() != nullptr) c_out[s](x, y, z) = c;
    // collision
    const Real om = omega[s];
    LATTIFLOW_UNROLL
    for (int i = 0; i < SS::Q; ++i)
      h_out[s](x, y, z, i) = h[i] - om * (h[i] - scalar_feq<SS>(i, c, jx, jy, jz));
  }
};

// Scalar populations at equilibrium with the current mass flux rho*u (from f,
// including the half force), for C given per cell (C order view) or uniformly
// (pass an empty view and `uniform`). Also fills the per-cell value c_out used
// by the buoyancy force.
template <class S, class SS, class Exec, class FView, class COut, class CView>
void fill_scalar(const FView& h, const FView& h2, const COut& c_out, const FView& f,
                 const CView& cvals, double uniform, const double force[3]) {
  using Layout = typename FView::array_layout;
  using Real = typename FView::non_const_value_type;
  const int nx = f.extent(0), ny = f.extent(1), nz = f.extent(2);
  const bool per_cell = cvals.data() != nullptr;
  const double fx = force[0], fy = force[1], fz = force[2];
  Kokkos::parallel_for(
      "lattiflow::fill_scalar", Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        double jx = 0, jy = 0, jz = 0;
        LATTIFLOW_UNROLL
        for (int i = 0; i < S::Q; ++i) {
          const double fi = f(x, y, z, i);
          jx += fi * S::cx(i);
          jy += fi * S::cy(i);
          jz += fi * S::cz(i);
        }
        const double c = per_cell ? cvals(x, y, z) : uniform;
        c_out(x, y, z) = Real(c);
        LATTIFLOW_UNROLL
        for (int i = 0; i < SS::Q; ++i) {
          // f holds post-collision populations: rho u = j* - F/2
          const Real v = Real(scalar_feq<SS, double>(i, c, jx - 0.5 * fx, jy - 0.5 * fy,
                                                     jz - 0.5 * fz));
          h(x, y, z, i) = v;
          h2(x, y, z, i) = v;
        }
      });
}

// Value of scalar s at cell (x, y, z). Boundary cells report their
// boundary's scalar_value[s].
template <class SS, class FView, class FlagView, class TableView>
KOKKOS_INLINE_FUNCTION double cell_scalar(const FView& h, const FlagView& flags,
                                          const TableView& table, int s, int x, int y, int z) {
  const CellId id = flags(x, y, z);
  if (is_boundary(id)) return table(id).scalar_value[s];
  double c = 0;
  LATTIFLOW_UNROLL
  for (int i = 0; i < SS::Q; ++i) c += double(h(x, y, z, i));
  return c;
}

// Value of scalar s per cell (see cell_scalar).
template <class SS, class Exec, class FView, class FlagView, class TableView, class OutView>
void compute_scalar(const FView& h, const FlagView& flags, const TableView& table,
                    const OutView& out, int s) {
  using Layout = typename FView::array_layout;
  const int nx = h.extent(0), ny = h.extent(1), nz = h.extent(2);
  Kokkos::parallel_for(
      "lattiflow::compute_scalar",
      Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        out(x, y, z) = cell_scalar<SS>(h, flags, table, s, x, y, z);
      });
}

}  // namespace lattiflow::detail
